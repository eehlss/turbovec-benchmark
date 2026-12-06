#!/usr/bin/env python3
"""turbovec 2/4-bit vs FAISS on public OpenAI text-embedding-3-large (1536-d).

Compares:
  - faiss_flat_ip          IndexFlatIP (exact; recall@10 = 1.0 by definition)
  - turbovec_4bit          TurboQuantIndex bit_width=4
  - turbovec_2bit          TurboQuantIndex bit_width=2
  - faiss_pqfastscan_4bit  IndexPQFastScan(m=dim, nbits=4)
  - faiss_indexpq          IndexPQ(m=dim//2, nbits=8)  # 4 bits/dim equivalent
  - faiss_hnswflat         IndexHNSWFlat(M=32)  # stand-in for HNSW/Qdrant

Inputs (same directory or --data-dir): base.npy, queries.npy, gt.npy
Outputs: results.json and results.md in --out-dir (default: script dir).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import tempfile
import time
import traceback
from pathlib import Path

import faiss
import numpy as np

K = 10
TRAIN_N = 20_000


def log(msg: str) -> None:
    print(msg, flush=True)


def rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        pass
    if os.name == "posix":
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
        except OSError:
            pass
        try:
            import resource

            # Linux ru_maxrss is KB; macOS is bytes
            val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if platform.system() == "Darwin":
                return val / (1024 * 1024)
            return val / 1024.0
        except Exception:
            pass
    return float("nan")


def recall_at_k(gt: np.ndarray, pred: np.ndarray, k: int) -> float:
    hits = 0
    for i in range(gt.shape[0]):
        hits += len(set(gt[i, :k].tolist()) & set(pred[i, :k].tolist()))
    return hits / (gt.shape[0] * k)


def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def timed(fn, repeats=1, warmup=0):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def file_mb(path: str) -> float:
    return os.path.getsize(path) / (1024 * 1024)


def normalize_copy(x: np.ndarray) -> np.ndarray:
    y = np.ascontiguousarray(x, dtype=np.float32)
    faiss.normalize_L2(y)
    return y


def measure_search(search_fn, xq, k, batch_repeats=5, single_repeats=20):
    nq = xq.shape[0]
    batch_times = timed(lambda: search_fn(xq, k), repeats=batch_repeats, warmup=1)
    single_times = timed(lambda: search_fn(xq[:1], k), repeats=single_repeats, warmup=2)
    batch_med = median(batch_times)
    return {
        "search_batch_nq": nq,
        "search_batch_median_s": round(batch_med, 4),
        "search_batch_ms_per_query": round(1000 * batch_med / nq, 4),
        "search_single_p50_ms": round(1000 * median(single_times), 4),
        "search_single_p90_ms": round(1000 * sorted(single_times)[int(0.9 * (len(single_times) - 1))], 4),
    }


def record(index_name, rec, results):
    results["indexes"][index_name] = rec
    log(
        f"{index_name}: recall@10={rec.get('recall@10')} "
        f"single_p50_ms={rec.get('search_single_p50_ms')} "
        f"batch_ms/q={rec.get('search_batch_ms_per_query')} "
        f"build_s={rec.get('build_s')} "
        f"index_mb={rec.get('index_file_mb')} "
        f"rss_mb={rec.get('rss_after_mb')}"
    )


def bench_flat(dim, xb, xq, gt, tmp: Path, results):
    rss0 = rss_mb()
    t0 = time.perf_counter()
    index = faiss.IndexFlatIP(dim)
    index.add(xb)
    build_s = time.perf_counter() - t0
    stats = measure_search(lambda q, k: index.search(q, k), xq, K)
    _, pred = index.search(xq, K)
    path = str(tmp / "flat.idx")
    t1 = time.perf_counter()
    faiss.write_index(index, path)
    write_s = time.perf_counter() - t1
    rec = {
        "factory": f"IndexFlatIP({dim})",
        "build_s": round(build_s, 3),
        "train_s": 0.0,
        "add_s": round(build_s, 3),
        "recall@10": round(recall_at_k(gt, pred, K), 4),
        "write_s": round(write_s, 3),
        "index_file_mb": round(file_mb(path), 2),
        "rss_before_mb": round(rss0, 1),
        "rss_after_mb": round(rss_mb(), 1),
        "peak_rss_mb": round(rss_mb(), 1),
        **stats,
    }
    record("faiss_flat_ip", rec, results)
    del index
    gc.collect()


def bench_turbovec(dim, xb, xq, gt, tmp: Path, results, bit_width: int):
    from turbovec import TurboQuantIndex

    name = f"turbovec_{bit_width}bit"
    rss0 = rss_mb()
    tqi = TurboQuantIndex(dim=dim, bit_width=bit_width)
    t0 = time.perf_counter()
    tqi.add(xb)
    build_s = time.perf_counter() - t0

    def _search(q, k):
        scores, idx = tqi.search(q, k=k)
        return scores, idx

    stats = measure_search(_search, xq, K)
    _, pred = tqi.search(xq, k=K)
    pred = np.asarray(pred)
    path = str(tmp / f"tv_{bit_width}.idx")
    t1 = time.perf_counter()
    if hasattr(tqi, "write"):
        tqi.write(path)
    else:
        tqi.sync(path)
    write_s = time.perf_counter() - t1
    rec = {
        "factory": f"TurboQuantIndex(dim={dim}, bit_width={bit_width})",
        "build_s": round(build_s, 3),
        "train_s": 0.0,
        "add_s": round(build_s, 3),
        "recall@10": round(recall_at_k(gt, pred, K), 4),
        "write_s": round(write_s, 3),
        "index_file_mb": round(file_mb(path), 2),
        "rss_before_mb": round(rss0, 1),
        "rss_after_mb": round(rss_mb(), 1),
        "peak_rss_mb": round(rss_mb(), 1),
        **stats,
    }
    record(name, rec, results)
    del tqi
    gc.collect()


def bench_pqfastscan(dim, xb, xq, gt, tmp: Path, results):
    rss0 = rss_mb()
    index = faiss.IndexPQFastScan(dim, dim, 4)
    train_n = min(TRAIN_N, xb.shape[0])
    t0 = time.perf_counter()
    index.train(xb[:train_n])
    train_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    index.add(xb)
    add_s = time.perf_counter() - t1
    stats = measure_search(lambda q, k: index.search(q, k), xq, K)
    _, pred = index.search(xq, K)
    path = str(tmp / "pqfs.idx")
    t2 = time.perf_counter()
    faiss.write_index(index, path)
    write_s = time.perf_counter() - t2
    rec = {
        "factory": f"IndexPQFastScan(dim={dim}, m={dim}, nbits=4)",
        "train_n": train_n,
        "train_s": round(train_s, 3),
        "add_s": round(add_s, 3),
        "build_s": round(train_s + add_s, 3),
        "recall@10": round(recall_at_k(gt, pred, K), 4),
        "write_s": round(write_s, 3),
        "index_file_mb": round(file_mb(path), 2),
        "rss_before_mb": round(rss0, 1),
        "rss_after_mb": round(rss_mb(), 1),
        "peak_rss_mb": round(rss_mb(), 1),
        **stats,
    }
    record("faiss_pqfastscan_4bit", rec, results)
    del index
    gc.collect()


def bench_indexpq(dim, xb, xq, gt, tmp: Path, results):
    rss0 = rss_mb()
    m = dim // 2
    index = faiss.IndexPQ(dim, m, 8)
    train_n = min(TRAIN_N, xb.shape[0])
    t0 = time.perf_counter()
    index.train(xb[:train_n])
    train_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    index.add(xb)
    add_s = time.perf_counter() - t1
    # PQ is slower; fewer batch repeats
    stats = measure_search(lambda q, k: index.search(q, k), xq, K, batch_repeats=3, single_repeats=10)
    _, pred = index.search(xq, K)
    path = str(tmp / "pq.idx")
    t2 = time.perf_counter()
    faiss.write_index(index, path)
    write_s = time.perf_counter() - t2
    rec = {
        "factory": f"IndexPQ(dim={dim}, m={m}, nbits=8)",
        "train_n": train_n,
        "train_s": round(train_s, 3),
        "add_s": round(add_s, 3),
        "build_s": round(train_s + add_s, 3),
        "recall@10": round(recall_at_k(gt, pred, K), 4),
        "write_s": round(write_s, 3),
        "index_file_mb": round(file_mb(path), 2),
        "rss_before_mb": round(rss0, 1),
        "rss_after_mb": round(rss_mb(), 1),
        "peak_rss_mb": round(rss_mb(), 1),
        **stats,
    }
    record("faiss_indexpq", rec, results)
    del index
    gc.collect()


def bench_hnsw(dim, xb, xq, gt, tmp: Path, results):
    rss0 = rss_mb()
    index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    # Default efConstruction is 40; efSearch 16 is a bit low for recall — use 64
    index.hnsw.efConstruction = 64
    index.hnsw.efSearch = 64
    t0 = time.perf_counter()
    index.add(xb)
    build_s = time.perf_counter() - t0
    stats = measure_search(lambda q, k: index.search(q, k), xq, K)
    _, pred = index.search(xq, K)
    path = str(tmp / "hnsw.idx")
    t1 = time.perf_counter()
    faiss.write_index(index, path)
    write_s = time.perf_counter() - t1
    rec = {
        "factory": "IndexHNSWFlat(M=32, METRIC_INNER_PRODUCT, efConstruction=64, efSearch=64)",
        "build_s": round(build_s, 3),
        "train_s": 0.0,
        "add_s": round(build_s, 3),
        "recall@10": round(recall_at_k(gt, pred, K), 4),
        "write_s": round(write_s, 3),
        "index_file_mb": round(file_mb(path), 2),
        "rss_before_mb": round(rss0, 1),
        "rss_after_mb": round(rss_mb(), 1),
        "peak_rss_mb": round(rss_mb(), 1),
        **stats,
    }
    record("faiss_hnswflat", rec, results)
    del index
    gc.collect()


def markdown_table(results: dict) -> str:
    cols = [
        ("index", None),
        ("recall@10", "recall@10"),
        ("single p50 ms", "search_single_p50_ms"),
        ("batch ms/query", "search_batch_ms_per_query"),
        ("build s", "build_s"),
        ("index MB", "index_file_mb"),
        ("RSS after MB", "rss_after_mb"),
    ]
    lines = []
    meta = results
    lines.append(f"# turbovec pilot — {meta.get('host_label', meta.get('hostname', ''))}")
    lines.append("")
    lines.append(f"- when (local): {meta.get('when_local')}")
    lines.append(f"- host: {meta.get('hostname')} ({meta.get('platform')})")
    lines.append(f"- cpu: {meta.get('cpu')}  nproc={meta.get('nproc')}")
    lines.append(f"- packages: {meta.get('packages')}")
    lines.append(
        f"- data: {meta.get('dataset')}  base={meta.get('n_base')} x {meta.get('dim')}  "
        f"queries={meta.get('n_queries')}  k={meta.get('k')}  metric={meta.get('metric')}"
    )
    lines.append(f"- float32 corpus: {meta.get('float32_corpus_mb')} MB")
    if meta.get("notes"):
        lines.append(f"- notes: {meta['notes']}")
    lines.append("")
    header = "| " + " | ".join(c[0] for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines.append(header)
    lines.append(sep)
    for name, rec in meta.get("indexes", {}).items():
        cells = [name]
        for _, key in cols[1:]:
            val = rec.get(key, "")
            cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    if meta.get("errors"):
        lines.append("")
        lines.append("## Errors")
        for e in meta["errors"]:
            lines.append("```")
            lines.append(e)
            lines.append("```")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--host-label", default="")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    data_dir = Path(args.data_dir) if args.data_dir else here
    out_dir = Path(args.out_dir) if args.out_dir else here
    out_dir.mkdir(parents=True, exist_ok=True)

    base = np.load(data_dir / "base.npy")
    queries = np.load(data_dir / "queries.npy")
    gt = np.load(data_dir / "gt.npy")
    if base.dtype != np.float32:
        base = base.astype(np.float32)
    if queries.dtype != np.float32:
        queries = queries.astype(np.float32)
    base = np.ascontiguousarray(base)
    queries = np.ascontiguousarray(queries)
    n, dim = base.shape
    nq = queries.shape[0]

    # Search is inner product on L2-normalized vectors (cosine).
    xb = normalize_copy(base)
    xq = normalize_copy(queries)
    del base, queries
    gc.collect()

    try:
        faiss.omp_set_num_threads(min(8, os.cpu_count() or 4))
    except Exception:
        pass

    packages = {}
    try:
        import turbovec as tv

        packages["turbovec"] = getattr(tv, "__version__", "unknown")
    except Exception as e:
        packages["turbovec"] = f"UNAVAILABLE: {e}"
    packages["faiss"] = faiss.__version__
    packages["numpy"] = np.__version__
    try:
        import psutil

        packages["psutil"] = psutil.__version__
    except Exception:
        pass

    hostname = platform.node()
    results = {
        "when_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "when_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " UTC",
        "hostname": hostname,
        "host_label": args.host_label or hostname,
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "machine": platform.machine(),
        "nproc": os.cpu_count(),
        "packages": packages,
        "dataset": "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K",
        "n_base": int(n),
        "n_queries": int(nq),
        "dim": int(dim),
        "k": K,
        "metric": "inner_product_on_l2_normalized",
        "float32_corpus_mb": round(n * dim * 4 / (1024 * 1024), 2),
        "rss_start_mb": round(rss_mb(), 1),
        "indexes": {},
        "errors": [],
        "notes": (
            "gt.npy is exact top-10 by IndexFlatIP on L2-normalized vectors. "
            "peak_rss_mb is process RSS after that index (sequential builds; "
            "allocator may not return memory). index_file_mb is the on-disk size. "
            "HNSW is a stand-in for an HNSW/Qdrant collection, not Qdrant itself."
        ),
    }
    try:
        results["faiss_compile_options"] = faiss.get_compile_options()
    except Exception:
        pass

    log(
        f"loaded base={n}x{dim} queries={nq} rss={results['rss_start_mb']} MB "
        f"host={hostname} faiss={packages.get('faiss')} turbovec={packages.get('turbovec')}"
    )

    tmpdir = tempfile.mkdtemp(prefix="turbovec-pilot-")
    tmp = Path(tmpdir)
    jobs = [
        ("faiss_flat_ip", lambda: bench_flat(dim, xb, xq, gt, tmp, results)),
        ("turbovec_4bit", lambda: bench_turbovec(dim, xb, xq, gt, tmp, results, 4)),
        ("turbovec_2bit", lambda: bench_turbovec(dim, xb, xq, gt, tmp, results, 2)),
        ("faiss_pqfastscan_4bit", lambda: bench_pqfastscan(dim, xb, xq, gt, tmp, results)),
        ("faiss_indexpq", lambda: bench_indexpq(dim, xb, xq, gt, tmp, results)),
        ("faiss_hnswflat", lambda: bench_hnsw(dim, xb, xq, gt, tmp, results)),
    ]
    for name, fn in jobs:
        log(f"=== {name} ===")
        try:
            fn()
        except Exception:
            err = f"{name}: " + traceback.format_exc()
            results["errors"].append(err)
            log(err)

    results["rss_end_mb"] = round(rss_mb(), 1)
    tv4 = results["indexes"].get("turbovec_4bit")
    fs = results["indexes"].get("faiss_pqfastscan_4bit")
    if tv4 and fs and tv4.get("search_single_p50_ms") and fs.get("search_single_p50_ms"):
        results["speedup_tv4_vs_fastscan_single"] = round(
            fs["search_single_p50_ms"] / tv4["search_single_p50_ms"], 2
        )
        results["speedup_tv4_vs_fastscan_batch"] = round(
            fs["search_batch_ms_per_query"] / tv4["search_batch_ms_per_query"], 2
        )

    json_path = out_dir / "results.json"
    md_path = out_dir / "results.md"
    json_path.write_text(json.dumps(results, indent=2))
    md_path.write_text(markdown_table(results))
    log(f"wrote {json_path}")
    log(f"wrote {md_path}")
    print(json.dumps(results, indent=2))

    # cleanup tmp index files
    for p in tmp.glob("*"):
        try:
            p.unlink()
        except OSError:
            pass
    try:
        tmp.rmdir()
    except OSError:
        pass
    return 0 if not results["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
