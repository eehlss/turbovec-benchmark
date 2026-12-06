#!/usr/bin/env python3
"""Box-only synthetic benchmark: turbovec 4-bit vs FAISS on 100k x 768.
Isotropic Gaussian L2-normalized vectors. Not a claim about real embeddings.
"""
from __future__ import annotations

import json
import os
import platform
import time
import traceback
from pathlib import Path

import faiss
import numpy as np
from turbovec import TurboQuantIndex

OUT = Path(__file__).resolve().parent.parent / "results" / "gaussian-cloud-vm.json"
N, DIM, NQ, K, SEED = 100_000, 768, 200, 10, 42
BIT_WIDTH = 4


def rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def recall_at_k(gt: np.ndarray, pred: np.ndarray, k: int) -> float:
    # gt, pred: (nq, k) int indices
    hits = 0
    for i in range(gt.shape[0]):
        hits += len(set(gt[i, :k].tolist()) & set(pred[i, :k].tolist()))
    return hits / (gt.shape[0] * k)


def timed(fn, repeats=1, warmup=0):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    return times


def file_mb(path: str) -> float:
    return os.path.getsize(path) / (1024 * 1024)


def main():
    result = {
        "when_utc3": time.strftime("%Y-%m-%d %H:%M %Z", time.localtime()),
        "host": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "nproc": os.cpu_count(),
        "n": N,
        "dim": DIM,
        "nq": NQ,
        "k": K,
        "seed": SEED,
        "note": (
            "Synthetic i.i.d. Gaussian, L2-normalized (isotropic). "
            "turbovec issue #370 reports this distribution can lose to FAISS PQ; "
            "project marketing uses real OpenAI/GloVe embeddings."
        ),
        "packages": {},
        "indexes": {},
        "errors": [],
    }
    try:
        import turbovec as tv

        result["packages"]["turbovec"] = getattr(tv, "__version__", "1.1.2")
        result["packages"]["faiss"] = faiss.__version__
        result["packages"]["numpy"] = np.__version__
        result["faiss_avx"] = {
            "avx2": bool(getattr(faiss, "get_compile_options", lambda: "")()),
        }
        try:
            result["faiss_compile_options"] = faiss.get_compile_options()
        except Exception:
            pass

        faiss.omp_set_num_threads(min(4, os.cpu_count() or 4))
        result["rss_start_mb"] = round(rss_mb(), 1)

        rng = np.random.default_rng(SEED)
        xb = rng.standard_normal((N, DIM), dtype=np.float32)
        faiss.normalize_L2(xb)
        xq = rng.standard_normal((NQ, DIM), dtype=np.float32)
        faiss.normalize_L2(xq)
        result["rss_after_data_mb"] = round(rss_mb(), 1)
        result["float32_corpus_mb"] = round(N * DIM * 4 / (1024 * 1024), 2)

        # Ground truth
        gt_index = faiss.IndexFlatIP(DIM)
        t0 = time.perf_counter()
        gt_index.add(xb)
        result["indexes"]["faiss_flat_ip"] = {"add_s": round(time.perf_counter() - t0, 3)}
        t0 = time.perf_counter()
        gt_scores, gt_idx = gt_index.search(xq, K)
        result["indexes"]["faiss_flat_ip"]["search_batch_s"] = round(time.perf_counter() - t0, 3)
        result["indexes"]["faiss_flat_ip"]["recall@10"] = 1.0
        result["indexes"]["faiss_flat_ip"]["rss_mb"] = round(rss_mb(), 1)

        # turbovec 4-bit
        try:
            tqi = TurboQuantIndex(dim=DIM, bit_width=BIT_WIDTH)
            t0 = time.perf_counter()
            tqi.add(xb)
            add_s = time.perf_counter() - t0
            # batch search
            def tv_batch():
                return tqi.search(xq, k=K)

            times = timed(lambda: tqi.search(xq, k=K), repeats=5, warmup=1)
            scores, tv_idx = tqi.search(xq, k=K)
            # single-query median
            def one():
                tqi.search(xq[:1], k=K)

            one_times = timed(one, repeats=20, warmup=2)
            rec = recall_at_k(gt_idx, np.asarray(tv_idx), K)
            tv_path = "/tmp/turbovec-bench.tv"
            t0 = time.perf_counter()
            tqi.write(tv_path) if hasattr(tqi, "write") else tqi.sync(tv_path)
            write_s = time.perf_counter() - t0
            result["indexes"]["turbovec_4bit"] = {
                "add_s": round(add_s, 3),
                "search_batch_200q_median_s": round(times[len(times) // 2], 4),
                "search_batch_per_query_ms": round(1000 * times[len(times) // 2] / NQ, 3),
                "search_single_median_ms": round(1000 * one_times[len(one_times) // 2], 3),
                "recall@10": round(rec, 4),
                "write_s": round(write_s, 3),
                "index_file_mb": round(file_mb(tv_path), 2),
                "rss_mb": round(rss_mb(), 1),
            }
            try:
                os.remove(tv_path)
            except OSError:
                pass
        except Exception as e:
            result["errors"].append("turbovec: " + traceback.format_exc())
            print("TURBOVEC FAILED", e)

        # FAISS IndexPQFastScan at matched 4 bits/dim (m=dim, nbits=4)
        try:
            m_pq = DIM  # 4 bits * 768 dims = 3072 bits = 384 bytes/vector
            pq = faiss.IndexPQFastScan(DIM, m_pq, 4)
            train_n = min(20_000, N)
            t0 = time.perf_counter()
            pq.train(xb[:train_n])
            train_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            pq.add(xb)
            add_s = time.perf_counter() - t0

            times = timed(lambda: pq.search(xq, K), repeats=5, warmup=1)
            _, pq_idx = pq.search(xq, K)
            one_times = timed(lambda: pq.search(xq[:1], K), repeats=20, warmup=2)
            rec = recall_at_k(gt_idx, pq_idx, K)
            faiss_path = "/tmp/faiss-pqfs.idx"
            t0 = time.perf_counter()
            faiss.write_index(pq, faiss_path)
            write_s = time.perf_counter() - t0
            result["indexes"]["faiss_pqfastscan_4bit"] = {
                "factory": "IndexPQFastScan(dim=768, m=768, nbits=4)",
                "train_n": train_n,
                "train_s": round(train_s, 3),
                "add_s": round(add_s, 3),
                "search_batch_200q_median_s": round(times[len(times) // 2], 4),
                "search_batch_per_query_ms": round(1000 * times[len(times) // 2] / NQ, 3),
                "search_single_median_ms": round(1000 * one_times[len(one_times) // 2], 3),
                "recall@10": round(rec, 4),
                "write_s": round(write_s, 3),
                "index_file_mb": round(file_mb(faiss_path), 2),
                "rss_mb": round(rss_mb(), 1),
            }
            try:
                os.remove(faiss_path)
            except OSError:
                pass
        except Exception as e:
            result["errors"].append("faiss_pqfastscan: " + traceback.format_exc())
            print("FAISS FastScan FAILED", e)

        # Classic IndexPQ for recall (m=384, nbits=8 => 4 bits/dim)
        try:
            pq2 = faiss.IndexPQ(DIM, DIM // 2, 8)
            train_n = min(20_000, N)
            t0 = time.perf_counter()
            pq2.train(xb[:train_n])
            train_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            pq2.add(xb)
            add_s = time.perf_counter() - t0
            times = timed(lambda: pq2.search(xq, K), repeats=3, warmup=1)
            _, pq2_idx = pq2.search(xq, K)
            rec = recall_at_k(gt_idx, pq2_idx, K)
            result["indexes"]["faiss_indexpq_4bit_equiv"] = {
                "factory": "IndexPQ(dim=768, m=384, nbits=8)",
                "train_n": train_n,
                "train_s": round(train_s, 3),
                "add_s": round(add_s, 3),
                "search_batch_200q_median_s": round(times[len(times) // 2], 4),
                "search_batch_per_query_ms": round(1000 * times[len(times) // 2] / NQ, 3),
                "recall@10": round(rec, 4),
                "rss_mb": round(rss_mb(), 1),
            }
        except Exception as e:
            result["errors"].append("faiss_indexpq: " + traceback.format_exc())
            print("FAISS IndexPQ FAILED", e)

        # Speed ratio if both present
        tv = result["indexes"].get("turbovec_4bit")
        fs = result["indexes"].get("faiss_pqfastscan_4bit")
        if tv and fs and fs["search_single_median_ms"] > 0:
            result["speedup_tv_vs_fastscan_single"] = round(
                fs["search_single_median_ms"] / tv["search_single_median_ms"], 2
            )
            result["speedup_tv_vs_fastscan_batch"] = round(
                fs["search_batch_per_query_ms"] / tv["search_batch_per_query_ms"], 2
            )
        result["rss_end_mb"] = round(rss_mb(), 1)
    except Exception:
        result["errors"].append("fatal: " + traceback.format_exc())

    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
