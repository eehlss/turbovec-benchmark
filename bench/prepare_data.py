#!/usr/bin/env python3
"""Download public Qdrant DBpedia OpenAI 1536-d 100K embeddings and write
base.npy, queries.npy, gt.npy.

Dataset: Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K
Public embeddings only. No document text is written to disk. Parquet files
are deleted after conversion.

- base.npy: float32, (N-200, 1536) or a 50k fallback
- queries.npy: 200 held-out vectors (seed 42)
- gt.npy: int64, (200, 10) exact top-10 neighbors in base by inner product
"""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

import faiss
import numpy as np
import pyarrow.parquet as pq

DATASET = "Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/main/data/"
FILES = [
    "train-00000-of-00003.parquet",
    "train-00001-of-00003.parquet",
    "train-00002-of-00003.parquet",
]
COL = "text-embedding-3-large-1536-embedding"
N_EXPECTED = 100_000
DIM = 1536
NQ = 200
K = 10
SEED = 42
FALLBACK_N = 50_000
UA = "turbovec-pilot/1.0 (public dataset benchmark; no auth)"


def log(msg: str) -> None:
    print(msg, flush=True)


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        log(f"already have {dest.name} ({dest.stat().st_size} bytes)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": UA})

    def copy_with_progress(resp, tmp_path: Path) -> None:
        total = resp.headers.get("Content-Length")
        total_i = int(total) if total else 0
        got = 0
        last_pct = -1
        with open(tmp_path, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if total_i:
                    pct = int(100 * got / total_i)
                    if pct != last_pct and pct % 5 == 0:
                        log(f"  {dest.name}: {pct:3d}% ({got}/{total_i})")
                        last_pct = pct
                elif got % (50 * 1024 * 1024) < 1024 * 1024:
                    log(f"  {dest.name}: {got} bytes")
        log(f"saved {dest.name} ({got} bytes)")

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            copy_with_progress(resp, tmp)
    except Exception as e:
        log(f"direct resolve failed ({e}); trying /resolve/main with hf-redirect")
        req2 = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req2, timeout=120) as resp:
            copy_with_progress(resp, tmp)
    tmp.replace(dest)


def extract_embeddings(raw: Path, emb_path: Path) -> np.ndarray:
    done_marker = emb_path.with_suffix(emb_path.suffix + ".done")
    if emb_path.exists() and done_marker.exists():
        arr = np.load(emb_path, mmap_mode="r")
        if arr.ndim == 2 and arr.shape[1] == DIM and arr.dtype == np.float32 and arr.shape[0] >= FALLBACK_N:
            log(f"reusing {emb_path} shape={arr.shape}")
            return np.asarray(arr)
        log("existing embeddings.npy unexpected; rebuilding")
        emb_path.unlink(missing_ok=True)
        done_marker.unlink(missing_ok=True)
    elif emb_path.exists():
        log("incomplete embeddings.npy (no done marker); rebuilding")
        emb_path.unlink(missing_ok=True)

    total = 0
    dim = None
    for name in FILES:
        path = raw / name
        if not path.exists():
            raise FileNotFoundError(path)
        pf = pq.ParquetFile(path)
        total += pf.metadata.num_rows
        if dim is None:
            batch = next(pf.iter_batches(batch_size=1, columns=[COL]))
            dim = len(batch.column(0)[0].as_py())
    log(f"parquet rows={total} dim={dim}")
    if dim != DIM:
        raise SystemExit(f"ERROR: expected dim {DIM}, got {dim}")
    if total < FALLBACK_N:
        raise SystemExit(f"ERROR: only {total} rows, need at least {FALLBACK_N}")

    use_n = total if total >= N_EXPECTED else total
    if use_n != N_EXPECTED:
        log(f"NOTE: using {use_n} rows (expected {N_EXPECTED})")

    mm = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float32, shape=(use_n, dim))
    cursor = 0
    for name in FILES:
        path = raw / name
        log(f"extracting embeddings from {name}")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096, columns=[COL]):
            col = batch.column(0)
            n = len(col)
            if cursor + n > use_n:
                n = use_n - cursor
                if n <= 0:
                    break
                block = np.asarray(col.to_pylist()[:n], dtype=np.float32)
            else:
                block = np.asarray(col.to_pylist(), dtype=np.float32)
            if block.shape != (n, dim):
                block = np.asarray(block, dtype=np.float32).reshape(n, dim)
            mm[cursor : cursor + n] = block
            cursor += n
            if cursor % 16384 < 4096 or cursor == use_n:
                log(f"  wrote {cursor}/{use_n}")
            if cursor >= use_n:
                break
        # Close the parquet handle before unlink. On Windows, leaving
        # ParquetFile open causes WinError 32 (file in use).
        del pf
        try:
            path.unlink(missing_ok=True)
            log(f"deleted {name}")
        except OSError as e:
            log(f"deferred delete of {name}: {e}")
        if cursor >= use_n:
            break
    mm.flush()
    if cursor != use_n:
        raise SystemExit(f"ERROR: wrote {cursor} rows, expected {use_n}")
    log(f"wrote {emb_path} shape=({use_n}, {dim}) float32")
    (emb_path.with_suffix(emb_path.suffix + ".done")).write_text("ok\n")
    return np.asarray(mm)


def split_and_gt(emb: np.ndarray, out_dir: Path) -> int:
    n, dim = emb.shape
    if n > N_EXPECTED:
        emb = emb[:N_EXPECTED]
        n = N_EXPECTED
    # If extraction was slow or memory is tight, allow 50k fallback only when
    # we were asked to (env TURBOVEC_N) or when n < 100k already.
    target = int(os.environ.get("TURBOVEC_N", n))
    target = max(FALLBACK_N, min(target, n))
    if target < n:
        log(f"using first {target} of {n} vectors (TURBOVEC_N)")
        emb = np.asarray(emb[:target])
        n = target

    rng = np.random.default_rng(SEED)
    q_idx = np.sort(rng.choice(n, size=NQ, replace=False))
    mask = np.ones(n, dtype=bool)
    mask[q_idx] = False
    base = np.ascontiguousarray(emb[mask], dtype=np.float32)
    queries = np.ascontiguousarray(emb[q_idx], dtype=np.float32)
    log(f"base={base.shape} queries={queries.shape}")

    # Cosine via inner product: L2-normalize copies for GT (do not mutate saved)
    base_n = base.copy()
    q_n = queries.copy()
    faiss.normalize_L2(base_n)
    faiss.normalize_L2(q_n)
    # Check if originals were already unit-ish
    norms = np.linalg.norm(base[:64], axis=1)
    log(f"sample L2 norms: min={norms.min():.4f} mean={norms.mean():.4f} max={norms.max():.4f}")

    index = faiss.IndexFlatIP(dim)
    t0 = __import__("time").perf_counter()
    index.add(base_n)
    _, gt = index.search(q_n, K)
    log(f"ground-truth IndexFlatIP search took {__import__('time').perf_counter()-t0:.2f}s")
    if gt.shape != (NQ, K):
        raise SystemExit(f"ERROR: gt shape {gt.shape}")

    base_path = out_dir / "base.npy"
    q_path = out_dir / "queries.npy"
    gt_path = out_dir / "gt.npy"
    np.save(base_path, base)
    np.save(q_path, queries)
    np.save(gt_path, np.ascontiguousarray(gt, dtype=np.int64))
    meta = {
        "dataset": DATASET,
        "n_base": int(base.shape[0]),
        "n_queries": int(queries.shape[0]),
        "dim": int(dim),
        "k": K,
        "seed": SEED,
        "metric": "inner_product_on_l2_normalized",
        "held_out_indices": q_idx.tolist(),
        "norm_sample_mean": float(norms.mean()),
    }
    (out_dir / "data_meta.json").write_text(__import__("json").dumps(meta, indent=2))
    log(f"wrote {base_path} ({base_path.stat().st_size} bytes)")
    log(f"wrote {q_path} ({q_path.stat().st_size} bytes)")
    log(f"wrote {gt_path} ({gt_path.stat().st_size} bytes)")
    return 0


def main() -> int:
    root = Path(__file__).resolve().parent
    raw = root / "raw"
    emb_path = root / "embeddings.npy"
    raw.mkdir(exist_ok=True)

    base_path = root / "base.npy"
    q_path = root / "queries.npy"
    gt_path = root / "gt.npy"
    if base_path.exists() and q_path.exists() and gt_path.exists():
        b = np.load(base_path, mmap_mode="r")
        q = np.load(q_path, mmap_mode="r")
        g = np.load(gt_path, mmap_mode="r")
        ok = (
            b.ndim == 2
            and b.shape[1] == DIM
            and b.dtype == np.float32
            and b.shape[0] >= FALLBACK_N - NQ
            and q.shape == (NQ, DIM)
            and g.shape == (NQ, K)
        )
        if ok:
            log(f"arrays already present base={tuple(b.shape)} queries={tuple(q.shape)} gt={tuple(g.shape)}")
            return 0
        log("existing arrays unexpected; rebuilding")

    for name in FILES:
        download(BASE_URL + name, raw / name)

    emb = extract_embeddings(raw, emb_path)
    try:
        raw.rmdir()
    except OSError:
        pass
    rc = split_and_gt(emb, root)
    # embeddings.npy is a temporary full dump; drop it once splits exist
    if (root / "base.npy").exists() and emb_path.exists():
        emb_path.unlink()
        log("deleted embeddings.npy after split")
    return rc


if __name__ == "__main__":
    sys.exit(main())
