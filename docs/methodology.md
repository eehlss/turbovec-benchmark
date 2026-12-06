# Methodology

## Data
`Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K` (public, Hugging Face): 100,000 OpenAI `text-embedding-3-large` vectors
at 1,536 dimensions, from Wikipedia/DBpedia entity text. `bench/prepare_data.py` downloads the Parquet files, keeps only the vector
column, L2-normalises, holds out 200 random vectors as queries (seed 42) and uses the other 99,800 as the corpus. Ground truth is the exact top-10 by
inner product (`IndexFlatIP`) on the normalised vectors, so inner product = cosine. Float32 corpus size: 584.77 MB. No document text is written to disk.
The ground-truth file had the identical SHA-256 on the cloud VM and the Mac mini, so both ran the same split.

## Indexes
| name in results | what it is |
|---|---|
| `faiss_flat_ip` | Exact brute-force search (FAISS `IndexFlatIP`). Recall 1.0 by definition. |
| `turbovec_4bit`, `turbovec_2bit` | `turbovec.TurboQuantIndex`, bit width 4 and 2. No training step. |
| `faiss_pqfastscan_4bit` | `IndexPQFastScan(dim, M=dim, nbits=4)`, trained on 20,000 vectors. This is the competitor the turbovec README compares against. |
| `faiss_indexpq` | `IndexPQ(dim, M=dim/2, nbits=8)`, same bits per dimension (4), classic non-SIMD-table search. |
| `faiss_hnswflat` | `IndexHNSWFlat(M=32, efConstruction=64, efSearch=64)`, a graph index with full float32 vectors. A **stand-in** for an HNSW vector database such as Qdrant. It is not Qdrant, and we did not benchmark Qdrant itself. |

## Metrics
- **recall@10**: fraction of the true top-10 neighbours returned, averaged over 200 queries.
- **single-query p50 / p90 (ms)**: one query at a time, repeated, median and 90th percentile (an interactive RAG call).
- **batch ms/query**: all 200 queries in one call, divided by 200 (offline throughput).
- **index MB**: size of the serialised index file. This is close to its in-memory size.
- **RSS after (MB)**: process resident memory right after building that index. Indexes were built one after another in one process, the 585 MB float32 corpus
  was loaded in the same process, and allocators do not always return memory, so this column is a rough guide only. Use *index MB* for the memory comparison.
- All machines ran with default thread settings. Nothing else was tuned. One run per machine: expect noise, especially on the Windows machine.

## Machines
| label | CPU | RAM | OS | turbovec | FAISS | NumPy |
|---|---|---|---|---|---|---|
| Cloud x86 VM | 8 vCPU Intel Xeon (AVX-512) | ~16 GB | Linux | 1.1.2 | 1.16.1 | 2.5.5 |
| Intel mini PC | Intel Core Ultra 9 285H (16 threads) | 64 GB | Windows 11 | 1.1.2 | 1.16.1 | 2.5.5 |
| Apple M4 Mac mini | Apple M4 (10 cores) | 16 GB | macOS 15 | 1.1.2 | 1.13.0 | 2.0.2 |

Versions differ slightly: the Mac used the newest FAISS/NumPy wheels available for its Python 3.9. On Windows, the FAISS wheel reported no SIMD
build options at all (empty `compile_options`), which probably explains why its PQ FastScan result is so slow there; we did not investigate further.

## Synthetic Gaussian test
`bench/bench_gaussian.py`: 100,000 i.i.d. Gaussian vectors, 768 dimensions, L2-normalised, on the cloud VM only. This is deliberately the hard case for any
quantiser (no structure to exploit). It is a stress test, not a prediction for real embeddings.

## What we did not test
Qdrant itself; concurrent searches (open issue #569); very large corpora (10M vectors, bulk-add memory, issue #571); other embedding models or dimensions;
filtered search; update/delete patterns; recall beyond k=10. One dataset, one embedding model.
