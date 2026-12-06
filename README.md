# turbovec on real embeddings: a practical benchmark

Does a 4-bit vector index really give you "31 GB down to 4 GB" and "4.4x faster than FAISS"? We tested [turbovec](https://github.com/RyanCodrai/turbovec)
(an open-source implementation of Google Research's TurboQuant) on 100,000 real embeddings, on three different machines, against exact search, FAISS
product quantisation and a graph (HNSW) index. Scripts, raw JSON and charts are all here.

Published by [ALAFIAAI](https://alafiaai.io), Dr. Emeka Patrick Chukwuka. Blog write-up: [`blog/turbovec-benchmark.md`](blog/turbovec-benchmark.md).

> **No clinical or patient data.** The only data is a public set of Wikipedia/DBpedia embeddings. This repo makes no medical claims, and nothing here is
> a recommendation for storing health data in any index. It is a speed, memory and accuracy measurement of a search library.

## What turbovec and TurboQuant are

Retrieval-augmented generation (RAG) and semantic search store each document as an *embedding*: a list of hundreds or thousands of 32-bit numbers. Millions of them
do not fit in a small machine's memory. **Vector quantisation** stores each number in 2 or 4 bits instead of 32, and searches the compressed vectors directly.

**TurboQuant** ([Zandieh et al., arXiv 2504.19874](https://arxiv.org/abs/2504.19874), Google Research, ICLR 2026;
[blog post](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)) is a quantisation method that needs **no training on your data**:
vectors are randomly rotated so their coordinates look alike, and each coordinate is then rounded with a fixed, precomputed codebook. Because there is no training
step, you can add vectors one at a time and the index never needs to be rebuilt.

**turbovec** is a Rust library with a Python API (MIT, one maintainer, version 1.1.2 at the time of testing, labelled alpha) that implements this idea with SIMD search kernels.
It is **not official Google code**: it is an independent implementation of a published paper.

## Results in one table (100k x 1536 real embeddings, recall@10)

Index size is the same on every machine. Latency is single-query median (one query at a time); lower is better.

| index | recall@10 | index size | latency: cloud x86 VM | latency: Intel mini PC (Windows) | latency: Apple M4 Mac mini |
|---|---:|---:|---:|---:|---:|
| FAISS flat (exact) | 1.000 | 585 MB | 20.0 ms | 16.7 ms | 8.8 ms |
| **turbovec 4-bit** | **0.966-0.969** | **75 MB** | **0.29 ms** | 1.87 ms | 0.24 ms |
| turbovec 2-bit | 0.896 | 38 MB | 0.43 ms | 0.95 ms | 0.26 ms |
| FAISS PQ FastScan 4-bit | 0.951 | 73 MB | 3.2 ms | 89.2 ms (*) | 2.8 ms |
| FAISS PQ (8-bit codes, 4 bits/dim) | 0.960-0.961 | 75 MB | 53.9 ms | 53.9 ms | 34.9 ms |
| FAISS HNSW (graph, float32) | 0.968 | 611 MB | 0.29 ms | 0.18 ms | 0.11 ms |

(*) The Windows FAISS wheel reported no SIMD build options, which probably explains this outlier. Treat the Windows FAISS numbers as wheel-specific, not as a property of FAISS. See [`docs/methodology.md`](docs/methodology.md).

Machines (generic descriptions): **cloud x86 VM**: 8 vCPU Intel Xeon, ~16 GB, Linux. **Intel mini PC**: Core Ultra 9 285H, 16 threads, 64 GB, Windows 11. **Apple M4 Mac mini**: 10 cores, 16 GB, macOS 15.
Per-machine tables with build times, p90 latency, batch throughput and memory: [`results/`](results/).

![recall versus latency on three machines](charts/recall_vs_latency.png)
![index sizes](charts/index_size.png)

### What the numbers say
- **Memory:** 4-bit turbovec cut the index from 585 MB to 75 MB (7.8x) and 2-bit to 38 MB (15.5x), as expected from the bit width. Recall@10 was 0.97 at 4 bits and 0.90 at 2 bits.
- **Against FAISS's own compressed index (PQ FastScan, same size):** better recall (0.966-0.969 vs 0.951) and about **11x lower single-query latency** on the cloud VM (3.2 ms vs 0.29 ms) and on the Mac (2.8 vs 0.24 ms). In batch mode the gap was about 4.5-4.9x. That is a much bigger gap than the 4.4x claimed.
- **Against a graph index (HNSW):** the same recall and, on the Linux VM, the same single-query speed, with **one eighth of the memory**. But HNSW was *faster* on the Windows PC (0.18 vs 1.87 ms) and on the Mac (0.11 vs 0.24 ms). turbovec's win is memory, not speed.
- **Build time:** no training. A 99,800-vector index built in 0.3 to 5.4 s depending on the machine. HNSW took 9-17 s; FAISS PQ with 8-bit codes took up to 45 s.
- **Single run per machine.** The Windows turbovec numbers are noisy (4-bit slower than 2-bit); we would not read anything into the 1.87 ms beyond "slower than Linux or Mac on this run".

## The synthetic "where it struggles" test

Same code on 100,000 random Gaussian vectors (768-d), where there is no structure to exploit (cloud VM only):

| index | recall@10 | single-query | index size |
|---|---:|---:|---:|
| turbovec 4-bit | 0.677 | 0.15 ms | 38 MB |
| FAISS PQ FastScan 4-bit | 0.690 | 1.26 ms | 37 MB |
| FAISS PQ (8-bit codes) | 0.723 | (batch only, 4.0 ms/query) | n/a |

All three compressed indexes lose a third of the true neighbours here, and turbovec is slightly behind the other two on recall (it stays much faster). Real embeddings are not like this, but your data might be closer to it than ours: **measure recall on your own vectors before you trust any number**. The turbovec issue tracker has reports of weaker results on isotropic or bimodal data (issues #370, #310, #309).

## The reel's claims versus what we measured

| Claim | What we found |
|---|---|
| "31 GB down to 4 GB" | It is arithmetic, not a benchmark: 10 million x 768 float32 values is 30.7 GB; at 4 bits it is 3.8 GB. The ratio held in our runs (585 -> 75 MB, 7.8x). We did not test 10 million vectors. |
| "4.4x faster than FAISS" | The project's own number, against FAISS `IndexPQFastScan` only. Same comparison here: 11x (single query) and 4.5-4.9x (batch) on Linux and Mac. Against an HNSW graph index it is not faster. |
| "Google's new technique" | The method is Google Research's. The code is a third-party implementation, not Google software. |
| "Replaces your vector database" | No. It is an in-process index. We did not test filters, updates, persistence at scale or concurrent searches, and an open issue (#569) reports a deadlock with concurrent searches. |

## When to use it, and when not to

**Worth a pilot when:** you have a large corpus of *non-sensitive* documents and little RAM (a laptop, a Mac mini, a small VPS, a phone); your search runs inside your own process; you add documents continuously and do not want a training step; 0.97 recall@10 is good enough (check yours).

**Do not use it (yet) when:** you need a production database with filters, replication or updates at scale (keep Qdrant, pgvector or similar); you search from many threads (issue #569); you need near-exact recall; your embeddings are unusual and you have not measured recall on them; or you cannot accept an alpha-stage, single-maintainer dependency.

**Our verdict:** pilot, not adopt. Keep your existing vector database; try turbovec where memory is the constraint, and re-test when it leaves alpha.

## Reproduce

```bash
python3 -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd bench
python prepare_data.py                # downloads ~1 GB of public Parquet from Hugging Face; writes base/queries/gt .npy (~600 MB) next to the script
python bench_real_embeddings.py --host-label my-machine   # writes results.json and results.md next to the script
python bench_gaussian.py              # optional synthetic stress test (Linux: reads /proc for RSS); writes ../results/gaussian-cloud-vm.json
```

`make_charts.py` rebuilds `charts/` from the three machine JSONs in `results/`. The `.npy` data files are not committed (see `.gitignore`).
Results vary by CPU, FAISS build and thread settings; please open an issue with yours.

## Layout
- `bench/`: `prepare_data.py`, `bench_real_embeddings.py`, `bench_gaussian.py`, `make_charts.py`
- `results/`: one JSON + one Markdown table per machine, plus the Gaussian result
- `charts/`: recall-vs-latency and index-size charts
- `docs/methodology.md`: exact setup, metrics, versions and what we did not test
- `blog/`, `social/`: the write-up and post drafts

## Limitations
One dataset (DBpedia, OpenAI `text-embedding-3-large` reduced to 1,536 dimensions), 100k vectors, k=10, 200 queries, one run per machine, default threads, no Qdrant. HNSW is FAISS's, used as a stand-in. Library versions differ slightly on the Mac. No concurrency, no 10M-scale test.

## Credits and licence
Code MIT; results, charts and prose CC BY 4.0. Data: [Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K) (public; credit to Qdrant). See [`NOTICE`](NOTICE).
