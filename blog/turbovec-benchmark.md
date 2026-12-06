---
title: "The reel said 4.4x faster. We measured turbovec on real embeddings, on three machines."
description: "turbovec is an open-source 4-bit vector index based on Google Research's TurboQuant. We tested it on 100,000 real embeddings against exact search, FAISS and an HNSW graph index on a cloud VM, a Windows mini PC and a Mac mini: what held up, what did not, and when to use it."
date: 2026-12-06
author: "Dr. Emeka Patrick Chukwuka, ALAFIAAI"
tags: [vector-search, rag, turbovec, turboquant, faiss, benchmarking, local-ai, apple-silicon]
originally_published_at: "ARTICLE_URL_PLACEHOLDER"
---

*Originally published at eehlss.dev: ARTICLE_URL_PLACEHOLDER*

# The reel said 4.4x faster. We measured turbovec on real embeddings.

> **No clinical data.** Everything here uses a public set of Wikipedia embeddings. Nothing in this post is medical advice or a recommendation about how to store health data. It is a speed, memory and accuracy test of a search library.

A short video crossed my feed: a vector index called **turbovec** that shrinks 31 GB of embeddings to 4 GB and searches them 4.4x faster than FAISS. I build with local AI on small machines, and memory is almost always my limit, so I took it seriously enough to test. I do not trust a number in a reel. I trust a number I can reproduce.

The repo, with scripts, raw JSON and charts, is here: [github.com/eehlss/turbovec-benchmark](https://github.com/eehlss/turbovec-benchmark).

## What it is, in plain language

When you build a "chat with your documents" system (RAG), every chunk of text becomes an *embedding*: a list of, say, 1,536 decimal numbers. Store millions of them at 32 bits each and you need tens of gigabytes of RAM just for the search index. On a laptop, a Mac mini or a small server, that is the wall you hit.

**Quantisation** stores each number in 2 or 4 bits instead of 32. The trick is doing it without wrecking search quality. **TurboQuant** is a method from Google Research (Zandieh et al., arXiv 2504.19874, ICLR 2026). As I understand the paper, it randomly rotates each vector so its coordinates look alike, then rounds each one using a fixed codebook. Because there is nothing to learn from your data, there is no training step: add a vector and it is searchable.

**turbovec** is a Rust library with a Python API that implements it. One thing the reel blurred: this is **not Google's code**. It is an independent open-source implementation (MIT, one maintainer, version 1.1.2, labelled alpha) of Google's published method. That matters, because it means the claims come from a hobbyist-scale project, not a vendor with a support team.

## The test

- **Data:** 100,000 real OpenAI `text-embedding-3-large` vectors (1,536 dimensions) of Wikipedia entries, from Qdrant's public dataset. 200 held-out queries; ground truth is exact search.
- **Competitors:** FAISS exact search (the accuracy ceiling), FAISS PQ FastScan 4-bit (the one turbovec's README compares against), FAISS 8-bit-code PQ, and a FAISS HNSW graph index as a stand-in for a vector database like Qdrant. I did not benchmark Qdrant itself.
- **Machines:** an 8-vCPU cloud Linux VM, a Windows 11 mini PC (Intel Core Ultra 9 285H, 64 GB) and an Apple M4 Mac mini (16 GB).
- **Metric:** recall@10, meaning how many of the true ten nearest neighbours the index returns, plus single-query latency and index size.

## What I found

On the cloud VM, with the same ground truth on every machine:

| index | recall@10 | index size | single query |
|---|---:|---:|---:|
| Exact (FAISS flat) | 1.000 | 585 MB | 20.0 ms |
| **turbovec 4-bit** | **0.969** | **75 MB** | **0.29 ms** |
| turbovec 2-bit | 0.896 | 38 MB | 0.43 ms |
| FAISS PQ FastScan 4-bit | 0.951 | 73 MB | 3.2 ms |
| FAISS HNSW (graph) | 0.968 | 611 MB | 0.29 ms |

![recall versus latency on three machines](https://github.com/eehlss/turbovec-benchmark/blob/main/charts/recall_vs_latency.png?raw=true)

**1. The memory claim is real, and it is arithmetic.** "31 GB to 4 GB" is simply 10 million x 768 numbers at 32 bits versus 4 bits. We saw the same ratio: 585 MB down to 75 MB at 4 bits (7.8x) and 38 MB at 2 bits. I did not test 10 million vectors, so I cannot tell you how it behaves at that scale.

**2. The speed claim held up, and then some, against the specific competitor.** The reel's 4.4x is the project's own figure against FAISS PQ FastScan. On the Linux VM I got about 11x for a single query (3.2 ms vs 0.29 ms) and about 4.5x in batch mode; on the Mac, 11.6x and 4.9x. Recall was also better (0.97 vs 0.95).

**3. Against a graph index, it is not faster.** The honest comparison for most people is with an HNSW index, which is what most vector databases use. On the Linux VM, turbovec and HNSW tied at 0.29 ms and 0.97 recall, with turbovec using an eighth of the memory. On the Mac, HNSW was faster (0.11 ms vs 0.24 ms), and on the Windows machine, faster still (0.18 ms vs 1.9 ms). So turbovec's pitch is **memory**, not raw speed.

**4. The Mac mini surprised me in a good way.** On an M4 with 16 GB, turbovec's 4-bit index answered in 0.24 ms and sat in 75 MB. That is the kind of machine where 5 million 1,536-dimension vectors (about 31 GB in float32) would never fit, but at 4 bits would take about 3.8 GB.

**5. Windows was the noisy one.** turbovec 4-bit took 1.9 ms there, slower than its own 2-bit mode, and the FAISS FastScan result (89 ms) is clearly an outlier, because that FAISS wheel reported no SIMD build options. I ran each machine once. Treat the Windows numbers as "works, noisy" and do not read much into them.

## Where it struggles

I also ran the same test on random Gaussian vectors, which have no structure to compress. There, turbovec's recall fell to 0.68, against 0.69 for FAISS FastScan and 0.72 for the 8-bit-code PQ. All three lose about a third of the true neighbours. Real embeddings are not random, so this is a stress test, not a forecast. But the project's issue tracker has reports of weaker results on isotropic or bimodal data, and your embeddings may not look like Wikipedia's. **Measure recall on your own vectors before you trust any index.**

Other cautions from the issue tracker, which I did not test: a reported deadlock when many searches run at once (#569) and high memory use when adding very large batches (#571). It is alpha software with one maintainer.

## When I would use it, and when I would not

**Worth a pilot:** a large corpus of non-sensitive documents on a machine with little RAM, with search running inside your own process, where 0.97 recall@10 is enough. Think a public-document knowledge base on a Mac mini or a small VPS.

**Not yet:** anything that needs a real database (filters, updates, replication, many concurrent users). Keep Qdrant, pgvector or whatever you already run. Also hold off if your recall target is near-exact, or if you cannot accept an alpha dependency.

That is my verdict: **pilot, not adopt.** The reel's headline numbers are roughly right for what they measured. They are just not the whole picture. Memory savings are the real prize, speed against a graph index is not, and "Google's technique" is not "Google's software."

## What I would test next

Real concurrency, a 5-10 million vector corpus, and my own non-sensitive document sets. The same Google method is also being applied to compress the memory an LLM uses while generating (the KV cache), which is a separate experiment on a separate machine.

## Reproduce it

Everything is in the repo: [github.com/eehlss/turbovec-benchmark](https://github.com/eehlss/turbovec-benchmark). Run `prepare_data.py` to download the public data and `bench_real_embeddings.py` to run the benchmark. If your numbers differ, especially on Windows, I would like to see them.

*Dr. Emeka Patrick Chukwuka is the founder of [ALAFIAAI](https://alafiaai.io). Data: Qdrant's public DBpedia embeddings dataset. turbovec is by Ryan Codrai (MIT); TurboQuant is by Zandieh et al., Google Research. This post is independent of both.*
