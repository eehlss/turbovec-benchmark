# X thread draft: turbovec benchmark
Status: DRAFT ONLY. Not posted. Repo is private until the owner makes it public.
URLs count as 23 characters. Replace ARTICLE_URL_PLACEHOLDER when the article is live.

Post 1 (hook)
A reel said turbovec is 4.4x faster than FAISS and shrinks 31 GB to 4 GB.

We tested it on 100k real embeddings, on 3 machines: 11x faster than FAISS's compressed index, 1/8 the memory, 0.97 recall. But not faster than HNSW. 🧵
[image: charts/recall_vs_latency.png]

Post 2
What it is: an open-source 4-bit vector index implementing Google Research's TurboQuant.

Important: it's not Google's code. One maintainer, alpha, MIT licence. The method is Google's; the software is independent.

Post 3
The 31 GB to 4 GB claim is arithmetic: 10M x 768 numbers at 32 bits vs 4 bits.

We saw the same ratio on real data: a 585 MB index became 75 MB (7.8x), and 38 MB at 2 bits. Recall@10: 0.97 at 4 bits, 0.90 at 2 bits.
[image: charts/index_size.png]

Post 4
The 4.4x claim is the project's own, against one FAISS index (PQ FastScan).

Same comparison on a Linux VM and an M4 Mac mini: about 11x for a single query, 4.5-4.9x in batch. Recall was better too: 0.97 vs 0.95.

Post 5
Against HNSW (what most vector databases use) it's a different story.

Same recall (0.97), same speed on Linux, 1/8 the memory. But HNSW was faster on the Mac (0.11 vs 0.24 ms) and on Windows. The win is memory, not speed.

Post 6
Where it struggles: on random Gaussian vectors, recall fell to 0.68 (FAISS PQ: 0.69-0.72).

Real embeddings aren't random, but yours may differ from Wikipedia's. Open issues also report a concurrent-search deadlock. Measure recall on your own data first.

Post 7
Verdict: pilot, not adopt.

Worth trying for big non-sensitive corpora on low-RAM machines (a Mac mini, a small VPS). Keep your vector database for production.

Scripts, raw JSON, charts: https://github.com/eehlss/turbovec-benchmark
Write-up: ARTICLE_URL_PLACEHOLDER

#RAG #LocalAI
