# LinkedIn draft: turbovec benchmark
Status: DRAFT ONLY. Not posted. Repo is private until the owner makes it public.

A reel told me a new vector index called turbovec is "4.4x faster than FAISS" and shrinks 31 GB of embeddings to 4 GB. I build with local AI on small machines, where memory is always the limit, so I measured it instead of repeating it.

What we tested: 100,000 real OpenAI embeddings of Wikipedia entries, three machines (a cloud Linux VM, a Windows mini PC and an Apple M4 Mac mini), against exact search, FAISS compression and an HNSW graph index. Here is what held up and what did not.

1. The memory claim is real, and it is arithmetic. Our 585 MB index became 75 MB at 4 bits (7.8x), with 0.97 recall@10. At 2 bits it was 38 MB with 0.90 recall.

2. The speed claim holds against the one competitor the project picked. Versus FAISS's own 4-bit compressed index, we saw about 11x lower single-query latency on Linux and on the Mac (the reel's figure was 4.4x), with better recall (0.97 vs 0.95).

3. Against a graph index, it is not faster. On Linux it tied HNSW at 0.29 ms and 0.97 recall using one eighth of the memory, but HNSW was faster on the Mac and on Windows. The pitch is memory, not speed.

4. It struggles on structureless data. On random Gaussian vectors, recall dropped to 0.68, and all compressed indexes lost about a third of the true neighbours. Real embeddings are not random, but yours may not look like Wikipedia's. Always measure recall on your own vectors.

5. It is not Google's software. The method (TurboQuant) is from Google Research; turbovec is an independent open-source implementation: alpha, one maintainer, and an open issue about concurrent searches.

My verdict: pilot, not adopt. It is worth trying for large, non-sensitive document collections on low-RAM machines, such as a Mac mini or a small server. Keep your existing vector database for production use.

Everything is reproducible: scripts, raw results and charts are in the repo.
Repo: https://github.com/eehlss/turbovec-benchmark
Full write-up: ARTICLE_URL_PLACEHOLDER

#RAG #VectorSearch #LocalAI #AIEngineering #ALAFIAAI
