# Apple M4 Mac mini (10 cores, 16 GB RAM, macOS 15)

- run (UTC): 2026-12-06 06:59:59 UTC
- packages: {'turbovec': '1.1.2', 'faiss': '1.13.0', 'numpy': '2.0.2', 'psutil': '7.2.2'}
- data: Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K (99800 x 1536, 200 queries, k=10)
- float32 corpus: 584.77 MB

| index | recall@10 | single-query p50 (ms) | batch (ms/query) | build (s) | index size (MB) | process RSS after (MB) |
|---|---|---|---|---|---|---|
| faiss_flat_ip | 1.0 | 8.8444 | 0.2874 | 0.052 | 584.77 | 1215.1 |
| turbovec_4bit | 0.9685 | 0.2423 | 0.0838 | 0.277 | 75.03 | 821.1 |
| turbovec_2bit | 0.8955 | 0.2604 | 0.091 | 0.234 | 37.72 | 810.5 |
| faiss_pqfastscan_4bit | 0.9505 | 2.8138 | 0.4095 | 4.518 | 73.2 | 1004.8 |
| faiss_indexpq | 0.96 | 34.9053 | 6.6772 | 11.652 | 74.6 | 1004.8 |
| faiss_hnswflat | 0.9675 | 0.105 | 0.1286 | 12.831 | 610.67 | 1605.3 |
