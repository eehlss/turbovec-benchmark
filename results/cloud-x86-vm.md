# Cloud x86 VM (8 vCPU Intel Xeon, ~16 GB RAM, Linux)

- run (UTC): 2026-12-06 01:46:22 UTC
- packages: {'turbovec': '1.1.2', 'faiss': '1.16.1', 'numpy': '2.5.5', 'psutil': '7.2.2'}
- data: Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K (99800 x 1536, 200 queries, k=10)
- float32 corpus: 584.77 MB

| index | recall@10 | single-query p50 (ms) | batch (ms/query) | build (s) | index size (MB) | process RSS after (MB) |
|---|---|---|---|---|---|---|
| faiss_flat_ip | 1.0 | 19.956 | 1.3854 | 0.723 | 584.77 | 1222.6 |
| turbovec_4bit | 0.9685 | 0.2907 | 0.0698 | 5.355 | 75.03 | 828.7 |
| turbovec_2bit | 0.8955 | 0.4261 | 0.1068 | 3.044 | 37.72 | 768.7 |
| faiss_pqfastscan_4bit | 0.951 | 3.2138 | 0.3141 | 4.575 | 73.2 | 758.3 |
| faiss_indexpq | 0.961 | 53.9057 | 5.3509 | 44.557 | 74.6 | 759.2 |
| faiss_hnswflat | 0.968 | 0.287 | 0.1137 | 8.643 | 610.67 | 1296.7 |
