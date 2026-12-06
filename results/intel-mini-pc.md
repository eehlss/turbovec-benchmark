# Intel Core Ultra 9 285H mini PC (16 threads, 64 GB RAM, Windows 11)

- run (UTC): 2026-12-06 02:00:56 UTC
- packages: {'turbovec': '1.1.2', 'faiss': '1.16.1', 'numpy': '2.5.5', 'psutil': '7.2.2'}
- data: Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-100K (99800 x 1536, 200 queries, k=10)
- float32 corpus: 584.77 MB

| index | recall@10 | single-query p50 (ms) | batch (ms/query) | build (s) | index size (MB) | process RSS after (MB) |
|---|---|---|---|---|---|---|
| faiss_flat_ip | 1.0 | 16.7468 | 1.0505 | 0.165 | 584.77 | 1234.4 |
| turbovec_4bit | 0.966 | 1.8667 | 0.3706 | 0.659 | 75.03 | 785.8 |
| turbovec_2bit | 0.8955 | 0.9533 | 0.1894 | 0.494 | 37.72 | 762.3 |
| faiss_pqfastscan_4bit | 0.951 | 89.1675 | 16.5923 | 2.671 | 73.2 | 729.5 |
| faiss_indexpq | 0.961 | 53.86 | 10.316 | 34.204 | 74.6 | 726.9 |
| faiss_hnswflat | 0.968 | 0.1751 | 0.1647 | 16.71 | 610.67 | 1267.2 |
