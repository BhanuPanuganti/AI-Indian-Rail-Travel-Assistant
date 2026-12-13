# Retrieval evaluation

42 answerable questions · vector backend: `local` · relevance judged at (document, page) level.

| Method | Hit@1 | Hit@3 | Hit@5 | Hit@7 | MRR@5 | nDCG@5 | Recall@5 | Recall@7 | Latency (ms) |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.762 | 0.881 | 0.881 | 0.881 | 0.810 | 0.535 | 0.821 | 0.829 | 0 |
| vector | 0.786 | 0.905 | 0.929 | 0.952 | 0.851 | 0.583 | 0.871 | 0.883 | 11 |
| hybrid | 0.810 | 0.905 | 0.905 | 0.952 | 0.853 | 0.598 | 0.845 | 0.901 | 11 |
| hybrid+rerank | 0.905 | 0.976 | 0.976 | 1.000 | 0.937 | 0.645 | 0.931 | 0.970 | 593 |

## Production path (hybrid+rerank) misses at k=7

- none
