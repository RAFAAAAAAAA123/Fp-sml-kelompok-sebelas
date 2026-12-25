# Results
Test set: 598 labeled cases.

| Method | P@5 | R@5 | MRR | nDCG |
|---|---|---|---|---|
| TF-IDF cosine | 0.066 | 0.161 | 0.161 | 0.128 |
| TF-IDF + SGD (3 seeds) | 0.387 ± 0.002 | 0.765 ± 0.003 | 0.846 ± 0.002 | 0.752 ± 0.001 |
| Case-graph retrieval | 0.379 | 0.754 | 0.835 | 0.736 |
| GraphRAG (Qwen3-4B) | 0.344 | 0.695 | 0.788 | 0.672 |

Ablation (offense-element graph instead of case graph): R@5 0.056 without and 0.076 with reranking.
