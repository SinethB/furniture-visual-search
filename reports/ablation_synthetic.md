# Ablation (held-out test split)

| ID | Configuration | recall@1 | recall@5 | recall@10 | mAP@10 | category_precision@10 | latency_p50_ms | latency_p95_ms |
|---|---|---|---|---|---|---|---|---|
| E0 | Untrained toy CNN (zero-shot stand-in) | 0.023 | 0.120 | 0.148 | 0.026 | 0.255 | 5.4 | 6.2 |
| E2 | Toy CNN, triplet loss | 0.199 | 0.556 | 0.773 | 0.184 | 0.693 | 5.6 | 6.3 |
| E3 | Toy CNN, supervised contrastive loss | 0.380 | 0.843 | 0.949 | 0.399 | 0.660 | 5.5 | 6.7 |
| E4 | Toy CNN, triplet + hard negative mining | 0.250 | 0.736 | 0.861 | 0.288 | 0.644 | 5.1 | 6.1 |
| E5 | E4 + attribute re-ranking (tuned on val) | 0.259 | 0.768 | 0.889 | 0.288 | 0.648 | 6.0 | 7.0 |

Queries per experiment: 216. Latency: single query end-to-end (embed + search + re-rank) on cpu.

- E0 top-1 failure buckets: {'same_category_near_duplicate': 12, 'same_category_wrong_color': 42, 'wrong_category': 151, 'same_category_wrong_style': 6}
- E2 top-1 failure buckets: {'same_category_wrong_color': 53, 'same_category_near_duplicate': 32, 'wrong_category': 49, 'same_category_wrong_style': 39}
- E3 top-1 failure buckets: {'wrong_category': 25, 'same_category_wrong_style': 58, 'same_category_near_duplicate': 41, 'same_category_wrong_color': 10}
- E4 top-1 failure buckets: {'wrong_category': 48, 'same_category_near_duplicate': 44, 'same_category_wrong_style': 48, 'same_category_wrong_color': 22}
- E5 top-1 failure buckets: {'wrong_category': 50, 'same_category_near_duplicate': 48, 'same_category_wrong_style': 49, 'same_category_wrong_color': 13}
- E5 tuned re-rank weights: {'visual': 1.0, 'color': 0.05, 'material': 0.0, 'category': 0.02}
