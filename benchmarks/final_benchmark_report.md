# BTP Final Benchmark Report

**Generated:** 2026-03-10T21:58:34.773382
**Train:** May 1–24 (../datasets/fandom_train_may2015.csv)
**Test:** May 25–31 (../datasets/fandom_test_may2015.csv) — Zero Lookahead Bias
**Embeddings:** 20,000 users (trained on training data only)

---

## Link Prediction

| Method | AUC-ROC | P@100 | P@500 | P@1000 |
|--------|--------|--------|--------|--------|
| Common Neighbors (Topo) | 0.6275 | 1.0 | 1.0 | 1.0 |
| Jaccard (Topo) | 0.6271 | 1.0 | 1.0 | 1.0 |
| Adamic-Adar (Topo) | 0.6275 | 1.0 | 1.0 | 1.0 |
| Pref. Attachment (Topo) | 0.8438 | 1.0 | 1.0 | 1.0 |
| Persona Cosine | 0.6441 | 1.0 | 1.0 | 1.0 |
| Hybrid α=0.3 | 0.6847 | 1.0 | 1.0 | 1.0 |
| Hybrid α=0.5 | 0.6847 | 1.0 | 1.0 | 1.0 |
| Hybrid α=0.7 | 0.6848 | 1.0 | 1.0 | 1.0 |

**Runtime:** 0.3 min

## Community Detection

| Method | NMI | Purity | Modularity | N_Communities |
|--------|--------|--------|--------|--------|
| Louvain (Topo) | 0.7536 | 0.7706 | 0.7318 | 14 |
| Label Propagation (Topo) | 0.746 | 0.8172 | 0.7056 | 103 |
| K-Means (Persona) | 0.6104 | 0.7248 | -1.0 | 28 |
| Hybrid Louvain+Persona | 0.7536 | 0.7706 | 0.7318 | 14 |

**Runtime:** 0.4 min

## Influence Maximization

| Method | IC_Spread | Persona_Spread | Precision@K |
|--------|--------|--------|--------|
| Degree (Topo) | 4389.9 | 4774.4 | 0.4667 |
| PageRank (Topo) | 4379.5 | 4778.2 | 0.7 |
| Diverse Bridges (Pers) | 4385.4 | 4779.4 | 0.4333 |
| Topic Affinity (Pers) | 4390.7 | 4776.8 | 0.4333 |

**Runtime:** 0.9 min

## Cascade Prediction

| Method | MAE | Correlation | Avg_F1 |
|--------|--------|--------|--------|
| IC (Topo) | 1034.24 | 0.1565 | 0.1247 |
| LT (Topo) | 32.21 | -0.0151 | 0.2972 |
| Persona IC | 1078.28 | 0.0747 | 0.1315 |
| S-NEM (Persona) | 98.48 | -0.0648 | 0.1643 |

**Runtime:** 3.2 min

## Opinion Dynamics

| Method | Avg_Final_Variance | Avg_Clusters |
|--------|--------|--------|
| Voter (Topo) | 0.074664 | 3.4 |
| DeGroot (Topo) | 0.000142 | 2.4 |
| Bounded Confidence (Pers) | 0.000273 | 3.4 |
| Weighted DeGroot (Pers) | 0.000101 | 2.4 |
| Polarization (Pers) | 0.000505 | 2.8 |

**Runtime:** 2.8 min

## S-NEM 7-State Cascade Evaluation

| Method | MAE | Jaccard | NDCG@100 | MAP@100 |
|--------|--------|--------|--------|--------|
| Classical IC | 40.35 | 0.1106 | 0.2177 | 0.1097 |
| Persona IC | 7695.86 | 0.0578 | 0.113 | 0.0576 |
| S-NEM 7-State | 31.05 | 0.0715 | 0.1395 | 0.0606 |

**Runtime:** 7.6 min

