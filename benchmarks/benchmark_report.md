# Persona Model Benchmark Report

**Generated:** 2026-04-06T20:46:13.789243

## Executive Summary

- **Benchmarks Compared:** 7
- **Persona Model Wins:** 3
- **Topology Model Wins:** 4

## Persona vs topology (same metric per task)

| Benchmark | Metric | Persona (method, value) | Topology (method, value) | Winner |
|-----------|--------|---------------------------|--------------------------|--------|
| link_prediction | AUC-ROC | Hybrid (α=0.7) (0.7416) | Pref. Attachment (0.8984) | topology |
| community_detection | NMI | Hybrid Louvain+Persona (0.6688) | Label Propagation (Topology) (0.7288) | topology |
| influence_maximization | Spread_Persona | Topic Affinity (Persona) (9382) | PageRank (Topology) (9376) | persona |
| cascade_prediction | MAE | Complex Contagion (Persona) (94.06) | LT (Topology) (65.16) | topology |
| opinion_dynamics | Avg_Clusters | Bounded Confidence (Persona) (2.4) | Voter (Topology) (4.2) | topology |
| sentiment_spread | Overall_F1 | Persona + Sentiment (S-NEM) (0.2394) | IC Topology (0.01478) | persona |
| churn_prediction | AUC-ROC | Hybrid (α=0.5) (0.6093) | Degree Centrality (Topology) (0.6084) | persona |

## Execution Times

| Benchmark | Time (min) |
|-----------|------------|
| link_prediction | 1.3 |
| community_detection | 1.4 |
| influence_maximization | 4.1 |
| cascade_prediction | 1090.1 |
| opinion_dynamics | 46.1 |
| cross_community | 0.3 |
| sentiment_spread | 78.8 |
| churn_prediction | 0.1 |

## Detailed Results

### Link Prediction

| Method | Metrics |
|--------|--------|
| Common Neighbors | AUC-ROC=0.6571, Precision@100=1.0000, Precision@500=1.0000, Precision@1000=1.0000 |
| Jaccard | AUC-ROC=0.6567, Precision@100=0.9200, Precision@500=0.9780, Precision@1000=0.9830 |
| Adamic-Adar | AUC-ROC=0.6571, Precision@100=1.0000, Precision@500=1.0000, Precision@1000=0.9990 |
| Pref. Attachment | AUC-ROC=0.8984, Precision@100=1.0000, Precision@500=0.9980, Precision@1000=0.9910 |
| Persona (Cosine) | AUC-ROC=0.7005, Precision@100=1.0000, Precision@500=1.0000, Precision@1000=0.9980 |
| Hybrid (α=0.3) | AUC-ROC=0.7414, Precision@100=1.0000, Precision@500=1.0000, Precision@1000=0.9990 |
| Hybrid (α=0.5) | AUC-ROC=0.7415, Precision@100=1.0000, Precision@500=1.0000, Precision@1000=0.9990 |
| Hybrid (α=0.7) | AUC-ROC=0.7416, Precision@100=1.0000, Precision@500=1.0000, Precision@1000=0.9990 |

### Community Detection

| Method | Metrics |
|--------|--------|
| Louvain (Topology) | NMI=0.7288, Purity=0.7226, Modularity=0.7085, Num_Communities=26 |
| Label Propagation (Topology) | NMI=0.7288, Purity=0.7046, Modularity=0.7027, Num_Communities=532 |
| K-Means (Persona) | NMI=0.6005, Purity=0.7290, Modularity=-1.0000, Num_Communities=28 |
| Spectral (Persona) | NMI=0.6264, Purity=0.7523, Modularity=-1.0000, Num_Communities=28 |
| Hybrid Louvain+Persona | NMI=0.6688, Purity=0.7279, Modularity=0.3013, Num_Communities=50 |

### Influence Maximization

| Method | Metrics |
|--------|--------|
| Degree (Topology) | Spread_IC=8476.8500, Spread_Persona=9375.4700, Precision@K=0.4000 |
| PageRank (Topology) | Spread_IC=8467.2100, Spread_Persona=9375.7400, Precision@K=0.6200 |
| Topic Affinity (Persona) | Spread_IC=8467.4600, Spread_Persona=9382.1600, Precision@K=0.3600 |
| Diverse Bridges (Persona) | Spread_IC=8462.9700, Spread_Persona=9380.0100, Precision@K=0.3400 |

### Cascade Prediction

| Method | Metrics |
|--------|--------|
| IC (Topology) | MAE=43915.0697, Correlation=0.0294, Avg_F1=0.0110 |
| LT (Topology) | MAE=65.1564, Correlation=0.0315, Avg_F1=0.2783 |
| Persona IC | MAE=34720.0585, Correlation=0.0268, Avg_F1=0.0080 |
| Complex Contagion (Persona) | MAE=94.0600, Correlation=-0.0057, Avg_F1=0.0907 |

### Opinion Dynamics

| Method | Metrics |
|--------|--------|
| Voter (Topology) | Avg_Final_Variance=0.0777, Std_Final_Variance=0.0245, Avg_Clusters=4.2000, Avg_Convergence_Time=-1, Convergence_Rate=0.0000 |
| DeGroot (Topology) | Avg_Final_Variance=0.0000, Std_Final_Variance=0.0000, Avg_Clusters=1.0000, Avg_Convergence_Time=5.0000, Convergence_Rate=1.0000 |
| Bounded Confidence (Persona) | Avg_Final_Variance=0.0001, Std_Final_Variance=0.0001, Avg_Clusters=2.4000, Avg_Convergence_Time=7.5000, Convergence_Rate=1.0000 |
| Weighted DeGroot (Persona) | Avg_Final_Variance=0.0000, Std_Final_Variance=0.0000, Avg_Clusters=1.0000, Avg_Convergence_Time=2.0000, Convergence_Rate=1.0000 |
| Polarization (Persona) | Avg_Final_Variance=0.0001, Std_Final_Variance=0.0000, Avg_Clusters=1.8000, Avg_Convergence_Time=26.2000, Convergence_Rate=1.0000 |

### Cross Community

| Method | Metrics |
|--------|--------|

### Sentiment Spread

| Method | Metrics |
|--------|--------|
| IC Topology | positive_MAE=43013.0076, positive_F1=0.0121, negative_MAE=45803.2394, negative_F1=0.0073, neutral_MAE=44926.9621, neutral_F1=0.0250, Overall_MAE=44581.0697, Overall_F1=0.0148 |
| LT Persona (Complex Contagion) | positive_MAE=196.6515, positive_F1=0.0716, negative_MAE=55.4697, negative_F1=0.0756, neutral_MAE=239.1515, neutral_F1=0.0636, Overall_MAE=163.7576, Overall_F1=0.0703 |
| Persona + Sentiment (S-NEM) | positive_MAE=75.2177, positive_F1=0.3069, negative_MAE=5162.5237, negative_F1=0.1063, neutral_MAE=51.6652, neutral_F1=0.3050, Overall_MAE=1763.1355, Overall_F1=0.2394 |

### Churn Prediction

| Method | Metrics |
|--------|--------|
| Degree Centrality (Topology) | AUC-ROC=0.6084, Avg_Precision=0.1023, F1_Optimal=0.1676, Optimal_Threshold=0.9934, Precision_at_K=0.1180 |
| Neighbor Activity (Topology) | AUC-ROC=0.5388, Avg_Precision=0.0962, F1_Optimal=0.1501, Optimal_Threshold=0.9939, Precision_at_K=0.1235 |
| Semantic Drift (S-NEM) | AUC-ROC=0.5975, Avg_Precision=0.1127, F1_Optimal=0.1627, Optimal_Threshold=0.0821, Precision_at_K=0.1445 |
| Topic Resonance Drop (S-NEM) | AUC-ROC=0.5736, Avg_Precision=0.0859, F1_Optimal=0.1594, Optimal_Threshold=0.0668, Precision_at_K=0.1900 |
| Hybrid (α=0.5) | AUC-ROC=0.6093, Avg_Precision=0.1151, F1_Optimal=0.1656, Optimal_Threshold=0.5347, Precision_at_K=0.1459 |
| Hybrid (α=0.7) | AUC-ROC=0.6033, Avg_Precision=0.1139, F1_Optimal=0.1631, Optimal_Threshold=0.3560, Precision_at_K=0.1465 |
| _meta | n_users_evaluated=20000, n_churned=48099, n_retained=88387, churn_rate=0.3524, min_train_posts=5 |

