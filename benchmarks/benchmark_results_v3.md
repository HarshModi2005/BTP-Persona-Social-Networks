# S-NEM v3 Benchmark Report

**Generated:** 2026-04-07T22:15:41.828185

## Cascade Prediction

| Method | Metrics |
|--------|--------|
| IC (Topology) | MAE=44741.6467, Correlation=0.0106, Avg_F1=0.0062 |
| LT (Topology) | MAE=84.3867, Correlation=-0.0601, Avg_F1=0.0871 |
| S-NEM v3 | MAE=11.0558, Correlation=0.0309, Avg_F1=0.3390 |

## Sentiment Spread

| Method | Metrics |
|--------|--------|
| IC Topology | positive_MAE=43007.0887, positive_F1=0.0160, negative_MAE=43806.9173, negative_F1=0.0026, neutral_MAE=44365.4153, neutral_F1=0.0003, Overall_F1=0.0063 |
| S-NEM v3 (Controversy) | positive_MAE=9.2760, positive_F1=0.3472, negative_MAE=10.9280, negative_F1=0.3277, neutral_MAE=11.1940, neutral_F1=0.3582, Overall_F1=0.3444 |

## Link Prediction

| Method | Metrics |
|--------|--------|
| CN | AUC-ROC=0.6041 |
| Jaccard | AUC-ROC=0.6041 |
| Adamic-Adar | AUC-ROC=0.6041 |
| Pref.Attach | AUC-ROC=0.6821 |
| Persona_Cos | AUC-ROC=0.5874 |
| Learned Hybrid (v3) | AUC-ROC=0.6831, Coefficients={...} |

## Community Detection

| Method | Metrics |
|--------|--------|
| K-Means 384d (v2) | NMI=0.6005 |
| K-Means PCA-32d (v3) | NMI=0.6066 |
| K-Means PCA-64d (v3) | NMI=0.6081 |

## Execution Times

| Benchmark | Time (min) |
|---|---|
| cascade_prediction | 8.6 |
| sentiment_spread | 7.0 |
| link_prediction | 2.3 |
| community_detection | 1.1 |
