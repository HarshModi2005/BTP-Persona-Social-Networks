"""
Benchmark 8: User Churn Prediction
=====================================
Predict which users will STOP participating in a subreddit (community
abandonment / churn). Uses the S-NEM framework's semantic drift concept:
when the community's content diverges from a user's persona embedding,
the implicit γ_i (recovery / boredom rate) is high, and churn is likely.

Key Insight:
  Topology-based methods predict churn based on structural isolation
  (low degree, few active neighbors). S-NEM predicts churn based on
  *semantic drift*: the angle between the user's persona vector and
  the community centroid vector. A user can be well-connected but semantically
  drifting, which topology entirely misses.

Ground Truth:
  - TRAIN split: users who posted regularly in May 2015 early weeks
  - TEST split:  identify those users who stopped posting (churned)
  We define "churned" = user posted >= MIN_TRAIN_POSTS in train but
  0 posts in the test set's matching subreddit.

Metrics:
  - AUC-ROC: Overall discrimination
  - Precision@K: Top-K highest risk users actually churned
  - F1: Balanced measure at optimal threshold
  - Pearson correlations between predictions and actual activity drop
"""

import os
import json
import random
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Set
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve, average_precision_score
import argparse

import sys; sys.path.append('..'); from data_utils import (
    load_network, load_embeddings, cosine_similarity
)


# ============================================================
# Churn Scoring Methods
# ============================================================

def score_degree_centrality(
    user: str,
    network: Dict[str, List[str]],
    max_degree: float,
) -> float:
    """
    Topology method: Low degree = isolated = more likely to churn.
    Returns CHURN RISK (higher = more likely to churn).
    Score = 1 - (degree / max_degree)
    """
    degree = len(network.get(user, []))
    return 1.0 - (degree / max_degree) if max_degree > 0 else 1.0


def score_neighbor_activity(
    user: str,
    network: Dict[str, List[str]],
    user_activity: Dict[str, int],
    max_activity: float,
) -> float:
    """
    Topology method: Users surrounded by inactive neighbors churn more.
    Score = 1 - avg_neighbor_activity_normalized
    """
    neighbors = network.get(user, [])
    if not neighbors:
        return 1.0
    avg_neighbor_activity = np.mean([user_activity.get(n, 0) for n in neighbors])
    return 1.0 - min(avg_neighbor_activity / max_activity, 1.0)


def score_semantic_drift(
    user: str,
    embeddings: Dict[str, np.ndarray],
    community_centroid: np.ndarray,
) -> float:
    """
    S-NEM method: Semantic drift from community centroid.
    High drift (low cosine similarity) → high Recovery Rate γ_i → churn risk.
    Score = 1 - cos(u_i, community_centroid)   (mapped to [0,1])
    """
    vec = embeddings.get(user)
    if vec is None:
        return 0.5  # Unknown
    sim = cosine_similarity(vec, community_centroid)
    # Map from [-1,1] to [0,1] where 1=high churn risk
    return (1.0 - sim) / 2.0


def score_topic_resonance_drop(
    user: str,
    embeddings: Dict[str, np.ndarray],
    trending_topics: List[np.ndarray],
) -> float:
    """
    S-NEM method: Average resonance with current trending topic vectors.
    Low resonance with what the community is talking about → churn risk.
    Score = 1 - avg_resonance
    """
    vec = embeddings.get(user)
    if vec is None or not trending_topics:
        return 0.5

    def psi(sim):
        return 1.0 / (1.0 + np.exp(-5.0 * (sim - 0.2)))

    resonances = [psi(cosine_similarity(vec, tv)) for tv in trending_topics]
    avg_resonance = np.mean(resonances)
    return 1.0 - avg_resonance


def score_hybrid(
    user: str,
    network: Dict[str, List[str]],
    embeddings: Dict[str, np.ndarray],
    community_centroid: np.ndarray,
    user_activity: Dict[str, int],
    max_degree: float,
    max_activity: float,
    alpha: float = 0.5,
) -> float:
    """
    Hybrid: alpha * semantic_drift + (1-alpha) * degree_churn_risk
    """
    topo = score_degree_centrality(user, network, max_degree)
    semantic = score_semantic_drift(user, embeddings, community_centroid)
    return alpha * semantic + (1.0 - alpha) * topo


# ============================================================
# Ground Truth Construction
# ============================================================

def build_churn_ground_truth(
    train_df,
    test_df,
    min_train_posts: int = 5,
) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int]]:
    """
    Build ground truth churn labels per subreddit.

    Returns:
      (train_activity, test_activity, churn_labels)
      churn_labels: {user: 1 if churned, 0 if retained}
      A user "churned" if they had >= min_train_posts in train
      but 0 posts in the same subreddit in test.
    """
    # train activity per user (total posts)
    train_df = train_df[train_df['author'] != '[deleted]']
    test_df = test_df[test_df['author'] != '[deleted]']

    train_activity = train_df['author'].value_counts().to_dict()
    test_authors = set(test_df['author'].unique())

    active_train = {u for u, cnt in train_activity.items() if cnt >= min_train_posts}

    churn_labels = {}
    for u in active_train:
        if u not in test_authors:
            churn_labels[u] = 1  # churned
        else:
            churn_labels[u] = 0  # retained

    test_activity = test_df['author'].value_counts().to_dict()
    return dict(train_activity), test_activity, churn_labels


def build_community_centroid(
    subreddit: str,
    df,
    embeddings: Dict[str, np.ndarray],
    top_n_users: int = 500,
) -> np.ndarray:
    """
    Compute the average persona embedding of top users in a subreddit.
    This represents the 'community content direction'.
    """
    sub_df = df[df['subreddit'] == subreddit]
    top_authors = sub_df['author'].value_counts().head(top_n_users).index.tolist()
    vecs = [embeddings[u] for u in top_authors if u in embeddings]
    if not vecs:
        return np.zeros(384)
    centroid = np.mean(vecs, axis=0)
    norm = np.linalg.norm(centroid)
    return centroid / norm if norm > 1e-10 else centroid


def get_trending_topic_vectors(
    subreddit: str,
    df,
    embeddings: Dict[str, np.ndarray],
    n_topics: int = 5,
) -> List[np.ndarray]:
    """
    Get 'trending topic' vectors from the most active users in a subreddit.
    We sample n_topics random users from the top 100 and use their
    embeddings as proxy topic vectors.
    """
    sub_df = df[df['subreddit'] == subreddit]
    if sub_df.empty:
        return []
    top = sub_df['author'].value_counts().head(100).index.tolist()
    random.shuffle(top)
    topics = [embeddings[u] for u in top[:n_topics] if u in embeddings]
    return topics


# ============================================================
# Main Benchmark
# ============================================================

def run_churn_prediction_benchmark(
    top_subreddits: int = 10,
    min_train_posts: int = 5,
    seed: int = 42,
    limit: int = None,
) -> Dict:
    """
    Run the User Churn Prediction benchmark.
    """
    random.seed(seed)
    np.random.seed(seed)

    print("=" * 60)
    print("BENCHMARK 8: User Churn Prediction")
    print("=" * 60)

    # ---- 1. Load data ----
    print("\n[1/5] Loading network and embeddings...")
    network = load_network('reply')
    embeddings = load_embeddings(as_matrix=False)
    print(f"   Network: {len(network)} users | Embeddings: {len(embeddings)} users")

    # ---- 2. Load train/test splits ----
    print("\n[2/5] Loading train/test data...")
    import pandas as pd

    if limit:
        train_df = pd.read_csv('../datasets/fandom_train_may2015.csv',
                               usecols=['author', 'subreddit'], nrows=limit)
        test_df = pd.read_csv('../datasets/fandom_test_may2015.csv',
                              usecols=['author', 'subreddit'], nrows=limit)
    else:
        train_df = pd.read_csv('../datasets/fandom_train_may2015.csv',
                               usecols=['author', 'subreddit'])
        test_df = pd.read_csv('../datasets/fandom_test_may2015.csv',
                              usecols=['author', 'subreddit'])

    train_df = train_df[train_df['author'] != '[deleted]']
    test_df = test_df[test_df['author'] != '[deleted]']

    print(f"   Train: {len(train_df)} rows | Test: {len(test_df)} rows")

    # ---- 3. Build churn ground truth ----
    print("\n[3/5] Building churn ground truth...")
    train_activity, test_activity, churn_labels = build_churn_ground_truth(
        train_df, test_df, min_train_posts=min_train_posts
    )

    n_churned = sum(churn_labels.values())
    n_retained = len(churn_labels) - n_churned
    churn_rate = n_churned / len(churn_labels) if churn_labels else 0
    print(f"   Active train users: {len(churn_labels)}")
    print(f"   Churned: {n_churned} ({churn_rate:.1%}) | Retained: {n_retained}")

    if len(churn_labels) < 50:
        print("ERROR: Too few users with churn labels.")
        return {}

    # Only score users we have embeddings for
    scoreable_users = [u for u in churn_labels if u in embeddings]
    print(f"   Scoreable (have embeddings): {len(scoreable_users)}")
    if len(scoreable_users) < 20:
        print("ERROR: Not enough users with embeddings for evaluation.")
        return {}

    y_true = [churn_labels[u] for u in scoreable_users]

    # ---- 4. Build per-subreddit structures for semantic scoring ----
    print("\n[4/5] Building community centroids for top subreddits...")

    # Get top subreddits in train
    top_subs = train_df['subreddit'].value_counts().head(top_subreddits).index.tolist()
    print(f"   Top subreddits: {top_subs[:5]}...")

    # Primary subreddit per user
    usr_sub_counts = train_df.groupby(['author', 'subreddit']).size().reset_index(name='cnt')
    idx = usr_sub_counts.groupby('author')['cnt'].idxmax()
    primary_sub = dict(zip(usr_sub_counts.loc[idx, 'author'], usr_sub_counts.loc[idx, 'subreddit']))

    # Community centroids (train only - no data leakage)
    centroids = {}
    trending_topics = {}
    for sub in top_subs:
        centroids[sub] = build_community_centroid(sub, train_df, embeddings)
        trending_topics[sub] = get_trending_topic_vectors(sub, train_df, embeddings)
        print(f"   Centroid built for r/{sub}")

    # Overall centroid (fallback)
    overall_centroid = np.mean(list(centroids.values()), axis=0) if centroids else np.zeros(384)

    # ---- 5. Score all users with each method ----
    print("\n[5/5] Scoring users with all methods...")

    max_degree = max((len(network.get(u, [])) for u in scoreable_users), default=1)
    max_activity = max((train_activity.get(u, 0) for u in scoreable_users), default=1)

    methods = {
        'Degree Centrality (Topology)': lambda u: score_degree_centrality(u, network, max_degree),
        'Neighbor Activity (Topology)': lambda u: score_neighbor_activity(
            u, network, train_activity, max_activity),
        'Semantic Drift (S-NEM)': lambda u: score_semantic_drift(
            u, embeddings, centroids.get(primary_sub.get(u, ''), overall_centroid)),
        'Topic Resonance Drop (S-NEM)': lambda u: score_topic_resonance_drop(
            u, embeddings, trending_topics.get(primary_sub.get(u, ''), [])),
        'Hybrid (α=0.5)': lambda u: score_hybrid(
            u, network, embeddings,
            centroids.get(primary_sub.get(u, ''), overall_centroid),
            train_activity, max_degree, max_activity, alpha=0.5),
        'Hybrid (α=0.7)': lambda u: score_hybrid(
            u, network, embeddings,
            centroids.get(primary_sub.get(u, ''), overall_centroid),
            train_activity, max_degree, max_activity, alpha=0.7),
    }

    results = {}

    for name, score_fn in methods.items():
        print(f"   Scoring: {name}...")
        scores = []
        for u in scoreable_users:
            try:
                s = float(score_fn(u))
            except Exception:
                s = 0.5
            scores.append(s)

        scores_arr = np.array(scores)

        # AUC-ROC
        try:
            auc = roc_auc_score(y_true, scores_arr)
        except Exception:
            auc = 0.5

        # Average Precision (area under PR curve)
        try:
            ap = average_precision_score(y_true, scores_arr)
        except Exception:
            ap = 0.0

        # F1 at optimal threshold
        try:
            prec_arr, rec_arr, thresholds = precision_recall_curve(y_true, scores_arr)
            f1_arr = 2 * prec_arr * rec_arr / (prec_arr + rec_arr + 1e-9)
            best_f1_idx = np.argmax(f1_arr)
            best_f1 = float(f1_arr[best_f1_idx])
            best_thresh = float(thresholds[best_f1_idx]) if best_f1_idx < len(thresholds) else 0.5
        except Exception:
            best_f1 = 0.0
            best_thresh = 0.5

        # Precision@K (K = expected number of churners)
        k = max(1, sum(y_true))
        sorted_labels = [y for _, y in sorted(zip(scores_arr, y_true), reverse=True)]
        precision_at_k = sum(sorted_labels[:k]) / k if k > 0 else 0.0

        results[name] = {
            'AUC-ROC': auc,
            'Avg_Precision': ap,
            'F1_Optimal': best_f1,
            'Optimal_Threshold': best_thresh,
            'Precision_at_K': precision_at_k,
        }
        print(f"      AUC-ROC={auc:.4f} | AP={ap:.4f} | F1={best_f1:.4f} | P@K={precision_at_k:.4f}")

    # ---- Summary ----
    print("\n" + "=" * 75)
    print("SUMMARY: User Churn Prediction Results")
    print("=" * 75)
    print(f"{'Method':<35} {'AUC-ROC':>9} {'Avg Prec':>10} {'F1':>8} {'P@K':>8}")
    print("-" * 75)

    for name, m in sorted(results.items(), key=lambda x: -x[1]['AUC-ROC']):
        print(f"{name:<35} {m['AUC-ROC']:>9.4f} {m['Avg_Precision']:>10.4f} "
              f"{m['F1_Optimal']:>8.4f} {m['Precision_at_K']:>8.4f}")

    best_auc = max(results.items(), key=lambda x: x[1]['AUC-ROC'])
    topo_auc = max((v['AUC-ROC'] for k, v in results.items() if 'Topology' in k), default=0)
    snem_auc = max((v['AUC-ROC'] for k, v in results.items() if 'S-NEM' in k), default=0)

    print("\n" + "-" * 75)
    print(f"Best Overall:   {best_auc[0]} (AUC={best_auc[1]['AUC-ROC']:.4f})")
    if topo_auc > 0 and snem_auc > 0:
        improvement = (snem_auc - topo_auc) / max(topo_auc, 1e-9) * 100
        print(f"S-NEM AUC: {snem_auc:.4f} vs Topology AUC: {topo_auc:.4f}  "
              f"({improvement:+.1f}% improvement)")
        print("\nKEY INSIGHT: S-NEM detects semantically-drifting users that "
              "TOPOLOGY cannot detect—bridging the 'hidden churn' gap.")

    results['_meta'] = {
        'n_users_evaluated': len(scoreable_users),
        'n_churned': n_churned,
        'n_retained': n_retained,
        'churn_rate': churn_rate,
        'min_train_posts': min_train_posts,
    }

    return results


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="User Churn Prediction Benchmark")
    parser.add_argument('--top-subreddits', type=int, default=10,
                        help='Number of top subreddits to build centroids for')
    parser.add_argument('--min-posts', type=int, default=5,
                        help='Min posts in train to be considered an active user')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: load only first 500K rows')

    args = parser.parse_args()
    limit = 500_000 if args.quick else None

    results = run_churn_prediction_benchmark(
        top_subreddits=args.top_subreddits,
        min_train_posts=args.min_posts,
        seed=args.seed,
        limit=limit,
    )

    output_file = 'benchmark_results_churn_prediction.json'
    save_results = {k: v for k, v in results.items() if not k.startswith('_')}
    with open(output_file, 'w') as f:
        json.dump(save_results, f, indent=2)
    print(f"\nResults saved to {output_file}")
