"""
Benchmark 1: Link Prediction
============================
Compare Topology-based vs Persona-based link prediction methods.

Ground Truth: Held-out interactions (temporal or random split)
Metrics: AUC-ROC, Precision@K
"""

import os
import sys
import json
import numpy as np
import random
from collections import defaultdict
from sklearn.metrics import roc_auc_score, precision_score
from typing import Dict, List, Tuple, Set
import argparse

# Local imports
import sys; sys.path.append('..'); from data_utils import (
    load_network, load_embeddings, load_raw_comments,
    temporal_split, random_split, build_network_from_df,
    get_user_similarity, get_common_neighbors, get_all_edges,
    sample_non_edges, cosine_similarity
)


# === Link Prediction Scoring Functions ===

def score_common_neighbors(u: str, v: str, network: Dict[str, List[str]]) -> float:
    """Common Neighbors: |N(u) ∩ N(v)|"""
    common = get_common_neighbors(u, v, network)
    return len(common)


def score_jaccard(u: str, v: str, network: Dict[str, List[str]]) -> float:
    """Jaccard Index: |N(u) ∩ N(v)| / |N(u) ∪ N(v)|"""
    neighbors_u = set(network.get(u, []))
    neighbors_v = set(network.get(v, []))
    
    intersection = len(neighbors_u.intersection(neighbors_v))
    union = len(neighbors_u.union(neighbors_v))
    
    return intersection / union if union > 0 else 0.0


def score_adamic_adar(u: str, v: str, network: Dict[str, List[str]]) -> float:
    """Adamic-Adar: Σ_{w ∈ N(u)∩N(v)} 1/log(|N(w)|)"""
    common = get_common_neighbors(u, v, network)
    
    score = 0.0
    for w in common:
        degree_w = len(network.get(w, []))
        if degree_w > 1:
            score += 1.0 / np.log(degree_w)
    
    return score


def score_preferential_attachment(u: str, v: str, network: Dict[str, List[str]]) -> float:
    """Preferential Attachment: |N(u)| × |N(v)|"""
    degree_u = len(network.get(u, []))
    degree_v = len(network.get(v, []))
    return degree_u * degree_v


def score_persona_similarity(u: str, v: str, embeddings: Dict[str, np.ndarray]) -> float:
    """Persona: Cosine similarity of user embeddings"""
    return get_user_similarity(u, v, embeddings)


def score_hybrid(u: str, v: str, network: Dict[str, List[str]], 
                 embeddings: Dict[str, np.ndarray], alpha: float = 0.5) -> float:
    """Hybrid: α × Adamic-Adar + (1-α) × Persona Similarity"""
    topo_score = score_adamic_adar(u, v, network)
    persona_score = score_persona_similarity(u, v, embeddings)
    
    # Normalize Adamic-Adar (rough scaling)
    topo_normalized = min(topo_score / 10.0, 1.0)
    
    return alpha * topo_normalized + (1 - alpha) * persona_score


# === Main Benchmark ===

def run_link_prediction_benchmark(
    sample_size: int = None,
    split_type: str = 'random',
    train_ratio: float = 0.8,
    seed: int = 42
) -> Dict:
    """
    Run link prediction benchmark comparing all methods.
    
    Args:
        sample_size: If set, only use this many users (for testing)
        split_type: 'temporal' or 'random'
        train_ratio: Fraction for training
        seed: Random seed
    
    Returns:
        Dict with results for each method
    """
    random.seed(seed)
    np.random.seed(seed)
    
    print("=" * 60)
    print("BENCHMARK: Link Prediction")
    print("=" * 60)
    
    # 1. Load pre-split data
    print("\n[1/5] Loading pre-split data...")
    import pandas as pd
    train_df = pd.read_csv('../datasets/fandom_train_may2015.csv', dtype=str)
    test_df = pd.read_csv('../datasets/fandom_test_may2015.csv', dtype=str)
    
    # 3. Build networks
    print("\n[3/5] Building networks from splits...")
    train_network = build_network_from_df(train_df)
    test_network = build_network_from_df(test_df)
    
    print(f"   Train network: {len(train_network)} users")
    print(f"   Test network: {len(test_network)} users")
    
    # 4. Prepare evaluation pairs
    print("\n[4/5] Preparing evaluation pairs...")
    
    # Find edges that exist in test but not in train (new edges)
    train_edges = get_all_edges(train_network)
    test_edges = get_all_edges(test_network)
    
    # New edges (positive samples)
    new_edges = test_edges - train_edges
    
    # Filter to edges where both users exist in train network (we can score them)
    train_users = set(train_network.keys())
    valid_new_edges = [(u, v) for u, v in new_edges 
                       if u in train_users and v in train_users]
    
    print(f"   New edges (positives): {len(valid_new_edges)}")
    
    if len(valid_new_edges) == 0:
        print("ERROR: No valid new edges found for evaluation!")
        return {}
    
    # Limit for speed
    max_positives = min(10000, len(valid_new_edges))
    positive_pairs = random.sample(valid_new_edges, max_positives)
    
    # Negative samples (non-edges)
    negative_pairs = sample_non_edges(train_network, len(positive_pairs), seed)
    
    print(f"   Using {len(positive_pairs)} positive, {len(negative_pairs)} negative pairs")
    
    # 5. Load embeddings
    print("\n[5/5] Loading embeddings and scoring...")
    embeddings = load_embeddings(as_matrix=False)
    
    # Prepare labels
    all_pairs = positive_pairs + negative_pairs
    labels = [1] * len(positive_pairs) + [0] * len(negative_pairs)
    
    # Define methods
    methods = {
        'Common Neighbors': lambda u, v: score_common_neighbors(u, v, train_network),
        'Jaccard': lambda u, v: score_jaccard(u, v, train_network),
        'Adamic-Adar': lambda u, v: score_adamic_adar(u, v, train_network),
        'Pref. Attachment': lambda u, v: score_preferential_attachment(u, v, train_network),
        'Persona (Cosine)': lambda u, v: score_persona_similarity(u, v, embeddings),
        'Hybrid (α=0.3)': lambda u, v: score_hybrid(u, v, train_network, embeddings, 0.3),
        'Hybrid (α=0.5)': lambda u, v: score_hybrid(u, v, train_network, embeddings, 0.5),
        'Hybrid (α=0.7)': lambda u, v: score_hybrid(u, v, train_network, embeddings, 0.7),
    }
    
    results = {}
    
    for name, score_fn in methods.items():
        print(f"\n   Scoring with {name}...")
        
        scores = []
        for u, v in all_pairs:
            try:
                s = score_fn(u, v)
            except Exception:
                s = 0.0
            scores.append(s)
        
        # Compute metrics
        try:
            auc = roc_auc_score(labels, scores)
        except Exception as e:
            print(f"   Error computing AUC: {e}")
            auc = 0.5
        
        # Precision@K
        k_values = [100, 500, 1000]
        precision_at_k = {}
        
        # Sort by score descending
        sorted_pairs = sorted(zip(scores, labels, all_pairs), key=lambda x: -x[0])
        
        for k in k_values:
            top_k_labels = [item[1] for item in sorted_pairs[:k]]
            precision_at_k[k] = sum(top_k_labels) / k
        
        results[name] = {
            'AUC-ROC': auc,
            'Precision@100': precision_at_k[100],
            'Precision@500': precision_at_k[500],
            'Precision@1000': precision_at_k[1000],
        }
        
        print(f"   AUC-ROC: {auc:.4f}")
        print(f"   P@100: {precision_at_k[100]:.4f}, P@500: {precision_at_k[500]:.4f}, P@1000: {precision_at_k[1000]:.4f}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY: Link Prediction Results")
    print("=" * 60)
    print(f"{'Method':<25} {'AUC-ROC':>10} {'P@100':>10} {'P@500':>10} {'P@1000':>10}")
    print("-" * 65)
    
    for name, metrics in sorted(results.items(), key=lambda x: -x[1]['AUC-ROC']):
        print(f"{name:<25} {metrics['AUC-ROC']:>10.4f} {metrics['Precision@100']:>10.4f} "
              f"{metrics['Precision@500']:>10.4f} {metrics['Precision@1000']:>10.4f}")
    
    # Identify best
    best_topo = max(
        [(k, v['AUC-ROC']) for k, v in results.items() if 'Persona' not in k and 'Hybrid' not in k],
        key=lambda x: x[1]
    )
    best_persona = results['Persona (Cosine)']['AUC-ROC']
    best_hybrid = max(
        [(k, v['AUC-ROC']) for k, v in results.items() if 'Hybrid' in k],
        key=lambda x: x[1]
    )
    
    print("\n" + "-" * 65)
    print(f"Best Topology: {best_topo[0]} (AUC={best_topo[1]:.4f})")
    print(f"Persona: Cosine (AUC={best_persona:.4f})")
    print(f"Best Hybrid: {best_hybrid[0]} (AUC={best_hybrid[1]:.4f})")
    
    improvement = (best_hybrid[1] - best_topo[1]) / best_topo[1] * 100
    print(f"\nHybrid Improvement over Topology: {improvement:+.2f}%")
    
    return results


# === Entry Point ===

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Link Prediction Benchmark")
    parser.add_argument('--sample', type=int, default=None, 
                        help='Sample size for testing (None = full)')
    parser.add_argument('--split', type=str, default='random', 
                        choices=['random', 'temporal'],
                        help='Split type')
    parser.add_argument('--train-ratio', type=float, default=0.8,
                        help='Training ratio')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    results = run_link_prediction_benchmark(
        sample_size=args.sample,
        split_type=args.split,
        train_ratio=args.train_ratio,
        seed=args.seed
    )
    
    # Save results
    output_file = 'benchmark_results_link_prediction.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")
