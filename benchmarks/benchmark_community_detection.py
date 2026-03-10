"""
Benchmark 2: Community Detection
================================
Compare Topology-based vs Persona-based community detection methods.

Ground Truth: Subreddit membership (primary subreddit per user)
Metrics: NMI, Modularity, Purity
"""

import os
import json
import numpy as np
import random
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Set
import argparse

# For community detection algorithms
try:
    import networkx as nx
    from networkx.algorithms.community import louvain_communities
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False
    print("Warning: networkx not available. Some methods will be skipped.")

try:
    from sklearn.cluster import KMeans, SpectralClustering
    from sklearn.metrics import normalized_mutual_info_score, silhouette_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("Warning: sklearn not available. Some methods will be skipped.")

# Local imports
import sys; sys.path.append('..'); from data_utils import (
    load_network, load_embeddings,
    get_subreddit_labels, sample_users
)


# === Evaluation Metrics ===

def compute_nmi(predicted: Dict[str, int], ground_truth: Dict[str, str]) -> float:
    """
    Compute Normalized Mutual Information between predicted clusters and ground truth.
    
    Args:
        predicted: Dict[user] -> cluster_id
        ground_truth: Dict[user] -> subreddit
    
    Returns:
        NMI score (0-1, higher is better)
    """
    if not HAS_SKLEARN:
        return -1.0
    
    # Align users
    common_users = set(predicted.keys()) & set(ground_truth.keys())
    if len(common_users) == 0:
        return 0.0
    
    pred_labels = [predicted[u] for u in common_users]
    true_labels = [ground_truth[u] for u in common_users]
    
    return normalized_mutual_info_score(true_labels, pred_labels)


def compute_purity(predicted: Dict[str, int], ground_truth: Dict[str, str]) -> float:
    """
    Compute cluster purity: fraction of samples in majority class per cluster.
    
    Returns:
        Purity score (0-1, higher is better)
    """
    common_users = set(predicted.keys()) & set(ground_truth.keys())
    if len(common_users) == 0:
        return 0.0
    
    # Group users by predicted cluster
    clusters = defaultdict(list)
    for u in common_users:
        clusters[predicted[u]].append(ground_truth[u])
    
    # For each cluster, find majority class
    total_correct = 0
    for cluster_id, labels in clusters.items():
        counter = Counter(labels)
        majority_count = counter.most_common(1)[0][1]
        total_correct += majority_count
    
    return total_correct / len(common_users)


def compute_modularity(network: Dict[str, List[str]], 
                       communities: Dict[str, int]) -> float:
    """
    Compute modularity of a partition.
    """
    if not HAS_NETWORKX:
        return -1.0
    
    # Build networkx graph
    G = nx.Graph()
    for u, neighbors in network.items():
        for v in neighbors:
            G.add_edge(u, v)
    
    # Convert communities dict to list of sets
    cluster_to_users = defaultdict(set)
    for u, c in communities.items():
        if u in G:
            cluster_to_users[c].add(u)
    
    community_sets = list(cluster_to_users.values())
    
    try:
        return nx.community.modularity(G, community_sets)
    except Exception as e:
        print(f"Modularity computation error: {e}")
        return -1.0


# === Community Detection Methods ===

def detect_louvain(network: Dict[str, List[str]]) -> Dict[str, int]:
    """
    Louvain community detection (topology-based).
    """
    if not HAS_NETWORKX:
        return {}
    
    # Build networkx graph
    G = nx.Graph()
    for u, neighbors in network.items():
        for v in neighbors:
            G.add_edge(u, v)
    
    print(f"   Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Run Louvain
    communities = louvain_communities(G, seed=42)
    
    # Convert to dict
    result = {}
    for idx, community in enumerate(communities):
        for user in community:
            result[user] = idx
    
    print(f"   Found {len(communities)} communities")
    return result


def detect_label_propagation(network: Dict[str, List[str]]) -> Dict[str, int]:
    """
    Label Propagation community detection (topology-based).
    """
    if not HAS_NETWORKX:
        return {}
    
    G = nx.Graph()
    for u, neighbors in network.items():
        for v in neighbors:
            G.add_edge(u, v)
    
    communities = nx.community.label_propagation_communities(G)
    
    result = {}
    for idx, community in enumerate(communities):
        for user in community:
            result[user] = idx
    
    print(f"   Found {idx + 1} communities")
    return result


def detect_kmeans_embeddings(embeddings: Dict[str, np.ndarray], 
                              n_clusters: int = 50) -> Dict[str, int]:
    """
    K-Means clustering on user embeddings (persona-based).
    """
    if not HAS_SKLEARN:
        return {}
    
    users = list(embeddings.keys())
    X = np.array([embeddings[u] for u in users])
    
    print(f"   Clustering {len(users)} users into {n_clusters} clusters...")
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    
    return dict(zip(users, labels))


def detect_spectral_embeddings(embeddings: Dict[str, np.ndarray], 
                                n_clusters: int = 50,
                                sample_size: int = 10000) -> Dict[str, int]:
    """
    Spectral clustering on user embeddings (persona-based).
    Uses sampling for large datasets.
    """
    if not HAS_SKLEARN:
        return {}
    
    users = list(embeddings.keys())
    
    # Sample if too large
    if len(users) > sample_size:
        random.seed(42)
        sampled_users = random.sample(users, sample_size)
    else:
        sampled_users = users
    
    X = np.array([embeddings[u] for u in sampled_users])
    
    print(f"   Spectral clustering {len(sampled_users)} users into {n_clusters} clusters...")
    
    spectral = SpectralClustering(n_clusters=n_clusters, random_state=42, 
                                   affinity='rbf', n_neighbors=10)
    labels = spectral.fit_predict(X)
    
    result = dict(zip(sampled_users, labels))
    
    # For non-sampled users, assign to nearest cluster centroid
    if len(users) > sample_size:
        # Compute centroids
        centroids = {}
        for cluster_id in range(n_clusters):
            mask = labels == cluster_id
            if mask.sum() > 0:
                centroids[cluster_id] = X[mask].mean(axis=0)
        
        # Assign remaining users
        for u in users:
            if u not in result:
                vec = embeddings[u]
                best_cluster = 0
                best_sim = -1
                for cid, centroid in centroids.items():
                    sim = np.dot(vec, centroid)
                    if sim > best_sim:
                        best_sim = sim
                        best_cluster = cid
                result[u] = best_cluster
    
    return result


def detect_hybrid_louvain_persona(network: Dict[str, List[str]], 
                                   embeddings: Dict[str, np.ndarray],
                                   similarity_threshold: float = 0.3) -> Dict[str, int]:
    """
    Hybrid: Louvain on topology, then split clusters with low intra-similarity.
    """
    if not HAS_NETWORKX:
        return {}
    
    # First run Louvain
    louvain_result = detect_louvain(network)
    
    # Group by cluster
    cluster_users = defaultdict(list)
    for u, c in louvain_result.items():
        cluster_users[c].append(u)
    
    print(f"   Louvain found {len(cluster_users)} base communities")
    
    # Check each cluster's internal similarity
    new_cluster_id = 0
    final_result = {}
    
    for cluster_id, users in cluster_users.items():
        if len(users) < 10:
            # Small cluster, keep as is
            for u in users:
                final_result[u] = new_cluster_id
            new_cluster_id += 1
            continue
        
        # Compute average pairwise similarity
        vecs = [embeddings.get(u, np.zeros(384)) for u in users]
        vecs = np.array(vecs)
        
        if len(vecs) > 100:
            # Sample for speed
            sample_idx = np.random.choice(len(vecs), 100, replace=False)
            sample_vecs = vecs[sample_idx]
        else:
            sample_vecs = vecs
        
        sims = np.dot(sample_vecs, sample_vecs.T)
        np.fill_diagonal(sims, 0)
        avg_sim = sims.sum() / (len(sample_vecs) * (len(sample_vecs) - 1))
        
        if avg_sim < similarity_threshold:
            # Cluster is not coherent, split with K-Means
            n_sub = min(3, len(users) // 5)
            if n_sub > 1:
                kmeans = KMeans(n_clusters=n_sub, random_state=42, n_init=5)
                sub_labels = kmeans.fit_predict(vecs)
                
                for i, u in enumerate(users):
                    final_result[u] = new_cluster_id + sub_labels[i]
                
                new_cluster_id += n_sub
            else:
                for u in users:
                    final_result[u] = new_cluster_id
                new_cluster_id += 1
        else:
            # Cluster is coherent
            for u in users:
                final_result[u] = new_cluster_id
            new_cluster_id += 1
    
    print(f"   Hybrid refinement: {new_cluster_id} final communities")
    return final_result


# === Main Benchmark ===

def run_community_detection_benchmark(
    n_clusters: int = 50,
    sample_size: int = None,
    seed: int = 42
) -> Dict:
    """
    Run community detection benchmark comparing all methods.
    
    Args:
        n_clusters: Number of clusters for K-Means/Spectral
        sample_size: If set, only use this many users
        seed: Random seed
    
    Returns:
        Dict with results for each method
    """
    random.seed(seed)
    np.random.seed(seed)
    
    print("=" * 60)
    print("BENCHMARK: Community Detection")
    print("=" * 60)
    
    # 1. Load data
    print("\n[1/4] Loading data...")
    network = load_network('reply')
    embeddings = load_embeddings(as_matrix=False)
    
    # 2. Get ground truth
    print("\n[2/4] Loading ground truth (subreddit membership)...")
    ground_truth = get_subreddit_labels()
    
    # Count unique subreddits
    unique_subs = set(ground_truth.values())
    print(f"   Ground truth has {len(unique_subs)} unique subreddits")
    
    # Adjust n_clusters
    n_clusters = min(n_clusters, len(unique_subs))
    
    # 3. Optionally sample
    if sample_size:
        print(f"\n[3/4] Sampling {sample_size} users...")
        sampled_users = sample_users(network, sample_size, strategy='degree', seed=seed)
        
        # Filter data
        network = {u: [v for v in neighbors if v in sampled_users] 
                   for u, neighbors in network.items() if u in sampled_users}
        embeddings = {u: v for u, v in embeddings.items() if u in sampled_users}
        ground_truth = {u: v for u, v in ground_truth.items() if u in sampled_users}
    else:
        print("\n[3/4] Using full dataset...")
    
    # 4. Run methods
    print("\n[4/4] Running community detection methods...")
    
    methods = {
        'Louvain (Topology)': lambda: detect_louvain(network),
        'Label Propagation (Topology)': lambda: detect_label_propagation(network),
        'K-Means (Persona)': lambda: detect_kmeans_embeddings(embeddings, n_clusters),
        'Spectral (Persona)': lambda: detect_spectral_embeddings(embeddings, n_clusters),
        'Hybrid Louvain+Persona': lambda: detect_hybrid_louvain_persona(network, embeddings),
    }
    
    results = {}
    
    for name, method_fn in methods.items():
        print(f"\n   Running {name}...")
        
        try:
            communities = method_fn()
            
            if not communities:
                print(f"   Skipped (dependencies missing)")
                continue
            
            # Compute metrics
            nmi = compute_nmi(communities, ground_truth)
            purity = compute_purity(communities, ground_truth)
            modularity = compute_modularity(network, communities)
            
            n_communities = len(set(communities.values()))
            
            results[name] = {
                'NMI': nmi,
                'Purity': purity,
                'Modularity': modularity,
                'Num_Communities': n_communities,
            }
            
            print(f"   NMI: {nmi:.4f}, Purity: {purity:.4f}, "
                  f"Modularity: {modularity:.4f}, #Communities: {n_communities}")
            
        except Exception as e:
            print(f"   Error: {e}")
            results[name] = {'error': str(e)}
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY: Community Detection Results")
    print("=" * 60)
    print(f"{'Method':<30} {'NMI':>8} {'Purity':>8} {'Modularity':>10} {'#Comm':>8}")
    print("-" * 70)
    
    for name, metrics in sorted(results.items(), key=lambda x: -x[1].get('NMI', 0)):
        if 'error' not in metrics:
            print(f"{name:<30} {metrics['NMI']:>8.4f} {metrics['Purity']:>8.4f} "
                  f"{metrics['Modularity']:>10.4f} {metrics['Num_Communities']:>8}")
    
    # Best methods
    valid_results = [(k, v) for k, v in results.items() if 'error' not in v]
    
    if valid_results:
        best_nmi = max(valid_results, key=lambda x: x[1]['NMI'])
        best_purity = max(valid_results, key=lambda x: x[1]['Purity'])
        
        print("\n" + "-" * 70)
        print(f"Best NMI: {best_nmi[0]} ({best_nmi[1]['NMI']:.4f})")
        print(f"Best Purity: {best_purity[0]} ({best_purity[1]['Purity']:.4f})")
    
    return results


# === Entry Point ===

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Community Detection Benchmark")
    parser.add_argument('--n-clusters', type=int, default=50,
                        help='Number of clusters for K-Means/Spectral')
    parser.add_argument('--sample', type=int, default=None,
                        help='Sample size for testing (None = full)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    results = run_community_detection_benchmark(
        n_clusters=args.n_clusters,
        sample_size=args.sample,
        seed=args.seed
    )
    
    # Save results
    output_file = 'benchmark_results_community_detection.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")
