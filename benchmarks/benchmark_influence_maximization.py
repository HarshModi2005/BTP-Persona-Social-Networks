"""
Benchmark 3: Influence Maximization
====================================
Compare Topology-based vs Persona-based seed selection for influence maximization.

Ground Truth: Actual viral posts and their early spreaders
Metrics: Spread@K, Precision@K against ground truth influencers
"""

import os
import json
import numpy as np
import random
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Set, Optional
import argparse

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False

from sentence_transformers import SentenceTransformer

# Local imports
import sys; sys.path.append('..'); from data_utils import (
    load_network, load_embeddings, load_raw_comments,
    extract_cascades, sample_users, cosine_similarity
)


# === Influence Propagation Models ===

def simulate_independent_cascade(
    network: Dict[str, List[str]], 
    seeds: Set[str],
    propagation_prob: float = 0.1,
    max_steps: int = 10
) -> Set[str]:
    """
    Simulate Independent Cascade model.
    
    Args:
        network: Adjacency list
        seeds: Initial seed set
        propagation_prob: Fixed prob of activation per edge
        max_steps: Maximum simulation steps
    
    Returns:
        Set of all activated users
    """
    activated = set(seeds)
    newly_activated = set(seeds)
    
    for _ in range(max_steps):
        next_wave = set()
        
        for u in newly_activated:
            for v in network.get(u, []):
                if v not in activated:
                    if random.random() < propagation_prob:
                        next_wave.add(v)
        
        if not next_wave:
            break
        
        activated.update(next_wave)
        newly_activated = next_wave
    
    return activated


def simulate_persona_cascade(
    network: Dict[str, List[str]],
    embeddings: Dict[str, np.ndarray],
    seeds: Set[str],
    topic_vector: np.ndarray = None,
    base_prob: float = 0.05,
    similarity_weight: float = 0.2,
    max_steps: int = 10
) -> Set[str]:
    """
    Simulate Persona-aware cascade.
    Propagation probability increases with semantic similarity.
    
    p(u -> v) = base_prob + similarity_weight * cos(emb_u, emb_v)
    """
    activated = set(seeds)
    newly_activated = set(seeds)
    
    for _ in range(max_steps):
        next_wave = set()
        
        for u in newly_activated:
            u_vec = embeddings.get(u)
            if u_vec is None:
                continue
            
            for v in network.get(u, []):
                if v not in activated:
                    v_vec = embeddings.get(v)
                    if v_vec is None:
                        sim = 0.0
                    else:
                        sim = cosine_similarity(u_vec, v_vec)
                    
                    # Persona-adjusted probability
                    prob = base_prob + similarity_weight * max(0, sim)
                    prob = min(prob, 0.5)  # Cap at 50%
                    
                    if random.random() < prob:
                        next_wave.add(v)
        
        if not next_wave:
            break
        
        activated.update(next_wave)
        newly_activated = next_wave
    
    return activated


def monte_carlo_spread(
    network: Dict[str, List[str]],
    seeds: Set[str],
    model: str = 'ic',
    embeddings: Dict[str, np.ndarray] = None,
    n_simulations: int = 100,
    **kwargs
) -> float:
    """
    Estimate expected spread via Monte Carlo simulation.
    """
    total_spread = 0
    
    for _ in range(n_simulations):
        if model == 'ic':
            activated = simulate_independent_cascade(network, seeds, **kwargs)
        elif model == 'persona':
            activated = simulate_persona_cascade(network, embeddings, seeds, **kwargs)
        else:
            raise ValueError(f"Unknown model: {model}")
        
        total_spread += len(activated)
    
    return total_spread / n_simulations


# === Seed Selection Methods ===

def select_by_degree(network: Dict[str, List[str]], k: int) -> List[str]:
    """Select top-k users by degree (Topology)."""
    degrees = {u: len(neighbors) for u, neighbors in network.items()}
    sorted_users = sorted(degrees.keys(), key=lambda u: -degrees[u])
    return sorted_users[:k]


def select_by_pagerank(network: Dict[str, List[str]], k: int) -> List[str]:
    """Select top-k users by PageRank (Topology)."""
    if not HAS_NETWORKX:
        return select_by_degree(network, k)  # Fallback
    
    G = nx.DiGraph()
    for u, neighbors in network.items():
        for v in neighbors:
            G.add_edge(u, v)
    
    pagerank = nx.pagerank(G)
    sorted_users = sorted(pagerank.keys(), key=lambda u: -pagerank[u])
    return sorted_users[:k]


def select_by_betweenness(network: Dict[str, List[str]], k: int, 
                          sample_size: int = 5000) -> List[str]:
    """Select top-k users by betweenness centrality (Topology, sampled)."""
    if not HAS_NETWORKX:
        return select_by_degree(network, k)
    
    G = nx.Graph()
    for u, neighbors in network.items():
        for v in neighbors:
            G.add_edge(u, v)
    
    # Sample nodes for faster computation
    nodes = list(G.nodes())
    if len(nodes) > sample_size:
        sample = random.sample(nodes, sample_size)
        betweenness = nx.betweenness_centrality_subset(G, sample, sample)
    else:
        betweenness = nx.betweenness_centrality(G)
    
    sorted_users = sorted(betweenness.keys(), key=lambda u: -betweenness[u])
    return sorted_users[:k]


def select_by_topic_affinity(
    embeddings: Dict[str, np.ndarray],
    network: Dict[str, List[str]],
    topic_vector: np.ndarray,
    k: int,
    degree_weight: float = 0.3
) -> List[str]:
    """
    Select top-k users by topic affinity + degree (Persona).
    
    Score = (1-w) * topic_similarity + w * normalized_degree
    """
    users = list(set(embeddings.keys()) & set(network.keys()))
    
    # Compute topic similarities
    topic_sims = {}
    for u in users:
        topic_sims[u] = cosine_similarity(embeddings[u], topic_vector)
    
    # Normalize degrees
    degrees = {u: len(network.get(u, [])) for u in users}
    max_degree = max(degrees.values()) if degrees else 1
    
    # Combined score
    scores = {}
    for u in users:
        sim_score = (topic_sims[u] + 1) / 2  # Normalize to [0, 1]
        deg_score = degrees[u] / max_degree
        scores[u] = (1 - degree_weight) * sim_score + degree_weight * deg_score
    
    sorted_users = sorted(scores.keys(), key=lambda u: -scores[u])
    return sorted_users[:k]


def select_diverse_bridges(
    embeddings: Dict[str, np.ndarray],
    network: Dict[str, List[str]],
    k: int
) -> List[str]:
    """
    Select users who bridge diverse communities (Persona).
    
    Score = degree * avg_distance_to_neighbors
    """
    users = list(set(embeddings.keys()) & set(network.keys()))
    
    scores = {}
    for u in users:
        neighbors = network.get(u, [])
        if len(neighbors) < 2:
            scores[u] = 0
            continue
        
        u_vec = embeddings[u]
        
        # Compute average semantic distance to neighbors
        distances = []
        for v in neighbors:
            if v in embeddings:
                sim = cosine_similarity(u_vec, embeddings[v])
                distances.append(1 - sim)  # Distance = 1 - similarity
        
        if distances:
            avg_dist = np.mean(distances)
            scores[u] = len(neighbors) * avg_dist  # degree * diversity
        else:
            scores[u] = 0
    
    sorted_users = sorted(scores.keys(), key=lambda u: -scores[u])
    return sorted_users[:k]


def select_greedy_ic(
    network: Dict[str, List[str]],
    k: int,
    n_simulations: int = 50,
    propagation_prob: float = 0.1
) -> List[str]:
    """
    Greedy seed selection for Independent Cascade (Topology, expensive).
    Uses marginal gain at each step.
    """
    seeds = []
    remaining = set(network.keys())
    
    for i in range(k):
        if i % 5 == 0:
            print(f"      Greedy iteration {i+1}/{k}...")
        
        best_user = None
        best_gain = -1
        
        for u in remaining:
            # Estimate marginal gain
            current_spread = monte_carlo_spread(
                network, set(seeds) | {u}, 'ic', 
                n_simulations=n_simulations,
                propagation_prob=propagation_prob
            )
            
            if current_spread > best_gain:
                best_gain = current_spread
                best_user = u
        
        if best_user:
            seeds.append(best_user)
            remaining.remove(best_user)
    
    return seeds


# === Ground Truth Extraction ===

def extract_ground_truth_influencers(
    cascades: List[Dict],
    top_n: int = 500
) -> Set[str]:
    """
    Extract ground truth influencers from cascade data.
    Users who initiated large cascades are considered influencers.
    """
    # Score by number of large cascades initiated
    user_scores = defaultdict(float)
    
    for cascade in cascades:
        root = cascade.get('root_author', '[deleted]')
        if root != '[deleted]':
            # Weight by cascade size
            user_scores[root] += np.log1p(cascade['size'])
    
    sorted_users = sorted(user_scores.keys(), key=lambda u: -user_scores[u])
    return set(sorted_users[:top_n])


# === Main Benchmark ===

def run_influence_maximization_benchmark(
    k: int = 50,
    n_simulations: int = 100,
    topic: str = "Dark Souls gameplay and lore",
    sample_size: int = None,
    seed: int = 42
) -> Dict:
    """
    Run influence maximization benchmark.
    
    Args:
        k: Number of seeds to select
        n_simulations: Monte Carlo simulations per evaluation
        topic: Topic for persona-based selection
        sample_size: If set, sample network
        seed: Random seed
    
    Returns:
        Dict with results
    """
    random.seed(seed)
    np.random.seed(seed)
    
    print("=" * 60)
    print("BENCHMARK: Influence Maximization")
    print("=" * 60)
    
    # 1. Load data
    print("\n[1/5] Loading data...")
    network = load_network('reply')
    embeddings = load_embeddings(as_matrix=False)
    
    # Sample if needed
    if sample_size:
        print(f"   Sampling {sample_size} users...")
        sampled = set(sample_users(network, sample_size, 'degree', seed))
        network = {u: [v for v in n if v in sampled] 
                   for u, n in network.items() if u in sampled}
        embeddings = {u: v for u, v in embeddings.items() if u in sampled}
    
    print(f"   Network: {len(network)} users")
    
    # 2. Extract ground truth
    print("\n[2/5] Extracting ground truth influencers from UNSEEN cascades...")
    try:
        import pandas as pd
        df = pd.read_csv('../datasets/fandom_test_may2015.csv', usecols=['id', 'parent_id', 'author'])
        cascades = extract_cascades(df, min_size=10)
        gt_influencers = extract_ground_truth_influencers(cascades, top_n=500)
        print(f"   Ground truth influencers: {len(gt_influencers)}")
    except Exception as e:
        print(f"   Warning: Could not extract cascades: {e}")
        gt_influencers = set()
    
    # 3. Encode topic
    print("\n[3/5] Encoding topic for persona-based selection...")
    model_path = '/Users/harsh/Desktop/BTP/all-MiniLM-L6-v2'
    
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_path, device='cpu')
        topic_vector = model.encode(topic)
        print(f"   Topic: '{topic}'")
    except Exception as e:
        print(f"   Warning: Could not encode topic: {e}")
        topic_vector = np.zeros(384)
    
    # 4. Run seed selection methods
    print(f"\n[4/5] Selecting {k} seeds with each method...")
    
    methods = {}
    
    # Topology methods
    print("\n   [Degree Centrality]")
    methods['Degree (Topology)'] = select_by_degree(network, k)
    
    print("   [PageRank]")
    methods['PageRank (Topology)'] = select_by_pagerank(network, k)
    
    # Persona methods
    print("   [Topic Affinity]")
    methods['Topic Affinity (Persona)'] = select_by_topic_affinity(
        embeddings, network, topic_vector, k
    )
    
    print("   [Diverse Bridges]")
    methods['Diverse Bridges (Persona)'] = select_diverse_bridges(
        embeddings, network, k
    )
    
    # Greedy (only if small network)
    if len(network) <= 5000:
        print("   [Greedy IC] (slow, small network only)")
        methods['Greedy IC (Topology)'] = select_greedy_ic(
            network, k, n_simulations=20, propagation_prob=0.1
        )
    
    # 5. Evaluate methods
    print(f"\n[5/5] Evaluating spread with Monte Carlo ({n_simulations} sims)...")
    
    results = {}
    
    for name, seeds in methods.items():
        print(f"\n   {name}:")
        seed_set = set(seeds)
        
        # Spread with IC model
        ic_spread = monte_carlo_spread(
            network, seed_set, 'ic',
            n_simulations=n_simulations,
            propagation_prob=0.1
        )
        
        # Spread with Persona model
        persona_spread = monte_carlo_spread(
            network, seed_set, 'persona',
            embeddings=embeddings,
            n_simulations=n_simulations,
            base_prob=0.05,
            similarity_weight=0.15
        )
        
        # Precision against ground truth
        if gt_influencers:
            precision_at_k = len(seed_set & gt_influencers) / k
        else:
            precision_at_k = -1
        
        results[name] = {
            'Spread_IC': ic_spread,
            'Spread_Persona': persona_spread,
            'Precision@K': precision_at_k,
            'Seeds': seeds[:10],  # Sample of seeds
        }
        
        print(f"      IC Spread: {ic_spread:.1f}")
        print(f"      Persona Spread: {persona_spread:.1f}")
        if precision_at_k >= 0:
            print(f"      Precision@{k}: {precision_at_k:.4f}")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY: Influence Maximization Results")
    print("=" * 60)
    print(f"{'Method':<30} {'IC Spread':>12} {'Persona Spread':>15} {'P@K':>8}")
    print("-" * 70)
    
    for name, metrics in sorted(results.items(), key=lambda x: -x[1]['Spread_Persona']):
        p_at_k = f"{metrics['Precision@K']:.4f}" if metrics['Precision@K'] >= 0 else "N/A"
        print(f"{name:<30} {metrics['Spread_IC']:>12.1f} {metrics['Spread_Persona']:>15.1f} {p_at_k:>8}")
    
    # Best methods
    best_ic = max(results.items(), key=lambda x: x[1]['Spread_IC'])
    best_persona = max(results.items(), key=lambda x: x[1]['Spread_Persona'])
    
    print("\n" + "-" * 70)
    print(f"Best for IC Model: {best_ic[0]} (spread={best_ic[1]['Spread_IC']:.1f})")
    print(f"Best for Persona Model: {best_persona[0]} (spread={best_persona[1]['Spread_Persona']:.1f})")
    
    return results


# === Entry Point ===

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Influence Maximization Benchmark")
    parser.add_argument('--k', type=int, default=50,
                        help='Number of seed users to select')
    parser.add_argument('--n-sims', type=int, default=100,
                        help='Monte Carlo simulations')
    parser.add_argument('--topic', type=str, default="Dark Souls gameplay and lore",
                        help='Topic for persona-based selection')
    parser.add_argument('--sample', type=int, default=None,
                        help='Sample network size')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    results = run_influence_maximization_benchmark(
        k=args.k,
        n_simulations=args.n_sims,
        topic=args.topic,
        sample_size=args.sample,
        seed=args.seed
    )
    
    # Save results (excluding seed lists for size)
    output_file = 'benchmark_results_influence_maximization.json'
    save_results = {k: {kk: vv for kk, vv in v.items() if kk != 'Seeds'} 
                    for k, v in results.items()}
    with open(output_file, 'w') as f:
        json.dump(save_results, f, indent=2)
    print(f"\nResults saved to {output_file}")
