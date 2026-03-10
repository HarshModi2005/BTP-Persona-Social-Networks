"""
Benchmark 5: Opinion Dynamics
=============================
Compare Topology-based vs Persona-based opinion evolution models.

Ground Truth: Sentiment trends in comment data (if available)
Metrics: Opinion variance, cluster count, convergence time
"""

import os
import json
import numpy as np
import random
from collections import defaultdict
from typing import Dict, List, Tuple, Set
import argparse

# Local imports
import sys; sys.path.append('..'); from data_utils import (
    load_network, load_embeddings, sample_users, cosine_similarity
)


# === Opinion Dynamics Models ===

def simulate_voter_model(
    network: Dict[str, List[str]],
    initial_opinions: Dict[str, float],
    steps: int = 100
) -> Dict[str, List[float]]:
    """
    Voter Model (Topology): Random neighbor imitation.
    At each step, each agent copies a random neighbor's opinion.
    
    Returns:
        History of opinion variance at each step
    """
    opinions = initial_opinions.copy()
    users = list(opinions.keys())
    
    history = {
        'variance': [np.var(list(opinions.values()))],
        'opinions': [opinions.copy()]
    }
    
    for _ in range(steps):
        # Shuffle update order
        random.shuffle(users)
        
        for u in users:
            neighbors = network.get(u, [])
            valid_neighbors = [n for n in neighbors if n in opinions]
            
            if valid_neighbors:
                # Copy random neighbor
                neighbor = random.choice(valid_neighbors)
                opinions[u] = opinions[neighbor]
        
        history['variance'].append(np.var(list(opinions.values())))
    
    history['final_opinions'] = opinions
    return history


def simulate_degroot(
    network: Dict[str, List[str]],
    initial_opinions: Dict[str, float],
    steps: int = 100
) -> Dict[str, List[float]]:
    """
    DeGroot Model (Topology): Average of neighbors' opinions.
    Each agent updates to weighted average of self and neighbors.
    """
    opinions = initial_opinions.copy()
    users = list(opinions.keys())
    
    history = {
        'variance': [np.var(list(opinions.values()))]
    }
    
    for _ in range(steps):
        new_opinions = {}
        
        for u in users:
            neighbors = network.get(u, [])
            valid_neighbors = [n for n in neighbors if n in opinions]
            
            if valid_neighbors:
                # Average: 0.5 * self + 0.5 * avg(neighbors)
                neighbor_avg = np.mean([opinions[n] for n in valid_neighbors])
                new_opinions[u] = 0.5 * opinions[u] + 0.5 * neighbor_avg
            else:
                new_opinions[u] = opinions[u]
        
        opinions = new_opinions
        history['variance'].append(np.var(list(opinions.values())))
    
    history['final_opinions'] = opinions
    return history


def simulate_bounded_confidence(
    network: Dict[str, List[str]],
    embeddings: Dict[str, np.ndarray],
    initial_opinions: Dict[str, float],
    epsilon: float = 0.3,
    similarity_boost: float = 0.1,
    steps: int = 100
) -> Dict[str, List[float]]:
    """
    Bounded Confidence Model (Persona): Only interact if opinions close AND similar interests.
    
    Agents interact if:
    - |opinion_diff| < epsilon + similarity_boost * cos_sim(u, v)
    """
    opinions = initial_opinions.copy()
    users = list(opinions.keys())
    
    history = {
        'variance': [np.var(list(opinions.values()))]
    }
    
    for _ in range(steps):
        new_opinions = {}
        
        for u in users:
            neighbors = network.get(u, [])
            valid_neighbors = [n for n in neighbors if n in opinions and n in embeddings]
            
            if not valid_neighbors:
                new_opinions[u] = opinions[u]
                continue
            
            u_vec = embeddings.get(u, np.zeros(384))
            u_opinion = opinions[u]
            
            # Find compatible neighbors
            compatible = []
            for n in valid_neighbors:
                n_opinion = opinions[n]
                n_vec = embeddings.get(n, np.zeros(384))
                
                # Semantic similarity
                sim = cosine_similarity(u_vec, n_vec)
                
                # Adjusted threshold
                threshold = epsilon + similarity_boost * max(0, sim)
                
                if abs(u_opinion - n_opinion) < threshold:
                    compatible.append(n)
            
            if compatible:
                # Average with compatible neighbors
                avg = np.mean([opinions[n] for n in compatible])
                new_opinions[u] = 0.5 * u_opinion + 0.5 * avg
            else:
                new_opinions[u] = u_opinion
        
        opinions = new_opinions
        history['variance'].append(np.var(list(opinions.values())))
    
    history['final_opinions'] = opinions
    return history


def simulate_weighted_degroot(
    network: Dict[str, List[str]],
    embeddings: Dict[str, np.ndarray],
    initial_opinions: Dict[str, float],
    steps: int = 100
) -> Dict[str, List[float]]:
    """
    Weighted DeGroot (Persona): Average weighted by semantic similarity.
    """
    opinions = initial_opinions.copy()
    users = list(opinions.keys())
    
    history = {
        'variance': [np.var(list(opinions.values()))]
    }
    
    for _ in range(steps):
        new_opinions = {}
        
        for u in users:
            neighbors = network.get(u, [])
            valid_neighbors = [n for n in neighbors if n in opinions and n in embeddings]
            
            if not valid_neighbors:
                new_opinions[u] = opinions[u]
                continue
            
            u_vec = embeddings.get(u, np.zeros(384))
            
            # Weighted average based on similarity
            total_weight = 0.5  # Self weight
            weighted_sum = 0.5 * opinions[u]
            
            for n in valid_neighbors:
                n_vec = embeddings.get(n, np.zeros(384))
                sim = cosine_similarity(u_vec, n_vec)
                weight = max(0.01, (sim + 1) / 2)  # Normalize to [0, 1]
                
                total_weight += weight
                weighted_sum += weight * opinions[n]
            
            new_opinions[u] = weighted_sum / total_weight
        
        opinions = new_opinions
        history['variance'].append(np.var(list(opinions.values())))
    
    history['final_opinions'] = opinions
    return history


def simulate_polarization(
    network: Dict[str, List[str]],
    embeddings: Dict[str, np.ndarray],
    initial_opinions: Dict[str, float],
    steps: int = 100,
    repulsion_threshold: float = 0.2
) -> Dict[str, List[float]]:
    """
    Polarization Model (Persona): Move away from dissimilar neighbors.
    
    If semantic similarity < threshold, opinions repel rather than attract.
    """
    opinions = initial_opinions.copy()
    users = list(opinions.keys())
    
    history = {
        'variance': [np.var(list(opinions.values()))]
    }
    
    for _ in range(steps):
        new_opinions = {}
        
        for u in users:
            neighbors = network.get(u, [])
            valid_neighbors = [n for n in neighbors if n in opinions and n in embeddings]
            
            if not valid_neighbors:
                new_opinions[u] = opinions[u]
                continue
            
            u_vec = embeddings.get(u, np.zeros(384))
            u_opinion = opinions[u]
            
            delta = 0.0
            for n in valid_neighbors:
                n_vec = embeddings.get(n, np.zeros(384))
                n_opinion = opinions[n]
                sim = cosine_similarity(u_vec, n_vec)
                
                diff = n_opinion - u_opinion
                
                if sim > repulsion_threshold:
                    # Attract (move towards)
                    delta += 0.1 * diff
                else:
                    # Repel (move away)
                    delta -= 0.05 * diff
            
            new_opinion = u_opinion + delta / len(valid_neighbors)
            new_opinions[u] = np.clip(new_opinion, 0, 1)
        
        opinions = new_opinions
        history['variance'].append(np.var(list(opinions.values())))
    
    history['final_opinions'] = opinions
    return history


# === Analysis Functions ===

def count_opinion_clusters(opinions: Dict[str, float], threshold: float = 0.1) -> int:
    """Count distinct opinion clusters."""
    values = sorted(opinions.values())
    if not values:
        return 0
    
    clusters = 1
    prev = values[0]
    
    for v in values[1:]:
        if v - prev > threshold:
            clusters += 1
        prev = v
    
    return clusters


def time_to_convergence(variance_history: List[float], threshold: float = 0.001) -> int:
    """Find when variance drops below threshold (or -1 if never)."""
    for i, var in enumerate(variance_history):
        if var < threshold:
            return i
    return -1


# === Main Benchmark ===

def run_opinion_dynamics_benchmark(
    n_users: int = 5000,
    steps: int = 100,
    n_runs: int = 10,
    seed: int = 42
) -> Dict:
    """
    Run opinion dynamics benchmark.
    
    Args:
        n_users: Number of users to simulate
        steps: Simulation steps
        n_runs: Number of runs to average
        seed: Random seed
    
    Returns:
        Dict with results
    """
    random.seed(seed)
    np.random.seed(seed)
    
    print("=" * 60)
    print("BENCHMARK: Opinion Dynamics")
    print("=" * 60)
    
    # 1. Load data
    print("\n[1/3] Loading data...")
    network = load_network('reply')
    embeddings = load_embeddings(as_matrix=False)
    
    # Sample users
    print(f"   Sampling {n_users} users...")
    sampled = set(sample_users(network, n_users, 'degree', seed))
    network = {u: [v for v in n if v in sampled] 
               for u, n in network.items() if u in sampled}
    embeddings = {u: v for u, v in embeddings.items() if u in sampled}
    
    users = list(set(network.keys()) & set(embeddings.keys()))
    print(f"   Active users: {len(users)}")
    
    # 2. Define models
    models = {
        'Voter (Topology)': lambda init: simulate_voter_model(network, init, steps),
        'DeGroot (Topology)': lambda init: simulate_degroot(network, init, steps),
        'Bounded Confidence (Persona)': lambda init: simulate_bounded_confidence(
            network, embeddings, init, steps=steps
        ),
        'Weighted DeGroot (Persona)': lambda init: simulate_weighted_degroot(
            network, embeddings, init, steps=steps
        ),
        'Polarization (Persona)': lambda init: simulate_polarization(
            network, embeddings, init, steps=steps
        ),
    }
    
    # 3. Run simulations
    print(f"\n[2/3] Running {n_runs} simulations per model ({steps} steps each)...")
    
    results = {name: {
        'final_variance': [],
        'final_clusters': [],
        'convergence_time': [],
        'variance_history': None,
    } for name in models}
    
    for run in range(n_runs):
        print(f"   Run {run + 1}/{n_runs}...")
        
        # Random initial opinions (uniform [0, 1])
        initial_opinions = {u: random.random() for u in users}
        
        for name, model_fn in models.items():
            history = model_fn(initial_opinions)
            
            final_opinions = history['final_opinions']
            final_var = history['variance'][-1]
            final_clusters = count_opinion_clusters(final_opinions)
            conv_time = time_to_convergence(history['variance'])
            
            results[name]['final_variance'].append(final_var)
            results[name]['final_clusters'].append(final_clusters)
            results[name]['convergence_time'].append(conv_time)
            
            # Store one variance history for plotting
            if results[name]['variance_history'] is None:
                results[name]['variance_history'] = history['variance']
    
    # 4. Aggregate results
    print("\n[3/3] Aggregating results...")
    
    final_results = {}
    for name, data in results.items():
        final_results[name] = {
            'Avg_Final_Variance': np.mean(data['final_variance']),
            'Std_Final_Variance': np.std(data['final_variance']),
            'Avg_Clusters': np.mean(data['final_clusters']),
            'Avg_Convergence_Time': np.mean([t for t in data['convergence_time'] if t >= 0]) if any(t >= 0 for t in data['convergence_time']) else -1,
            'Convergence_Rate': sum(1 for t in data['convergence_time'] if t >= 0) / len(data['convergence_time']),
        }
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY: Opinion Dynamics Results")
    print("=" * 60)
    print(f"{'Model':<30} {'Final Var':>12} {'Clusters':>10} {'Conv Time':>12} {'Conv Rate':>10}")
    print("-" * 80)
    
    for name, metrics in sorted(final_results.items(), key=lambda x: x[1]['Avg_Final_Variance']):
        conv = f"{metrics['Avg_Convergence_Time']:.1f}" if metrics['Avg_Convergence_Time'] >= 0 else "N/A"
        print(f"{name:<30} {metrics['Avg_Final_Variance']:>12.6f} {metrics['Avg_Clusters']:>10.1f} "
              f"{conv:>12} {metrics['Convergence_Rate']:>10.1%}")
    
    # Interpretation
    print("\n" + "-" * 80)
    print("INTERPRETATION:")
    
    lowest_var = min(final_results.items(), key=lambda x: x[1]['Avg_Final_Variance'])
    highest_clusters = max(final_results.items(), key=lambda x: x[1]['Avg_Clusters'])
    
    print(f"  - Most Consensus (lowest variance): {lowest_var[0]}")
    print(f"  - Most Fragmented (most clusters): {highest_clusters[0]}")
    
    # Compare topology vs persona
    topo_vars = [v['Avg_Final_Variance'] for k, v in final_results.items() if 'Topology' in k]
    persona_vars = [v['Avg_Final_Variance'] for k, v in final_results.items() if 'Persona' in k]
    
    if topo_vars and persona_vars:
        print(f"  - Topology avg variance: {np.mean(topo_vars):.6f}")
        print(f"  - Persona avg variance: {np.mean(persona_vars):.6f}")
        
        if np.mean(persona_vars) > np.mean(topo_vars):
            print("  - Persona models preserve more diversity (higher variance)")
        else:
            print("  - Persona models lead to more consensus (lower variance)")
    
    return final_results


# === Entry Point ===

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Opinion Dynamics Benchmark")
    parser.add_argument('--n-users', type=int, default=5000,
                        help='Number of users to simulate')
    parser.add_argument('--steps', type=int, default=100,
                        help='Simulation steps')
    parser.add_argument('--n-runs', type=int, default=10,
                        help='Number of runs to average')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    results = run_opinion_dynamics_benchmark(
        n_users=args.n_users,
        steps=args.steps,
        n_runs=args.n_runs,
        seed=args.seed
    )
    
    # Save results
    output_file = 'benchmark_results_opinion_dynamics.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")
