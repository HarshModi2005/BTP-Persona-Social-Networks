"""
Benchmark 4: Cascade Prediction
================================
Compare Topology-based vs Persona-based cascade prediction.

Ground Truth: Real cascade sizes from reply trees
Metrics: MAE (size prediction), F1 (participation prediction)
"""

import os
import json
import numpy as np
import random
from collections import defaultdict
from typing import Dict, List, Tuple, Set
from sklearn.metrics import mean_absolute_error, f1_score
import argparse

# Local imports
import sys; sys.path.append('..'); from data_utils import (
    load_network, load_embeddings, load_raw_comments,
    extract_cascades, cosine_similarity
)


# === Cascade Prediction Models ===

def predict_cascade_ic(
    network: Dict[str, List[str]],
    seed: str,
    propagation_prob: float = 0.1,
    n_simulations: int = 50,
    max_steps: int = 10
) -> Tuple[float, Set[str]]:
    """
    Predict cascade size using Independent Cascade model.
    Returns expected size and likely participants.
    """
    total_size = 0
    participant_counts = defaultdict(int)
    
    for _ in range(n_simulations):
        activated = {seed}
        newly_activated = {seed}
        
        for _ in range(max_steps):
            next_wave = set()
            for u in newly_activated:
                for v in network.get(u, []):
                    if v not in activated and random.random() < propagation_prob:
                        next_wave.add(v)
            
            if not next_wave:
                break
            activated.update(next_wave)
            newly_activated = next_wave
        
        total_size += len(activated)
        for u in activated:
            participant_counts[u] += 1
    
    avg_size = total_size / n_simulations
    
    # Likely participants (appeared in >50% of simulations)
    likely_participants = {u for u, count in participant_counts.items() 
                          if count > n_simulations * 0.5}
    
    return avg_size, likely_participants


def predict_cascade_lt(
    network: Dict[str, List[str]],
    seed: str,
    n_simulations: int = 50,
    max_steps: int = 10
) -> Tuple[float, Set[str]]:
    """
    Predict cascade size using Linear Threshold model.
    Each node has a random threshold; activates when fraction of active neighbors exceeds it.
    """
    total_size = 0
    participant_counts = defaultdict(int)
    
    # Build reverse adjacency (who can influence whom)
    reverse_adj = defaultdict(list)
    for u, neighbors in network.items():
        for v in neighbors:
            reverse_adj[v].append(u)
    
    for _ in range(n_simulations):
        # Random thresholds
        thresholds = {u: random.random() for u in network.keys()}
        
        activated = {seed}
        changed = True
        steps = 0
        
        while changed and steps < max_steps:
            changed = False
            steps += 1
            
            for v in list(network.keys()):
                if v in activated:
                    continue
                
                # Count active influencers
                influencers = reverse_adj.get(v, [])
                if not influencers:
                    continue
                
                active_count = sum(1 for u in influencers if u in activated)
                fraction = active_count / len(influencers)
                
                if fraction >= thresholds[v]:
                    activated.add(v)
                    changed = True
        
        total_size += len(activated)
        for u in activated:
            participant_counts[u] += 1
    
    avg_size = total_size / n_simulations
    likely_participants = {u for u, count in participant_counts.items() 
                          if count > n_simulations * 0.5}
    
    return avg_size, likely_participants


def predict_cascade_persona(
    network: Dict[str, List[str]],
    embeddings: Dict[str, np.ndarray],
    seed: str,
    base_prob: float = 0.05,
    similarity_weight: float = 0.15,
    n_simulations: int = 50,
    max_steps: int = 10
) -> Tuple[float, Set[str]]:
    """
    Predict cascade using Persona model.
    Propagation probability depends on semantic similarity.
    """
    total_size = 0
    participant_counts = defaultdict(int)
    
    seed_vec = embeddings.get(seed, np.zeros(384))
    
    for _ in range(n_simulations):
        activated = {seed}
        newly_activated = {seed}
        
        for _ in range(max_steps):
            next_wave = set()
            
            for u in newly_activated:
                u_vec = embeddings.get(u, seed_vec)
                
                for v in network.get(u, []):
                    if v in activated:
                        continue
                    
                    v_vec = embeddings.get(v)
                    if v_vec is not None:
                        sim = cosine_similarity(u_vec, v_vec)
                    else:
                        sim = 0.0
                    
                    prob = base_prob + similarity_weight * max(0, sim)
                    prob = min(prob, 0.5)
                    
                    if random.random() < prob:
                        next_wave.add(v)
            
            if not next_wave:
                break
            activated.update(next_wave)
            newly_activated = next_wave
        
        total_size += len(activated)
        for u in activated:
            participant_counts[u] += 1
    
    avg_size = total_size / n_simulations
    likely_participants = {u for u, count in participant_counts.items() 
                          if count > n_simulations * 0.5}
    
    return avg_size, likely_participants


def predict_cascade_complex_contagion(
    network: Dict[str, List[str]],
    embeddings: Dict[str, np.ndarray],
    seed: str,
    base_threshold: float = 0.15,
    semantic_sensitivity: float = 0.1,
    topic_vector: np.ndarray = None,
    n_simulations: int = 50,
    max_steps: int = 10
) -> Tuple[float, Set[str]]:
    """
    Predict cascade using Complex Contagion with persona-adjusted thresholds.
    Users with high topic affinity have lower adoption thresholds.
    """
    total_size = 0
    participant_counts = defaultdict(int)
    
    # Pre-compute topic similarities
    topic_sims = {}
    if topic_vector is not None:
        for u, vec in embeddings.items():
            topic_sims[u] = cosine_similarity(vec, topic_vector)
    
    # Build reverse adjacency
    reverse_adj = defaultdict(list)
    for u, neighbors in network.items():
        for v in neighbors:
            reverse_adj[v].append(u)
    
    for _ in range(n_simulations):
        activated = {seed}
        # Maintain candidates: neighbors of activated nodes who are not yet activated
        candidates = set()
        for v in network.get(seed, []):
            if v not in activated:
                candidates.add(v)
                
        changed = True
        steps = 0
        
        while changed and steps < max_steps:
            changed = False
            steps += 1
            next_activated = set()
            
            #Only iterate candidates (Frontier), not entire network
            current_candidates = list(candidates) 
            # (Copy because we might remove from set during iteration if we were removing, 
            # but here we just iterate. Actually we can iterate the set directly if we don't modify it.)
            
            for v in current_candidates:
                if v in activated: # Should not happen if logic is correct
                    continue 

                # In reverse_adj optimization:
                # We need to know who influences V.
                # If we don't have reverse_adj, we have to rely on undirected assumption or build it?
                # The code builds 'reverse_adj' above. Perfect.
                
                influencers = reverse_adj.get(v, [])
                if not influencers:
                    continue
                
                active_count = sum(1 for u in influencers if u in activated)
                fraction = active_count / len(influencers)
                
                # Persona-adjusted threshold
                sim = topic_sims.get(v, 0.0)
                threshold = base_threshold - (sim * semantic_sensitivity)
                threshold = max(0.01, threshold)
                
                if fraction >= threshold:
                    next_activated.add(v)
                    changed = True
            
            if next_activated:
                activated.update(next_activated)
                # Update candidates: Add neighbors of NEWLY activated nodes
                for u in next_activated:
                    if u in candidates:
                        candidates.remove(u) # No longer a candidate, is active
                    for v in network.get(u, []):
                        if v not in activated:
                            candidates.add(v)
        
        total_size += len(activated)
        for u in activated:
            participant_counts[u] += 1
    
    avg_size = total_size / n_simulations
    likely_participants = {u for u, count in participant_counts.items() 
                          if count > n_simulations * 0.5}
    
    return avg_size, likely_participants


# === Main Benchmark ===

def run_cascade_prediction_benchmark(
    n_cascades: int = 200,
    n_simulations: int = 50,
    topic: str = "Game of Thrones",
    seed: int = 42,
    limit: int = None
) -> Dict:
    """
    Run cascade prediction benchmark.
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # ... (header prints moved to main, but innocuous to keep or remove, let's keep quiet)
    
    # 1. Load data
    # NOTE: In main block we already loaded data to verify limit, but inside here we do it again? 
    # The previous main block EDIT was actually messy because it duplicated logic. 
    # Let's just fix THIS function to do the work, and the Main block update should have just passed the arg.
    # But since I already edited Main to do loading... wait. The previous edit inserted loading logic BEFORE calling this function.
    # So this function will load it AGAIN. That's inefficient but fine for now.
    
    print("\n[1/4] Loading data...")
    network = load_network('reply')
    embeddings = load_embeddings(as_matrix=False)
    
    # 2. Extract ground truth cascades from test set
    print("\n[2/4] Extracting ground truth cascades from UNSEEN test set...")
    import pandas as pd
    if limit:
        df = pd.read_csv('../datasets/fandom_test_may2015.csv', usecols=['id', 'parent_id', 'author'], nrows=limit)
    else:
        df = pd.read_csv('../datasets/fandom_test_may2015.csv', usecols=['id', 'parent_id', 'author'])
        
    cascades = extract_cascades(df, min_size=5)
    
    # Filter cascades (rest of logic)
    valid_cascades = [c for c in cascades 
                      if c['root_author'] in network and c['root_author'] in embeddings]
    
    print(f"   Valid cascades: {len(valid_cascades)}")
    
    if len(valid_cascades) < n_cascades:
        print(f"   Warning: Only {len(valid_cascades)} valid cascades available")
        n_cascades = len(valid_cascades)
    
    # Sample cascades
    test_cascades = random.sample(valid_cascades, n_cascades)
    
    # 3. Encode topic
    print("\n[3/4] Encoding topic...")
    model_path = '/Users/harsh/Desktop/BTP/all-MiniLM-L6-v2'
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_path, device='cpu')
        topic_vector = model.encode(topic)
    except:
        topic_vector = np.zeros(384)
    
    # 4. Evaluate models
    print(f"\n[4/4] Evaluating on {n_cascades} cascades...")
    
    models = {
        'IC (Topology)': lambda s: predict_cascade_ic(network, s, n_simulations=n_simulations),
        'LT (Topology)': lambda s: predict_cascade_lt(network, s, n_simulations=n_simulations),
        'Persona IC': lambda s: predict_cascade_persona(network, embeddings, s, n_simulations=n_simulations),
        'Complex Contagion (Persona)': lambda s: predict_cascade_complex_contagion(
            network, embeddings, s, topic_vector=topic_vector, n_simulations=n_simulations
        ),
    }
    
    results = {name: {'predicted_sizes': [], 'actual_sizes': [], 
                      'participant_f1s': []} for name in models}
    
    for i, cascade in enumerate(test_cascades):
        if (i + 1) % 50 == 0:
            print(f"   Progress: {i+1}/{n_cascades}")
        
        root = cascade['root_author']
        actual_size = cascade['size']
        actual_participants = set(cascade['participants'])
        
        for name, predict_fn in models.items():
            pred_size, pred_participants = predict_fn(root)
            
            results[name]['predicted_sizes'].append(pred_size)
            results[name]['actual_sizes'].append(actual_size)
            
            # F1 for participant prediction
            if actual_participants:
                all_users = actual_participants | pred_participants
                y_true = [1 if u in actual_participants else 0 for u in all_users]
                y_pred = [1 if u in pred_participants else 0 for u in all_users]
                
                if sum(y_pred) > 0:
                    f1 = f1_score(y_true, y_pred)
                else:
                    f1 = 0.0
                results[name]['participant_f1s'].append(f1)
    
    # Compute final metrics
    final_results = {}
    
    for name, data in results.items():
        mae = mean_absolute_error(data['actual_sizes'], data['predicted_sizes'])
        avg_f1 = np.mean(data['participant_f1s']) if data['participant_f1s'] else 0.0
        
        # Correlation
        corr = np.corrcoef(data['actual_sizes'], data['predicted_sizes'])[0, 1]
        
        final_results[name] = {
            'MAE': mae,
            'Correlation': corr,
            'Avg_F1': avg_f1,
        }
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY: Cascade Prediction Results")
    print("=" * 60)
    print(f"{'Model':<30} {'MAE':>10} {'Correlation':>12} {'Avg F1':>10}")
    print("-" * 65)
    
    for name, metrics in sorted(final_results.items(), key=lambda x: x[1]['MAE']):
        print(f"{name:<30} {metrics['MAE']:>10.2f} {metrics['Correlation']:>12.4f} {metrics['Avg_F1']:>10.4f}")
    
    # Best models
    best_mae = min(final_results.items(), key=lambda x: x[1]['MAE'])
    best_corr = max(final_results.items(), key=lambda x: x[1]['Correlation'])
    best_f1 = max(final_results.items(), key=lambda x: x[1]['Avg_F1'])
    
    print("\n" + "-" * 65)
    print(f"Best MAE: {best_mae[0]} ({best_mae[1]['MAE']:.2f})")
    print(f"Best Correlation: {best_corr[0]} ({best_corr[1]['Correlation']:.4f})")
    print(f"Best F1: {best_f1[0]} ({best_f1[1]['Avg_F1']:.4f})")
    
    return final_results


# === Entry Point ===

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cascade Prediction Benchmark")
    parser.add_argument('--n-cascades', type=int, default=200,
                        help='Number of cascades to evaluate')
    parser.add_argument('--n-sims', type=int, default=50,
                        help='Monte Carlo simulations per prediction')
    parser.add_argument('--topic', type=str, default="Game of Thrones",
                        help='Topic for complex contagion')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--quick', action='store_true',
                        help='Run in quick mode (1M row limit)')
    
    args = parser.parse_args()
    
    print("\n[!] Initializing Cascade Prediction Benchmark...")
    limit = 1000000 if args.quick else None
    if args.quick:
        print(f"   Quick mode: Loading first {limit} comments only")
    
    results = run_cascade_prediction_benchmark(
        n_cascades=args.n_cascades,
        n_simulations=args.n_sims,
        topic=args.topic,
        seed=args.seed,
        limit=limit
    )
    
    # Save results
    output_file = 'benchmark_results_cascade_prediction.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")
