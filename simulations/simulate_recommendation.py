"""
Recommendation System Simulation
================================
Build and evaluate persona-based vs topology-based recommendation systems.

Types of recommendations:
1. User-to-User: "Who should you follow/interact with?"
2. User-to-Subreddit: "What communities might interest you?"

Comparison:
- Topology (Collaborative Filtering): Recommend based on network neighbors
- Persona (Content-Based): Recommend based on embedding similarity
- Hybrid: Combine both
"""

import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from typing import Dict, List, Set, Tuple
from sklearn.metrics.pairwise import cosine_similarity
import random

# Files
NETWORK_FILE = '../datasets/fandom_reply_network.json'
EMBEDDINGS_FILE = '../datasets/fandom_user_embeddings_v2.json'
RAW_CSV = '../datasets/fandom_may2015.csv'


def load_data():
    """Load network and embeddings."""
    print("Loading data...")
    with open(NETWORK_FILE, 'r') as f:
        network = json.load(f)
    with open(EMBEDDINGS_FILE, 'r') as f:
        embeddings = json.load(f)
    return network, embeddings


def load_user_subreddits() -> Dict[str, List[str]]:
    """Load which subreddits each user posts in."""
    print(f"Loading user-subreddit data...")
    df = pd.read_csv(RAW_CSV, usecols=['author', 'subreddit'])
    df = df[df['author'] != '[deleted]']
    
    user_subs = df.groupby('author')['subreddit'].apply(list).to_dict()
    print(f"Loaded subreddit data for {len(user_subs)} users")
    return user_subs


def recommend_users_topology(
    network: Dict[str, List[str]], 
    user: str, 
    k: int = 10,
    exclude: Set[str] = None
) -> List[str]:
    """
    Recommend users based on network topology (Friend-of-Friend).
    Users who are 2 hops away but not directly connected.
    """
    if exclude is None:
        exclude = set()
    
    direct_neighbors = set(network.get(user, []))
    exclude = exclude.union(direct_neighbors).union({user})
    
    # Count appearances in 2-hop neighborhood
    fof_counts = Counter()
    for neighbor in direct_neighbors:
        for fof in network.get(neighbor, []):
            if fof not in exclude:
                fof_counts[fof] += 1
    
    # Return top k
    return [u for u, _ in fof_counts.most_common(k)]


def recommend_users_persona(
    embeddings: Dict[str, np.ndarray],
    user: str,
    k: int = 10,
    exclude: Set[str] = None,
    user_matrix: np.ndarray = None,
    user_list: List[str] = None
) -> List[str]:
    """
    Recommend users based on persona similarity (embedding cosine similarity).
    """
    if user not in embeddings:
        return []
    
    if exclude is None:
        exclude = set()
    exclude = exclude.union({user})
    
    user_vec = np.array(embeddings[user]).reshape(1, -1)
    
    if user_matrix is not None and user_list is not None:
        # Fast batch similarity
        sims = cosine_similarity(user_vec, user_matrix)[0]
        
        # Get top k (excluding self and excluded)
        sorted_indices = sims.argsort()[::-1]
        recommendations = []
        for idx in sorted_indices:
            candidate = user_list[idx]
            if candidate not in exclude:
                recommendations.append(candidate)
                if len(recommendations) >= k:
                    break
        return recommendations
    else:
        # Slow individual computation
        similarities = []
        for other_user, other_vec in embeddings.items():
            if other_user in exclude:
                continue
            sim = cosine_similarity(user_vec, [other_vec])[0][0]
            similarities.append((other_user, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return [u for u, _ in similarities[:k]]


def recommend_users_hybrid(
    network: Dict[str, List[str]],
    embeddings: Dict[str, np.ndarray],
    user: str,
    k: int = 10,
    alpha: float = 0.5,
    user_matrix: np.ndarray = None,
    user_list: List[str] = None
) -> List[str]:
    """
    Hybrid recommendation: Combine topology and persona scores.
    alpha = weight for topology (1-alpha = weight for persona)
    """
    direct_neighbors = set(network.get(user, []))
    exclude = direct_neighbors.union({user})
    
    # Get topology candidates with scores
    topo_recs = recommend_users_topology(network, user, k=k*3, exclude=set())
    topo_scores = {u: 1 - (i / len(topo_recs)) for i, u in enumerate(topo_recs)}
    
    # Get persona candidates with scores
    persona_recs = recommend_users_persona(
        embeddings, user, k=k*3, exclude=set(),
        user_matrix=user_matrix, user_list=user_list
    )
    persona_scores = {u: 1 - (i / len(persona_recs)) for i, u in enumerate(persona_recs)}
    
    # Combine
    all_candidates = set(topo_recs) | set(persona_recs)
    combined_scores = {}
    
    for candidate in all_candidates:
        if candidate in exclude:
            continue
        t_score = topo_scores.get(candidate, 0)
        p_score = persona_scores.get(candidate, 0)
        combined_scores[candidate] = alpha * t_score + (1 - alpha) * p_score
    
    # Sort and return top k
    sorted_candidates = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
    return [u for u, _ in sorted_candidates[:k]]


def recommend_subreddits_persona(
    embeddings: Dict[str, np.ndarray],
    user_subreddits: Dict[str, List[str]],
    user: str,
    k: int = 5,
    user_matrix: np.ndarray = None,
    user_list: List[str] = None
) -> List[str]:
    """
    Recommend subreddits based on similar users' activity.
    Find semantically similar users and recommend their subreddits.
    """
    if user not in embeddings:
        return []
    
    # User's current subreddits
    current_subs = set(user_subreddits.get(user, []))
    
    # Find similar users
    similar_users = recommend_users_persona(
        embeddings, user, k=50, 
        user_matrix=user_matrix, user_list=user_list
    )
    
    # Aggregate their subreddits
    sub_counts = Counter()
    for sim_user in similar_users:
        for sub in user_subreddits.get(sim_user, []):
            if sub not in current_subs:
                sub_counts[sub] += 1
    
    # Return top k new subreddits
    return [sub for sub, _ in sub_counts.most_common(k)]


def evaluate_recommendations(
    network: Dict[str, List[str]],
    embeddings: Dict[str, np.ndarray],
    test_users: List[str],
    held_out_edges: Dict[str, Set[str]],
    user_matrix: np.ndarray,
    user_list: List[str],
    k: int = 10
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate recommendation quality.
    
    Task: Given a user, predict which users they will interact with.
    Held-out edges are the ground truth.
    """
    results = {
        'topology': {'hits': 0, 'mrr': 0, 'total': 0},
        'persona': {'hits': 0, 'mrr': 0, 'total': 0},
        'hybrid': {'hits': 0, 'mrr': 0, 'total': 0}
    }
    
    for user in test_users:
        if user not in held_out_edges or not held_out_edges[user]:
            continue
        
        ground_truth = held_out_edges[user]
        results['topology']['total'] += 1
        results['persona']['total'] += 1
        results['hybrid']['total'] += 1
        
        # Topology recommendations
        topo_recs = recommend_users_topology(network, user, k=k)
        hits = len(set(topo_recs) & ground_truth)
        results['topology']['hits'] += hits
        
        # MRR: Find rank of first correct recommendation
        for i, rec in enumerate(topo_recs):
            if rec in ground_truth:
                results['topology']['mrr'] += 1 / (i + 1)
                break
        
        # Persona recommendations
        persona_recs = recommend_users_persona(
            embeddings, user, k=k,
            user_matrix=user_matrix, user_list=user_list
        )
        hits = len(set(persona_recs) & ground_truth)
        results['persona']['hits'] += hits
        
        for i, rec in enumerate(persona_recs):
            if rec in ground_truth:
                results['persona']['mrr'] += 1 / (i + 1)
                break
        
        # Hybrid recommendations
        hybrid_recs = recommend_users_hybrid(
            network, embeddings, user, k=k,
            user_matrix=user_matrix, user_list=user_list
        )
        hits = len(set(hybrid_recs) & ground_truth)
        results['hybrid']['hits'] += hits
        
        for i, rec in enumerate(hybrid_recs):
            if rec in ground_truth:
                results['hybrid']['mrr'] += 1 / (i + 1)
                break
    
    # Calculate averages
    for method in results:
        total = results[method]['total']
        if total > 0:
            results[method]['hit_rate'] = results[method]['hits'] / (total * k)
            results[method]['mrr'] = results[method]['mrr'] / total
        else:
            results[method]['hit_rate'] = 0
            results[method]['mrr'] = 0
    
    return results


def simulate_recommendation():
    """Main simulation function."""
    
    # 1. Load Data
    network, embeddings = load_data()
    user_subreddits = load_user_subreddits()
    
    # 2. Prepare embedding matrix for fast similarity
    print("Preparing embedding matrix...")
    user_list = list(embeddings.keys())
    user_matrix = np.array([embeddings[u] for u in user_list])
    
    # 3. Create train/test split
    # Hold out 20% of edges as "future interactions" to predict
    print("\nCreating train/test split...")
    random.seed(42)
    
    # Find users with enough connections
    active_users = [u for u in embeddings.keys() 
                    if u in network and len(network[u]) >= 5]
    
    if len(active_users) > 1000:
        test_users = random.sample(active_users, 1000)
    else:
        test_users = active_users
    
    held_out_edges = {}
    for user in test_users:
        neighbors = network.get(user, [])
        if len(neighbors) >= 3:
            # Hold out 30% of edges
            n_holdout = max(1, len(neighbors) // 3)
            held_out = set(random.sample(neighbors, n_holdout))
            held_out_edges[user] = held_out
    
    print(f"Test users: {len(test_users)}")
    print(f"Users with held-out edges: {len(held_out_edges)}")
    
    # 4. Evaluate
    print("\nEvaluating recommendation methods...")
    results = evaluate_recommendations(
        network, embeddings, test_users, held_out_edges,
        user_matrix, user_list, k=10
    )
    
    # 5. Results
    print("\n" + "=" * 60)
    print("RECOMMENDATION SYSTEM RESULTS")
    print("=" * 60)
    
    print(f"\n--- User-to-User Recommendation (k=10) ---")
    print(f"Task: Predict which users someone will interact with")
    print()
    
    for method, metrics in results.items():
        print(f"{method.upper()}:")
        print(f"  Hit Rate@10: {metrics['hit_rate']:.4f}")
        print(f"  MRR: {metrics['mrr']:.4f}")
        print()
    
    # Winner
    methods = list(results.keys())
    best_method = max(methods, key=lambda m: results[m]['hit_rate'])
    print(f"Best Method (by Hit Rate): {best_method.upper()}")
    
    # 6. Subreddit Recommendation Demo
    print("\n--- Subreddit Recommendation Demo ---")
    
    demo_users = random.sample(active_users[:100], min(5, len(active_users)))
    
    for user in demo_users:
        current = list(set(user_subreddits.get(user, [])))[:3]
        recommended = recommend_subreddits_persona(
            embeddings, user_subreddits, user, k=3,
            user_matrix=user_matrix, user_list=user_list
        )
        
        print(f"\nUser: {user}")
        print(f"  Currently active in: {current}")
        print(f"  Persona recommends: {recommended}")
    
    # 7. Diversity Analysis
    print("\n--- Recommendation Diversity Analysis ---")
    
    # How diverse are the recommendations from each method?
    sample_users = random.sample(active_users, min(100, len(active_users)))
    
    topo_diversity = []
    persona_diversity = []
    
    for user in sample_users:
        # Topology recommendations
        topo_recs = recommend_users_topology(network, user, k=10)
        if len(topo_recs) >= 2:
            topo_vecs = [embeddings[u] for u in topo_recs if u in embeddings]
            if len(topo_vecs) >= 2:
                topo_sims = cosine_similarity(topo_vecs)
                # Average pairwise similarity (lower = more diverse)
                n = len(topo_vecs)
                avg_sim = (np.sum(topo_sims) - n) / (n * (n - 1)) if n > 1 else 0
                topo_diversity.append(1 - avg_sim)
        
        # Persona recommendations
        persona_recs = recommend_users_persona(
            embeddings, user, k=10,
            user_matrix=user_matrix, user_list=user_list
        )
        if len(persona_recs) >= 2:
            persona_vecs = [embeddings[u] for u in persona_recs if u in embeddings]
            if len(persona_vecs) >= 2:
                persona_sims = cosine_similarity(persona_vecs)
                n = len(persona_vecs)
                avg_sim = (np.sum(persona_sims) - n) / (n * (n - 1)) if n > 1 else 0
                persona_diversity.append(1 - avg_sim)
    
    print(f"Topology Recommendations:")
    print(f"  Average Diversity: {np.mean(topo_diversity):.4f}")
    print(f"Persona Recommendations:")
    print(f"  Average Diversity: {np.mean(persona_diversity):.4f}")
    
    if np.mean(topo_diversity) > np.mean(persona_diversity):
        print("\n-> Topology recommends MORE diverse users (structurally varied)")
    else:
        print("\n-> Persona recommends MORE diverse users (semantically varied)")
    
    print("\n" + "=" * 60)
    print("INSIGHT: Persona-based recommendations excel at content-based")
    print("discovery, finding users with similar interests regardless of")
    print("network distance. Hybrid approaches balance reach and relevance.")
    print("=" * 60)


if __name__ == "__main__":
    simulate_recommendation()
