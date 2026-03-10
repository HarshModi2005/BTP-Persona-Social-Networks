"""
Echo Chamber Detection Simulation
==================================
Detect users trapped in semantic "filter bubbles" where they only interact
with users who share similar interests/opinions.

Comparison:
- Topology: High clustering coefficient = echo chamber
- Persona: High semantic homogeneity in neighborhood = echo chamber
"""

import os
import json
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Set
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx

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


def calculate_clustering_coefficient(network: Dict[str, List[str]], users: List[str]) -> Dict[str, float]:
    """
    Calculate local clustering coefficient for each user (Topology approach).
    Higher = more tightly connected neighborhood = potential echo chamber.
    """
    print("Calculating clustering coefficients (Topology)...")
    
    G = nx.Graph()
    for u, neighbors in network.items():
        for v in neighbors:
            G.add_edge(u, v)
    
    clustering = {}
    for user in users:
        if user in G:
            clustering[user] = nx.clustering(G, user)
        else:
            clustering[user] = 0.0
    
    return clustering


def calculate_semantic_homogeneity(
    network: Dict[str, List[str]], 
    embeddings: Dict[str, np.ndarray],
    users: List[str]
) -> Dict[str, float]:
    """
    Calculate semantic homogeneity of user's neighborhood (Persona approach).
    
    Homogeneity = average pairwise similarity among neighbors
    Higher = all neighbors are similar = echo chamber
    """
    print("Calculating neighborhood semantic homogeneity (Persona)...")
    
    homogeneity = {}
    
    for user in users:
        neighbors = network.get(user, [])
        # Filter to neighbors with embeddings
        valid_neighbors = [n for n in neighbors if n in embeddings]
        
        if len(valid_neighbors) < 2:
            homogeneity[user] = 0.0
            continue
        
        # Get embeddings for neighbors
        neighbor_vecs = np.array([embeddings[n] for n in valid_neighbors])
        
        # Pairwise similarity matrix
        sim_matrix = cosine_similarity(neighbor_vecs)
        
        # Average off-diagonal similarity (exclude self-similarity)
        n = len(valid_neighbors)
        total_sim = (np.sum(sim_matrix) - n) / 2  # Upper triangle sum
        num_pairs = n * (n - 1) / 2
        
        homogeneity[user] = total_sim / num_pairs if num_pairs > 0 else 0.0
    
    return homogeneity


def calculate_diversity_index(
    network: Dict[str, List[str]], 
    embeddings: Dict[str, np.ndarray],
    users: List[str]
) -> Dict[str, float]:
    """
    Calculate diversity index = variance in neighbor embeddings.
    Lower variance = less diverse neighborhood = potential echo chamber.
    """
    print("Calculating diversity index (Persona)...")
    
    diversity = {}
    
    for user in users:
        neighbors = network.get(user, [])
        valid_neighbors = [n for n in neighbors if n in embeddings]
        
        if len(valid_neighbors) < 2:
            diversity[user] = 0.0
            continue
        
        neighbor_vecs = np.array([embeddings[n] for n in valid_neighbors])
        
        # Variance across embedding dimensions, then average
        variance = np.var(neighbor_vecs, axis=0).mean()
        diversity[user] = variance
    
    return diversity


def detect_echo_chambers(
    clustering: Dict[str, float],
    homogeneity: Dict[str, float],
    diversity: Dict[str, float],
    threshold_clustering: float = 0.5,
    threshold_homogeneity: float = 0.7,
    threshold_diversity: float = 0.01
) -> Dict[str, Dict[str, bool]]:
    """
    Classify users as being in echo chambers based on different criteria.
    """
    results = {}
    
    for user in clustering.keys():
        results[user] = {
            'topology_echo': clustering.get(user, 0) >= threshold_clustering,
            'persona_echo_homogeneity': homogeneity.get(user, 0) >= threshold_homogeneity,
            'persona_echo_low_diversity': diversity.get(user, 1) <= threshold_diversity
        }
    
    return results


def simulate_echo_chambers():
    """Main simulation function."""
    
    # 1. Load Data
    network, embeddings = load_data()
    
    # Get users with both network connections and embeddings
    active_users = [u for u in embeddings.keys() if u in network and len(network[u]) >= 3]
    print(f"Active users with 3+ connections: {len(active_users)}")
    
    # Sample for efficiency
    if len(active_users) > 5000:
        import random
        random.seed(42)
        sample_users = random.sample(active_users, 5000)
    else:
        sample_users = active_users
    
    print(f"Analyzing {len(sample_users)} users...")
    
    # 2. Calculate Metrics
    clustering = calculate_clustering_coefficient(network, sample_users)
    homogeneity = calculate_semantic_homogeneity(network, embeddings, sample_users)
    diversity = calculate_diversity_index(network, embeddings, sample_users)
    
    # 3. Detect Echo Chambers
    echo_results = detect_echo_chambers(clustering, homogeneity, diversity)
    
    # 4. Analysis
    print("\n" + "=" * 60)
    print("ECHO CHAMBER DETECTION RESULTS")
    print("=" * 60)
    
    # Count by method
    topo_echo = sum(1 for r in echo_results.values() if r['topology_echo'])
    persona_echo_homo = sum(1 for r in echo_results.values() if r['persona_echo_homogeneity'])
    persona_echo_div = sum(1 for r in echo_results.values() if r['persona_echo_low_diversity'])
    
    print(f"\nUsers in Echo Chambers (out of {len(sample_users)}):")
    print(f"  Topology (High Clustering): {topo_echo} ({topo_echo/len(sample_users)*100:.1f}%)")
    print(f"  Persona (High Homogeneity): {persona_echo_homo} ({persona_echo_homo/len(sample_users)*100:.1f}%)")
    print(f"  Persona (Low Diversity): {persona_echo_div} ({persona_echo_div/len(sample_users)*100:.1f}%)")
    
    # Agreement analysis
    both_agree = sum(1 for r in echo_results.values() 
                     if r['topology_echo'] and r['persona_echo_homogeneity'])
    topo_only = sum(1 for r in echo_results.values() 
                    if r['topology_echo'] and not r['persona_echo_homogeneity'])
    persona_only = sum(1 for r in echo_results.values() 
                       if not r['topology_echo'] and r['persona_echo_homogeneity'])
    
    print(f"\nAgreement Analysis:")
    print(f"  Both agree (echo chamber): {both_agree}")
    print(f"  Topology only: {topo_only} <- Structurally clustered but semantically diverse")
    print(f"  Persona only: {persona_only} <- Semantically homogeneous but structurally sparse")
    
    # Correlation
    users_list = list(echo_results.keys())
    clust_vals = [clustering[u] for u in users_list]
    homo_vals = [homogeneity[u] for u in users_list]
    
    correlation = np.corrcoef(clust_vals, homo_vals)[0, 1]
    print(f"\nCorrelation (Clustering vs Homogeneity): {correlation:.3f}")
    
    if correlation < 0.3:
        print("  -> WEAK correlation: Topology and Persona capture DIFFERENT echo chambers!")
    elif correlation < 0.6:
        print("  -> MODERATE correlation: Some overlap between methods.")
    else:
        print("  -> STRONG correlation: Methods largely agree.")
    
    # Example users
    print("\n--- Example Users ---")
    
    # Find user high in topology low in persona
    for user in users_list[:500]:
        if clustering[user] > 0.6 and homogeneity[user] < 0.5:
            print(f"Structural but Diverse: {user}")
            print(f"  Clustering: {clustering[user]:.3f}, Homogeneity: {homogeneity[user]:.3f}")
            break
    
    # Find user high in persona low in topology  
    for user in users_list[:500]:
        if clustering[user] < 0.3 and homogeneity[user] > 0.7:
            print(f"Semantic but Sparse: {user}")
            print(f"  Clustering: {clustering[user]:.3f}, Homogeneity: {homogeneity[user]:.3f}")
            break
    
    print("\n" + "=" * 60)
    print("INSIGHT: The Persona model can identify 'hidden' echo chambers")
    print("where users have few connections but interact with semantically")
    print("identical content, something invisible to topology-only analysis.")
    print("=" * 60)


if __name__ == "__main__":
    simulate_echo_chambers()
