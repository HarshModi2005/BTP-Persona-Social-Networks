import os
import json
import random
import numpy as np
import time
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict

# Files
NETWORK_FILE = '../datasets/fandom_reply_network.json'
EMBEDDINGS_FILE = '../datasets/fandom_user_embeddings_v2.json'

def load_data():
    print("Loading Network & Embeddings...")
    with open(NETWORK_FILE, 'r') as f:
        network = json.load(f)
    with open(EMBEDDINGS_FILE, 'r') as f:
        embeddings = json.load(f)
    
    active_users = list(embeddings.keys())
    # Filter network to only active users
    active_set = set(active_users)
    valid_network = {}
    edges_count = 0
    for u, neighbors in network.items():
        if u in active_set:
            valid_neighbors = [n for n in neighbors if n in active_set]
            if valid_neighbors:
                valid_network[u] = valid_neighbors
                edges_count += len(valid_neighbors)
                
    print(f"Loaded: {len(active_users)} users, {edges_count} edges.")
    return valid_network, embeddings, active_users

# --- EXPERIMENT 1: SCHELLING SEGREGATION ---
def run_schelling(network, embeddings, active_users):
    print("\n[EXP 1] SCHELLING SEGREGATION (Homophily)")
    print("Hypothesis: The 'Persona' network is more segregated (Filtered) than a Random Network.")
    
    sample_users = random.sample(active_users, 5000)
    
    # 1. Measure "Satisfaction" (Avg Sim of Neighbors) in Real Graph (Persona)
    total_sim = 0
    count = 0
    
    # Pre-compute sims for sample
    # For each user, get neighbors, compute cosine
    
    print("  Computing Persona Satisfaction...")
    for u in sample_users:
        if u not in network: continue
        neighbors = network[u]
        if not neighbors: continue
        
        u_vec = np.array(embeddings[u])
        n_vecs = np.array([embeddings[n] for n in neighbors])
        
        # Dot product
        sims = np.dot(n_vecs, u_vec)
        total_sim += np.sum(sims)
        count += len(neighbors)
        
    avg_persona_sim = total_sim / count if count > 0 else 0
    
    # 2. Measure "Satisfaction" in Random Graph (Topology Baseline)
    # Rewire edges randomly but keep degree distribution (Configuration Model approx)
    print("  Computing Random Baseline Satisfaction...")
    total_rand_sim = 0
    rand_count = 0
    
    all_nodes = active_users
    
    for u in sample_users:
        if u not in network: continue
        k = len(network[u])
        if k == 0: continue
        
        # Pick k random strangers
        random_neighbors = random.sample(all_nodes, k)
        
        u_vec = np.array(embeddings[u])
        n_vecs = np.array([embeddings[n] for n in random_neighbors])
        
        sims = np.dot(n_vecs, u_vec)
        total_rand_sim += np.sum(sims)
        rand_count += k
        
    avg_rand_sim = total_rand_sim / rand_count if rand_count > 0 else 0
    
    print(f"  > Random Network Similarity: {avg_rand_sim:.4f}")
    print(f"  > Persona Network Similarity: {avg_persona_sim:.4f}")
    print(f"  > Segregation Index: {avg_persona_sim / avg_rand_sim:.2f}x")
    return avg_persona_sim, avg_rand_sim

# --- EXPERIMENT 2: STRUCTURAL BALANCE ---
def run_structural_balance(network, embeddings, active_users):
    print("\n[EXP 2] STRUCTURAL BALANCE (Signed Triads)")
    print("Hypothesis: The Persona network minimizes 'Unbalanced' triads (+ + -) compared to random signs.")
    
    # Triad Sampling
    TRIALS = 10000
    print(f"  Sampling {TRIALS} triangles...")
    
    triangles = []
    keys = list(network.keys())
    
    while len(triangles) < TRIALS:
        a = random.choice(keys)
        neighbors = network[a]
        if len(neighbors) < 2: continue
        
        b = random.choice(neighbors)
        if b not in network: continue
        
        # Check if b connects to someone a knows (triangle)
        # This searches for a-b-c-a
        # Fast way: Intersect neighbors(a) and neighbors(b)
        n_a = set(neighbors)
        n_b = set(network[b])
        
        common = n_a.intersection(n_b)
        if not common: continue
        
        c = random.choice(list(common))
        triangles.append((a, b, c))
        
    print(f"  Found {TRIALS} triangles. Analyzing Balance...")
    
    # Helper: Get Sign
    # Persona: + if sim > 0, - if sim < 0? Or Mean?
    # Let's use Median Sim as threshold.
    # Actually, structural balance often uses "+ = Friend, - = Enemy".
    
    # Logic:
    # 1. Calculate Sim(a,b), Sim(b,c), Sim(a,c).
    # 2. Define Sign based on threshold T (e.g. 0.2).
    # 3. Check Balance: (+ + +) or (+ - -) is Balanced. (+ + -) or (- - -) is Unbalanced.
    
    balanced_persona = 0
    balanced_random = 0
    
    # Threshold = Average Sim from Exp 1 (approx 0.15 usually)
    THRESHOLD = 0.15 
    
    for a, b, c in triangles:
        # Vectors
        va = np.array(embeddings[a])
        vb = np.array(embeddings[b])
        vc = np.array(embeddings[c])
        
        # Sims
        sab = np.dot(va, vb)
        sbc = np.dot(vb, vc)
        sac = np.dot(va, vc)
        
        # Persona Signs
        sig_ab = 1 if sab > THRESHOLD else -1
        sig_bc = 1 if sbc > THRESHOLD else -1
        sig_ac = 1 if sac > THRESHOLD else -1
        
        # Random Signs (50/50)
        rand_ab = random.choice([1, -1])
        rand_bc = random.choice([1, -1])
        rand_ac = random.choice([1, -1])
        
        # Balance Condition: Product is Positive
        if (sig_ab * sig_bc * sig_ac) > 0:
            balanced_persona += 1
            
        if (rand_ab * rand_bc * rand_ac) > 0:
            balanced_random += 1
            
    p_pct = (balanced_persona / TRIALS) * 100
    r_pct = (balanced_random / TRIALS) * 100
    
    print(f"  > Random Signs Balance: {r_pct:.1f}% (Expected ~50%)")
    print(f"  > Persona Signs Balance: {p_pct:.1f}%")
    print(f"  > Conclusion: Persona is {'More' if p_pct > r_pct else 'Less'} Balanced.")

# --- MAIN ---
if __name__ == "__main__":
    net, emb, users = load_data()
    run_schelling(net, emb, users)
    run_structural_balance(net, emb, users)
    # Complex Contagion was already run in 'simulate_complex_contagion.py'.
    # We will reference those results in the final report.
