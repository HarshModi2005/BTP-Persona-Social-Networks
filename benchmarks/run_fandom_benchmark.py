import json
import random
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

NETWORK_FILE = '../datasets/fandom_reply_network.json'
EMBEDDINGS_FILE = '../datasets/fandom_user_embeddings_v2.json'
SAMPLE_SIZE = 1000

def load_data():
    print("Loading network...")
    with open(NETWORK_FILE, 'r') as f:
        network = json.load(f)
    print("Loading embeddings...")
    with open(EMBEDDINGS_FILE, 'r') as f:
        embeddings = json.load(f)
    return network, embeddings

def run_benchmark():
    network, embeddings = load_data()
    active_users = list(embeddings.keys())
    user_set = set(active_users)
    
    # Pre-compute adjacency sets for fast lookup
    # Only consider users who have embeddings (intersection)
    valid_network = {}
    for u, neighbors in network.items():
        if u in user_set:
            valid_neighbors = [n for n in neighbors if n in user_set]
            if valid_neighbors:
                valid_network[u] = set(valid_neighbors)
    
    # 1. Sample Test Edges (True Positives)
    # We need pairs (source, target) where source replied to target (or vice versa depending on definition)
    # definition in build_network: reply_adj[user_a].append(user_b) -> user_a replied to user_b
    # Prediction Task: Given User A (Commenter), predict User B (Parent Author).
    # Or: Given User B (Parent), predict User A (Replier).
    # Let's do: Given User A, who are they replying to? (Predicting Target).
    
    print(f"Selecting {SAMPLE_SIZE} test interactions...")
    test_samples = []
    keys = list(valid_network.keys())
    
    while len(test_samples) < SAMPLE_SIZE:
        u = random.choice(keys)
        if not valid_network[u]: continue
        
        true_target = random.choice(list(valid_network[u]))
        test_samples.append((u, true_target))
        
    print("Running evaluation (1-vs-99 Negative Sampling)...")
    
    hits_topo = 0
    mrr_topo = 0
    hits_persona = 0
    mrr_persona = 0
    
    # Pre-compute Matrix for fast persona scoring
    # But for 1-vs-100, we can just do dot product for the 100 candidates on the fly
    # user_matrix is not needed in full.
    
    for i, (source, true_target) in enumerate(test_samples):
        # 2. Generate Negatives
        candidates = [true_target]
        while len(candidates) < 100:
            rand_u = random.choice(active_users)
            if rand_u != source and rand_u not in valid_network[source] and rand_u not in candidates:
                candidates.append(rand_u)
                
        # 3. Score Candidates
        
        # --- Topology ---
        # Score = Common Neighbors? Or just "Is Neighbor"? 
        # Since we are predicting an EXISTING edge, "Is Neighbor" is 1.0 for the true target.
        # But that's circular if we don't hold it out.
        # However, this is "Ground Truth Verification" of the MODEL's logic.
        # IF we assume a Link Prediction setting (Held Out), we remove the edge.
        # If we remove the edge (Source->Target), then "Is Neighbor" becomes 0.
        # Then Topology Score = Common Neighbors (Jaccard or count).
        
        source_neighbors = valid_network[source].copy()
        if true_target in source_neighbors:
            source_neighbors.remove(true_target) # Hide truth
            
        topo_scores = []
        for cand in candidates:
            # Common neighbors
            cand_neighbors = valid_network.get(cand, set())
            common = len(source_neighbors.intersection(cand_neighbors))
            topo_scores.append(common)
            
        # --- Persona ---
        # Score = Cosine Similarity(Source, Candidate)
        src_vec = np.array(embeddings[source])
        cand_vecs = np.array([embeddings[c] for c in candidates])
        
        # (100, 384) x (384,) -> (100,)
        persona_scores = np.dot(cand_vecs, src_vec) 
        
        # 4. Rank
        # Topology
        # Add tiny jitter to break ties (Common Neighbors is often 0 for everyone)
        topo_scores = np.array(topo_scores) + np.random.random(100) * 0.001
        topo_rank_indices = np.argsort(topo_scores)[::-1] # Descending
        # True target is at index 0 of candidates list
        # Where did index 0 land in the sorted list?
        rank_t = np.where(topo_rank_indices == 0)[0][0] + 1
        
        # Persona
        persona_rank_indices = np.argsort(persona_scores)[::-1]
        rank_p = np.where(persona_rank_indices == 0)[0][0] + 1
        
        # Metrics
        if rank_t <= 10: hits_topo += 1
        mrr_topo += 1.0 / rank_t
        
        if rank_p <= 10: hits_persona += 1
        mrr_persona += 1.0 / rank_p
        
        if (i+1) % 100 == 0:
            print(f"Eval {i+1}/{SAMPLE_SIZE} | MRR(T): {mrr_topo/(i+1):.4f} | MRR(P): {mrr_persona/(i+1):.4f}")

    print("\n--- FINAL BENCHMARK RESULTS (N=1000, 1-vs-99) ---")
    print(f"Topological (Common Neighbors): Hits@10={hits_topo/SAMPLE_SIZE:.3f} | MRR={mrr_topo/SAMPLE_SIZE:.4f}")
    print(f"Persona (Semantic Similarity):  Hits@10={hits_persona/SAMPLE_SIZE:.3f} | MRR={mrr_persona/SAMPLE_SIZE:.4f}")
    
    if mrr_persona > mrr_topo:
        print("Conclusion: Persona Model OUTPERFORMS Topology.")
    else:
        print("Conclusion: Topology Model OUTPERFORMS Persona (or they are comparable).")

if __name__ == "__main__":
    run_benchmark()
