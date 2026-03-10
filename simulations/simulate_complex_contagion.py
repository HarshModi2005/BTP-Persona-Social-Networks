import os
import json
import numpy as np
import random
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Files
NETWORK_FILE = '../datasets/fandom_reply_network.json'
EMBEDDINGS_FILE = '../datasets/fandom_user_embeddings_v2.json'
MODEL_PATH = os.path.join(os.getcwd(), 'all-MiniLM-L6-v2')

# Config
# Complex Contagion Parameters
BASE_THRESHOLD = 0.15  # Requires 15% of neighbors to be active
SEMANTIC_SENSITIVITY = 0.1 # How much does interest lower the threshold?
STEPS = 10

def simulate_complex_contagion():
    print("Loading Data...")
    with open(NETWORK_FILE, 'r') as f:
        network = json.load(f)
    with open(EMBEDDINGS_FILE, 'r') as f:
        embeddings = json.load(f)
        
    active_users = list(embeddings.keys())
    active_users.sort()
    
    # Pre-build user index map
    user_idx_map = {u: i for i, u in enumerate(active_users)}
    matrix = np.array([embeddings[u] for u in active_users])
    
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    model = SentenceTransformer(MODEL_PATH)
    
    # Scenario: Adoption of a Niche Interest
    # "Dark Souls" (Hardcore gaming) -> High Threshold?
    # "Minions" (Mass appeal) -> Low Threshold?
    
    topic = "Dark Souls gameplay mechanics and lore"
    topic_vec = model.encode(topic)
    
    print(f"Topic: {topic}")
    print("Computing Semantic Affinity...")
    sims = cosine_similarity([topic_vec], matrix)[0]
    # Map user -> sim
    # Optimization: Store as array, access by index
    
    # Define Core (Early Adopters)
    top_indices = sims.argsort()[-500:] # Top 500 fans
    seeds = [active_users[i] for i in top_indices]
    
    # MODELS to compare
    # 1. Standard Topology Threshold (Fixed T = 0.10)
    # 2. Semantic Threshold (T_i = Base - Sim_i * Sensitivity)
    
    scenarios = [
        ("Standard Topology (T=0.10)", "topo"),
        ("Persona Adaptive (T ~ Interest)", "persona")
    ]
    
    for name, mode in scenarios:
        print(f"\nRunning Model: {name}")
        infected = set(seeds)
        newly_infected = set(seeds)
        
        history = [len(infected)]
        
        for t in range(STEPS):
            # Complex Contagion Evaluation
            # We must check ALL neighbors of ALL infected nodes? 
            # No, we check neighbors of infected nodes (potential targets).
            
            # Optimization: 
            # Candidates = Neighbors of Infected - Infected
            candidates = set()
            for u in infected:
                for v in network.get(u, []):
                    if v not in infected and v in user_idx_map:
                        candidates.add(v)
            
            if not candidates: break
            
            next_batch = set()
            
            for candidate in candidates:
                neighbors = network.get(candidate, [])
                if not neighbors: continue
                
                # Count infected neighbors
                k_infected = sum(1 for n in neighbors if n in infected)
                k_total = len(neighbors)
                fraction = k_infected / k_total
                
                # Determine Threshold
                if mode == "topo":
                    threshold = 0.10
                else:
                    # Adaptive
                    idx = user_idx_map[candidate]
                    sim = sims[idx] 
                    # If high interest (sim=0.6), threshold drops.
                    # T = 0.15 - 0.6 * 0.2 = 0.03 (Needs very few friends)
                    # If low interest (sim=0.0), T = 0.15 (Needs 15%)
                    # If negative interest (sim=-0.2), T = 0.19 (Hard to convince)
                    threshold = BASE_THRESHOLD - (sim * SEMANTIC_SENSITIVITY)
                    threshold = max(0.01, threshold) # Minimum 1%
                
                if fraction >= threshold:
                    next_batch.add(candidate)
            
            infected.update(next_batch)
            newly_infected = next_batch # Actually for complex, we re-evaluate everyone, but optimization is ok
            history.append(len(infected))
            print(f"  Step {t+1}: {len(infected)} infected (+{len(next_batch)})")
            
            if not next_batch: break
            
        print(f"  Final Reach: {history[-1]}")

if __name__ == "__main__":
    simulate_complex_contagion()
