import os
import json
import numpy as np
import random
from sentence_transformers import SentenceTransformer

# Files
NETWORK_FILE = '../datasets/fandom_reply_network.json'
EMBEDDINGS_FILE = '../datasets/fandom_user_embeddings_v2.json'
MODEL_PATH = os.path.join(os.getcwd(), 'all-MiniLM-L6-v2')

def simulate_sentiment():
    print("Loading data...")
    with open(NETWORK_FILE, 'r') as f:
        network = json.load(f)
    print(f"Network: {len(network)} nodes")
    
    # We don't strictly need embeddings for the "Simulation Logic" if we just assume sentiment weights,
    # BUT we want to keep the Persona component (Semantic alignment).
    # So: P = Base * (1 + Alpha * Sim) * Sentiment_Boost
    
    with open(EMBEDDINGS_FILE, 'r') as f:
        embeddings = json.load(f)
        
    active_users = list(embeddings.keys())
    user_matrix = np.array([embeddings[u] for u in active_users])
    
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    model = SentenceTransformer(MODEL_PATH)
    
    # Topic: Game of Thrones Season 8 (Controversial)
    topic_pos = "Game of Thrones Season 8 had some stunning visuals and great acting moments."
    topic_neg = "Game of Thrones Season 8 was a complete disaster and ruined the entire show."
    
    print(f"Pos: {topic_pos}")
    print(f"Neg: {topic_neg}")
    
    vec_pos = model.encode(topic_pos)
    vec_neg = model.encode(topic_neg)
    
    from sklearn.metrics.pairwise import cosine_similarity
    sims_pos = cosine_similarity([vec_pos], user_matrix)[0]
    sims_neg = cosine_similarity([vec_neg], user_matrix)[0]
    
    map_pos = {u: s for u, s in zip(active_users, sims_pos)}
    map_neg = {u: s for u, s in zip(active_users, sims_neg)}
    
    # PARAMETERS
    P_BASE = 0.05
    ALPHA = 3.0
    NEGATIVITY_BIAS = 1.5 # 50% higher transmission chance for Negative content
    
    seeds = random.sample(active_users, 100) # Same seeds for fairness
    
    def run(pmap, bias_mult):
        infected = set(seeds)
        newly_infected = set(seeds)
        history = [len(infected)]
        
        for t in range(8):
            next_img = set()
            for s in newly_infected:
                neighbors = network.get(s, [])
                for t_node in neighbors:
                    if t_node in infected or t_node not in pmap: continue
                    
                    sim = pmap[t_node]
                    p = P_BASE * (1 + ALPHA * sim) * bias_mult
                    p = max(0.001, min(1.0, p))
                    
                    if random.random() < p:
                        next_img.add(t_node)
                        infected.add(t_node)
            newly_infected = next_img
            history.append(len(infected))
            if not newly_infected: break
        return history
        
    print("Running Positive Simulation...")
    hist_pos = run(map_pos, 1.0)
    
    print("Running Negative Simulation (Bias=1.5)...")
    hist_neg = run(map_neg, NEGATIVITY_BIAS)
    
    print("\n--- Diffusion Results ---")
    print(f"Positive Reach: {hist_pos[-1]}")
    print(f"Negative Reach: {hist_neg[-1]}")
    print(f"Viral Ratio: {hist_neg[-1] / hist_pos[-1]:.2f}x")

if __name__ == "__main__":
    simulate_sentiment()
