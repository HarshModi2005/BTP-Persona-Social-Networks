import os
import json
import numpy as np
import random
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# Files
NETWORK_FILE = '../datasets/fandom_reply_network.json'
EMBEDDINGS_FILE = '../datasets/fandom_user_embeddings_v2.json'
MODEL_PATH = os.path.join(os.getcwd(), 'all-MiniLM-L6-v2')

# Config
# Simulate the launch of "The Witcher 3: Wild Hunt" (May 2015)
# Target Audience: RPG Fans, Open World Fans, Dark Fantasy
P_BASE = 0.05
ALPHA = 3.0
STEPS = 8

def load_data():
    print("Loading data...")
    with open(NETWORK_FILE, 'r') as f:
        network = json.load(f)
    with open(EMBEDDINGS_FILE, 'r') as f:
        embeddings = json.load(f)
    return network, embeddings

def run_cascade(network, active_users, user_sim_map, seeds):
    infected = set(seeds)
    newly_infected = set(seeds)
    
    for t in range(STEPS):
        next_img = set()
        for s_node in newly_infected:
            neighbors = network.get(s_node, [])
            for t_node in neighbors:
                if t_node in infected: continue
                if t_node not in user_sim_map: continue
                
                # Persona-aware Spread Probability
                # Highly interested users are much more likely to spread the news
                sim = user_sim_map[t_node]
                p = P_BASE * (1 + ALPHA * sim)
                p = max(0.001, min(1.0, p))
                
                if random.random() < p:
                    next_img.add(t_node)
                    infected.add(t_node)
        newly_infected = next_img
        if not newly_infected: break
        
    return infected

def simulate_viral_injection():
    network, embeddings = load_data()
    active_users = list(embeddings.keys())
    active_users.sort()
    
    print("Building Matrix...")
    matrix = np.array([embeddings[u] for u in active_users])
    
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    model = SentenceTransformer(MODEL_PATH)
    
    # === REALISTIC SCENARIO: LAUNCH OF THE WITCHER 3 (May 2015) ===
    product_name = "The Witcher 3: Wild Hunt"
    product_desc = "Open world RPG with dark fantasy storytelling, complex choices, and monster hunting."
    product_vec = model.encode(product_name + " " + product_desc)
    
    print(f"\nProduct Launch: {product_name}")
    print(f"Desc: {product_desc}")
    
    # 1. Score Users by Affinity (Persona)
    print("Scoring Users by Affinity...")
    sims = cosine_similarity([product_vec], matrix)[0]
    user_sim_map = {u: s for u, s in zip(active_users, sims)}
    
    # Define "Target Audience" (Top 10% interested users)
    # This is who we WANT to reach.
    target_threshold = np.percentile(sims, 90)
    target_audience = set([u for u, s in user_sim_map.items() if s >= target_threshold])
    print(f"Target Audience Size (Top 10%): {len(target_audience)}")
    
    # 2. Define Strategies
    
    # Strategy A: Random Seeding (Standard Marketing)
    # Just pay 50 random influencers.
    random_seeds = random.sample(active_users, 50)
    
    # Strategy B: High Degree Seeding (Topology Marketing)
    # Pay the biggest celebrities, regardless of their interest.
    by_degree = sorted(active_users, key=lambda u: len(network.get(u, [])), reverse=True)
    degree_seeds = by_degree[:50]
    
    # Strategy C: Persona-Targeted Seeding (Semantic Marketing)
    # Pay "Micro-influencers" who LOVE the genre (High Affinity + Decent Connectivity)
    # Score = Affinity * log(Degree + 1)
    persona_scores = []
    for i, u in enumerate(active_users):
        deg = len(network.get(u, []))
        if deg < 5: continue # Ignore isolated users
        score = sims[i] * np.log(deg + 1)
        persona_scores.append((score, u))
    
    persona_scores.sort(reverse=True)
    persona_seeds = [u for _, u in persona_scores[:50]]
    
    scenarios = [
        ("Random Seeding (Baseline)", random_seeds),
        ("High Degree (Topology)", degree_seeds),
        ("Persona Targeted (Interest)", persona_seeds)
    ]
    
    # 3. Simulation
    print("\nRunning Viral Spread Simulations...")
    for name, seeds in scenarios:
        avg_total = 0
        avg_target = 0
        TRIALS = 5
        
        for _ in range(TRIALS):
            infected = run_cascade(network, active_users, user_sim_map, seeds)
            
            avg_total += len(infected)
            # How many of the infected were actually in our target audience?
            avg_target += len(infected.intersection(target_audience))
            
        avg_total /= TRIALS
        avg_target /= TRIALS
        
        conversion_rate = (avg_target / avg_total * 100) if avg_total > 0 else 0
        
        print(f"\nStrategy: {name}")
        print(f"  Total Reach: {avg_total:.1f}")
        print(f"  Target Audience Reach: {avg_target:.1f} (High Value Users)")
        print(f"  Quality Ratio: {conversion_rate:.1f}%")

if __name__ == "__main__":
    simulate_viral_injection()
