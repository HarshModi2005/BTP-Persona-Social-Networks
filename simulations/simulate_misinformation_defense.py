import os
import json
import numpy as np
import random
from typing import List, Set, Dict
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Files
NETWORK_FILE = '../datasets/fandom_reply_network.json'
EMBEDDINGS_FILE = '../datasets/fandom_user_embeddings_v2.json'
MODEL_PATH = os.path.join(os.getcwd(), 'all-MiniLM-L6-v2')

# Config
SIMULATION_STEPS = 10
P_BASE = 0.05
ALPHA = 3.0
BUDGET = 200 # Number of nodes to immunize

def load_data():
    print("Loading data...")
    with open(NETWORK_FILE, 'r') as f:
        network = json.load(f)
    with open(EMBEDDINGS_FILE, 'r') as f:
        embeddings = json.load(f)
    return network, embeddings

def simulate_misinformation_defense():
    network, embeddings = load_data()
    active_users = list(embeddings.keys())
    active_users.sort()
    
    # 1. Setup Semantic Context (Misinformation Topic)
    print("Initializing semantic model...")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    model = SentenceTransformer(MODEL_PATH)
    
    # Misinformation: "Controversial fan theory presented as fact"
    # Example: "Solaire is actually the Firstborn of Gwyn confirmed" (Dark Souls)
    # This appeals to "Lore" fans.
    misinfo_topic = "Solaire is the Firstborn of Gwyn confirmed by Miyazaki"
    print(f"Misinformation Topic: '{misinfo_topic}'")
    
    vec = model.encode(misinfo_topic)
    matrix = np.array([embeddings[u] for u in active_users])
    
    print("Computing user vulnerabilities (similarity)...")
    sims = cosine_similarity([vec], matrix)[0]
    user_sim_map = {u: s for u, s in zip(active_users, sims)}
    
    # 2. Select Seeds (Sources of Misinformation)
    # We pick users with HIGH interest in the topic but RANDOM degree (organic start)
    top_indices = sims.argsort()[-1000:] # Top 1000 most interested
    potential_seeds = [active_users[i] for i in top_indices]
    seeds = random.sample(potential_seeds, 50)
    print(f"Selected 50 seeds from {len(potential_seeds)} highly interested users.")
    
    # 3. Define Immunization Strategies
    
    def get_immunized_nodes(strategy: str) -> Set[str]:
        if strategy == "None":
            return set()
            
        elif strategy == "Topology: High Degree":
            # Vaccinate hubs
            by_degree = sorted(active_users, key=lambda u: len(network.get(u, [])), reverse=True)
            return set(by_degree[:BUDGET])
            
        elif strategy == "Topology: Random":
            return set(random.sample(active_users, BUDGET))
            
        elif strategy == "Persona: High Vulnerability":
            # Vaccinate those most likely to believe/spread (High Similarity)
            # (Top indices are already sorted ascending, so take last BUDGET)
            most_vulnerable = sims.argsort()[-BUDGET:]
            return set([active_users[i] for i in most_vulnerable])
            
        elif strategy == "Persona: Bridge Nodes":
            # Vaccinate nodes that bridge structural holes AND are relevant
            # Simplified: High Betweenness is hard to compute. 
            # Proxy: High Degree * Low Clustering? Or just users who connect different sub-communities?
            # Let's use the logic from Viral Injection: Users with high affinity to MULTIPLE topics.
            # But here, let's try: "Opinion Leaders" = High Degree + High Similarity
             
            # Score = Degree * Similarity
            scores = []
            for i, u in enumerate(active_users):
                deg = len(network.get(u, []))
                sim = sims[i]
                scores.append((deg * (sim + 1), u)) # (score, user)
            
            scores.sort(reverse=True)
            return set([u for _, u in scores[:BUDGET]])
            
        return set()

    strategies = [
        "None",
        "Topology: Random",
        "Topology: High Degree",
        "Persona: High Vulnerability",
        "Persona: Bridge Nodes" # (Degree * Interest)
    ]
    
    results = {}
    
    # 4. Run Simulations
    for strat in strategies:
        print(f"\nEvaluating Strategy: {strat}")
        immunized = get_immunized_nodes(strat)
        
        # Run Monte Carlo
        avg_infected = 0
        TRIALS = 5
        
        for trial in range(TRIALS):
            infected = set(seeds)
            newly_infected = set(seeds)
            
            # Remove seeds if they happen to be immunized (unlikely but possible)
            completed_infected = infected - immunized
            if len(completed_infected) < len(infected):
                # If seed was immunized, it doesn't spread
                newly_infected = newly_infected - immunized
                infected = completed_infected
            
            for t in range(SIMULATION_STEPS):
                next_batch = set()
                for u in newly_infected:
                    neighbors = network.get(u, [])
                    for v in neighbors:
                        if v in infected or v in immunized: continue
                        if v not in user_sim_map: continue
                        
                        # Transmission Probability
                        # P = Base * (1 + Alpha * Similarity)
                        sim = user_sim_map[v]
                        p = P_BASE * (1 + ALPHA * sim)
                        p = max(0.001, min(1.0, p))
                        
                        if random.random() < p:
                            next_batch.add(v)
                            infected.add(v)
                
                newly_infected = next_batch
                if not newly_infected: break
            
            avg_infected += len(infected)
        
        avg_infected /= TRIALS
        results[strat] = avg_infected
        print(f"  Avg Infections: {avg_infected:.1f}")

    # 5. Summary
    print("\n==========================================")
    print("MISINFORMATION DEFENSE RESULTS")
    print("==========================================")
    print(f"Budget: {BUDGET} nodes ({BUDGET/len(active_users)*100:.2f}% of network)")
    print(f"Base Infection (No Defense): {results['None']:.1f}")
    
    print("\nEffectiveness (% Reduction):")
    base = results['None']
    for strat, count in results.items():
        if strat == "None": continue
        reduction = (base - count) / base * 100
        print(f"  {strat:30s}: {reduction:.1f}% reduction (Final: {count:.0f})")

if __name__ == "__main__":
    simulate_misinformation_defense()
