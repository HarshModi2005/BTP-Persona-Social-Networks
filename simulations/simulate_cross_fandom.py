import os
import json
import numpy as np
import random
import time
from sklearn.metrics.pairwise import cosine_similarity

# Files
NETWORK_FILE = '../datasets/fandom_reply_network.json'
EMBEDDINGS_FILE = '../datasets/fandom_user_embeddings_v2.json'
MODEL_PATH = os.path.join(os.getcwd(), 'all-MiniLM-L6-v2')

# Config
P_BASE = 0.05
ALPHA = 3.0
STEPS = 5

def load_data():
    print("Loading network & embeddings...")
    with open(NETWORK_FILE, 'r') as f:
        network = json.load(f)
    print(f"Network loaded: {len(network)} nodes")
    
    with open(EMBEDDINGS_FILE, 'r') as f:
        embeddings = json.load(f)
    print(f"Embeddings loaded: {len(embeddings)} users")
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
                
                sim = user_sim_map[t_node]
                p = P_BASE * (1 + ALPHA * sim)
                p = max(0.001, min(1.0, p))
                
                if random.random() < p:
                    next_img.add(t_node)
                    infected.add(t_node)
        newly_infected = next_img
        if not newly_infected: break
        
    return infected

def simulate_cross_fandom():
    network, embeddings = load_data()
    
    # Define Semantic Clusters
    # Broad keywords to capture the "vibe" of the fandom
    fandom_definitions = {
        'Marvel': "Marvel Avengers Iron Man Captain America Thor MCU Spiderman",
        'DC': "DC Comics Batman Superman Justice League Joker Wonder Woman",
        'GoT': "Game of Thrones Stark Lannister Jon Snow Daenerys Westeros",
        'Anime': "Anime Manga Naruto One Piece Attack on Titan Otaku",
        'League': "League of Legends LoL Riot Games MOBA Summoner",
        'Dota': "Dota 2 Valve MOBA Defense of the Ancients",
        'Nintendo': "Nintendo Mario Zelda Pokemon Smash Bros Switch",
        'Politics': "Politics Government Election Democrat Republican News" # Control group?
    }
    
    from sentence_transformers import SentenceTransformer
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    model = SentenceTransformer(MODEL_PATH)
    
    active_users = list(embeddings.keys())
    # Sort for deterministic matrix mapping
    active_users.sort()
    
    print("Building User Matrix for Cluster Identification...")
    # Loading 178k vectors might take a moment
    user_matrix = np.array([embeddings[u] for u in active_users])
    
    fandom_users = {}
    
    print("\n--- Identifying Fandom Cores (Top 500 Semantic Match) ---")
    for name, keywords in fandom_definitions.items():
        vec = model.encode(keywords)
        # Cosine Sim
        sims = cosine_similarity([vec], user_matrix)[0]
        # Top 500
        top_indices = sims.argsort()[-500:][::-1]
        users = [active_users[i] for i in top_indices]
        fandom_users[name] = set(users)
        print(f"  {name}: Defined Core of {len(users)} users.")

    print("\n--- Running Inter-Fandom Diffusion ---")
    
    pairs = [
        ('Marvel', 'DC'),       # Highly Related (Comics)
        ('League', 'Dota'),     # Rivals (MOBA)
        ('GoT', 'Nintendo'),    # Unrelated
        ('Anime', 'Marvel'),    # Overlap?
        ('Politics', 'Nintendo') # Very Distant
    ]
    
    # Message to propagate: Use the SOURCE fandom's keyword string as the message content
    # i.e., Does a "Marvel" message spread to "DC" fans?
    
    results = []
    
    for source, target in pairs:
        print(f"\nScenario: {source} Content spreading to {target} Community...")
        
        # Message
        msg_text = fandom_definitions[source]
        msg_vec = model.encode(msg_text)
        
        # Seeds: 50 random users from Source Core
        source_core = list(fandom_users[source])
        if len(source_core) < 50:
            seeds = source_core
        else:
            seeds = random.sample(source_core, 50)
            
        target_core = fandom_users[target]
        
        # Pre-compute Sim Map for this message
        print("  Computing similarity map...")
        sims = cosine_similarity([msg_vec], user_matrix)[0]
        user_sim_map = {u: s for u, s in zip(active_users, sims)}
        
        # Run
        print("  Simulating cascade...")
        infected_set = run_cascade(network, active_users, user_sim_map, seeds)
        
        # Metrics
        reached_target = len(infected_set.intersection(target_core))
        pct_target = (reached_target / len(target_core)) * 100
        
        print(f"  RESULT: Reached {reached_target}/{len(target_core)} ({pct_target:.1f}%) of {target} core.")
        results.append({
            'source': source,
            'target': target,
            'pct': pct_target
        })

    print("\n--- Summary Matrix (Permeability) ---")
    for r in results:
        print(f"{r['source']} -> {r['target']}: {r['pct']:.1f}%")

if __name__ == "__main__":
    simulate_cross_fandom()
