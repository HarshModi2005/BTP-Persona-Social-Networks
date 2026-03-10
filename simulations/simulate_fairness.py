import os
import json
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import networkx as nx

# Files
NETWORK_FILE = '../datasets/fandom_reply_network.json'
EMBEDDINGS_FILE = '../datasets/fandom_user_embeddings_v2.json'
RAW_CSV = '../datasets/fandom_may2015.csv'
MODEL_PATH = os.path.join(os.getcwd(), 'all-MiniLM-L6-v2')

def load_data():
    print("Loading data...")
    with open(NETWORK_FILE, 'r') as f:
        network = json.load(f)
    with open(EMBEDDINGS_FILE, 'r') as f:
        embeddings = json.load(f)
    return network, embeddings

def get_fairness_groups(df):
    """
    Identify Majority and Minority user groups based on subreddit activity.
    """
    print("Identifying fairness groups...")
    df = df[df['author'] != '[deleted]']
    
    # Primary subreddit for each user
    user_counts = df.groupby(['author', 'subreddit']).size().reset_index(name='count')
    idx = user_counts.groupby('author')['count'].idxmax()
    primary = user_counts.loc[idx]
    
    user_labels = dict(zip(primary['author'], primary['subreddit']))
    
    # Community sizes
    sub_counts = Counter(user_labels.values())
    sorted_subs = sub_counts.most_common()
    
    # Top 5 Majority (e.g., League of Legends, Gaming)
    majority_subs = set([sub for sub, count in sorted_subs[:5]])
    # Bottom 20 Minority (e.g., small fandoms)
    # Filter out extremely small ones (< 10 users) to ensure stability
    minority_pool = [sub for sub, count in sorted_subs if count > 10 and count < 1000]
    minority_subs = set(minority_pool[-20:])
    
    majority_users = {u for u, sub in user_labels.items() if sub in majority_subs}
    minority_users = {u for u, sub in user_labels.items() if sub in minority_subs}
    
    print(f"Majority Subs: {list(majority_subs)}")
    print(f"Majority Users: {len(majority_users)}")
    print(f"Minority Subs: {list(minority_subs)}")
    print(f"Minority Users: {len(minority_users)}")
    
    return majority_users, minority_users

def compute_pagerank(network, active_users):
    print("Computing PageRank (Topology)...")
    active_users_set = set(active_users) # Optimization: O(1) lookup
    
    G = nx.Graph()
    G.add_nodes_from(active_users)
    edges = []
    
    # Progress check for large networks
    count = 0
    total = len(network)
    
    for u, neighbors in network.items():
        if u not in active_users_set: continue
        for v in neighbors:
            if v in active_users_set:
                edges.append((u, v))
                
    G.add_edges_from(edges)
    
    try:
        pr = nx.pagerank(G, alpha=0.85, max_iter=50) # Faster
    except:
        pr = {u: 0 for u in active_users}
        
    return pr

def simulate_fairness():
    # 1. Load Data
    network, embeddings = load_data()
    active_users = list(embeddings.keys())
    active_users_set = set(active_users)
    
    # 2. Get Groups (Need raw CSV for this)
    # Use chunk loading or quick limit if needed, but for fairness we need accurate labels.
    # We'll use a large limit or full load.
    if os.path.exists(RAW_CSV):
        # Sample for speed if file is huge, but we need users in our embedding set
        # Let's trust the logic from data_utils
        df = pd.read_csv(RAW_CSV, usecols=['author', 'subreddit'])
    else:
        print("Raw CSV not found, cannot compute groups.")
        return

    maj_users, min_users = get_fairness_groups(df)
    
    # intersect with active users
    maj_users = maj_users.intersection(active_users_set)
    min_users = min_users.intersection(active_users_set)
    
    # 3. Experiment: Search Visibility
    # Scenario: Query for "Role Playing Games" (relevant to both LoL and niche RPGs)
    # or "Animation" (relevant to Movies and Anime)
    
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    model = SentenceTransformer(MODEL_PATH)
    
    matrix = np.array([embeddings[u] for u in active_users])
    
    queries = [
        "Discussion about complex role playing game mechanics",
        "Best animated series with deep storytelling"
    ]
    
    for query in queries:
        print(f"\n--- Query: '{query}' ---")
        q_vec = model.encode(query)
        
        # Model A: Topology (PageRank)
        # Just return top PageRank nodes (Generic influence)
        # "Who are the most important people?"
        pr_scores = compute_pagerank(network, active_users)
        
        # Sort users by PageRank
        sorted_pr = sorted(active_users, key=lambda u: pr_scores.get(u, 0), reverse=True)
        top_k_pr = sorted_pr[:100]
        
        # Model B: Persona (Semantic Similarity)
        # "Who is most relevant to this query?"
        sims = cosine_similarity([q_vec], matrix)[0]
        # Sort
        sorted_sim_indices = sims.argsort()[::-1]
        top_k_sim = [active_users[i] for i in sorted_sim_indices[:100]]
        
        # Evaluate Visibility
        def get_visibility_stats(top_k, name):
            n_maj = len([u for u in top_k if u in maj_users])
            n_min = len([u for u in top_k if u in min_users])
            
            # Normalization (Participation Ratio)
            # Expectation: ratio roughly equal to population ratio? 
            # Or better: are niche users visible at all?
            return n_maj, n_min
            
        maj_pr, min_pr = get_visibility_stats(top_k_pr, "Topology")
        maj_sim, min_sim = get_visibility_stats(top_k_sim, "Persona")
        
        print(f"\nTop 100 Results Visualization:")
        print(f"  Topology (PageRank): Majority={maj_pr}, Minority={min_pr}")
        print(f"  Persona (Semantic): Majority={maj_sim}, Minority={min_sim}")
        
        if min_sim > min_pr:
            print("  -> Persona model gives MORE visibility to minority voices.")
        else:
            print("  -> Topology model gives more visibility.")

if __name__ == "__main__":
    simulate_fairness()
