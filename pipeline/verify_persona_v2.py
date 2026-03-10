
import json
import numpy as np
import os

V1_PATH = '../datasets/fandom_user_embeddings_v2.json'
V2_PATH = '../datasets/fandom_user_embeddings_v2.json'

def load_embeddings(path):
    print(f"Loading {path}...")
    with open(path) as f:
        data = json.load(f)
    print(f"Loaded {len(data)} users")
    return {k: np.array(v) for k, v in data.items()}

def verify():
    if not os.path.exists(V2_PATH):
        print("V2 embeddings not found!")
        return

    v1 = load_embeddings(V1_PATH)
    v2 = load_embeddings(V2_PATH)
    
    common_users = set(v1.keys()) & set(v2.keys())
    print(f"Common users: {len(common_users)}")
    
    if len(common_users) == 0:
        print("No common users found (maybe v2 run on different subset?)")
        return
        
    sims = []
    diffs = []
    
    for u in common_users:
        vec1 = v1[u]
        vec2 = v2[u]
        
        # Cosine Sim
        sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        sims.append(sim)
        diffs.append((u, sim))
        
    sims = np.array(sims)
    
    print("\n=== Verification Results ===")
    print(f"Mean Similarity v1 vs v2: {np.mean(sims):.4f}")
    print(f"Min Similarity: {np.min(sims):.4f}")
    print(f"Max Similarity: {np.max(sims):.4f}")
    print(f"Std Dev: {np.std(sims):.4f}")
    
    print("\nMost changed users (Lowest Sim):")
    diffs.sort(key=lambda x: x[1])
    for u, s in diffs[:5]:
        print(f"  User {u}: {s:.4f}")
        
    print("\nLeast changed users (Highest Sim):")
    for u, s in diffs[-5:]:
        print(f"  User {u}: {s:.4f}")

    if np.mean(sims) < 0.99:
        print("\nSUCCESS: v2 embeddings are distinct from v1 (as expected due to weighting).")
    else:
        print("\nWARNING: v2 embeddings are nearly identical to v1. Check weighting logic.")

if __name__ == "__main__":
    verify()
