import pandas as pd
import json
import os
from collections import defaultdict

# Files
INPUT_CSV = '../datasets/fandom_train_may2015.csv'
REPLY_OUTPUT = '../datasets/fandom_reply_network.json'
CHAIN_OUTPUT = '../datasets/fandom_chain_network.json'
MIN_COMMENTS = 5 

def build_fandom_network():
    if not os.path.exists(INPUT_CSV):
        print(f"Error: {INPUT_CSV} not found.")
        return

    print(f"Loading {INPUT_CSV}...")
    try:
        # Load author/parent_id/id/subreddit
        # Using iterator or chunksize might be needed if file > 2GB RAM
        # But pandas can usually handle ~200MB-500MB csv fine.
        df = pd.read_csv(INPUT_CSV, usecols=['id', 'parent_id', 'author', 'subreddit'])
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    print(f"Loaded {len(df)} comments.")
    
    df = df[df['author'] != '[deleted]']
    print(f"Valid comments: {len(df)}")

    # 1. Identify Active Users
    author_counts = df['author'].value_counts()
    active_users = set(author_counts[author_counts >= MIN_COMMENTS].index)
    print(f"Active Users (>= {MIN_COMMENTS} comments): {len(active_users)}")

    # 2. Build Maps
    # Normalize IDs
    example_id = str(df.iloc[0]['id'])
    has_prefix = example_id.startswith('t1_')
    
    comment_map = {}
    # Use Zip for speed
    ids = df['id'].values
    pids = df['parent_id'].values
    authors = df['author'].values
    
    for i in range(len(ids)):
        cid = ids[i]
        full_cid = cid if has_prefix else f"t1_{cid}"
        comment_map[full_cid] = {
            'author': authors[i],
            'parent_id': pids[i]
        }

    print("Building Networks...")
    reply_adj = defaultdict(list)
    chain_adj = defaultdict(list)
    
    count_reply = 0
    count_chain = 0
    
    for cid, data in comment_map.items():
        user_a = data['author']
        if user_a not in active_users:
            continue
            
        pid = data['parent_id']
        
        # Direct Reply
        if pid in comment_map:
            parent_data = comment_map[pid]
            user_b = parent_data['author']
            if user_b in active_users and user_b != user_a:
                reply_adj[user_a].append(user_b)
                count_reply += 1
                
                # Chain (Grandparent)
                gpid = parent_data['parent_id']
                if gpid in comment_map:
                    grandparent = comment_map[gpid]['author']
                    if grandparent in active_users and grandparent != user_a:
                        chain_adj[user_a].append(grandparent)
                        count_chain += 1

    print(f"Replies detected: {count_reply}")
    print(f"Chain links detected: {count_chain}")

    print(f"Saving {REPLY_OUTPUT}...")
    with open(REPLY_OUTPUT, 'w') as f:
        json.dump(reply_adj, f)
    with open(CHAIN_OUTPUT, 'w') as f:
        json.dump(chain_adj, f)
        
    print("Done building Fandom networks.")

if __name__ == "__main__":
    build_fandom_network()
