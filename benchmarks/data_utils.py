"""
Shared Data Utilities for Benchmarking Suite
============================================
Common functions for loading network, embeddings, and preparing data splits.
"""

import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Optional, Union

# === File Paths ===
_BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
NETWORK_FILE = os.path.join(_BASE, 'datasets/fandom_reply_network.json')
CHAIN_NETWORK_FILE = os.path.join(_BASE, 'datasets/fandom_chain_network.json')
EMBEDDINGS_FILE = os.path.join(_BASE, 'datasets/fandom_user_embeddings_v2.json')
EMBEDDINGS_NPY = os.path.join(_BASE, 'datasets/fandom_user_embeddings_v2.npy')
USER_INDEX_MAP = os.path.join(_BASE, 'datasets/fandom_user_index_map.json')
RAW_CSV = os.path.join(_BASE, 'datasets/fandom_train_may2015.csv')

# === Data Loading Functions ===

def load_network(network_type: str = 'reply') -> Dict[str, List[str]]:
    """
    Load social network as adjacency list.
    
    Args:
        network_type: 'reply' (direct replies) or 'chain' (grandparent links)
    
    Returns:
        Dict mapping user -> list of connected users
    """
    file_path = NETWORK_FILE if network_type == 'reply' else CHAIN_NETWORK_FILE
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Network file not found: {file_path}")
    
    with open(file_path, 'r') as f:
        network = json.load(f)
    
    print(f"Loaded {network_type} network: {len(network)} users, "
          f"{sum(len(v) for v in network.values())} edges")
    return network


def load_embeddings(as_matrix: bool = False) -> Union[Dict[str, np.ndarray], Tuple[np.ndarray, List[str]]]:
    """
    Load user embeddings.
    
    Args:
        as_matrix: If True, return (matrix, user_list) for vectorized ops.
                   If False, return dict[user] -> embedding vector.
    
    Returns:
        Either dict or (np.ndarray, list[str])
    """
    if as_matrix:
        if not os.path.exists(EMBEDDINGS_NPY) or not os.path.exists(USER_INDEX_MAP):
            raise FileNotFoundError("NPY matrix or user index map not found")
        
        matrix = np.load(EMBEDDINGS_NPY)
        with open(USER_INDEX_MAP, 'r') as f:
            user_list = json.load(f)
        
        print(f"Loaded embedding matrix: {matrix.shape}")
        return matrix, user_list
    else:
        if not os.path.exists(EMBEDDINGS_FILE):
            raise FileNotFoundError(f"Embeddings file not found: {EMBEDDINGS_FILE}")
        
        with open(EMBEDDINGS_FILE, 'r') as f:
            embeddings = json.load(f)
        
        # Convert to numpy arrays
        embeddings = {k: np.array(v, dtype=np.float32) for k, v in embeddings.items()}
        print(f"Loaded embeddings for {len(embeddings)} users")
        return embeddings


def load_raw_comments(columns: Optional[List[str]] = None, limit: Optional[int] = None) -> pd.DataFrame:
    """
    Load raw comment data from CSV.
    
    Args:
        columns: Specific columns to load (None = all)
        limit: Max rows to load (None = all)
    
    Returns:
        DataFrame with comments
    """
    if not os.path.exists(RAW_CSV):
        raise FileNotFoundError(f"Raw CSV not found: {RAW_CSV}")
    
    if columns:
        df = pd.read_csv(RAW_CSV, usecols=columns, nrows=limit)
    else:
        df = pd.read_csv(RAW_CSV, nrows=limit)
    
    print(f"Loaded {len(df)} comments")
    return df


# === Data Splitting Functions ===

def temporal_split(df: pd.DataFrame, train_ratio: float = 0.8, 
                   time_col: str = 'created_utc') -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data temporally (first X% for train, rest for test).
    
    Args:
        df: DataFrame with timestamp column
        train_ratio: Fraction of data for training (by time)
        time_col: Name of timestamp column
    
    Returns:
        (train_df, test_df)
    """
    if time_col not in df.columns:
        raise ValueError(f"Time column '{time_col}' not found in DataFrame")
    
    df_sorted = df.sort_values(time_col)
    split_idx = int(len(df_sorted) * train_ratio)
    
    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()
    
    print(f"Temporal split: {len(train_df)} train, {len(test_df)} test")
    return train_df, test_df


def random_split(df: pd.DataFrame, train_ratio: float = 0.8, 
                 seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Random split (for when temporal split isn't needed).
    
    Args:
        df: DataFrame to split
        train_ratio: Fraction for training
        seed: Random seed for reproducibility
    
    Returns:
        (train_df, test_df)
    """
    df_shuffled = df.sample(frac=1, random_state=seed)
    split_idx = int(len(df_shuffled) * train_ratio)
    
    train_df = df_shuffled.iloc[:split_idx].copy()
    test_df = df_shuffled.iloc[split_idx:].copy()
    
    print(f"Random split: {len(train_df)} train, {len(test_df)} test")
    return train_df, test_df


# === Ground Truth Extraction ===

def get_subreddit_labels(df: pd.DataFrame = None) -> Dict[str, str]:
    """
    Get primary subreddit for each user (most comments).
    Used as ground truth for community detection.
    
    Returns:
        Dict mapping user -> primary subreddit
    """
    if df is None:
        df = load_raw_comments(columns=['author', 'subreddit'])
    
    df = df[df['author'] != '[deleted]']
    
    # Count comments per user per subreddit
    user_sub_counts = df.groupby(['author', 'subreddit']).size().reset_index(name='count')
    
    # Get primary subreddit (max count) for each user
    idx = user_sub_counts.groupby('author')['count'].idxmax()
    primary = user_sub_counts.loc[idx]
    
    labels = dict(zip(primary['author'], primary['subreddit']))
    print(f"Extracted primary subreddits for {len(labels)} users")
    return labels


def build_network_from_df(df: pd.DataFrame, min_comments: int = 5) -> Dict[str, List[str]]:
    """
    Build reply network from a DataFrame subset (for train/test splits).
    
    Args:
        df: DataFrame with 'id', 'parent_id', 'author' columns
        min_comments: Minimum comments to be considered active
    
    Returns:
        Adjacency list
    """
    df = df[df['author'] != '[deleted]']
    
    # Identify active users
    author_counts = df['author'].value_counts()
    active_users = set(author_counts[author_counts >= min_comments].index)
    
    # Check ID format
    example_id = str(df.iloc[0]['id'])
    has_prefix = example_id.startswith('t1_')
    
    # Build comment map
    comment_map = {}
    for _, row in df.iterrows():
        cid = row['id']
        full_cid = cid if has_prefix else f"t1_{cid}"
        comment_map[full_cid] = {
            'author': row['author'],
            'parent_id': row['parent_id']
        }
    
    # Build adjacency
    adj = defaultdict(list)
    for cid, data in comment_map.items():
        user_a = data['author']
        if user_a not in active_users:
            continue
        
        pid = data['parent_id']
        if pid in comment_map:
            user_b = comment_map[pid]['author']
            if user_b in active_users and user_b != user_a:
                adj[user_a].append(user_b)
    
    return dict(adj)


# === Similarity Functions ===

def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = np.dot(vec_a, vec_b)
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    
    return dot / (norm_a * norm_b)


def get_user_similarity(user_a: str, user_b: str, 
                        embeddings: Dict[str, np.ndarray]) -> float:
    """
    Get semantic similarity between two users.
    
    Args:
        user_a, user_b: User identifiers
        embeddings: Dict of user embeddings
    
    Returns:
        Cosine similarity (0 if either user not found)
    """
    if user_a not in embeddings or user_b not in embeddings:
        return 0.0
    
    return cosine_similarity(embeddings[user_a], embeddings[user_b])


def batch_similarities(users: List[str], embeddings: Dict[str, np.ndarray], 
                       matrix: np.ndarray = None, 
                       user_idx_map: Dict[str, int] = None) -> np.ndarray:
    """
    Compute pairwise similarity matrix for a list of users (optimized).
    
    Returns:
        N x N similarity matrix
    """
    n = len(users)
    
    if matrix is not None and user_idx_map is not None:
        # Use pre-computed matrix
        indices = [user_idx_map.get(u, -1) for u in users]
        valid_mask = np.array([i >= 0 for i in indices])
        
        if not all(valid_mask):
            print(f"Warning: {sum(~valid_mask)} users not found in matrix")
        
        # Extract submatrix
        valid_indices = [i for i in indices if i >= 0]
        sub_matrix = matrix[valid_indices]
        sims = np.dot(sub_matrix, sub_matrix.T)
    else:
        # Build manually
        vecs = np.array([embeddings.get(u, np.zeros(384)) for u in users])
        sims = np.dot(vecs, vecs.T)
    
    return sims


# === Network Utilities ===

def get_common_neighbors(user_a: str, user_b: str, 
                         network: Dict[str, List[str]]) -> Set[str]:
    """Get common neighbors between two users."""
    neighbors_a = set(network.get(user_a, []))
    neighbors_b = set(network.get(user_b, []))
    return neighbors_a.intersection(neighbors_b)


def get_all_edges(network: Dict[str, List[str]]) -> Set[Tuple[str, str]]:
    """Get all edges as a set of (user_a, user_b) tuples."""
    edges = set()
    for u, neighbors in network.items():
        for v in neighbors:
            # Use sorted tuple for undirected
            edge = tuple(sorted([u, v]))
            edges.add(edge)
    return edges


def sample_non_edges(network: Dict[str, List[str]], 
                     num_samples: int, 
                     seed: int = 42) -> List[Tuple[str, str]]:
    """
    Sample user pairs that are NOT connected (negative samples for link prediction).
    
    Args:
        network: Adjacency list
        num_samples: Number of negative samples to generate
        seed: Random seed
    
    Returns:
        List of (user_a, user_b) pairs that have no edge
    """
    import random
    random.seed(seed)
    
    all_users = list(network.keys())
    existing_edges = get_all_edges(network)
    
    non_edges = []
    attempts = 0
    max_attempts = num_samples * 100
    
    while len(non_edges) < num_samples and attempts < max_attempts:
        u = random.choice(all_users)
        v = random.choice(all_users)
        
        if u != v:
            edge = tuple(sorted([u, v]))
            if edge not in existing_edges:
                non_edges.append((u, v))
                existing_edges.add(edge)  # Avoid duplicates
        
        attempts += 1
    
    if len(non_edges) < num_samples:
        print(f"Warning: Only generated {len(non_edges)} non-edges")
    
    return non_edges


# === Cascade Extraction ===

def extract_cascades(df: pd.DataFrame, min_size: int = 5) -> List[Dict]:
    """
    Extract reply cascades (trees) from comment data.
    
    Args:
        df: DataFrame with 'id', 'parent_id', 'author' columns
        min_size: Minimum cascade size to keep
    
    Returns:
        List of cascade dicts with 'root', 'participants', 'size', 'edges'
    """
    df = df[df['author'] != '[deleted]']
    
    # Build parent-child map
    example_id = str(df.iloc[0]['id'])
    has_prefix = example_id.startswith('t1_')
    
    # Map: child_id -> (parent_id, author)
    child_to_parent = {}
    id_to_author = {}
    
    for _, row in df.iterrows():
        cid = str(row['id'])
        full_cid = cid if has_prefix else f"t1_{cid}"
        pid = str(row['parent_id']) if pd.notna(row['parent_id']) else ''
        
        child_to_parent[full_cid] = pid
        id_to_author[full_cid] = row['author']
    
    # Find roots (comments whose parent is a submission t3_* or not in our data)
    roots = []
    for cid, pid in child_to_parent.items():
        if pid.startswith('t3_') or pid not in child_to_parent:
            roots.append(cid)
    
    # Build inverted index: parent -> children (Optimization: Do this ONCE)
    children_of = defaultdict(list)
    for cid, pid in child_to_parent.items():
        children_of[pid].append(cid)
    
    # Build cascades
    cascades = []
    
    for root in roots:
        # BFS to find all descendants
        cascade_nodes = [root]
        queue = [root]
        
        # children_of is now pre-computed
        
        visited = {root}
        while queue:
            current = queue.pop(0)
            for child in children_of.get(current, []):
                if child not in visited:
                    visited.add(child)
                    cascade_nodes.append(child)
                    queue.append(child)
        
        if len(cascade_nodes) >= min_size:
            participants = list(set(id_to_author.get(n, '[deleted]') for n in cascade_nodes))
            participants = [p for p in participants if p != '[deleted]']
            
            cascades.append({
                'root': root,
                'root_author': id_to_author.get(root, '[deleted]'),
                'size': len(cascade_nodes),
                'participants': participants,
                'num_participants': len(participants)
            })
    
    print(f"Extracted {len(cascades)} cascades with size >= {min_size}")
    return cascades


# === Sampling Utilities ===

def sample_users(network: Dict[str, List[str]], 
                 n: int, 
                 strategy: str = 'random',
                 seed: int = 42) -> List[str]:
    """
    Sample n users from the network.
    
    Args:
        network: Adjacency list
        n: Number of users to sample
        strategy: 'random', 'degree' (high degree first), 'diverse'
        seed: Random seed
    
    Returns:
        List of sampled user IDs
    """
    import random
    random.seed(seed)
    
    all_users = list(network.keys())
    
    if strategy == 'random':
        return random.sample(all_users, min(n, len(all_users)))
    
    elif strategy == 'degree':
        # Sort by degree, take top n
        by_degree = sorted(all_users, key=lambda u: len(network[u]), reverse=True)
        return by_degree[:n]
    
    elif strategy == 'diverse':
        # Mix of high, medium, low degree
        by_degree = sorted(all_users, key=lambda u: len(network[u]), reverse=True)
        high = by_degree[:n//3]
        mid = by_degree[len(by_degree)//3 : len(by_degree)//3 + n//3]
        low = by_degree[-(n//3):]
        return high + mid + low
    
    else:
        raise ValueError(f"Unknown sampling strategy: {strategy}")


# === Test ===

if __name__ == "__main__":
    print("=== Testing data_utils.py ===\n")
    
    # Test loading
    print("1. Loading network...")
    net = load_network('reply')
    
    print("\n2. Loading embeddings...")
    emb = load_embeddings(as_matrix=False)
    
    print("\n3. Testing similarity...")
    users = list(emb.keys())[:2]
    if len(users) >= 2:
        sim = get_user_similarity(users[0], users[1], emb)
        print(f"   Similarity({users[0]}, {users[1]}) = {sim:.4f}")
    
    print("\n4. Testing subreddit labels...")
    labels = get_subreddit_labels()
    sample_labels = list(labels.items())[:5]
    for u, sub in sample_labels:
        print(f"   {u} -> {sub}")
    
    print("\n=== All tests passed ===")
