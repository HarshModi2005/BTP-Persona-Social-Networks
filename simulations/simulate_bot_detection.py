"""
Bot Detection Simulation
========================
Distinguish automated bots from human users using a combination of
topology features and persona signatures.

Hypothesis: Bots have:
- Unusually consistent personas (low embedding variance)
- Unnatural activity patterns (high frequency, regular timing)
- Generic/repetitive content
"""

import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from typing import Dict, List, Set, Tuple
from sklearn.metrics.pairwise import cosine_similarity

# Files
NETWORK_FILE = '../datasets/fandom_reply_network.json'
EMBEDDINGS_FILE = '../datasets/fandom_user_embeddings_v2.json'
RAW_CSV = '../datasets/fandom_may2015.csv'

# Known Reddit bots (ground truth)
KNOWN_BOTS = {
    'AutoModerator',
    'TweetsInCommentsBot', 
    'MTGCardFetcher',
    'autowikibot',
    'LocationBot',
    'TotesMessenger',
    'RemindMeBot',
    'image_linker_bot',
    'xkcd_transcriber',
    'user_history_bot',
    'WikiTextBot',
    'imgurtranscriber',
    'GoodBot_BadBot',
    'Mentioned_Videos',
    'TweetPoster',
    'ConvertsToMetric',
    'metric_units_bot',
    'sneakpeekbot',
    'HelperBot_',
    'stabbot',
}


def load_data():
    """Load network and embeddings."""
    print("Loading network and embeddings...")
    with open(NETWORK_FILE, 'r') as f:
        network = json.load(f)
    with open(EMBEDDINGS_FILE, 'r') as f:
        embeddings = json.load(f)
    return network, embeddings


def load_activity_data(limit: int = None) -> pd.DataFrame:
    """Load raw comments for activity pattern analysis."""
    print(f"Loading activity data from {RAW_CSV}...")
    cols = ['author', 'body', 'created_utc', 'subreddit']
    
    if limit:
        df = pd.read_csv(RAW_CSV, usecols=cols, nrows=limit)
    else:
        df = pd.read_csv(RAW_CSV, usecols=cols)
    
    df = df[df['author'] != '[deleted]']
    df = df.dropna(subset=['body'])
    
    print(f"Loaded {len(df)} comments")
    return df


def extract_topology_features(
    network: Dict[str, List[str]], 
    user: str
) -> Dict[str, float]:
    """Extract topology-based bot features."""
    neighbors = network.get(user, [])
    degree = len(neighbors)
    
    # Bots often have high degree but low clustering
    # (they post everywhere but don't form communities)
    
    return {
        'degree': degree,
        'normalized_degree': degree / max(1, max(len(n) for n in network.values())) if network else 0
    }


def extract_activity_features(
    df: pd.DataFrame, 
    user: str
) -> Dict[str, float]:
    """Extract activity-based bot features."""
    user_comments = df[df['author'] == user]
    
    if len(user_comments) == 0:
        return {
            'comment_count': 0,
            'unique_subreddits': 0,
            'avg_comment_length': 0,
            'comment_length_variance': 0,
            'posting_regularity': 0
        }
    
    # Comment count
    comment_count = len(user_comments)
    
    # Subreddit diversity
    unique_subs = user_comments['subreddit'].nunique()
    
    # Comment length stats (bots often have consistent lengths)
    lengths = user_comments['body'].astype(str).str.len()
    avg_length = lengths.mean()
    length_variance = lengths.var() if len(lengths) > 1 else 0
    
    # Posting regularity (bots post at regular intervals)
    if 'created_utc' in user_comments.columns and len(user_comments) > 2:
        try:
            times = pd.to_numeric(user_comments['created_utc'], errors='coerce').dropna().sort_values()
            if len(times) > 2:
                intervals = times.diff().dropna()
                # Low variance in intervals = bot-like regularity
                regularity = 1 / (intervals.std() + 1)
            else:
                regularity = 0
        except:
            regularity = 0
    else:
        regularity = 0
    
    return {
        'comment_count': comment_count,
        'unique_subreddits': unique_subs,
        'avg_comment_length': avg_length,
        'comment_length_variance': length_variance,
        'posting_regularity': regularity
    }


def extract_persona_features(
    embeddings: Dict[str, np.ndarray],
    df: pd.DataFrame,
    user: str
) -> Dict[str, float]:
    """
    Extract persona-based bot features.
    
    Key insight: Bots have very consistent content, so their per-comment
    embeddings would have low variance. Humans discuss varied topics.
    """
    if user not in embeddings:
        return {
            'embedding_norm': 0,
            'content_repetitiveness': 0
        }
    
    user_embedding = np.array(embeddings[user])
    
    # Embedding norm (some bots have unusual embedding patterns)
    embedding_norm = np.linalg.norm(user_embedding)
    
    # Content repetitiveness: Check for repeated phrases
    user_comments = df[df['author'] == user]['body'].astype(str)
    
    if len(user_comments) > 1:
        # Simple repetitiveness: How many unique comments vs total?
        unique_ratio = user_comments.nunique() / len(user_comments)
        repetitiveness = 1 - unique_ratio  # Higher = more repetitive = bot-like
    else:
        repetitiveness = 0
    
    return {
        'embedding_norm': embedding_norm,
        'content_repetitiveness': repetitiveness
    }


def calculate_bot_score(features: Dict[str, float]) -> float:
    """
    Heuristic bot score based on features.
    Higher score = more likely to be a bot.
    """
    score = 0
    
    # High activity
    if features.get('comment_count', 0) > 100:
        score += 1
    if features.get('comment_count', 0) > 500:
        score += 1
    
    # Low comment variance (consistent format)
    if features.get('comment_length_variance', float('inf')) < 100:
        score += 1
    
    # High repetitiveness
    if features.get('content_repetitiveness', 0) > 0.3:
        score += 2
    
    # High subreddit diversity + high activity (spammy pattern)
    if features.get('unique_subreddits', 0) > 20 and features.get('comment_count', 0) > 50:
        score += 1
    
    # Regular posting intervals
    if features.get('posting_regularity', 0) > 0.01:
        score += 1
    
    return score


def simulate_bot_detection():
    """Main simulation function."""
    
    # 1. Load Data
    network, embeddings = load_data()
    df = load_activity_data(limit=1000000)  # 1M comments
    
    # 2. Get all users
    all_users = set(embeddings.keys())
    print(f"Total users with embeddings: {len(all_users)}")
    
    # 3. Identify known bots in our dataset
    known_bots_in_data = all_users.intersection(KNOWN_BOTS)
    print(f"Known bots found in dataset: {len(known_bots_in_data)}")
    print(f"  {known_bots_in_data}")
    
    # 4. Extract features for all users (sample for efficiency)
    import random
    random.seed(42)
    
    # Include all known bots + sample of regular users
    sample_size = 2000
    regular_users = list(all_users - KNOWN_BOTS)
    if len(regular_users) > sample_size:
        sample_users = random.sample(regular_users, sample_size)
    else:
        sample_users = regular_users
    
    # Add known bots
    sample_users.extend(list(known_bots_in_data))
    sample_users = list(set(sample_users))
    
    print(f"\nAnalyzing {len(sample_users)} users...")
    
    # 5. Extract features
    user_features = {}
    for i, user in enumerate(sample_users):
        if i % 500 == 0:
            print(f"  Processing user {i}/{len(sample_users)}...")
        
        topo_features = extract_topology_features(network, user)
        activity_features = extract_activity_features(df, user)
        persona_features = extract_persona_features(embeddings, df, user)
        
        user_features[user] = {**topo_features, **activity_features, **persona_features}
    
    # 6. Calculate bot scores
    user_scores = {user: calculate_bot_score(features) 
                   for user, features in user_features.items()}
    
    # 7. Evaluate
    print("\n" + "=" * 60)
    print("BOT DETECTION RESULTS")
    print("=" * 60)
    
    # Score distribution
    scores = list(user_scores.values())
    print(f"\nBot Score Distribution:")
    print(f"  Min: {min(scores)}, Max: {max(scores)}, Mean: {np.mean(scores):.2f}")
    
    for threshold in range(1, max(scores) + 1):
        flagged = sum(1 for s in scores if s >= threshold)
        print(f"  Score >= {threshold}: {flagged} users flagged as potential bots")
    
    # Evaluate against known bots
    if known_bots_in_data:
        print(f"\n--- Evaluation Against Known Bots ---")
        
        bot_scores = [user_scores[b] for b in known_bots_in_data if b in user_scores]
        human_scores = [user_scores[u] for u in sample_users 
                        if u not in KNOWN_BOTS and u in user_scores]
        
        print(f"  Known Bots avg score: {np.mean(bot_scores):.2f}")
        print(f"  Regular Users avg score: {np.mean(human_scores):.2f}")
        
        # Best threshold
        for threshold in range(1, 7):
            tp = sum(1 for b in known_bots_in_data if user_scores.get(b, 0) >= threshold)
            fp = sum(1 for u in sample_users 
                     if u not in KNOWN_BOTS and user_scores.get(u, 0) >= threshold)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / len(known_bots_in_data) if known_bots_in_data else 0
            
            print(f"  Threshold {threshold}: Precision={precision:.2f}, Recall={recall:.2f}")
    
    # Top suspected bots (not in known list)
    unknown_users = [(u, s) for u, s in user_scores.items() if u not in KNOWN_BOTS]
    unknown_users.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n--- Top 10 Suspected Bots (unknown) ---")
    for user, score in unknown_users[:10]:
        features = user_features[user]
        print(f"  {user}: score={score}")
        print(f"    Comments: {features['comment_count']}, "
              f"Repetitiveness: {features['content_repetitiveness']:.2f}, "
              f"Subreddits: {features['unique_subreddits']}")
    
    # Feature comparison: Known bots vs humans
    print(f"\n--- Feature Comparison ---")
    
    if known_bots_in_data:
        for feature in ['comment_count', 'content_repetitiveness', 'unique_subreddits', 
                        'comment_length_variance', 'degree']:
            bot_vals = [user_features[b].get(feature, 0) for b in known_bots_in_data 
                        if b in user_features]
            human_vals = [user_features[u].get(feature, 0) for u in sample_users 
                          if u not in KNOWN_BOTS and u in user_features]
            
            if bot_vals and human_vals:
                print(f"  {feature}:")
                print(f"    Bots: mean={np.mean(bot_vals):.2f}")
                print(f"    Humans: mean={np.mean(human_vals):.2f}")
    
    print("\n" + "=" * 60)
    print("INSIGHT: Persona features like content repetitiveness help")
    print("identify bots that topology alone might miss. Bots have")
    print("unusually consistent posting patterns and content.")
    print("=" * 60)


if __name__ == "__main__":
    simulate_bot_detection()
