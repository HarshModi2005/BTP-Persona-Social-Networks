"""
Temporal Dynamics Simulation
============================
Analyze how user personas evolve over time within the May 2015 dataset.

Key Questions:
- Do user personas stabilize over time?
- Which users show the most drift?
- Can we predict persona evolution?
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Tuple
from sklearn.metrics.pairwise import cosine_similarity

# Files
RAW_CSV = '../datasets/fandom_may2015.csv'
EMBEDDINGS_FILE = '../datasets/fandom_user_embeddings_v2.json'

# For lightweight embedding generation
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def load_comments_with_time(limit: int = None) -> pd.DataFrame:
    """Load comments with timestamp information."""
    print(f"Loading comments from {RAW_CSV}...")
    
    cols = ['author', 'body', 'created_utc', 'subreddit']
    if limit:
        df = pd.read_csv(RAW_CSV, usecols=cols, nrows=limit)
    else:
        df = pd.read_csv(RAW_CSV, usecols=cols)
    
    df = df[df['author'] != '[deleted]']
    df = df.dropna(subset=['body', 'created_utc'])
    
    # Convert timestamp
    df['created_utc'] = pd.to_numeric(df['created_utc'], errors='coerce')
    df = df.dropna(subset=['created_utc'])
    df['datetime'] = pd.to_datetime(df['created_utc'], unit='s')
    df['week'] = df['datetime'].dt.isocalendar().week
    
    print(f"Loaded {len(df)} comments")
    return df


def split_by_week(df: pd.DataFrame) -> Dict[int, pd.DataFrame]:
    """Split data into weekly buckets."""
    weeks = df['week'].unique()
    print(f"Weeks in data: {sorted(weeks)}")
    
    week_data = {}
    for week in sorted(weeks):
        week_df = df[df['week'] == week]
        week_data[week] = week_df
        print(f"  Week {week}: {len(week_df)} comments")
    
    return week_data


def generate_weekly_embeddings(
    week_data: Dict[int, pd.DataFrame],
    min_comments: int = 5
) -> Dict[int, Dict[str, np.ndarray]]:
    """
    Generate lightweight embeddings for each user per week.
    Uses simple TF-IDF + SVD for speed (not deep embeddings).
    """
    print("\nGenerating weekly embeddings (lightweight TF-IDF)...")
    
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    
    weekly_embeddings = {}
    
    for week, df in week_data.items():
        print(f"  Processing week {week}...")
        
        # Group by author
        user_texts = df.groupby('author')['body'].apply(lambda x: ' '.join(x.astype(str)))
        
        # Filter users with enough comments
        user_counts = df['author'].value_counts()
        active_users = user_counts[user_counts >= min_comments].index
        user_texts = user_texts[user_texts.index.isin(active_users)]
        
        if len(user_texts) < 10:
            print(f"    Skipping week {week}: too few active users")
            continue
        
        # TF-IDF
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        try:
            tfidf_matrix = vectorizer.fit_transform(user_texts.values)
        except ValueError:
            continue
        
        # Reduce to 64 dimensions
        n_components = min(64, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
        if n_components < 10:
            continue
            
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        embeddings_matrix = svd.fit_transform(tfidf_matrix)
        
        # Normalize
        norms = np.linalg.norm(embeddings_matrix, axis=1, keepdims=True)
        embeddings_matrix = embeddings_matrix / np.maximum(norms, 1e-10)
        
        # Store
        weekly_embeddings[week] = {
            user: embeddings_matrix[i]
            for i, user in enumerate(user_texts.index)
        }
        print(f"    Week {week}: {len(weekly_embeddings[week])} user embeddings")
    
    return weekly_embeddings


def calculate_persona_drift(
    weekly_embeddings: Dict[int, Dict[str, np.ndarray]]
) -> Dict[str, List[float]]:
    """
    Calculate persona drift for users across weeks.
    Drift = cosine distance from one week to the next.
    """
    print("\nCalculating persona drift...")
    
    weeks = sorted(weekly_embeddings.keys())
    if len(weeks) < 2:
        print("Need at least 2 weeks to calculate drift!")
        return {}
    
    # Find users present in multiple weeks
    all_users = set()
    for week_emb in weekly_embeddings.values():
        all_users.update(week_emb.keys())
    
    user_drift = defaultdict(list)
    
    for i in range(len(weeks) - 1):
        w1, w2 = weeks[i], weeks[i + 1]
        emb1 = weekly_embeddings[w1]
        emb2 = weekly_embeddings[w2]
        
        # Users present in both weeks
        common_users = set(emb1.keys()) & set(emb2.keys())
        
        for user in common_users:
            vec1 = emb1[user]
            vec2 = emb2[user]
            
            # Cosine similarity
            sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-10)
            drift = 1 - sim  # 0 = no drift, 1 = complete change
            
            user_drift[user].append(drift)
    
    print(f"Tracked drift for {len(user_drift)} users")
    return dict(user_drift)


def analyze_community_migration(
    week_data: Dict[int, pd.DataFrame]
) -> Dict[str, List[str]]:
    """
    Track primary subreddit for each user per week.
    Detect community migration.
    """
    print("\nAnalyzing community migration...")
    
    user_communities = defaultdict(list)
    weeks = sorted(week_data.keys())
    
    for week in weeks:
        df = week_data[week]
        
        # Primary subreddit for each user this week
        user_subs = df.groupby('author')['subreddit'].agg(
            lambda x: x.value_counts().index[0] if len(x) > 0 else None
        )
        
        for user, sub in user_subs.items():
            user_communities[user].append((week, sub))
    
    return dict(user_communities)


def simulate_temporal_dynamics():
    """Main simulation function."""
    
    # 1. Load Data (sample for speed)
    df = load_comments_with_time(limit=500000)  # ~500k comments
    
    # 2. Split by Week
    week_data = split_by_week(df)
    
    # 3. Generate Weekly Embeddings
    weekly_embeddings = generate_weekly_embeddings(week_data, min_comments=3)
    
    if len(weekly_embeddings) < 2:
        print("Not enough weeks with data for temporal analysis!")
        return
    
    # 4. Calculate Drift
    user_drift = calculate_persona_drift(weekly_embeddings)
    
    # 5. Community Migration
    user_communities = analyze_community_migration(week_data)
    
    # 6. Analysis
    print("\n" + "=" * 60)
    print("TEMPORAL DYNAMICS RESULTS")
    print("=" * 60)
    
    # Average drift
    avg_drifts = {u: np.mean(d) for u, d in user_drift.items() if len(d) > 0}
    
    if avg_drifts:
        overall_avg = np.mean(list(avg_drifts.values()))
        overall_std = np.std(list(avg_drifts.values()))
        
        print(f"\nPersona Drift Statistics:")
        print(f"  Average drift: {overall_avg:.4f} (0=stable, 1=complete change)")
        print(f"  Std deviation: {overall_std:.4f}")
        
        # Categorize users
        stable = sum(1 for d in avg_drifts.values() if d < 0.2)
        moderate = sum(1 for d in avg_drifts.values() if 0.2 <= d < 0.5)
        volatile = sum(1 for d in avg_drifts.values() if d >= 0.5)
        
        print(f"\nUser Categories:")
        print(f"  Stable (drift < 0.2): {stable} ({stable/len(avg_drifts)*100:.1f}%)")
        print(f"  Moderate (0.2-0.5): {moderate} ({moderate/len(avg_drifts)*100:.1f}%)")
        print(f"  Volatile (drift >= 0.5): {volatile} ({volatile/len(avg_drifts)*100:.1f}%)")
        
        # Top drifters
        sorted_drift = sorted(avg_drifts.items(), key=lambda x: x[1], reverse=True)
        print(f"\nMost Volatile Users (top 5):")
        for user, drift in sorted_drift[:5]:
            print(f"  {user}: drift = {drift:.4f}")
        
        print(f"\nMost Stable Users (top 5):")
        for user, drift in sorted_drift[-5:]:
            print(f"  {user}: drift = {drift:.4f}")
    
    # Community migration
    migrations = 0
    for user, communities in user_communities.items():
        if len(communities) >= 2:
            subs = [c[1] for c in communities if c[1] is not None]
            if len(set(subs)) > 1:
                migrations += 1
    
    print(f"\nCommunity Migration:")
    print(f"  Users who changed primary subreddit: {migrations}")
    
    # Correlation: Do high-activity users have more stable personas?
    print("\n--- Engagement vs Stability Analysis ---")
    
    weeks = sorted(weekly_embeddings.keys())
    user_activity = {}
    for user in avg_drifts.keys():
        weeks_active = sum(1 for w in weeks if user in weekly_embeddings.get(w, {}))
        user_activity[user] = weeks_active
    
    # Split by activity level
    high_activity = [avg_drifts[u] for u, a in user_activity.items() if a >= len(weeks) and u in avg_drifts]
    low_activity = [avg_drifts[u] for u, a in user_activity.items() if a < len(weeks) and u in avg_drifts]
    
    if high_activity and low_activity:
        print(f"  High-activity users (all weeks): avg drift = {np.mean(high_activity):.4f}")
        print(f"  Low-activity users: avg drift = {np.mean(low_activity):.4f}")
        
        if np.mean(high_activity) < np.mean(low_activity):
            print("  -> HYPOTHESIS CONFIRMED: Regular users have more stable personas!")
        else:
            print("  -> Interesting: Regular users show MORE drift (exploring?)")
    
    print("\n" + "=" * 60)
    print("INSIGHT: Temporal analysis reveals that personas are dynamic.")
    print("Tracking drift over time can help identify users undergoing")
    print("interest changes, which is valuable for recommendation systems.")
    print("=" * 60)


if __name__ == "__main__":
    simulate_temporal_dynamics()
