import pandas as pd
import numpy as np
import json
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from collections import defaultdict

INPUT_CSV = '../datasets/fandom_may2015.csv'
NETWORK_FILE = '../datasets/fandom_reply_network.json'

def validate_real_virality():
    print("Loading Reply Network (to get ground truth impact)...")
    # Network is User->User. 
    # To measure per-comment virality, we ideally need the comment-level tree.
    # But we can approximate: 
    #   User's Total Sentiment vs User's Total Replies? (User Level)
    #   OR, we iterate the CSV and count direct replies (if we had the tree structure).
    # The CSV has 'parent_id'. We can build a fast "Reply Count" map.
    
    print("Scanning CSV to build Comment-Level Reply Counts...")
    # This might take a minute for 4M rows.
    try:
        # Load ID and ParentID
        df = pd.read_csv(INPUT_CSV, usecols=['id', 'parent_id', 'body', 'score'])
    except Exception as e:
        print(e)
        return

    # Normalize IDs
    df['id'] = df['id'].apply(lambda x: x if str(x).startswith('t1_') else f"t1_{x}")
    
    # Count replies per parent
    reply_counts = df['parent_id'].value_counts().to_dict()
    
    print("Scoring Sentiment of 50,000 random comments...")
    # Sample non-deleted bodies
    df = df.dropna(subset=['body'])
    df = df[df['body'] != '[deleted]']
    
    sample = df.sample(50000)
    
    analyzer = SentimentIntensityAnalyzer()
    
    pos_replies = []
    neg_replies = []
    neu_replies = []
    
    for idx, row in sample.iterrows():
        text = str(row['body'])
        cid = row['id']
        
        # Ground Truth Virality: How many people replied to THIS comment?
        real_replies = reply_counts.get(cid, 0)
        
        # Sentiment
        scores = analyzer.polarity_scores(text)
        compound = scores['compound']
        
        if compound >= 0.05:
            pos_replies.append(real_replies)
        elif compound <= -0.05:
            neg_replies.append(real_replies)
        else:
            neu_replies.append(real_replies)
            
    avg_pos = np.mean(pos_replies)
    avg_neg = np.mean(neg_replies)
    avg_neu = np.mean(neu_replies)
    
    print("\n--- GROUND TRUTH VIRALITY (May 2015) ---")
    print(f"Sample Size: {len(sample)}")
    print(f"Positive Comments: {len(pos_replies)} | Avg Replies: {avg_pos:.4f}")
    print(f"Negative Comments: {len(neg_replies)} | Avg Replies: {avg_neg:.4f}")
    print(f"Neutral  Comments: {len(neu_replies)} | Avg Replies: {avg_neu:.4f}")
    
    ratio = avg_neg / avg_pos if avg_pos > 0 else 0
    print(f"Real Negativity Bias Ratio: {ratio:.2f}x")
    
    # Also check 'score' (Upvotes)
    # Often negative comments get replies (arguments) but low upvotes.
    # Viral Spread usually implies visibility (Upvotes) OR engagement (Replies).
    # My simulation modeled 'Infection' (Replies/Transmission). So Replies is the correct metric.

if __name__ == "__main__":
    validate_real_virality()
