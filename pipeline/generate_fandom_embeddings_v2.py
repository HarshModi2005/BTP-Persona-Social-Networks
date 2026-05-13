
import os
# CRITICAL for M-series deadlock prevention with HuggingFace
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pandas as pd
import json
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer
from collections import defaultdict
import time
import argparse
import math

# Try importing VADER for sentiment
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
    analyzer = SentimentIntensityAnalyzer()
    print("VADER Sentiment Analysis available.")
except ImportError:
    VADER_AVAILABLE = False
    print("WARNING: vaderSentiment not found. Emotional intensity weight will be 1.0.")

# Config
INPUT_CSV = '/Users/harsh/Desktop/BTP/datasets/fandom_train_may2015.csv'
BASELINE_EMBEDDINGS = '/Users/harsh/Desktop/BTP/datasets/fandom_user_embeddings_v1.json' # Let's ignore it or point to a non-existent if we don't care, wait, we need it. Let me just remove the aborting behavior.
OUTPUT_JSON = '/Users/harsh/Desktop/BTP/datasets/fandom_user_embeddings_v2.json'
OUTPUT_NPY = '/Users/harsh/Desktop/BTP/datasets/fandom_user_embeddings_v2.npy'
OUTPUT_MAPPING = '/Users/harsh/Desktop/BTP/datasets/fandom_user_index_map.json'

# Hyperparameters for weighting
ALPHA = 1.0       # Consistency steepness (v3: reduced from 3.0 to preserve diverse interests)
BETA = 0.5        # Emotion weight (1 + beta * |polarity|)
DELTA = 1e-7      # Temporal decay rate (approx 1/year decay?)
# 1 year ~ 3e7 seconds. If we want 1 year to be 0.5 weight: e^(-delta * 3e7) = 0.5 => delta ~ 2.3e-8
# Let's start with something discernible.

MIN_COMMENTS = 10 
BATCH_SIZE = 256
DEVICE = 'mps'

print(f"Running on DEVICE: {DEVICE}")

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def get_sentiment_weight(text):
    if not VADER_AVAILABLE:
        return 1.0
    try:
        # VADER is fast
        scores = analyzer.polarity_scores(str(text))
        # compound is normalized [-1, 1], but we want intensity |compound|
        # Or maybe max of pos/neg? Compound is good summary.
        return 1.0 + BETA * abs(scores['compound'])
    except:
        return 1.0

def load_baseline_embeddings():
    if not os.path.exists(BASELINE_EMBEDDINGS):
        print(f"Baseline embeddings {BASELINE_EMBEDDINGS} not found! Cannot compute Semantic Consistency.")
        return None
    print(f"Loading baseline embeddings from {BASELINE_EMBEDDINGS}...")
    with open(BASELINE_EMBEDDINGS, 'r') as f:
        data = json.load(f)
    # Convert list to np array for fast lookup
    # Actually, simpler to keep as dict of np arrays
    return {k: np.array(v, dtype=np.float32) for k, v in data.items()}

def generate_v2(quick=False):
    t0 = time.time()
    
    # 1. Load Baseline
    baseline_vectors = load_baseline_embeddings()
    if baseline_vectors is None:
        print("WARNING: V1 embeddings not found. Semantic Consistency will be 1.0 for all users.")
        baseline_vectors = {}

    # 2. Load Data
    print(f"Loading {INPUT_CSV}...")
    cols = ['author', 'body', 'created_utc', 'score']
    
    try:
        if quick:
            df = pd.read_csv(INPUT_CSV, usecols=cols, nrows=100000)
        else:
            df = pd.read_csv(INPUT_CSV, usecols=cols)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    print(f"Data loaded in {time.time()-t0:.2f}s. Rows: {len(df)}")
    
    # Force numeric types
    df['created_utc'] = pd.to_numeric(df['created_utc'], errors='coerce')
    df['score'] = pd.to_numeric(df['score'], errors='coerce')
    
    # Filter
    df = df[df['author'] != '[deleted]']
    df = df.dropna(subset=['body', 'created_utc', 'score'])
    
    # 3. Identify Active Users
    print("Identifying active users...")
    author_counts = df['author'].value_counts()
    active_authors = set(author_counts[author_counts >= MIN_COMMENTS].head(20000).index)
    print(f"Top Active authors (>= {MIN_COMMENTS}): {len(active_authors)}")
    
    if len(active_authors) == 0:
        print("No active authors found! Check MIN_COMMENTS or data.")
        return

    # Filter DF
    df_active = df[df['author'].isin(active_authors)]
    
    # 4. Precompute Max Time for Decay
    max_time = df_active['created_utc'].max()
    print(f"Max timestamp: {max_time}")
    
    # 5. Prepare Data for Batching
    print("Preparing batch data...")
    # We need to store metadata alongside text for the weighting
    # user_data[author] = [(text, score, time), ...]
    
    # Optimization: Parallel arrays
    all_texts = []
    all_meta = [] # (author, score, time)
    
    # Sorting ensures we process one author's data together (good for cache? maybe not needed for batching but good for structure)
    # Actually for V2 we rely on indices.
    
    # Use a list of tuples is cleanest
    # It consumes memory but we are fine (4M rows * small metadata)
    
    # Let's iterate and build
    # We also need to compute Sentiment Weight *before* GPU batching? 
    # Or after? VADER is CPU based. We can do it in the loop or parallelize.
    # Doing it in loop is easiest.
    
    count = 0
    print("Preprocessing metadata & sentiment...")
    
    # We need to map author -> baseline_vec
    # Pre-filter baseline to only active authors?
    # baseline_vectors is a dict.
    
    meta_list = [] # structure: (author_name, score_weight, time_weight, sentiment_weight)
    
    # Let's iterate efficiently
    # converting to list of dicts or tuples
    records = df_active.to_dict('records')
    
    for row in records:
        txt = row['body']
        if not isinstance(txt, str) or len(txt) < 2:
            continue
            
        auth = row['author']
        
        # Precompute weights that don't need embedding
        # 1. Temporal
        delta_t = max_time - row['created_utc']
        w_time = math.exp(-DELTA * delta_t) 
        
        # 2. Social
        # strict log(score + 1) might fail if score < -1
        scr = max(0, row['score'])
        w_score = 1 + math.log(scr + 1)
        
        # 3. Emotion
        w_emo = get_sentiment_weight(txt)
        
        all_texts.append(txt)
        meta_list.append((auth, w_score, w_time, w_emo))
        count += 1
        
        if count % 100000 == 0:
            print(f"Preprocessed {count} comments...")

    print(f"Ready to encode {len(all_texts)} items.")

    # 6. Model Setup
    model_path = '/Users/harsh/Desktop/BTP/all-MiniLM-L6-v2'
    print(f"Loading SentenceTransformer on {DEVICE}...")
    encoder = SentenceTransformer(model_path, device=DEVICE)
    
    # 7. Batch Inference & Aggregation
    print(f"Starting Inference (Batch Size: {BATCH_SIZE})...")
    
    author_weighted_sums = defaultdict(lambda: np.zeros(384, dtype=np.float32))
    author_total_weights = defaultdict(float)
    
    start_time = time.time()
    total_batches = (len(all_texts) + BATCH_SIZE - 1) // BATCH_SIZE
    
    for i in range(0, len(all_texts), BATCH_SIZE):
        batch_texts = all_texts[i : i + BATCH_SIZE]
        batch_meta = meta_list[i : i + BATCH_SIZE]
        
        # Tokenize & encode using safe higher level api
        batch_vecs = encoder.encode(batch_texts, show_progress_bar=False, normalize_embeddings=True)
        
        # Weighting & Aggregation
        for j, vec in enumerate(batch_vecs):
            auth, w_score, w_time, w_emo = batch_meta[j]
            
            # 4. Semantic Consistency Weight
            base_vec = baseline_vectors.get(auth)
            
            w_cons = 1.0
            if base_vec is not None:
                sim = np.dot(vec, base_vec)
                sim = max(0.0, sim)
                w_cons = sim ** ALPHA
            
            # Final Weight
            w_final = w_cons * w_emo * w_time * w_score
            
            author_weighted_sums[auth] += vec * w_final
            author_total_weights[auth] += w_final
        
        if (i // BATCH_SIZE) % 50 == 0:
            print(f"Batch {i//BATCH_SIZE}/{total_batches} done.")

    # 8. Finalize
    print("Normalizing final personas...")
    final_dict = {}
    final_matrix_list = []
    final_index_map = []
    
    sorted_active = sorted(list(active_authors))
    
    for auth in sorted_active:
        if author_total_weights[auth] > 0:
            weighted_mean = author_weighted_sums[auth] / author_total_weights[auth]
            # Normalize
            norm = np.linalg.norm(weighted_mean)
            if norm > 1e-9:
                weighted_mean = weighted_mean / norm
            
            final_dict[auth] = weighted_mean.tolist()
            final_matrix_list.append(weighted_mean)
            final_index_map.append(auth)
            
    print(f"Saving {len(final_dict)} users to {OUTPUT_JSON}...")
    
    with open(OUTPUT_JSON, 'w') as f:
        json.dump(final_dict, f)
        
    np.save(OUTPUT_NPY, np.array(final_matrix_list, dtype=np.float32))
    
    with open(OUTPUT_MAPPING, 'w') as f:
        json.dump(final_index_map, f)
        
    print("DONE. Persona v2 Generation Complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true', help="Run on partial data for testing")
    args = parser.parse_args()
    
    generate_v2(quick=args.quick)
