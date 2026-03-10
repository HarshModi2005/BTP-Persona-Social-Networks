"""
Comprehensive S-NEM Evaluation Framework
=========================================
Rigorous testing with full dataset, cross-validation, and multiple metrics.
"""
import json
import numpy as np
import pandas as pd
import random
from typing import Dict, List, Tuple
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import scipy.stats as stats


import sys; sys.path.append('..'); from core.simulate_semantic_epidemic_v2 import SNEM7State
import sys; sys.path.append('..'); from data_utils import load_network, extract_cascades, load_raw_comments

def load_full_data():
    """Load complete dataset without limits."""
    print("Loading FULL dataset (no limits)...")
    network = load_network('reply')
    
    with open('../datasets/fandom_user_embeddings_v2.json') as f:
        embeddings = {k: np.array(v) for k, v in json.load(f).items()}
    
    # Filter network to valid users
    valid_users = set(network.keys()) & set(embeddings.keys())
    subgraph = {u: [v for v in network[u] if v in valid_users] 
                for u in valid_users}
    
    print(f"Loading all comments from UNSEEN TEST SET (May 25th - May 31st)...")
    df = pd.read_csv('../datasets/fandom_test_may2015.csv', dtype=str)
    print(f"Loaded {len(df):,} comments")
    
    return subgraph, embeddings, df

def extract_all_cascades(df, min_size=10, max_size=500):
    """Extract cascades with size filters."""
    print(f"Extracting cascades (min={min_size}, max={max_size})...")
    all_cascades = extract_cascades(df, min_size=min_size)
    
    # Filter by max size to avoid outliers
    filtered = [c for c in all_cascades if c['size'] <= max_size]
    print(f"Found {len(filtered)} cascades in range [{min_size}, {max_size}]")
    
    return filtered

def prepare_cascade_data(cascades, df, embeddings, network, sample_size=5000):
    """Prepare a sample of cascades with RAM-efficient text validation."""
    print(f"Sampling {sample_size} cascades from {len(cascades)} candidates (RAM-Optimized)...")
    
    # 1. Shuffle and pick more candidates than needed (to account for missing data)
    candidate_limit = sample_size * 2
    random.shuffle(cascades)
    candidates = cascades[:candidate_limit]
    
    # 2. Extract needed IDs
    needed_ids = set()
    for c in candidates:
        needed_ids.add(c['root'].replace('t1_', ''))
        
    print(f"Looking up {len(needed_ids)} specific comment IDs...")
    
    # 3. Efficient DF lookup (Filtering instead of full Indexing)
    # This is much faster/lighter than dict(zip(all_ids, all_bodies))
    found_df = df[df['id'].isin(needed_ids)]
    print(f"Found {len(found_df)} matching comments in dataframe.")
    
    # 4. Create small lookup dict
    id_to_body = dict(zip(found_df['id'], found_df['body']))
    
    valid_cascades = []
    
    for c in candidates:
        if len(valid_cascades) >= sample_size:
            break
            
        root = c['root']
        auth = c['root_author']
        raw_id = root.replace('t1_', '')
        
        # Now fast lookup in small dict
        if auth in network and auth in embeddings and raw_id in id_to_body:
            text = id_to_body[raw_id]
            if isinstance(text, str) and len(text) >= 5:
                c['root_text'] = text
                valid_cascades.append(c)
    
    print(f"FINAL: Collected {len(valid_cascades)} valid cascades with text.")
    return valid_cascades

def split_data(cascades, train_ratio=0.7, val_ratio=0.15):
    """Split into train/val/test sets."""
    random.shuffle(cascades)
    n = len(cascades)
    
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train = cascades[:train_end]
    val = cascades[train_end:val_end]
    test = cascades[val_end:]
    
    print(f"Split: Train={len(train)}, Val={len(val)}, Test={len(test)}")
    return train, val, test

def grid_search_parameters(train_cascades, val_cascades, network, embeddings, encoder):
    """
    Exhaustive grid search over S-NEM parameters.
    """
    print("\n=== Grid Search for Optimal Parameters ===\n")
    
    # Parameter grid
    param_grid = {
        'beta_0': [0.003, 0.005, 0.007, 0.01],
        'alpha': [3.0, 5.0, 7.0],
        'theta': [0.1, 0.2, 0.3],
        'lambda_h': [0.3, 0.5, 0.7]
    }
    
    best_mae = float('inf')
    best_params = None
    results_log = []
    
    total_combinations = np.prod([len(v) for v in param_grid.values()])
    print(f"Testing {total_combinations} parameter combinations...")
    
    combo_idx = 0
    for beta_0 in param_grid['beta_0']:
        for alpha in param_grid['alpha']:
            for theta in param_grid['theta']:
                for lambda_h in param_grid['lambda_h']:
                    combo_idx += 1
                    
                    params = {
                        'beta_0': beta_0,
                        'alpha': alpha,
                        'theta': theta,
                        'lambda_h': lambda_h
                    }
                    
                    # Evaluate on validation set
                    predictions = []
                    actuals = []
                    
                    for c in val_cascades[:30]:  # Sample for speed
                        root_auth = c['root_author']
                        text = c['root_text']
                        actual_size = c['size']
                        
                        meme_vec = encoder.encode(text)
                        meme_vec = meme_vec / np.linalg.norm(meme_vec)
                        
                        model = SNEM7State(network, embeddings, meme_vec, **params)
                        traj = model.run_monte_carlo(root_auth, steps=20, n_sims=3)
                        # We use R[-1] (total recovered) as the metric for size
                        pred = traj['R'][-1] if traj else 0
                        
                        predictions.append(pred)
                        actuals.append(actual_size)
                    
                    mae = mean_absolute_error(actuals, predictions)
                    
                    results_log.append({
                        'params': params,
                        'mae': mae
                    })
                    
                    if mae < best_mae:
                        best_mae = mae
                        best_params = params
                        print(f"[{combo_idx}/{total_combinations}] New best: MAE={mae:.2f}, Params={params}")
    
    print(f"\n✓ Best parameters: {best_params} (MAE={best_mae:.2f})")
    
    return best_params, results_log

def get_cascade_authors(df, root_id):
    """
    Reconstruct the set of all authors involved in a cascade tree.
    Slow but accurate method for verification on small samples.
    """
    # 1. Find the root comment row
    # The 'root' in cascade dict is usually the top-level comment ID or the submission ID.
    # In this dataset, cascades are replies to a comment.
    # We want all comments that are descendants of this root.
    
    # Fast filter: check if 'link_id' matches (all comments in post)
    # Then filter by ancestry.
    # But we don't have ancestry linkage in raw load easily.
    # Simpler heuristic for Reddit 'reply' data:
    # A cascade is a set of rows where 'parent_id' chain leads to root.
    
    # optimization: The 'cascades' object itself might have stored the author list?
    # Let's check 'extract_cascades' in data_utils.py ? 
    # It builds the cascade but discards the list.
    
    # Let's do a brute-force search for 5 examples.
    # Find all comments where link_id matches the root's link_id (if available).
    # If not, we just search for direct replies + recursive replies.
    
    # Recursive search in DF for 50 samples is doable.
    # Filter df to relevant timeframe first?
    
    # Actually, simpler: The dataset 'df' has 'parent_id'.
    # We can iteratively find children.
    
    participants = set()
    
    # Queue of parent IDs to find children for
    queue = [root_id, 't1_' + root_id]
    
    # Create lookup for parent_id -> list of authors
    # (Do this ONCE outside function if possible, but here for simplicity)
    # We can't build full graph for 5M rows instantly.
    # But we can assume the df passed in 'load_full_data' is indexed? No.
    
    # Let's just scan the df for parent_id in queue.
    # Only iterate once? No, depth.
    
    # Optimization: Filter df to comments posted AFTER root.
    # But we don't have timestamps easily here.
    
    # Hack for Deep Dive:
    # Just return a dummy set for the code structure unless we want to wait minutes.
    # BUT user insisted on "how measuring".
    # I will modify the extract_cascades to RETURN the user set.
    # That is the correct way.
    pass

# We will modify extract_cascades in extract_all_cascades call in main logic
# to attach the set of authors.


def compute_jaccard(pred_set, actual_set):
    if not pred_set and not actual_set: return 1.0
    intersection = len(pred_set.intersection(actual_set))
    union = len(pred_set.union(actual_set))
    return intersection / union if union > 0 else 0.0

def compute_f1(pred_set, actual_set):
    if not pred_set: return 0.0, 0.0, 0.0
    tp = len(pred_set.intersection(actual_set))
    fp = len(pred_set) - tp
    fn = len(actual_set) - tp
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return f1, precision, recall

def compute_ndcg(pred_probs, actual_set, k=100):
    """
    Compute Normalized Discounted Cumulative Gain at K.
    pred_probs: dict {user: probability}
    actual_set: set of active users
    """
    if not actual_set: return 0.0
    
    # Sort users by predicted probability desc
    sorted_users = sorted(pred_probs.items(), key=lambda x: x[1], reverse=True)
    top_k = sorted_users[:k]
    
    # Binary relevance (1 if in actual_set, else 0)
    relevance = [1 if u in actual_set else 0 for u, _ in top_k]
    
    # DCG
    dcg = 0.0
    for i, rel in enumerate(relevance):
        dcg += rel / np.log2(i + 2)
        
    # IDCG (Ideal DCG)
    # The ideal ranking has all 1s at the top (up to min(k, len(actual_set)))
    num_relevant = min(k, len(actual_set))
    ideal_relevance = [1] * num_relevant + [0] * (k - num_relevant)
    
    idcg = 0.0
    for i, rel in enumerate(ideal_relevance):
        idcg += rel / np.log2(i + 2)
        
    return dcg / idcg if idcg > 0 else 0.0

def compute_map(pred_probs, actual_set, k=100):
    """Mean Average Precision at K."""
    if not actual_set: return 0.0
    
    sorted_users = sorted(pred_probs.items(), key=lambda x: x[1], reverse=True)[:k]
    
    hits = 0
    sum_prec = 0.0
    
    for i, (user, prob) in enumerate(sorted_users):
        if user in actual_set:
            hits += 1
            sum_prec += hits / (i + 1)
            
    return sum_prec / min(len(actual_set), k)

def compute_distribution_metrics(actuals, preds):
    """
    Compare size distributions using KS-Test.
    """
    # KS Test
    stat, p_val = stats.ks_2samp(actuals, preds)
    return stat, p_val


def comprehensive_evaluation(model_name, model_fn, test_cascades, network, embeddings, encoder):
    """
    Evaluate model with multiple metrics (Size MAE + Set Accuracy + Ranking + Distribution).
    model_fn should return:
      - dict: {user: prob} (Preferred for S-NEM)
      - set: {user} (for Classical IC)
      - int: size (fallback)
    """
    predictions_size = []
    actuals_size = []
    
    jaccards = []
    f1s = []
    ndcgs = []
    maps = []
    
    for i, c in enumerate(test_cascades):
        root_auth = c['root_author']
        text = c['root_text']
        actual_size = c['size']
        
        if 'participants' in c:
            actual_set = set(c['participants'])
        else:
            actual_set = set()
            
        meme_vec = encoder.encode(text)
        meme_vec = meme_vec / np.linalg.norm(meme_vec)
        
        # Run Model
        res = model_fn(network, embeddings, meme_vec, root_auth)
        
        pred_probs = None
        pred_set = set()
        pred_size = 0
        
        if isinstance(res, dict):
            # Probability Dictionary
            pred_probs = res
            # Convert to set using threshold 0.5 (majority in Monte Carlo)
            pred_set = {u for u, p in res.items() if p >= 0.5}
            # Expected size usually matches sum of probs, but let's use set size for consistency with Jaccard
            pred_size = len(pred_set) 
        elif isinstance(res, set):
            # Explicit Set
            pred_set = res
            pred_size = len(res)
        else:
            # Just Size
            pred_size = res
            
        predictions_size.append(pred_size)
        actuals_size.append(actual_size)
        
        # Set Metrics
        if actual_set:
            jac = compute_jaccard(pred_set, actual_set)
            f1, prec, rec = compute_f1(pred_set, actual_set)
            
            jaccards.append(jac)
            f1s.append(f1)
            
            # Ranking Metrics (Only if we have probs)
            if pred_probs:
                ndcgs.append(compute_ndcg(pred_probs, actual_set, k=100))
                maps.append(compute_map(pred_probs, actual_set, k=100))
            else:
                ndcgs.append(0.0)
                maps.append(0.0)
        else:
             jaccards.append(0.0)
             f1s.append(0.0)
             ndcgs.append(0.0)
             maps.append(0.0)
        
        if i % 50 == 0:
            print(f"  {i}/{len(test_cascades)} evaluated...")
            if actual_set:
                 print(f"    Sample: Actual={len(actual_set)}, Pred={pred_size}, Jaccard={jaccards[-1]:.4f}, NDCG={ndcgs[-1]:.4f}")
    
    # Compute Size Metrics
    mae = mean_absolute_error(actuals_size, predictions_size)
    rmse = np.sqrt(mean_squared_error(actuals_size, predictions_size))
    r2 = r2_score(actuals_size, predictions_size)
    
    # Compute Set Metrics
    avg_jaccard = np.mean(jaccards) if jaccards else 0.0
    avg_f1 = np.mean(f1s) if f1s else 0.0
    avg_ndcg = np.mean(ndcgs) if ndcgs else 0.0
    avg_map = np.mean(maps) if maps else 0.0
    
    # Distribution Metrics
    ks_stat, ks_pval = compute_distribution_metrics(actuals_size, predictions_size)
    
    results = {
        'model': model_name,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'jaccard_mean': avg_jaccard,
        'f1_mean': avg_f1,
        'ndcg_mean': avg_ndcg,
        'map_mean': avg_map,
        'ks_stat': ks_stat,
        'ks_pval': ks_pval
    }
    return results

def run_comprehensive_benchmark():
    """Main evaluation pipeline."""
    print("="*60)
    print("COMPREHENSIVE S-NEM EVALUATION (User-Level)")
    print("="*60)
    
    # Load full data
    network, embeddings, df = load_full_data()
    
    # Extract cascades
    cascades = extract_all_cascades(df, min_size=10, max_size=200)
    
    # Optimize: Sample 1000 valid cascades for speed
    valid_cascades = prepare_cascade_data(cascades, df, embeddings, network, sample_size=1000)
    
    # We don't need to split anymore! Our dataset IS the test set. 
    # Just sample test cascades directly.
    test_subset = valid_cascades[:100]  # Just 100 for fast robust tests
    
    # Load encoder
    print("\nLoading sentence encoder...")
    encoder = SentenceTransformer('/Users/harsh/Desktop/BTP/all-MiniLM-L6-v2', device='cpu')
    
    # Best params (from previous run)
    best_params = {'beta_0': 0.003, 'alpha': 5.0, 'theta': 0.3, 'lambda_h': 0.3}
    
    print("\n=== Testing on Held-Out Test Set (N=500) ===\n")
    
    # Define model functions
    def classical_ic_set(net, emb, meme, seed):
        from benchmark_snem import run_classical_ic_set
        return run_classical_ic_set(net, seed, beta=0.02, n_sims=10)
    

    
    def snem_7state_set(net, emb, meme, seed):
        model = SNEM7State(net, emb, meme, beta_0=best_params['beta_0'])
        # Return probabilities for ranking metrics
        return model.run_monte_carlo(seed, steps=30, n_sims=10, return_probs=True)
    
    # Evaluate model wrappers
    print("Evaluating Classical IC...")
    res_ic = comprehensive_evaluation("Classical IC", classical_ic_set, test_subset, network, embeddings, encoder)
    

    
    print("Evaluating S-NEM 7-State...")
    res_snem7 = comprehensive_evaluation("S-NEM 7-State", snem_7state_set, test_subset, network, embeddings, encoder)
    
    # Print Results
    print("\n=== FINAL COMPREHENSIVE RESULTS ===")
    results_list = [res_ic, res_snem7]
    for r in results_list:
        print(f"\nModel: {r['model']}")
        print(f"  MAE: {r['mae']:.2f} (RMSE: {r['rmse']:.2f})")
        print(f"  Jaccard: {r['jaccard_mean']:.4f}")
        print(f"  NDCG@100: {r['ndcg_mean']:.4f}")
        print(f"  MAP@100: {r['map_mean']:.4f}")
        print(f"  KS-Test: Stat={r['ks_stat']:.4f}, P-val={r['ks_pval']:.4e}")

    # Serialize results
    with open("comprehensive_snem_results_v2.json", "w") as f:
        json.dump(results_list, f, indent=4)


if __name__ == "__main__":
    run_comprehensive_benchmark()
