"""
Benchmark 6: Cross-Community Contagion
========================================
Compare Topology-based vs Persona-based models for predicting
information spread ACROSS subreddit (fandom) boundaries.

Key Insight:
  Classical topology models treat bridge-users as equally likely to
  cross-post anything. The Persona model (via the Double Resonance Gate)
  predicts that only semantically compatible content crosses fandom
  boundaries. This benchmark validates that claim against real data.

Ground Truth: Real cascades in the TEST set that span >= 2 subreddits.
Metrics:
  - Cross-community Reach Accuracy (did a cascade breach fandom B?)
  - Participant F1 (who in fandom B actually joined?)
  - False Positive Rate (how often topology over-predicts cross-spread?)
"""

import os
import json
import random
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Set
from sklearn.metrics import f1_score, precision_score, recall_score
import argparse

import sys; sys.path.append('..'); from data_utils import (
    load_network, load_embeddings, cosine_similarity, extract_cascades
)


# ============================================================
# Cross-Community Spread Simulators
# ============================================================

def simulate_ic_cross_community(
    network: Dict[str, List[str]],
    seed: str,
    propagation_prob: float = 0.1,
    n_simulations: int = 50,
    max_steps: int = 15,
) -> Tuple[float, Set[str]]:
    """
    Standard IC model (Topology).
    Returns (expected_cascade_size, likely_participants).
    """
    participant_counts = defaultdict(int)
    total_size = 0

    for _ in range(n_simulations):
        activated = {seed}
        newly_activated = {seed}

        for _ in range(max_steps):
            next_wave = set()
            for u in newly_activated:
                for v in network.get(u, []):
                    if v not in activated and random.random() < propagation_prob:
                        next_wave.add(v)
            if not next_wave:
                break
            activated.update(next_wave)
            newly_activated = next_wave

        total_size += len(activated)
        for u in activated:
            participant_counts[u] += 1

    avg_size = total_size / n_simulations
    likely = {u for u, c in participant_counts.items() if c > n_simulations * 0.5}
    return avg_size, likely


def simulate_persona_cross_community(
    network: Dict[str, List[str]],
    embeddings: Dict[str, np.ndarray],
    seed: str,
    meme_vector: np.ndarray,
    base_prob: float = 0.03,
    homophily_weight: float = 0.15,
    resonance_threshold: float = 0.1,
    n_simulations: int = 50,
    max_steps: int = 15,
) -> Tuple[float, Set[str]]:
    """
    Persona-aware IC model with Double Resonance Gate.

    Transmission probability from j -> i:
      p = base_prob * psi_j * psi_i * (1 + homophily * cos(u_j, u_i))

    where psi_i = sigmoid(5 * (cos(u_i, meme) - 0.2))

    This suppresses cross-community spread unless the target user's
    persona actually aligns with the content's topic.
    """
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def psi(user):
        vec = embeddings.get(user)
        if vec is None:
            return 0.1
        sim = cosine_similarity(vec, meme_vector)
        return sigmoid(5.0 * (sim - 0.2))

    participant_counts = defaultdict(int)
    total_size = 0

    # Pre-compute resonance for known users (speed optimisation)
    psi_cache = {}

    for _ in range(n_simulations):
        activated = {seed}
        newly_activated = {seed}

        for _ in range(max_steps):
            next_wave = set()
            for u in newly_activated:
                psi_u = psi_cache.setdefault(u, psi(u))
                u_vec = embeddings.get(u, np.zeros(384))

                for v in network.get(u, []):
                    if v in activated:
                        continue
                    psi_v = psi_cache.setdefault(v, psi(v))
                    v_vec = embeddings.get(v, np.zeros(384))
                    homophily = 1.0 + homophily_weight * max(0.0, cosine_similarity(u_vec, v_vec))
                    prob = base_prob * psi_u * psi_v * homophily
                    prob = min(prob, 0.5)

                    if random.random() < prob:
                        next_wave.add(v)

            if not next_wave:
                break
            activated.update(next_wave)
            newly_activated = next_wave

        total_size += len(activated)
        for u in activated:
            participant_counts[u] += 1

    avg_size = total_size / n_simulations
    likely = {u for u, c in participant_counts.items() if c > n_simulations * 0.5}
    return avg_size, likely


def simulate_homophily_only(
    network: Dict[str, List[str]],
    embeddings: Dict[str, np.ndarray],
    seed: str,
    base_prob: float = 0.05,
    homophily_weight: float = 0.2,
    n_simulations: int = 50,
    max_steps: int = 15,
) -> Tuple[float, Set[str]]:
    """
    Homophily-only IC model (no meme/topic vector).
    Spread probability proportional to sender-receiver similarity only.
    This is the 'Persona without topic resonance' baseline.
    """
    participant_counts = defaultdict(int)
    total_size = 0

    for _ in range(n_simulations):
        activated = {seed}
        newly_activated = {seed}

        for _ in range(max_steps):
            next_wave = set()
            for u in newly_activated:
                u_vec = embeddings.get(u, np.zeros(384))
                for v in network.get(u, []):
                    if v in activated:
                        continue
                    v_vec = embeddings.get(v, np.zeros(384))
                    sim = cosine_similarity(u_vec, v_vec)
                    prob = base_prob + homophily_weight * max(0.0, sim)
                    prob = min(prob, 0.5)
                    if random.random() < prob:
                        next_wave.add(v)
            if not next_wave:
                break
            activated.update(next_wave)
            newly_activated = next_wave

        total_size += len(activated)
        for u in activated:
            participant_counts[u] += 1

    avg_size = total_size / n_simulations
    likely = {u for u, c in participant_counts.items() if c > n_simulations * 0.5}
    return avg_size, likely


# ============================================================
# Cross-Community Ground Truth Extraction
# ============================================================

def extract_cross_community_cascades(
    df,
    min_size: int = 5,
    min_communities: int = 2,
) -> List[Dict]:
    """
    Extract cascades that span multiple subreddits.

    Each record has:
      - root_author, root_subreddit
      - participants per subreddit {sub: [users]}
      - all_participants (set)
      - size
    """
    import pandas as pd

    df = df[df['author'] != '[deleted]'].copy()

    # Build comment -> (subreddit, author, parent_id) map
    example_id = str(df.iloc[0]['id'])
    has_prefix = example_id.startswith('t1_')

    id_to_meta = {}
    for _, row in df.iterrows():
        cid = str(row['id'])
        full_cid = cid if has_prefix else f"t1_{cid}"
        id_to_meta[full_cid] = {
            'author': row['author'],
            'parent_id': str(row['parent_id']) if pandas_notna(row['parent_id']) else '',
            'subreddit': row.get('subreddit', 'unknown'),
        }

    # Build parent->children map
    children_of = defaultdict(list)
    for cid, meta in id_to_meta.items():
        children_of[meta['parent_id']].append(cid)

    # Find roots
    all_ids = set(id_to_meta.keys())
    roots = [cid for cid, meta in id_to_meta.items()
             if meta['parent_id'].startswith('t3_') or meta['parent_id'] not in all_ids]

    cascades = []
    for root in roots:
        # BFS
        visited = {root}
        queue = [root]
        nodes = [root]
        while queue:
            cur = queue.pop(0)
            for child in children_of.get(cur, []):
                if child not in visited:
                    visited.add(child)
                    nodes.append(child)
                    queue.append(child)

        if len(nodes) < min_size:
            continue

        # Build per-subreddit participant lists
        sub_participants = defaultdict(set)
        for n in nodes:
            meta = id_to_meta.get(n, {})
            author = meta.get('author', '[deleted]')
            sub = meta.get('subreddit', 'unknown')
            if author != '[deleted]':
                sub_participants[sub].add(author)

        if len(sub_participants) < min_communities:
            continue

        root_meta = id_to_meta.get(root, {})
        all_participants = set()
        for users in sub_participants.values():
            all_participants.update(users)

        cascades.append({
            'root': root,
            'root_author': root_meta.get('author', '[deleted]'),
            'root_subreddit': root_meta.get('subreddit', 'unknown'),
            'sub_participants': {k: list(v) for k, v in sub_participants.items()},
            'all_participants': list(all_participants),
            'size': len(nodes),
            'n_communities': len(sub_participants),
        })

    return cascades


def pandas_notna(val):
    """Pandas NA check without importing pandas globally here."""
    try:
        import pandas as pd
        return pd.notna(val)
    except Exception:
        return val is not None and val == val


# ============================================================
# Main Benchmark
# ============================================================

def run_cross_community_benchmark(
    n_cascades: int = 150,
    n_simulations: int = 30,
    topic: str = "Game of Thrones lore and fan theories",
    seed: int = 42,
    limit: int = None,
) -> Dict:
    """
    Run the Cross-Community Contagion benchmark.

    Returns dict with per-model metrics.
    """
    random.seed(seed)
    np.random.seed(seed)

    print("=" * 60)
    print("BENCHMARK 6: Cross-Community Contagion")
    print("=" * 60)

    # ---- 1. Load data ----
    print("\n[1/5] Loading network and embeddings...")
    network = load_network('reply')
    embeddings = load_embeddings(as_matrix=False)
    print(f"   Network: {len(network)} users | Embeddings: {len(embeddings)} users")

    # ---- 2. Extract cross-community cascades from test set ----
    print("\n[2/5] Extracting cross-community cascades from UNSEEN test set...")
    import pandas as pd
    if limit:
        df = pd.read_csv('../datasets/fandom_test_may2015.csv',
                         usecols=['id', 'parent_id', 'author', 'subreddit'],
                         nrows=limit)
    else:
        df = pd.read_csv('../datasets/fandom_test_may2015.csv',
                         usecols=['id', 'parent_id', 'author', 'subreddit'])

    cross_cascades = extract_cross_community_cascades(df, min_size=5, min_communities=2)
    print(f"   Found {len(cross_cascades)} cross-community cascades")

    # Filter to roots we can score
    valid = [c for c in cross_cascades
             if c['root_author'] in network and c['root_author'] in embeddings
             and c['root_author'] != '[deleted]']
    print(f"   Valid (root in network+embeddings): {len(valid)}")

    if len(valid) < n_cascades:
        print(f"   Warning: only {len(valid)} valid cascades, using all")
        n_cascades = len(valid)

    if n_cascades == 0:
        print("ERROR: No valid cross-community cascades found.")
        return {}

    test_cascades = random.sample(valid, n_cascades)

    # ---- 3. Build user->primary subreddit map from train data (no look-ahead) ----
    print("\n[3/5] Building user->subreddit map from TRAIN data...")
    train_df = pd.read_csv('../datasets/fandom_train_may2015.csv',
                           usecols=['author', 'subreddit'])
    train_df = train_df[train_df['author'] != '[deleted]']
    user_sub = (train_df.groupby(['author', 'subreddit'])
                .size().reset_index(name='cnt'))
    idx = user_sub.groupby('author')['cnt'].idxmax()
    primary_sub = dict(zip(user_sub.loc[idx, 'author'], user_sub.loc[idx, 'subreddit']))
    print(f"   Known primary subreddits: {len(primary_sub)}")

    # ---- 4. Encode topic vector ----
    print("\n[4/5] Encoding topic vector...")
    model_path = '/Users/harsh/Desktop/BTP/all-MiniLM-L6-v2'
    try:
        from sentence_transformers import SentenceTransformer
        st_model = SentenceTransformer(model_path, device='cpu')
        meme_vec = st_model.encode(topic)
        meme_vec = meme_vec / (np.linalg.norm(meme_vec) + 1e-10)
        print(f"   Topic: '{topic}'")
    except Exception as e:
        print(f"   Warning: Could not encode topic ({e}). Using zero vector.")
        meme_vec = np.zeros(384)

    # ---- 5. Evaluate models ----
    print(f"\n[5/5] Evaluating {n_cascades} cross-community cascades ({n_simulations} sims each)...")

    models = {
        'IC (Topology)': lambda root: simulate_ic_cross_community(
            network, root, propagation_prob=0.1, n_simulations=n_simulations),
        'Homophily Only': lambda root: simulate_homophily_only(
            network, embeddings, root, n_simulations=n_simulations),
        'Persona + Topic (S-NEM)': lambda root: simulate_persona_cross_community(
            network, embeddings, root, meme_vec, n_simulations=n_simulations),
    }

    records = {name: {
        'predicted_sizes': [], 'actual_sizes': [],
        'participant_f1': [], 'participant_precision': [], 'participant_recall': [],
        'cross_breach_predicted': [], 'cross_breach_actual': [],
        'false_positive_rates': [],
    } for name in models}

    for idx_c, cascade in enumerate(test_cascades):
        if (idx_c + 1) % 50 == 0:
            print(f"   Progress: {idx_c + 1}/{n_cascades}")

        root = cascade['root_author']
        root_sub = cascade['root_subreddit']
        actual_all = set(cascade['all_participants'])
        actual_size = cascade['size']

        # Cross-community ground truth:
        # Which users in OTHER subreddits (not root_sub) participated?
        actual_cross_users = set()
        for sub, users in cascade['sub_participants'].items():
            if sub != root_sub:
                actual_cross_users.update(users)

        did_breach = len(actual_cross_users) > 0

        for name, predict_fn in models.items():
            pred_size, pred_participants = predict_fn(root)

            # Predicted cross-community participants:
            # users whose primary subreddit differs from root_sub
            pred_cross = {u for u in pred_participants
                          if primary_sub.get(u, root_sub) != root_sub}

            records[name]['predicted_sizes'].append(pred_size)
            records[name]['actual_sizes'].append(actual_size)
            records[name]['cross_breach_predicted'].append(len(pred_cross) > 0)
            records[name]['cross_breach_actual'].append(did_breach)

            # Participant F1 across all communities
            if actual_all:
                universe = actual_all | pred_participants
                y_true = [1 if u in actual_all else 0 for u in universe]
                y_pred = [1 if u in pred_participants else 0 for u in universe]
                if sum(y_pred) > 0:
                    f1 = f1_score(y_true, y_pred, zero_division=0)
                    prec = precision_score(y_true, y_pred, zero_division=0)
                    rec = recall_score(y_true, y_pred, zero_division=0)
                else:
                    f1 = prec = rec = 0.0
                records[name]['participant_f1'].append(f1)
                records[name]['participant_precision'].append(prec)
                records[name]['participant_recall'].append(rec)

            # False positive rate for cross-community prediction
            if not did_breach and len(pred_cross) > 0:
                records[name]['false_positive_rates'].append(1)
            elif not did_breach:
                records[name]['false_positive_rates'].append(0)

    # ---- Aggregate ----
    from sklearn.metrics import mean_absolute_error, accuracy_score
    final_results = {}

    for name, data in records.items():
        mae = mean_absolute_error(data['actual_sizes'], data['predicted_sizes'])

        breach_acc = accuracy_score(
            data['cross_breach_actual'], data['cross_breach_predicted']
        ) if data['cross_breach_actual'] else 0.0

        fp_rate = (np.mean(data['false_positive_rates'])
                   if data['false_positive_rates'] else 0.0)

        final_results[name] = {
            'MAE': mae,
            'Avg_F1': float(np.mean(data['participant_f1'])) if data['participant_f1'] else 0.0,
            'Avg_Precision': float(np.mean(data['participant_precision'])) if data['participant_precision'] else 0.0,
            'Avg_Recall': float(np.mean(data['participant_recall'])) if data['participant_recall'] else 0.0,
            'Cross_Breach_Accuracy': breach_acc,
            'False_Positive_Rate': fp_rate,
        }

    # ---- Summary ----
    print("\n" + "=" * 75)
    print("SUMMARY: Cross-Community Contagion Results")
    print("=" * 75)
    print(f"{'Model':<30} {'MAE':>8} {'F1':>8} {'Prec':>8} {'Rec':>8} {'BreachAcc':>10} {'FPR':>7}")
    print("-" * 75)

    for name, m in sorted(final_results.items(), key=lambda x: -x[1]['Avg_F1']):
        print(f"{name:<30} {m['MAE']:>8.2f} {m['Avg_F1']:>8.4f} "
              f"{m['Avg_Precision']:>8.4f} {m['Avg_Recall']:>8.4f} "
              f"{m['Cross_Breach_Accuracy']:>10.4f} {m['False_Positive_Rate']:>7.4f}")

    best_f1 = max(final_results.items(), key=lambda x: x[1]['Avg_F1'])
    best_breach = max(final_results.items(), key=lambda x: x[1]['Cross_Breach_Accuracy'])
    lowest_fpr = min(final_results.items(), key=lambda x: x[1]['False_Positive_Rate'])

    print("\n" + "-" * 75)
    print(f"Best Participant F1:        {best_f1[0]} ({best_f1[1]['Avg_F1']:.4f})")
    print(f"Best Breach Accuracy:       {best_breach[0]} ({best_breach[1]['Cross_Breach_Accuracy']:.4f})")
    print(f"Lowest False Positive Rate: {lowest_fpr[0]} ({lowest_fpr[1]['False_Positive_Rate']:.4f})")

    topo_fpr = final_results.get('IC (Topology)', {}).get('False_Positive_Rate', None)
    snem_fpr = final_results.get('Persona + Topic (S-NEM)', {}).get('False_Positive_Rate', None)
    if topo_fpr is not None and snem_fpr is not None and topo_fpr > 0:
        reduction = (topo_fpr - snem_fpr) / topo_fpr * 100
        print(f"\nS-NEM reduces false-positive cross-spread by {reduction:+.1f}% vs Topology IC")

    return final_results


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-Community Contagion Benchmark")
    parser.add_argument('--n-cascades', type=int, default=150,
                        help='Number of cross-community cascades to evaluate')
    parser.add_argument('--n-sims', type=int, default=30,
                        help='Monte Carlo simulations per prediction')
    parser.add_argument('--topic', type=str, default="Game of Thrones lore and fan theories",
                        help='Topic for S-NEM resonance')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: load only first 1M rows of test CSV')

    args = parser.parse_args()
    limit = 1_000_000 if args.quick else None

    results = run_cross_community_benchmark(
        n_cascades=args.n_cascades,
        n_simulations=args.n_sims,
        topic=args.topic,
        seed=args.seed,
        limit=limit,
    )

    output_file = 'benchmark_results_cross_community.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")
