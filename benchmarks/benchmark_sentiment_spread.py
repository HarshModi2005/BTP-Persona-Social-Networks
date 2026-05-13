"""
Benchmark 7: Sentiment / Controversy Spread
============================================
Compare Topology-based vs Persona-based models for predicting how
NEGATIVE (controversial/backlash) cascades spread differently from
POSITIVE (hype/excitement) cascades.

Key Insight:
  Classical topology models use the same propagation probability for
  all content. S-NEM's content-dependent recovery (γ_i) and persona
  resonance (ψ_i) mean that 'controversial' content drives higher
  recovery in misaligned users and deeper engagement in aligned users,
  creating different cascade shapes than purely positive content.

Ground Truth:
  - Sentiment of each cascade root comment (via VADER)
  - Actual cascade sizes and participant sets from test data

Metrics:
  - MAE: Size prediction accuracy (positive vs negative cascades)
  - Sentiment MAE Ratio: How much worse topology is on controversy
  - F1 / Precision / Recall: Participant prediction
  - Negative Cascade F1 Gap: Topology_F1 - Persona_F1 on negative cascades
"""

import os
import json
import random
import re
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Set
from sklearn.metrics import mean_absolute_error, f1_score
import argparse

import sys; sys.path.append('..'); from data_utils import (
    load_network, load_embeddings, cosine_similarity, extract_cascades
)

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    HAS_VADER = True
except ImportError:
    HAS_VADER = False
    print("Warning: vaderSentiment not installed. Using heuristic scoring.")


# ============================================================
# Sentiment Classification
# ============================================================

def classify_sentiment(text: str, analyzer=None) -> Tuple[float, str]:
    """
    Classify text sentiment. Returns (compound_score, label).
    label in {'positive', 'neutral', 'negative'}
    """
    if analyzer is not None:
        scores = analyzer.polarity_scores(str(text))
        compound = scores['compound']
    else:
        # Heuristic: count positive/negative words
        text_lower = str(text).lower()
        pos_words = ['great', 'love', 'amazing', 'awesome', 'excellent', 'best',
                     'fantastic', 'wonderful', 'brilliant', 'perfect']
        neg_words = ['hate', 'awful', 'terrible', 'worst', 'disappointing', 'bad',
                     'horrible', 'pathetic', 'garbage', 'disgusting', 'ruined', 'destroyed']
        pos_count = sum(1 for w in pos_words if w in text_lower)
        neg_count = sum(1 for w in neg_words if w in text_lower)
        compound = (pos_count - neg_count) / max(1, pos_count + neg_count)
        compound = max(-1.0, min(1.0, compound * 2))

    if compound >= 0.05:
        label = 'positive'
    elif compound <= -0.05:
        label = 'negative'
    else:
        label = 'neutral'

    return compound, label


# ============================================================
# Cascade Simulators
# ============================================================

def simulate_ic_standard(
    network: Dict[str, List[str]],
    seed: str,
    propagation_prob: float = 0.1,
    n_simulations: int = 50,
    max_steps: int = 10,
) -> Tuple[float, Set[str]]:
    """Standard IC model - same probability for all content (Topology baseline)."""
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


def simulate_persona_sentiment(
    network: Dict[str, List[str]],
    embeddings: Dict[str, np.ndarray],
    seed: str,
    meme_vector: np.ndarray,
    sentiment_score: float,
    base_prob: float = 0.04,
    homophily_weight: float = 0.15,
    controversy_boost: float = 0.1,
    n_simulations: int = 50,
    max_steps: int = 10,
) -> Tuple[float, Set[str]]:
    """
    Persona-aware cascade with sentiment-aware propagation.

    For negative/controversial content:
    - Highly aligned users (fans of the topic) get a CONTROVERSY BOOST:
      they are more likely to share outrage content.
    - Misaligned users have LOWER probability: they ignore/recover fast.

    This models the empirical observation that backlash cascades are
    concentrated among core fans, not distributed broadly.

    p(j->i) = base_prob * psi_j * psi_i * phi_ji
              + controversy_boost * |sentiment| * psi_j * psi_i   (if negative)
    """
    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    is_negative = sentiment_score < -0.05
    abs_sentiment = abs(sentiment_score)

    psi_cache = {}

    def psi(user):
        if user in psi_cache:
            return psi_cache[user]
        vec = embeddings.get(user)
        if vec is None:
            val = 0.1
        else:
            sim = cosine_similarity(vec, meme_vector)
            val = sigmoid(5.0 * (sim - 0.2))
        psi_cache[user] = val
        return val

    participant_counts = defaultdict(int)
    total_size = 0

    for _ in range(n_simulations):
        activated = {seed}
        newly_activated = {seed}

        for _ in range(max_steps):
            next_wave = set()
            for u in newly_activated:
                psi_u = psi(u)
                u_vec = embeddings.get(u, np.zeros(384))

                for v in network.get(u, []):
                    if v in activated:
                        continue
                    psi_v = psi(v)
                    v_vec = embeddings.get(v, np.zeros(384))
                    phi = 1.0 + homophily_weight * max(0.0, cosine_similarity(u_vec, v_vec))

                    prob = base_prob * psi_u * psi_v * phi
                    if is_negative:
                        # Controversy amplifies spread among engaged users
                        prob += controversy_boost * abs_sentiment * psi_u * psi_v
                    prob = min(prob, 0.6)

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


def simulate_lt_threshold(
    network: Dict[str, List[str]],
    embeddings: Dict[str, np.ndarray],
    seed: str,
    meme_vector: np.ndarray,
    base_threshold: float = 0.15,
    semantic_sensitivity: float = 0.10,
    n_simulations: int = 50,
    max_steps: int = 10,
) -> Tuple[float, Set[str]]:
    """
    Persona-adjusted Linear Threshold (Complex Contagion).
    Users who align with the topic have a lower adoption threshold.
    Validated against Section 10 of main.tex.
    """
    participant_counts = defaultdict(int)
    total_size = 0

    # Pre-compute topic similarities
    topic_sims = {}
    for u, vec in embeddings.items():
        topic_sims[u] = cosine_similarity(vec, meme_vector)

    # Build reverse adjacency once
    reverse_adj = defaultdict(list)
    for u, neighbors in network.items():
        for v in neighbors:
            reverse_adj[v].append(u)

    for _ in range(n_simulations):
        activated = {seed}
        candidates = set()
        for v in network.get(seed, []):
            if v != seed:
                candidates.add(v)

        changed = True
        steps = 0
        while changed and steps < max_steps:
            changed = False
            steps += 1
            next_activated = set()

            for v in list(candidates):
                if v in activated:
                    continue
                influencers = reverse_adj.get(v, [])
                if not influencers:
                    continue

                active_count = sum(1 for u in influencers if u in activated)
                fraction = active_count / len(influencers)

                sim = topic_sims.get(v, 0.0)
                threshold = base_threshold - (sim * semantic_sensitivity)
                threshold = max(0.01, threshold)

                if fraction >= threshold:
                    next_activated.add(v)
                    changed = True

            if next_activated:
                activated.update(next_activated)
                for u in next_activated:
                    candidates.discard(u)
                    for v in network.get(u, []):
                        if v not in activated:
                            candidates.add(v)

        total_size += len(activated)
        for u in activated:
            participant_counts[u] += 1

    avg_size = total_size / n_simulations
    likely = {u for u, c in participant_counts.items() if c > n_simulations * 0.5}
    return avg_size, likely


# ============================================================
# Main Benchmark
# ============================================================

def run_sentiment_spread_benchmark(
    n_cascades: int = 200,
    n_simulations: int = 30,
    topic: str = "Game of Thrones lore and fan theories",
    seed: int = 42,
    limit: int = None,
) -> Dict:
    """
    Run the Sentiment / Controversy Spread benchmark.
    """
    random.seed(seed)
    np.random.seed(seed)

    print("=" * 60)
    print("BENCHMARK 7: Sentiment / Controversy Spread")
    print("=" * 60)

    # ---- 1. Load data ----
    print("\n[1/5] Loading network and embeddings...")
    network = load_network('reply')
    embeddings = load_embeddings(as_matrix=False)

    # ---- 2. Extract cascades with sentiment labels ----
    print("\n[2/5] Extracting and labelling cascades from UNSEEN test set...")
    import pandas as pd

    if limit:
        df = pd.read_csv('../datasets/fandom_test_may2015.csv',
                         usecols=['id', 'parent_id', 'author', 'body', 'score'],
                         nrows=limit)
    else:
        df = pd.read_csv('../datasets/fandom_test_may2015.csv',
                         usecols=['id', 'parent_id', 'author', 'body', 'score'])

    print("   Running VADER sentiment analysis on root comments...")
    analyzer = SentimentIntensityAnalyzer() if HAS_VADER else None

    # Build id->body map for sentiment scoring
    has_prefix = str(df.iloc[0]['id']).startswith('t1_')
    id_to_body = {}
    for _, row in df.iterrows():
        cid = str(row['id'])
        full_cid = cid if has_prefix else f"t1_{cid}"
        id_to_body[full_cid] = str(row.get('body', ''))

    cascades = extract_cascades(df, min_size=5)
    print(f"   Total cascades: {len(cascades)}")

    # Attach sentiment labels
    labelled = []
    for c in cascades:
        root_id = c['root']
        body = id_to_body.get(root_id, '')
        compound, label = classify_sentiment(body, analyzer)
        c['sentiment_score'] = compound
        c['sentiment_label'] = label
        labelled.append(c)

    # Filter to roots in network+embeddings
    valid = [c for c in labelled
             if c['root_author'] in network and c['root_author'] in embeddings
             and c['root_author'] != '[deleted]']

    pos_cascades = [c for c in valid if c['sentiment_label'] == 'positive']
    neg_cascades = [c for c in valid if c['sentiment_label'] == 'negative']
    neu_cascades = [c for c in valid if c['sentiment_label'] == 'neutral']

    print(f"   Pos: {len(pos_cascades)} | Neg: {len(neg_cascades)} | Neutral: {len(neu_cascades)}")

    # Sample balanced sets
    n_per_class = min(n_cascades // 3, len(pos_cascades), len(neg_cascades), len(neu_cascades))
    if n_per_class < 5:
        print("   Warning: too few labelled cascades. Lowering n_per_class to 5.")
        n_per_class = 5

    test_pos = random.sample(pos_cascades, min(n_per_class, len(pos_cascades)))
    test_neg = random.sample(neg_cascades, min(n_per_class, len(neg_cascades)))
    test_neu = random.sample(neu_cascades, min(n_per_class, len(neu_cascades)))
    all_test = test_pos + test_neg + test_neu
    print(f"   Evaluating: {len(test_pos)} pos + {len(test_neg)} neg + {len(test_neu)} neutral")

    # ---- 3. Encode topic vector ----
    print("\n[3/5] Encoding topic vector...")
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

    # ---- 4. Run models ----
    print(f"\n[4/5] Evaluating on {len(all_test)} cascades ({n_simulations} sims each)...")

    models = {
        'IC Topology': lambda c: simulate_ic_standard(
            network, c['root_author'], n_simulations=n_simulations),
        'LT Persona (Complex Contagion)': lambda c: simulate_lt_threshold(
            network, embeddings, c['root_author'], meme_vec, n_simulations=n_simulations),
        'Persona + Sentiment (S-NEM)': lambda c: simulate_persona_sentiment(
            network, embeddings, c['root_author'], meme_vec,
            c['sentiment_score'], n_simulations=n_simulations),
    }

    # Per-model per-class buckets
    results_by_class = {name: {cls: {'pred_sizes': [], 'actual_sizes': [], 'f1s': []}
                                for cls in ['positive', 'negative', 'neutral']}
                        for name in models}

    for idx_c, cascade in enumerate(all_test):
        if (idx_c + 1) % 50 == 0:
            print(f"   Progress: {idx_c + 1}/{len(all_test)}")

        root = cascade['root_author']
        actual_size = cascade['size']
        actual_participants = set(cascade['participants'])
        cls = cascade['sentiment_label']

        for name, predict_fn in models.items():
            pred_size, pred_participants = predict_fn(cascade)

            results_by_class[name][cls]['pred_sizes'].append(pred_size)
            results_by_class[name][cls]['actual_sizes'].append(actual_size)

            if actual_participants:
                universe = actual_participants | pred_participants
                y_true = [1 if u in actual_participants else 0 for u in universe]
                y_pred = [1 if u in pred_participants else 0 for u in universe]
                if sum(y_pred) > 0:
                    f1 = f1_score(y_true, y_pred, zero_division=0)
                else:
                    f1 = 0.0
                results_by_class[name][cls]['f1s'].append(f1)

    # ---- 5. Aggregate ----
    print("\n[5/5] Aggregating results...")

    final_results = {}
    for name in models:
        entry = {}
        for cls in ['positive', 'negative', 'neutral']:
            bucket = results_by_class[name][cls]
            if bucket['pred_sizes']:
                mae = mean_absolute_error(bucket['actual_sizes'], bucket['pred_sizes'])
                avg_f1 = float(np.mean(bucket['f1s'])) if bucket['f1s'] else 0.0
                entry[f'{cls}_MAE'] = mae
                entry[f'{cls}_F1'] = avg_f1
        # Overall
        all_pred = []
        all_actual = []
        all_f1 = []
        for cls in ['positive', 'negative', 'neutral']:
            all_pred.extend(results_by_class[name][cls]['pred_sizes'])
            all_actual.extend(results_by_class[name][cls]['actual_sizes'])
            all_f1.extend(results_by_class[name][cls]['f1s'])
        entry['Overall_MAE'] = mean_absolute_error(all_actual, all_pred) if all_actual else 0.0
        entry['Overall_F1'] = float(np.mean(all_f1)) if all_f1 else 0.0
        final_results[name] = entry

    # ---- Summary ----
    print("\n" + "=" * 80)
    print("SUMMARY: Sentiment Spread Results")
    print("=" * 80)
    print(f"{'Model':<35} {'Overall MAE':>12} {'Neg MAE':>10} {'Pos MAE':>10} {'Overall F1':>11}")
    print("-" * 80)
    for name, m in sorted(final_results.items(), key=lambda x: x[1].get('Overall_MAE', 9999)):
        neg_mae = m.get('negative_MAE', 0.0)
        pos_mae = m.get('positive_MAE', 0.0)
        print(f"{name:<35} {m['Overall_MAE']:>12.2f} {neg_mae:>10.2f} {pos_mae:>10.2f} {m['Overall_F1']:>11.4f}")

    # Key Insight: Topology F1 gap on negative cascades
    print("\n[KEY INSIGHT - Negative Cascade F1 Comparison]")
    for name, m in final_results.items():
        neg_f1 = m.get('negative_F1', 0.0)
        pos_f1 = m.get('positive_F1', 0.0)
        print(f"  {name}: Neg F1={neg_f1:.4f}, Pos F1={pos_f1:.4f}  "
              f"(gap={pos_f1 - neg_f1:+.4f})")

    topo_neg = final_results.get('IC Topology', {}).get('negative_F1', None)
    snem_neg = final_results.get('Persona + Sentiment (S-NEM)', {}).get('negative_F1', None)
    if topo_neg is not None and snem_neg is not None:
        improvement = (snem_neg - topo_neg) / max(topo_neg, 1e-9) * 100
        print(f"\nS-NEM improves Negative Cascade F1 over Topology by {improvement:+.1f}%")

    return final_results


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sentiment Spread Benchmark")
    parser.add_argument('--n-cascades', type=int, default=200,
                        help='Total cascades to evaluate (balanced across sentiment classes)')
    parser.add_argument('--n-sims', type=int, default=30,
                        help='Monte Carlo simulations per prediction')
    parser.add_argument('--topic', type=str, default="Game of Thrones lore and fan theories")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: load only first 1M rows')

    args = parser.parse_args()
    limit = 1_000_000 if args.quick else None

    results = run_sentiment_spread_benchmark(
        n_cascades=args.n_cascades,
        n_simulations=args.n_sims,
        topic=args.topic,
        seed=args.seed,
        limit=limit,
    )

    output_file = 'benchmark_results_sentiment_spread.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_file}")
