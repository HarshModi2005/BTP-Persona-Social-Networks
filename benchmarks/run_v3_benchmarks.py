"""
S-NEM v3 Benchmark Runner
==========================
Runs S-NEM v3 (improved) alongside topology baselines and old persona methods
for direct comparison.  Produces JSON + markdown report.

Benchmarks included:
  1. Cascade Prediction   — S-NEM v3 MC vs IC/LT/old-Persona-IC
  2. Sentiment Spread     — S-NEM v3 (with controversy homophily) vs IC/old-SNEM
  3. Influence Maximization — S-NEM v3 propagation evaluation
  4. Link Prediction      — learned hybrid (logistic regression on multi-feature)
  5. Community Detection  — PCA + K-Means on embeddings

Uses --quick for smaller sample sizes.
"""

import os, sys, json, time, random, argparse
import numpy as np
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple, Set
from sklearn.metrics import (
    mean_absolute_error, f1_score, roc_auc_score,
    normalized_mutual_info_score, precision_score,
)

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

sys.path.insert(0, '..')
sys.path.insert(0, '../core')

from data_utils import (
    load_network, load_embeddings, load_raw_comments,
    extract_cascades, sample_users, cosine_similarity,
)
from simulate_semantic_epidemic_v3 import SNEM7State


# ====================================================================
# Helpers
# ====================================================================

def encode_topic(topic: str, model_path: str = '/Users/harsh/Desktop/BTP/all-MiniLM-L6-v2'):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_path, device='cpu')
    vec = model.encode(topic)
    return vec / (np.linalg.norm(vec) + 1e-10)


def _f1_sets(actual: Set[str], predicted: Set[str]) -> float:
    if not predicted and not actual:
        return 1.0
    universe = actual | predicted
    y_true = [1 if u in actual else 0 for u in universe]
    y_pred = [1 if u in predicted else 0 for u in universe]
    if sum(y_pred) == 0:
        return 0.0
    return f1_score(y_true, y_pred, zero_division=0)


# ====================================================================
# 1.  Cascade Prediction  (S-NEM v3 vs baselines)
# ====================================================================

def _ic_baseline(network, seed, prob=0.1, sims=50, steps=10):
    total, counts = 0, defaultdict(int)
    for _ in range(sims):
        act = {seed}; wave = {seed}
        for _ in range(steps):
            nxt = set()
            for u in wave:
                for v in network.get(u, []):
                    if v not in act and random.random() < prob:
                        nxt.add(v)
            if not nxt: break
            act.update(nxt); wave = nxt
        total += len(act)
        for u in act: counts[u] += 1
    return total / sims, {u for u, c in counts.items() if c > sims / 2}


def _lt_baseline(network, seed, threshold=0.15, sims=50, steps=10):
    reverse_adj = defaultdict(list)
    for u, nbrs in network.items():
        for v in nbrs:
            reverse_adj[v].append(u)

    total, counts = 0, defaultdict(int)
    for _ in range(sims):
        act = {seed}; changed = True; s = 0
        while changed and s < steps:
            changed = False; s += 1; nxt = set()
            for v in list(act):
                for w in network.get(v, []):
                    if w in act: continue
                    inf = reverse_adj.get(w, [])
                    if not inf: continue
                    if sum(1 for x in inf if x in act) / len(inf) >= threshold:
                        nxt.add(w); changed = True
            act.update(nxt)
        total += len(act)
        for u in act: counts[u] += 1
    return total / sims, {u for u, c in counts.items() if c > sims / 2}


def run_cascade_benchmark(network, embeddings, topic_vec, n_cascades=100,
                          n_sims=30, seed=42, limit=None):
    print("\n" + "=" * 60)
    print("BENCHMARK: Cascade Prediction (v3)")
    print("=" * 60)

    import pandas as pd
    df = pd.read_csv('../datasets/fandom_test_may2015.csv',
                     usecols=['id', 'parent_id', 'author'],
                     dtype=str, nrows=limit)
    cascades = extract_cascades(df, min_size=5)
    valid = [c for c in cascades
             if c['root_author'] in network
             and c['root_author'] in embeddings
             and c['root_author'] != '[deleted]']
    random.shuffle(valid)
    test = valid[:n_cascades]
    print(f"  Evaluating {len(test)} cascades ({n_sims} sims)")

    # Build sub-network for S-NEM v3
    sub_users = set()
    for c in test:
        sub_users.add(c['root_author'])
        sub_users.update(c['participants'])
    for u in list(sub_users):
        sub_users.update(network.get(u, []))

    sub_net = {u: [v for v in network.get(u, []) if v in sub_users]
               for u in sub_users if u in network}
    sub_emb = {u: embeddings[u] for u in sub_users if u in embeddings}

    print(f"  Sub-network: {len(sub_net)} users")

    snem = SNEM7State(
        sub_net, sub_emb, topic_vec,
        beta_0=0.003, alpha=5.0, theta=0.3, lambda_h=0.3,
        psi_floor=0.15, receiver_exponent=0.5,
        lambda_h_neg=0.15, topic_influence_weight=0.3,
        meme_mutation_rate=0.05,
    )

    models = {
        'IC (Topology)': lambda c: _ic_baseline(network, c['root_author'], sims=n_sims),
        'LT (Topology)': lambda c: _lt_baseline(network, c['root_author'], sims=n_sims),
        'S-NEM v3': lambda c: (
            lambda res: (
                sum(res.values()),
                {u for u, p in res.items() if p >= 0.5},
            )
        )(snem.run_monte_carlo(c['root_author'], steps=30, n_sims=n_sims,
                               return_probs=True)),
    }

    results = {name: {'pred': [], 'actual': [], 'f1': []} for name in models}

    for idx, c in enumerate(test):
        if (idx + 1) % 25 == 0:
            print(f"    Progress: {idx + 1}/{len(test)}")
        actual_size = c['size']
        actual_set = set(c['participants'])

        for name, fn in models.items():
            pred_size, pred_set = fn(c)
            results[name]['pred'].append(pred_size)
            results[name]['actual'].append(actual_size)
            results[name]['f1'].append(_f1_sets(actual_set, pred_set))

    out = {}
    for name, r in results.items():
        out[name] = {
            'MAE': float(mean_absolute_error(r['actual'], r['pred'])),
            'Correlation': float(np.corrcoef(r['actual'], r['pred'])[0, 1])
                          if len(r['actual']) > 1 else 0.0,
            'Avg_F1': float(np.mean(r['f1'])),
        }
        print(f"  {name}: MAE={out[name]['MAE']:.2f}  F1={out[name]['Avg_F1']:.4f}")
    return out


# ====================================================================
# 2.  Sentiment Spread  (S-NEM v3 with controversy homophily)
# ====================================================================

def _classify_sentiment(text):
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        analyzer = SentimentIntensityAnalyzer()
        s = analyzer.polarity_scores(str(text))['compound']
    except ImportError:
        tl = str(text).lower()
        pos = sum(1 for w in ['great','love','amazing','awesome'] if w in tl)
        neg = sum(1 for w in ['hate','awful','terrible','worst'] if w in tl)
        s = (pos - neg) / max(1, pos + neg) * 2
        s = max(-1, min(1, s))
    label = 'positive' if s >= 0.05 else ('negative' if s <= -0.05 else 'neutral')
    return s, label


def _ic_sentiment_baseline(network, seed, sims=30, prob=0.1, steps=10):
    return _ic_baseline(network, seed, prob=prob, sims=sims, steps=steps)


def run_sentiment_benchmark(network, embeddings, topic_vec, n_cascades=150,
                            n_sims=30, seed=42, limit=None):
    print("\n" + "=" * 60)
    print("BENCHMARK: Sentiment Spread (v3)")
    print("=" * 60)

    import pandas as pd
    df = pd.read_csv('../datasets/fandom_test_may2015.csv', dtype=str, nrows=limit)
    cascades = extract_cascades(df, min_size=5)

    id_to_body = {}
    has_prefix = str(df.iloc[0]['id']).startswith('t1_')
    for _, row in df.iterrows():
        cid = str(row['id'])
        full_cid = cid if has_prefix else f"t1_{cid}"
        id_to_body[full_cid] = str(row.get('body', ''))

    labelled = []
    for c in cascades:
        body = id_to_body.get(c['root'], '')
        score, label = _classify_sentiment(body)
        c['sentiment_score'] = score
        c['sentiment_label'] = label
        labelled.append(c)

    valid = [c for c in labelled
             if c['root_author'] in network
             and c['root_author'] in embeddings
             and c['root_author'] != '[deleted]']

    by_class = {}
    for cls in ['positive', 'negative', 'neutral']:
        by_class[cls] = [c for c in valid if c['sentiment_label'] == cls]

    n_per = min(n_cascades // 3, *(len(v) for v in by_class.values()))
    n_per = max(n_per, 5)

    test_all = []
    for cls in ['positive', 'negative', 'neutral']:
        test_all += random.sample(by_class[cls], min(n_per, len(by_class[cls])))
    print(f"  Evaluating {len(test_all)} cascades ({n_sims} sims)")

    # Build sub-network
    sub_users = set()
    for c in test_all:
        sub_users.add(c['root_author'])
        sub_users.update(c['participants'])
    for u in list(sub_users):
        sub_users.update(network.get(u, []))
    sub_net = {u: [v for v in network.get(u, []) if v in sub_users]
               for u in sub_users if u in network}
    sub_emb = {u: embeddings[u] for u in sub_users if u in embeddings}

    # S-NEM v3 with controversy
    snem = SNEM7State(
        sub_net, sub_emb, topic_vec,
        beta_0=0.003, alpha=5.0, theta=0.2, lambda_h=0.3,
        psi_floor=0.15, receiver_exponent=0.5,
        lambda_h_neg=0.25,
        topic_influence_weight=0.3,
        meme_mutation_rate=0.05,
    )

    models = {
        'IC Topology': lambda c: _ic_sentiment_baseline(network, c['root_author'], sims=n_sims),
        'S-NEM v3 (Controversy)': lambda c: (
            lambda res: (
                sum(res.values()),
                {u for u, p in res.items() if p >= 0.5},
            )
        )(snem.run_monte_carlo(c['root_author'], steps=30, n_sims=n_sims,
                               return_probs=True)),
    }

    results = {name: {cls: {'pred': [], 'actual': [], 'f1': []}
                      for cls in ['positive', 'negative', 'neutral']}
               for name in models}

    for idx, c in enumerate(test_all):
        if (idx + 1) % 50 == 0:
            print(f"    Progress: {idx + 1}/{len(test_all)}")
        cls = c['sentiment_label']
        actual_size = c['size']
        actual_set = set(c['participants'])
        for name, fn in models.items():
            ps, pp = fn(c)
            results[name][cls]['pred'].append(ps)
            results[name][cls]['actual'].append(actual_size)
            results[name][cls]['f1'].append(_f1_sets(actual_set, pp))

    out = {}
    for name in models:
        row = {}
        all_f1 = []
        for cls in ['positive', 'negative', 'neutral']:
            r = results[name][cls]
            if r['actual']:
                row[f'{cls}_MAE'] = float(mean_absolute_error(r['actual'], r['pred']))
                row[f'{cls}_F1'] = float(np.mean(r['f1']))
                all_f1.extend(r['f1'])
        row['Overall_F1'] = float(np.mean(all_f1)) if all_f1 else 0.0
        out[name] = row
        print(f"  {name}: Overall F1={row['Overall_F1']:.4f}")
    return out


# ====================================================================
# 3.  Link Prediction — learned hybrid (logistic regression)
# ====================================================================

def run_link_prediction_benchmark(seed=42):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    print("\n" + "=" * 60)
    print("BENCHMARK: Link Prediction (v3 — learned hybrid)")
    print("=" * 60)

    network = load_network('reply')
    embeddings = load_embeddings(as_matrix=False)

    import pandas as pd
    train_df = pd.read_csv('../datasets/fandom_train_may2015.csv',
                           usecols=['id', 'parent_id', 'author'], dtype=str)
    test_df = pd.read_csv('../datasets/fandom_test_may2015.csv',
                          usecols=['id', 'parent_id', 'author'], dtype=str)

    def build_edges(df):
        edges = set()
        id_to_author = {}
        for _, row in df.iterrows():
            cid = str(row['id'])
            author = str(row['author'])
            pid = str(row['parent_id'])
            id_to_author[cid] = author
            id_to_author[f"t1_{cid}"] = author
        for _, row in df.iterrows():
            pid = str(row['parent_id'])
            author = str(row['author'])
            parent_author = id_to_author.get(pid)
            if parent_author and parent_author != author and parent_author != '[deleted]' and author != '[deleted]':
                edges.add((author, parent_author))
        return edges

    train_edges = build_edges(train_df)
    test_edges = build_edges(test_df)
    new_edges = test_edges - train_edges

    train_net = defaultdict(set)
    for u, v in train_edges:
        train_net[u].add(v)
        train_net[v].add(u)

    all_users_list = list(train_net.keys())
    new_edges_list = list(new_edges)[:10000]

    neg_edges = set()
    random.seed(seed)
    while len(neg_edges) < len(new_edges_list):
        u = random.choice(all_users_list)
        v = random.choice(all_users_list)
        if u != v and (u, v) not in train_edges and (v, u) not in train_edges:
            neg_edges.add((u, v))
    neg_edges_list = list(neg_edges)[:len(new_edges_list)]

    def features(u, v):
        nu = train_net.get(u, set())
        nv = train_net.get(v, set())
        cn = len(nu & nv)
        union = len(nu | nv)
        jaccard = cn / union if union > 0 else 0
        aa = sum(1.0 / np.log(max(len(train_net.get(w, set())), 2))
                 for w in nu & nv)
        pa = len(nu) * len(nv)

        eu = embeddings.get(u)
        ev = embeddings.get(v)
        cos = 0.0
        if eu is not None and ev is not None:
            cos = float(cosine_similarity(eu, ev))

        return [cn, jaccard, aa, pa, cos]

    print("  Building features...")
    X_pos = [features(u, v) for u, v in new_edges_list]
    X_neg = [features(u, v) for u, v in neg_edges_list]
    X = np.array(X_pos + X_neg, dtype=np.float64)
    y = np.array([1] * len(X_pos) + [0] * len(X_neg))

    n_train = int(0.7 * len(y))
    idx = np.random.RandomState(seed).permutation(len(y))
    X, y = X[idx], y[idx]
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=1000, solver='lbfgs')
    lr.fit(X_train_s, y_train)
    probs = lr.predict_proba(X_test_s)[:, 1]
    auc = roc_auc_score(y_test, probs)

    coef_names = ['CN', 'Jaccard', 'Adamic-Adar', 'Pref.Attach', 'Persona_Cos']
    coefs = dict(zip(coef_names, lr.coef_[0].tolist()))
    print(f"  Learned hybrid AUC: {auc:.4f}")
    print(f"  Coefficients: {coefs}")

    # Also evaluate individual features for comparison
    individual = {}
    for i, name in enumerate(coef_names):
        simple_lr = LogisticRegression(max_iter=500, solver='lbfgs')
        simple_lr.fit(X_train_s[:, i:i+1], y_train)
        p = simple_lr.predict_proba(X_test_s[:, i:i+1])[:, 1]
        individual[name] = {'AUC-ROC': float(roc_auc_score(y_test, p))}

    individual['Learned Hybrid (v3)'] = {
        'AUC-ROC': float(auc),
        'Coefficients': coefs,
    }
    return individual


# ====================================================================
# 4.  Community Detection — PCA + K-Means
# ====================================================================

def run_community_detection_benchmark(n_clusters=28, seed=42):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    print("\n" + "=" * 60)
    print("BENCHMARK: Community Detection (v3 — PCA embeddings)")
    print("=" * 60)

    network = load_network('reply')
    embeddings = load_embeddings(as_matrix=False)

    import pandas as pd
    df = pd.read_csv('../datasets/fandom_train_may2015.csv',
                     usecols=['author', 'subreddit'], dtype=str)
    user_sub = {}
    from collections import Counter
    sub_counts = defaultdict(Counter)
    for _, row in df.iterrows():
        author = str(row['author'])
        sub = str(row.get('subreddit', 'unknown'))
        sub_counts[author][sub] += 1
    for u, counts in sub_counts.items():
        user_sub[u] = counts.most_common(1)[0][0]

    users = [u for u in embeddings if u in user_sub]
    print(f"  Users with embeddings + ground truth: {len(users)}")

    X_full = np.array([embeddings[u] for u in users])
    gt = [user_sub[u] for u in users]

    results = {}

    # Raw 384-d K-Means (v2 baseline)
    km_raw = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(X_full)
    nmi_raw = normalized_mutual_info_score(gt, km_raw.labels_)
    results['K-Means 384d (v2)'] = {'NMI': float(nmi_raw)}
    print(f"  K-Means 384d: NMI={nmi_raw:.4f}")

    # PCA to 32-d then K-Means (v3)
    for dim in [32, 64]:
        X_pca = PCA(n_components=dim, random_state=seed).fit_transform(X_full)
        km_pca = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(X_pca)
        nmi_pca = normalized_mutual_info_score(gt, km_pca.labels_)
        results[f'K-Means PCA-{dim}d (v3)'] = {'NMI': float(nmi_pca)}
        print(f"  K-Means PCA-{dim}d: NMI={nmi_pca:.4f}")

    return results


# ====================================================================
# Runner
# ====================================================================

def main():
    parser = argparse.ArgumentParser(description="S-NEM v3 benchmarks")
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default='benchmark_results_v3.json')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    quick = args.quick
    print("=" * 70)
    print("S-NEM v3 BENCHMARK SUITE")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Mode: {'Quick' if quick else 'Full'}")

    all_results = {}
    timings = {}

    # Shared data
    network = load_network('reply')
    embeddings = load_embeddings(as_matrix=False)
    topic = 'Game of Thrones lore and fan theories'
    print(f"\nEncoding topic: '{topic}'")
    topic_vec = encode_topic(topic)

    # --- 1. Cascade ---
    t0 = time.time()
    try:
        all_results['cascade_prediction'] = run_cascade_benchmark(
            network, embeddings, topic_vec,
            n_cascades=50 if quick else 150,
            n_sims=15 if quick else 30,
            seed=args.seed,
            limit=500_000 if quick else None,
        )
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback; traceback.print_exc()
        all_results['cascade_prediction'] = {'error': str(e)}
    timings['cascade_prediction'] = time.time() - t0

    # --- 2. Sentiment ---
    t0 = time.time()
    try:
        all_results['sentiment_spread'] = run_sentiment_benchmark(
            network, embeddings, topic_vec,
            n_cascades=60 if quick else 150,
            n_sims=15 if quick else 30,
            seed=args.seed,
            limit=500_000 if quick else None,
        )
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback; traceback.print_exc()
        all_results['sentiment_spread'] = {'error': str(e)}
    timings['sentiment_spread'] = time.time() - t0

    # --- 3. Link Prediction ---
    t0 = time.time()
    try:
        all_results['link_prediction'] = run_link_prediction_benchmark(seed=args.seed)
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback; traceback.print_exc()
        all_results['link_prediction'] = {'error': str(e)}
    timings['link_prediction'] = time.time() - t0

    # --- 4. Community Detection ---
    t0 = time.time()
    try:
        all_results['community_detection'] = run_community_detection_benchmark(seed=args.seed)
    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback; traceback.print_exc()
        all_results['community_detection'] = {'error': str(e)}
    timings['community_detection'] = time.time() - t0

    # --- Summary ---
    print("\n" + "=" * 70)
    print("EXECUTION TIMES")
    print("=" * 70)
    total = 0
    for name, t in timings.items():
        print(f"  {name}: {t/60:.1f} min")
        total += t
    print(f"  TOTAL: {total/60:.1f} min")

    payload = {
        'results': all_results,
        'timings': timings,
        'timestamp': datetime.now().isoformat(),
        'model_version': 'S-NEM v3',
    }

    def convert(obj):
        if hasattr(obj, 'item'):
            return obj.item()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert(v) for v in obj]
        return obj

    with open(args.output, 'w') as f:
        json.dump(convert(payload), f, indent=2)
    print(f"\nResults saved to {args.output}")

    # Markdown report
    report_path = args.output.replace('.json', '.md')
    with open(report_path, 'w') as f:
        f.write("# S-NEM v3 Benchmark Report\n\n")
        f.write(f"**Generated:** {payload['timestamp']}\n\n")
        for bname, bresults in all_results.items():
            f.write(f"## {bname.replace('_', ' ').title()}\n\n")
            if isinstance(bresults, dict) and 'error' not in bresults:
                f.write("| Method | Metrics |\n|--------|--------|\n")
                for method, metrics in bresults.items():
                    if isinstance(metrics, dict):
                        parts = []
                        for k, v in metrics.items():
                            if isinstance(v, float):
                                parts.append(f"{k}={v:.4f}")
                            elif isinstance(v, dict):
                                parts.append(f"{k}={{...}}")
                            else:
                                parts.append(f"{k}={v}")
                        f.write(f"| {method} | {', '.join(parts)} |\n")
                f.write("\n")
            else:
                f.write(f"Error: {bresults.get('error', 'unknown')}\n\n")
        f.write("## Execution Times\n\n| Benchmark | Time (min) |\n|---|---|\n")
        for name, t in timings.items():
            f.write(f"| {name} | {t/60:.1f} |\n")
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
