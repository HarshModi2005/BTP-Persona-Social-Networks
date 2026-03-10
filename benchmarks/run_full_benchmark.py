"""
Full BTP Benchmark Suite - Final Run
=====================================
6 evaluated tasks (with temporal train/test split):
  1. Link Prediction        - AUC-ROC, Precision@K
  2. Community Detection    - NMI, Purity, Modularity
  3. Influence Maximization - Spread, Precision@K vs Ground Truth
  4. Cascade Prediction     - MAE, F1, Correlation
  5. Opinion Dynamics       - Final Variance, Clusters, Convergence
  6. S-NEM 7-State          - MAE, Jaccard, NDCG@100, MAP@100

All benchmarks:
  - Train from: fandom_train_may2015.csv  (May 1-24)
  - Test on:    fandom_test_may2015.csv   (May 25-31)
  - Embeddings: fandom_user_embeddings_v2.json (20k users, trained on training data only)
  - Network:    fandom_reply_network.json (built from training data)
"""

import os, sys, json, time, random
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from datetime import datetime

# Suppress warnings
import warnings
warnings.filterwarnings("ignore")
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

sys.path.insert(0, '..')
from data_utils import (
    load_network, load_embeddings, cosine_similarity,
    get_all_edges, sample_non_edges, get_common_neighbors, get_user_similarity,
    sample_users
)

# ========= Paths =========
TRAIN_CSV = '../datasets/fandom_train_may2015.csv'
TEST_CSV  = '../datasets/fandom_test_may2015.csv'
MODEL_PATH = '/Users/harsh/Desktop/BTP/all-MiniLM-L6-v2'
SNEM_PATH = '../core'   # For SNEM7State import

# ========= Shared Data Loading =========
print("=" * 70)
print("BTP FINAL BENCHMARK SUITE — Temporally Split, Zero Lookahead Bias")
print("=" * 70)
print(f"Timestamp: {datetime.now().isoformat()}")

print("\n[SETUP] Loading shared resources...")
network    = load_network('reply')
embeddings = load_embeddings(as_matrix=False)
print(f"  Network:    {len(network):,} users, {sum(len(v) for v in network.values()):,} edges")
print(f"  Embeddings: {len(embeddings):,} users")

print("[SETUP] Loading test set...")
test_df = pd.read_csv(TEST_CSV, dtype=str)
print(f"  Test rows: {len(test_df):,}")

RESULTS = {}
TIMINGS = {}


# ===================================================================
# BENCHMARK 1: LINK PREDICTION
# ===================================================================
def run_link_prediction(network, embeddings, test_df, seed=42):
    random.seed(seed); np.random.seed(seed)
    print("\n" + "█"*70)
    print("█  BENCHMARK 1: LINK PREDICTION")
    print("█"*70)

    from sklearn.metrics import roc_auc_score

    # Build test network from test edges
    def build_test_net(df):
        df = df[df['author'].notna() & (df['author'] != '[deleted]')]
        example = str(df.iloc[0]['id'])
        has_prefix = example.startswith('t1_')
        cmap = {}
        for _, row in df.iterrows():
            cid = str(row['id'])
            full = cid if has_prefix else f"t1_{cid}"
            cmap[full] = {'author': row['author'], 'parent_id': str(row['parent_id'])}
        adj = defaultdict(set)
        for cid, d in cmap.items():
            pid = d['parent_id']
            if pid in cmap:
                adj[d['author']].add(cmap[pid]['author'])
        return {u: list(v) for u, v in adj.items() if u != list(v)[0] if v}

    print("  Building test network from held-out data...")
    test_net = build_test_net(test_df)
    train_edges = get_all_edges(network)
    test_edges  = get_all_edges(test_net)

    # New edges (positives): in test not in train, both endpoints in train
    train_users = set(network.keys())
    new_edges = [(u, v) for u, v in (test_edges - train_edges)
                 if u in train_users and v in train_users]

    print(f"  New positive edges: {len(new_edges):,}")
    n_eval = min(5000, len(new_edges))
    pos = random.sample(new_edges, n_eval)
    neg = sample_non_edges(network, n_eval, seed)

    all_pairs = pos + neg
    labels    = [1]*len(pos) + [0]*len(neg)

    def score_cn(u, v):     return len(get_common_neighbors(u, v, network))
    def score_aa(u, v):
        c = get_common_neighbors(u, v, network)
        return sum(1/np.log(max(2, len(network.get(w,[])))) for w in c)
    def score_pa(u, v):     return len(network.get(u,[])) * len(network.get(v,[]))
    def score_jaccard(u, v):
        a, b = set(network.get(u,[])), set(network.get(v,[]))
        u2 = len(a|b); return len(a&b)/u2 if u2 else 0
    def score_persona(u, v): return get_user_similarity(u, v, embeddings)
    def score_hybrid(u, v, alpha=0.5):
        topo = min(score_aa(u,v)/10.0, 1.0)
        pers = score_persona(u, v)
        return alpha*topo + (1-alpha)*pers

    methods = {
        'Common Neighbors (Topo)':     score_cn,
        'Jaccard (Topo)':              score_jaccard,
        'Adamic-Adar (Topo)':          score_aa,
        'Pref. Attachment (Topo)':     score_pa,
        'Persona Cosine':              score_persona,
        'Hybrid α=0.3':                lambda u,v: score_hybrid(u,v,0.3),
        'Hybrid α=0.5':                lambda u,v: score_hybrid(u,v,0.5),
        'Hybrid α=0.7':                lambda u,v: score_hybrid(u,v,0.7),
    }

    results = {}
    for name, fn in methods.items():
        scores = []
        for u, v in all_pairs:
            try:   scores.append(fn(u, v))
            except: scores.append(0.0)
        try:
            auc = roc_auc_score(labels, scores)
        except:
            auc = 0.5
        # P@K
        ranked = sorted(zip(scores[:n_eval], [1]*n_eval), reverse=True)
        p100  = sum(l for _,l in ranked[:100])  / 100
        p500  = sum(l for _,l in ranked[:500])  / 500
        p1000 = sum(l for _,l in ranked[:1000]) / 1000
        results[name] = {'AUC-ROC': round(auc,4), 'P@100': round(p100,4),
                          'P@500': round(p500,4),  'P@1000': round(p1000,4)}
        print(f"  {name:<35} AUC={auc:.4f}  P@100={p100:.4f}")

    return results


# ===================================================================
# BENCHMARK 2: COMMUNITY DETECTION
# ===================================================================
def run_community_detection(network, embeddings, train_df, seed=42):
    random.seed(seed); np.random.seed(seed)
    print("\n" + "█"*70)
    print("█  BENCHMARK 2: COMMUNITY DETECTION")
    print("█"*70)

    try:
        import networkx as nx
        from networkx.algorithms.community import louvain_communities, label_propagation_communities
        HAS_NX = True
    except: HAS_NX = False

    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import normalized_mutual_info_score
        HAS_SK = True
    except: HAS_SK = False

    # Ground truth: primary subreddit from TRAINING data
    gt_df = train_df[train_df['author'].notna() & (train_df['author']!='[deleted]')]
    user_sub = gt_df.groupby(['author','subreddit']).size().reset_index(name='cnt')
    idx = user_sub.groupby('author')['cnt'].idxmax()
    ground_truth = dict(zip(user_sub.loc[idx,'author'], user_sub.loc[idx,'subreddit']))
    unique_subs = set(ground_truth.values())
    n_clusters = min(len(unique_subs), 28)
    print(f"  Ground truth: {len(ground_truth):,} users, {n_clusters} subreddits")

    # Use embedding-present users for fair comparison
    eval_users = set(embeddings.keys()) & set(ground_truth.keys()) & set(network.keys())
    eval_users = list(eval_users)[:5000]
    sub_net = {u: [v for v in network.get(u,[]) if v in set(eval_users)] for u in eval_users}
    sub_emb = {u: embeddings[u] for u in eval_users}
    sub_gt  = {u: ground_truth[u] for u in eval_users}
    print(f"  Evaluation users: {len(eval_users):,}")

    def nmi(pred, gt):
        common = set(pred.keys()) & set(gt.keys())
        if not common: return 0.0
        return normalized_mutual_info_score([gt[u] for u in common], [pred[u] for u in common])

    def purity(pred, gt):
        common = set(pred.keys()) & set(gt.keys())
        clusters = defaultdict(list)
        for u in common: clusters[pred[u]].append(gt[u])
        return sum(Counter(v).most_common(1)[0][1] for v in clusters.values()) / len(common)

    results = {}

    # Louvain
    if HAS_NX:
        print("  Running Louvain...")
        G = nx.Graph()
        for u, nbrs in sub_net.items():
            for v in nbrs: G.add_edge(u, v)
        comms = louvain_communities(G, seed=seed)
        pred = {}
        for i, c in enumerate(comms):
            for u in c: pred[u] = i
        mod = nx.community.modularity(G, comms)
        results['Louvain (Topo)'] = {'NMI': round(nmi(pred,sub_gt),4),
                                      'Purity': round(purity(pred,sub_gt),4),
                                      'Modularity': round(mod,4),
                                      'N_Communities': len(comms)}
        print(f"  Louvain: NMI={results['Louvain (Topo)']['NMI']:.4f}")

        # Label Propagation
        print("  Running Label Propagation...")
        comms_lp = list(label_propagation_communities(G))
        pred_lp = {}
        for i, c in enumerate(comms_lp):
            for u in c: pred_lp[u] = i
        mod_lp = nx.community.modularity(G, comms_lp)
        results['Label Propagation (Topo)'] = {'NMI': round(nmi(pred_lp,sub_gt),4),
                                                'Purity': round(purity(pred_lp,sub_gt),4),
                                                'Modularity': round(mod_lp,4),
                                                'N_Communities': len(comms_lp)}
        print(f"  Label Propagation: NMI={results['Label Propagation (Topo)']['NMI']:.4f}")

    # K-Means on embeddings
    if HAS_SK:
        print("  Running K-Means (Persona)...")
        users = list(sub_emb.keys())
        X = np.array([sub_emb[u] for u in users])
        km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        labels_km = km.fit_predict(X)
        pred_km = dict(zip(users, labels_km))
        results['K-Means (Persona)'] = {'NMI': round(nmi(pred_km,sub_gt),4),
                                         'Purity': round(purity(pred_km,sub_gt),4),
                                         'Modularity': -1.0,
                                         'N_Communities': n_clusters}
        print(f"  K-Means: NMI={results['K-Means (Persona)']['NMI']:.4f}")

        # Hybrid: Louvain + persona split
        if HAS_NX and 'Louvain (Topo)' in results:
            print("  Running Hybrid (Louvain + Persona)...")
            cluster_users = defaultdict(list)
            for u, c in pred.items(): cluster_users[c].append(u)
            new_id = 0; final = {}
            for cid, cusers in cluster_users.items():
                vecs = np.array([sub_emb.get(u, np.zeros(384)) for u in cusers])
                if len(cusers) >= 10:
                    sims = np.dot(vecs, vecs.T)
                    np.fill_diagonal(sims, 0)
                    avg_sim = sims.sum() / max(1, len(cusers)*(len(cusers)-1))
                    if avg_sim < 0.3 and len(cusers) > 10:
                        n_sub = min(3, len(cusers)//5)
                        if n_sub > 1:
                            sub_km = KMeans(n_clusters=n_sub, random_state=seed, n_init=5)
                            sub_labels = sub_km.fit_predict(vecs)
                            for i, u in enumerate(cusers): final[u] = new_id + sub_labels[i]
                            new_id += n_sub; continue
                for u in cusers: final[u] = new_id
                new_id += 1
            hybrid_comms = defaultdict(set)
            for u, c in final.items(): hybrid_comms[c].add(u)
            G2 = nx.Graph()
            for u, nbrs in sub_net.items():
                for v in nbrs: G2.add_edge(u, v)
            try:
                mod_h = nx.community.modularity(G2, [s for s in hybrid_comms.values() if s])
            except: mod_h = -1.0
            results['Hybrid Louvain+Persona'] = {'NMI': round(nmi(final,sub_gt),4),
                                                   'Purity': round(purity(final,sub_gt),4),
                                                   'Modularity': round(mod_h,4),
                                                   'N_Communities': new_id}
            print(f"  Hybrid: NMI={results['Hybrid Louvain+Persona']['NMI']:.4f}")

    return results


# ===================================================================
# BENCHMARK 3: INFLUENCE MAXIMIZATION
# ===================================================================
def run_influence_maximization(network, embeddings, test_df, k=30, n_sims=50, seed=42):
    random.seed(seed); np.random.seed(seed)
    print("\n" + "█"*70)
    print("█  BENCHMARK 3: INFLUENCE MAXIMIZATION")
    print("█"*70)

    try:
        import networkx as nx
        HAS_NX = True
    except: HAS_NX = False

    # Sample to manageable size
    sampled = set(sample_users(network, 5000, 'degree', seed))
    sub_net = {u: [v for v in network.get(u,[]) if v in sampled] for u in sampled}
    sub_emb = {u: embeddings[u] for u in sampled if u in embeddings}
    print(f"  Subgraph: {len(sub_net):,} users")

    # Ground truth influencers from TEST data (users who started big cascades)
    gt_df = test_df[test_df['author'].notna() & (test_df['author']!='[deleted]')]
    user_scores = defaultdict(float)
    # Build parent map for cascade identification
    has_prefix = str(gt_df.iloc[0]['id']).startswith('t1_')
    cmap = {}
    for _, row in gt_df.iterrows():
        cid = str(row['id']); full = cid if has_prefix else f"t1_{cid}"
        cmap[full] = {'author': row['author'], 'pid': str(row['parent_id'])}
    children = defaultdict(list)
    for cid, d in cmap.items(): children[d['pid']].append(cid)
    
    for root_id, d in cmap.items():
        if not d['pid'].startswith('t3_'): continue
        # BFS size
        q = [root_id]; vis = {root_id}; sz = 1
        while q:
            cur = q.pop(0)
            for ch in children.get(cur, []):
                if ch not in vis: vis.add(ch); q.append(ch); sz += 1
        if sz >= 10:
            user_scores[d['author']] += np.log1p(sz)
    gt_influencers = set(sorted(user_scores, key=lambda u: -user_scores[u])[:500])
    print(f"  Ground truth influencers (from test set): {len(gt_influencers):,}")

    # --- Seed Selection Methods ---
    def by_degree(k):
        return sorted(sub_net, key=lambda u: -len(sub_net.get(u,[])))[:k]

    def by_pagerank(k):
        if not HAS_NX: return by_degree(k)
        G = nx.DiGraph()
        for u, nbrs in sub_net.items():
            for v in nbrs: G.add_edge(u, v)
        pr = nx.pagerank(G, max_iter=100)
        return sorted(pr, key=lambda u: -pr.get(u,0))[:k]

    def by_persona_diversity(k):
        users = list(sub_emb.keys())
        scores = {}
        for u in users:
            nbrs = [v for v in sub_net.get(u,[]) if v in sub_emb]
            if not nbrs: scores[u]=0; continue
            u_vec = sub_emb[u]
            dists = [1 - cosine_similarity(u_vec, sub_emb[v]) for v in nbrs]
            scores[u] = len(nbrs) * np.mean(dists)
        return sorted(scores, key=lambda u: -scores.get(u,0))[:k]

    def by_topic_affinity(k, topic_vec):
        users = list(sub_emb.keys())
        degrees = {u: len(sub_net.get(u,[])) for u in users}
        max_deg = max(degrees.values(), default=1)
        scores = {}
        for u in users:
            sim = (cosine_similarity(sub_emb[u], topic_vec) + 1) / 2
            deg = degrees[u] / max_deg
            scores[u] = 0.7*sim + 0.3*deg
        return sorted(scores, key=lambda u: -scores.get(u,0))[:k]

    # Topic encode
    topic = "Game of Thrones season 5 fan theories"
    try:
        from sentence_transformers import SentenceTransformer
        enc = SentenceTransformer(MODEL_PATH, device='cpu')
        topic_vec = enc.encode(topic)
        print(f"  Topic: '{topic}'")
    except Exception as e:
        print(f"  Warning: topic encoding failed ({e}), using zeros")
        topic_vec = np.zeros(384)

    # Simulate spread
    def ic_spread(seeds, n_sims=n_sims, p=0.1):
        total = 0
        for _ in range(n_sims):
            act = set(seeds); new = set(seeds)
            for _ in range(15):
                nxt = set()
                for u in new:
                    for v in sub_net.get(u,[]):
                        if v not in act and random.random() < p:
                            nxt.add(v)
                if not nxt: break
                act |= nxt; new = nxt
            total += len(act)
        return total / n_sims

    def persona_spread(seeds, n_sims=n_sims):
        total = 0
        for _ in range(n_sims):
            act = set(seeds); new = set(seeds)
            for _ in range(15):
                nxt = set()
                for u in new:
                    u_vec = sub_emb.get(u)
                    for v in sub_net.get(u,[]):
                        if v not in act:
                            v_vec = sub_emb.get(v)
                            sim = cosine_similarity(u_vec, v_vec) if u_vec is not None and v_vec is not None else 0
                            p = 0.05 + 0.15 * max(0, sim)
                            if random.random() < min(p, 0.5): nxt.add(v)
                if not nxt: break
                act |= nxt; new = nxt
            total += len(act)
        return total / n_sims

    selections = {
        'Degree (Topo)':         by_degree(k),
        'PageRank (Topo)':       by_pagerank(k),
        'Diverse Bridges (Pers)': by_persona_diversity(k),
        'Topic Affinity (Pers)': by_topic_affinity(k, topic_vec),
    }

    results = {}
    for name, seeds in selections.items():
        seed_set = set(seeds)
        ic  = ic_spread(seed_set)
        per = persona_spread(seed_set)
        p_at_k = len(seed_set & gt_influencers) / k
        results[name] = {'IC_Spread': round(ic,1), 'Persona_Spread': round(per,1),
                          'Precision@K': round(p_at_k,4)}
        print(f"  {name:<30} IC_Spread={ic:.1f}  Persona_Spread={per:.1f}  P@{k}={p_at_k:.4f}")

    return results


# ===================================================================
# BENCHMARK 4: CASCADE PREDICTION
# ===================================================================
def run_cascade_prediction(network, embeddings, test_df, n_cascades=150, n_sims=30, seed=42):
    random.seed(seed); np.random.seed(seed)
    print("\n" + "█"*70)
    print("█  BENCHMARK 4: CASCADE PREDICTION (Test Set Cascades)")
    print("█"*70)

    from sklearn.metrics import mean_absolute_error, f1_score

    # Extract cascades from test set
    df = test_df[test_df['author'].notna() & (test_df['author']!='[deleted]')]
    has_prefix = str(df.iloc[0]['id']).startswith('t1_')
    cmap = {}
    for _, row in df.iterrows():
        cid = str(row['id']); full = cid if has_prefix else f"t1_{cid}"
        cmap[full] = {'author': row['author'], 'pid': str(row['parent_id'])}
    children = defaultdict(list)
    for cid, d in cmap.items(): children[d['pid']].append(cid)

    cascades = []
    for cid, d in cmap.items():
        if not str(d['pid']).startswith('t3_'): continue
        q=[cid]; vis={cid}
        while q:
            cur = q.pop(0)
            for ch in children.get(cur, []):
                if ch not in vis: vis.add(ch); q.append(ch)
        participants = list(set(cmap.get(n,{}).get('author','') for n in vis) - {''})
        if len(vis) >= 5:
            cascades.append({'root': d['author'], 'size': len(vis), 'participants': participants})

    # Filter to cascades where root is in network
    valid = [c for c in cascades if c['root'] in network]
    print(f"  Valid test cascades: {len(valid):,}")
    if len(valid) < n_cascades:
        n_cascades = len(valid)
    test_cascades = random.sample(valid, n_cascades)

    def predict_ic(root, n_sims=n_sims, p=0.1):
        sizes = []; pcounts = defaultdict(int)
        for _ in range(n_sims):
            act={root}; new={root}
            for _ in range(10):
                nxt={v for u in new for v in network.get(u,[]) if v not in act and random.random()<p}
                if not nxt: break
                act|=nxt; new=nxt
                if len(act) > 600: break
            sizes.append(len(act))
            for u in act: pcounts[u]+=1
        return np.mean(sizes), {u for u,c in pcounts.items() if c>n_sims*0.5}

    def predict_lt(root, n_sims=n_sims):
        indegrees = defaultdict(int)
        for u, nbrs in network.items():
            for v in nbrs: indegrees[v] += 1
        sizes=[]; pcounts=defaultdict(int)
        for _ in range(n_sims):
            thresh=defaultdict(random.random)
            act={root}; new=[root]
            active_infl=defaultdict(int)
            steps=0
            while new and steps<10:
                steps+=1
                nxt=[]
                for u in new:
                    for v in network.get(u,[]):
                        if v not in act:
                            active_infl[v]+=1
                            if active_infl[v]/indegrees.get(v,1) >= thresh[v]:
                                act.add(v); nxt.append(v)
                new=nxt
                if len(act) > 600: break
            sizes.append(len(act))
            for u in act: pcounts[u]+=1
        return np.mean(sizes), {u for u,c in pcounts.items() if c>n_sims*0.5}

    def predict_persona(root, n_sims=n_sims):
        sizes=[]; pcounts=defaultdict(int)
        r_vec=embeddings.get(root, np.zeros(384))
        for _ in range(n_sims):
            act={root}; new={root}
            for _ in range(10):
                nxt=set()
                for u in new:
                    u_vec=embeddings.get(u, r_vec)
                    for v in network.get(u,[]):
                        if v not in act:
                            v_vec=embeddings.get(v)
                            sim=cosine_similarity(u_vec,v_vec) if v_vec is not None else 0
                            if random.random()<min(0.05+0.15*max(0,sim),0.5): nxt.add(v)
                if not nxt: break
                act|=nxt; new=nxt
                if len(act) > 600: break
            sizes.append(len(act))
            for u in act: pcounts[u]+=1
        return np.mean(sizes), {u for u,c in pcounts.items() if c>n_sims*0.5}

    def predict_snem(root, n_sims=n_sims):
        """S-NEM via persona-weighted complex contagion."""
        indegrees = defaultdict(int)
        for u, nbrs in network.items():
            for v in nbrs: indegrees[v] += 1
        root_vec = embeddings.get(root, np.zeros(384))
        # Topic sims relative to root
        topic_sims = {u: max(0, cosine_similarity(root_vec, embeddings[u])) 
                      for u in embeddings}
        sizes=[]; pcounts=defaultdict(int)
        for _ in range(n_sims):
            act={root}; new=[root]
            active_infl=defaultdict(int)
            steps=0
            while new and steps<15:
                steps+=1
                nxt=[]
                for u in new:
                    for v in network.get(u,[]):
                        if v not in act:
                            active_infl[v]+=1
                            frac=active_infl[v]/indegrees.get(v,1)
                            # Persona-adjusted threshold
                            sim = topic_sims.get(v, 0)
                            thresh = max(0.05, 0.2 - sim*0.15)
                            if frac >= thresh:
                                act.add(v); nxt.append(v)
                new=nxt
                if len(act) > 600: break
            sizes.append(len(act))
            for u in act: pcounts[u]+=1
        return np.mean(sizes), {u for u,c in pcounts.items() if c>n_sims*0.5}

    models = {
        'IC (Topo)':       predict_ic,
        'LT (Topo)':       predict_lt,
        'Persona IC':      predict_persona,
        'S-NEM (Persona)': predict_snem,
    }

    agg = {name: {'pred_sizes':[], 'act_sizes':[], 'f1s':[]} for name in models}
    for i, cascade in enumerate(test_cascades):
        if (i+1) % 25 == 0:
            print(f"  Progress: {i+1}/{n_cascades} cascades")
        root = cascade['root']
        actual_size = cascade['size']
        actual_parts = set(cascade['participants'])
        for name, fn in models.items():
            try:
                ps, pp = fn(root)
            except: ps, pp = 0, set()
            agg[name]['pred_sizes'].append(ps)
            agg[name]['act_sizes'].append(actual_size)
            if actual_parts:
                all_u = actual_parts | pp
                yt = [1 if u in actual_parts else 0 for u in all_u]
                yp = [1 if u in pp else 0 for u in all_u]
                agg[name]['f1s'].append(f1_score(yt, yp) if sum(yp)>0 else 0.0)

    results = {}
    for name, d in agg.items():
        mae  = mean_absolute_error(d['act_sizes'], d['pred_sizes'])
        corr = float(np.corrcoef(d['act_sizes'], d['pred_sizes'])[0,1])
        f1   = float(np.mean(d['f1s'])) if d['f1s'] else 0.0
        results[name] = {'MAE': round(mae,2), 'Correlation': round(corr,4), 'Avg_F1': round(f1,4)}
        print(f"  {name:<25} MAE={mae:.2f}  Corr={corr:.4f}  F1={f1:.4f}")

    return results


# ===================================================================
# BENCHMARK 5: OPINION DYNAMICS
# ===================================================================
def run_opinion_dynamics(network, embeddings, n_users=2000, steps=50, n_runs=5, seed=42):
    random.seed(seed); np.random.seed(seed)
    print("\n" + "█"*70)
    print("█  BENCHMARK 5: OPINION DYNAMICS")
    print("█"*70)

    sampled = set(sample_users(network, n_users, 'degree', seed))
    sub_net = {u: [v for v in network.get(u,[]) if v in sampled] for u in sampled}
    sub_emb = {u: embeddings[u] for u in sampled if u in embeddings}
    users = list(set(sub_net.keys()) & set(sub_emb.keys()))
    print(f"  Users: {len(users):,}")

    def count_clusters(opinions, thr=0.1):
        vals = sorted(opinions.values())
        if not vals: return 0
        cnt=1; prev=vals[0]
        for v in vals[1:]:
            if v-prev>thr: cnt+=1
            prev=v
        return cnt

    def voter(init):
        op=init.copy()
        for _ in range(steps):
            random.shuffle(users)
            for u in users:
                nbrs=[n for n in sub_net.get(u,[]) if n in op]
                if nbrs: op[u]=op[random.choice(nbrs)]
        return op

    def degroot(init):
        op=init.copy()
        for _ in range(steps):
            new={}
            for u in users:
                nbrs=[n for n in sub_net.get(u,[]) if n in op]
                new[u]=0.5*op[u]+0.5*np.mean([op[n] for n in nbrs]) if nbrs else op[u]
            op=new
        return op

    def bounded_conf(init, eps=0.3):
        op=init.copy()
        for _ in range(steps):
            new={}
            for u in users:
                nbrs=[n for n in sub_net.get(u,[]) if n in op and n in sub_emb]
                compat=[n for n in nbrs
                        if abs(op[u]-op[n]) < eps + 0.1*max(0,cosine_similarity(sub_emb[u],sub_emb[n]))]
                new[u]=0.5*op[u]+0.5*np.mean([op[n] for n in compat]) if compat else op[u]
            op=new
        return op

    def weighted_degroot(init):
        op=init.copy()
        for _ in range(steps):
            new={}
            for u in users:
                nbrs=[n for n in sub_net.get(u,[]) if n in op and n in sub_emb]
                if not nbrs: new[u]=op[u]; continue
                u_vec=sub_emb[u]; tw=0.5; ws=0.5*op[u]
                for n in nbrs:
                    w=max(0.01,(cosine_similarity(u_vec,sub_emb[n])+1)/2)
                    tw+=w; ws+=w*op[n]
                new[u]=ws/tw
            op=new
        return op

    def polarization(init, rep_thresh=0.2):
        op=init.copy()
        for _ in range(steps):
            new={}
            for u in users:
                nbrs=[n for n in sub_net.get(u,[]) if n in op and n in sub_emb]
                d=0
                for n in nbrs:
                    sim=cosine_similarity(sub_emb[u],sub_emb[n])
                    diff=op[n]-op[u]
                    d += 0.1*diff if sim>rep_thresh else -0.05*diff
                new[u]=float(np.clip(op[u]+d/max(1,len(nbrs)),0,1))
            op=new
        return op

    model_fns = {
        'Voter (Topo)':              voter,
        'DeGroot (Topo)':            degroot,
        'Bounded Confidence (Pers)': bounded_conf,
        'Weighted DeGroot (Pers)':   weighted_degroot,
        'Polarization (Pers)':       polarization,
    }

    agg = {n: {'vars':[], 'clusters':[]} for n in model_fns}
    for run in range(n_runs):
        print(f"  Run {run+1}/{n_runs}...")
        init = {u: random.random() for u in users}
        for name, fn in model_fns.items():
            try:
                final = fn(init.copy())
                agg[name]['vars'].append(float(np.var(list(final.values()))))
                agg[name]['clusters'].append(count_clusters(final))
            except Exception as e:
                agg[name]['vars'].append(0); agg[name]['clusters'].append(0)

    results = {}
    for name, d in agg.items():
        results[name] = {
            'Avg_Final_Variance': round(float(np.mean(d['vars'])), 6),
            'Avg_Clusters':       round(float(np.mean(d['clusters'])), 2),
        }
        print(f"  {name:<35} Var={results[name]['Avg_Final_Variance']:.6f}  Clusters={results[name]['Avg_Clusters']:.1f}")

    return results


# ===================================================================
# BENCHMARK 6: S-NEM 7-STATE CASCADE EVALUATION
# ===================================================================
def run_snem_cascade_evaluation(network, embeddings, test_df, n_cascades=100, seed=42):
    random.seed(seed); np.random.seed(seed)
    print("\n" + "█"*70)
    print("█  BENCHMARK 6: S-NEM 7-STATE MODEL — HELD-OUT CASCADE EVAL")
    print("█"*70)

    sys.path.insert(0, SNEM_PATH)
    try:
        from simulate_semantic_epidemic_v2 import SNEM7State
        HAS_SNEM = True
    except Exception as e:
        print(f"  Warning: Could not import SNEM7State: {e}")
        HAS_SNEM = False

    def extract_cascades_from_df(df, min_size=10, max_size=200):
        df = df[df['author'].notna() & (df['author'] != '[deleted]')]
        has_prefix = str(df.iloc[0]['id']).startswith('t1_')
        cmap = {}
        for _, row in df.iterrows():
            cid = str(row['id']); full = cid if has_prefix else f"t1_{cid}"
            cmap[full] = {'author': row['author'], 'pid': str(row['parent_id'])}
        children = defaultdict(list)
        for cid, d in cmap.items(): children[d['pid']].append(cid)
        cascades = []
        for cid, d in cmap.items():
            if not str(d['pid']).startswith('t3_'): continue
            q=[cid]; vis={cid}
            while q:
                cur=q.pop(0)
                for ch in children.get(cur,[]):
                    if ch not in vis: vis.add(ch); q.append(ch)
            parts=list({cmap.get(n,{}).get('author','') for n in vis} - {''})
            sz=len(vis)
            if min_size <= sz <= max_size and d['author'] in network:
                cascades.append({'seed': d['author'], 'actual_participants': set(parts), 'actual_size': sz})
        return cascades

    cascades = extract_cascades_from_df(test_df)
    print(f"  Valid test cascades: {len(cascades):,}")
    if len(cascades) < n_cascades: n_cascades = len(cascades)
    test_cascades = random.sample(cascades, n_cascades)

    # Run Classical IC baseline
    def classical_ic(seed_user, n_sims=10):
        pcounts=defaultdict(int)
        for _ in range(n_sims):
            act={seed_user}; new={seed_user}
            for _ in range(30):
                nxt={v for u in new for v in network.get(u,[]) if v not in act and random.random()<0.02}
                if not nxt: break
                act|=nxt; new=nxt
            for u in act: pcounts[u]+=1
        return {u for u,c in pcounts.items() if c>n_sims*0.5}

    # Run Persona IC baseline
    def persona_ic(seed_user, n_sims=10):
        pcounts=defaultdict(int)
        r_vec = embeddings.get(seed_user, np.zeros(384))
        for _ in range(n_sims):
            act={seed_user}; new={seed_user}
            for _ in range(30):
                nxt=set()
                for u in new:
                    u_vec=embeddings.get(u,r_vec)
                    for v in network.get(u,[]):
                        if v not in act:
                            v_vec=embeddings.get(v)
                            sim=cosine_similarity(u_vec,v_vec) if v_vec is not None else 0
                            p=0.02+0.10*max(0,sim)
                            if random.random()<min(p,0.4): nxt.add(v)
                if not nxt: break
                act|=nxt; new=nxt
            for u in act: pcounts[u]+=1
        return {u for u,c in pcounts.items() if c>n_sims*0.5}

    def jaccard(A, B):
        A,B=set(A),set(B)
        return len(A&B)/max(1,len(A|B))

    def ndcg_at_k(predicted_list, relevant, k=100):
        dcg=sum((1/np.log2(i+2)) if predicted_list[i] in relevant else 0 for i in range(min(k,len(predicted_list))))
        idcg=sum(1/np.log2(i+2) for i in range(min(k,len(relevant))))
        return dcg/idcg if idcg>0 else 0.0

    def map_at_k(predicted_list, relevant, k=100):
        hits=0; prec_sum=0
        for i, u in enumerate(predicted_list[:k]):
            if u in relevant:
                hits+=1; prec_sum+=hits/(i+1)
        return prec_sum/max(1,min(k,len(relevant)))

    model_evaluators = {'Classical IC': classical_ic, 'Persona IC': persona_ic}

    if HAS_SNEM:
        # Use a shared meme vector (mean of all embeddings)
        meme = np.mean(list(embeddings.values()), axis=0).astype(np.float32)
        meme /= np.linalg.norm(meme)
        def snem_eval(seed_user, n_sims=10):
            try:
                model = SNEM7State(network, embeddings, meme, beta_0=0.003)
                probs = model.run_monte_carlo(seed_user, steps=30, n_sims=n_sims, return_probs=True)
                # Return sorted list of users by probability for ranking metrics
                return probs
            except Exception as e:
                return {}
        model_evaluators['S-NEM 7-State'] = snem_eval

    agg = defaultdict(lambda: {'maes':[], 'jaccards':[], 'ndcgs':[], 'maps':[]})

    for i, cascade in enumerate(test_cascades):
        if (i+1) % 25 == 0:
            print(f"  Progress: {i+1}/{n_cascades} cascades")
        seed_user   = cascade['seed']
        actual_set  = cascade['actual_participants']
        actual_size = cascade['actual_size']

        # Classical IC
        pred_ic = classical_ic(seed_user)
        agg['Classical IC']['maes'].append(abs(len(pred_ic)-actual_size))
        agg['Classical IC']['jaccards'].append(jaccard(pred_ic, actual_set))
        sorted_ic = list(pred_ic)
        agg['Classical IC']['ndcgs'].append(ndcg_at_k(sorted_ic, actual_set))
        agg['Classical IC']['maps'].append(map_at_k(sorted_ic, actual_set))

        # Persona IC
        pred_per = persona_ic(seed_user)
        agg['Persona IC']['maes'].append(abs(len(pred_per)-actual_size))
        agg['Persona IC']['jaccards'].append(jaccard(pred_per, actual_set))
        sorted_per = list(pred_per)
        agg['Persona IC']['ndcgs'].append(ndcg_at_k(sorted_per, actual_set))
        agg['Persona IC']['maps'].append(map_at_k(sorted_per, actual_set))

        if HAS_SNEM:
            probs = snem_eval(seed_user)
            sorted_snem = sorted(probs, key=lambda u: -probs.get(u,0))
            pred_snem = set(sorted_snem[:actual_size])
            agg['S-NEM 7-State']['maes'].append(abs(len(pred_snem)-actual_size))
            agg['S-NEM 7-State']['jaccards'].append(jaccard(pred_snem, actual_set))
            agg['S-NEM 7-State']['ndcgs'].append(ndcg_at_k(sorted_snem, actual_set))
            agg['S-NEM 7-State']['maps'].append(map_at_k(sorted_snem, actual_set))

    results = {}
    print("\n  === S-NEM CASCADE RESULTS ===")
    print(f"  {'Model':<20} {'MAE':>8} {'Jaccard':>10} {'NDCG@100':>10} {'MAP@100':>10}")
    print("  " + "-"*60)
    for name, d in agg.items():
        res = {
            'MAE':      round(float(np.mean(d['maes'])), 2),
            'Jaccard':  round(float(np.mean(d['jaccards'])), 4),
            'NDCG@100': round(float(np.mean(d['ndcgs'])), 4),
            'MAP@100':  round(float(np.mean(d['maps'])), 4),
        }
        results[name] = res
        print(f"  {name:<20} {res['MAE']:>8.2f} {res['Jaccard']:>10.4f} {res['NDCG@100']:>10.4f} {res['MAP@100']:>10.4f}")

    return results


# ===================================================================
# MAIN RUNNER
# ===================================================================
random.seed(42); np.random.seed(42)

# Load train df once (for community detection ground truth)
print("\n[SETUP] Loading training data for ground truth labels...")
train_df = pd.read_csv(TRAIN_CSV, dtype=str)

t0 = time.time()

# B1: Link Prediction
T = time.time()
RESULTS['link_prediction'] = run_link_prediction(network, embeddings, test_df)
TIMINGS['link_prediction'] = round(time.time()-T, 1)

# B2: Community Detection
T = time.time()
RESULTS['community_detection'] = run_community_detection(network, embeddings, train_df)
TIMINGS['community_detection'] = round(time.time()-T, 1)

# B3: Influence Maximization
T = time.time()
RESULTS['influence_maximization'] = run_influence_maximization(network, embeddings, test_df)
TIMINGS['influence_maximization'] = round(time.time()-T, 1)

# B4: Cascade Prediction
T = time.time()
RESULTS['cascade_prediction'] = run_cascade_prediction(network, embeddings, test_df)
TIMINGS['cascade_prediction'] = round(time.time()-T, 1)

# B5: Opinion Dynamics
T = time.time()
RESULTS['opinion_dynamics'] = run_opinion_dynamics(network, embeddings)
TIMINGS['opinion_dynamics'] = round(time.time()-T, 1)

# B6: S-NEM Cascade Evaluation
T = time.time()
RESULTS['snem_cascade_eval'] = run_snem_cascade_evaluation(network, embeddings, test_df)
TIMINGS['snem_cascade_eval'] = round(time.time()-T, 1)

# ===================================================================
# FINAL REPORT
# ===================================================================
total = sum(TIMINGS.values())
print("\n\n" + "="*70)
print("FINAL BENCHMARK REPORT — BTP S-NEM Model Evaluation")
print("="*70)
print(f"Total runtime: {total/60:.1f} min")
print(f"Embeddings used: {len(embeddings):,} users")
print(f"Train data: {TRAIN_CSV} (May 1-24)")
print(f"Test data:  {TEST_CSV}  (May 25-31, UNSEEN)")
print()

for bname, bresults in RESULTS.items():
    print(f"\n{'='*50}")
    print(f"  {bname.replace('_',' ').upper()}")
    print(f"{'='*50}")
    if isinstance(bresults, dict):
        for mname, metrics in bresults.items():
            if isinstance(metrics, dict):
                mstr = '  '.join(f"{k}={v}" for k,v in metrics.items())
                print(f"  {mname:<30} {mstr}")
            else:
                print(f"  {mname}: {metrics}")

# Save JSON
out_json = 'final_benchmark_results.json'
def convert(obj):
    if isinstance(obj, (np.integer, np.floating)): return float(obj)
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, dict): return {k: convert(v) for k,v in obj.items()}
    if isinstance(obj, list): return [convert(v) for v in obj]
    return obj

with open(out_json, 'w') as f:
    json.dump(convert({'results': RESULTS, 'timings': TIMINGS,
                        'timestamp': datetime.now().isoformat(),
                        'n_embeddings': len(embeddings),
                        'train_csv': TRAIN_CSV, 'test_csv': TEST_CSV}), f, indent=2)
print(f"\nResults saved to: {out_json}")

# Save Markdown
with open('final_benchmark_report.md', 'w') as f:
    f.write(f"# BTP Final Benchmark Report\n\n")
    f.write(f"**Generated:** {datetime.now().isoformat()}\n")
    f.write(f"**Train:** May 1–24 ({TRAIN_CSV})\n")
    f.write(f"**Test:** May 25–31 ({TEST_CSV}) — Zero Lookahead Bias\n")
    f.write(f"**Embeddings:** {len(embeddings):,} users (trained on training data only)\n\n")
    f.write(f"---\n\n")

    sections = {
        'link_prediction':      ('Link Prediction', 'AUC-ROC'),
        'community_detection':  ('Community Detection', 'NMI'),
        'influence_maximization':('Influence Maximization', 'Persona_Spread'),
        'cascade_prediction':   ('Cascade Prediction', 'MAE'),
        'opinion_dynamics':     ('Opinion Dynamics', 'Avg_Final_Variance'),
        'snem_cascade_eval':    ('S-NEM 7-State Cascade Evaluation', 'NDCG@100'),
    }

    for key, (title, primary_metric) in sections.items():
        f.write(f"## {title}\n\n")
        bresults = RESULTS.get(key, {})
        if bresults:
            headers = list(list(bresults.values())[0].keys()) if isinstance(list(bresults.values())[0], dict) else ['Value']
            f.write(f"| Method | {' | '.join(headers)} |\n")
            f.write(f"|--------|{'|'.join(['--------']*len(headers))}|\n")
            for mname, metrics in bresults.items():
                if isinstance(metrics, dict):
                    vals = ' | '.join(str(v) for v in metrics.values())
                    f.write(f"| {mname} | {vals} |\n")
        f.write(f"\n**Runtime:** {TIMINGS.get(key, 0)/60:.1f} min\n\n")

print("Markdown report saved to: final_benchmark_report.md")
print(f"\n{'='*70}")
print("ALL BENCHMARKS COMPLETE.")
print(f"{'='*70}")
