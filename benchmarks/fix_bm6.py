import sys, json, random, os
import numpy as np
import pandas as pd
from collections import defaultdict
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.abspath('..'))
from benchmarks.data_utils import load_network, load_embeddings, cosine_similarity
from core.simulate_semantic_epidemic_v2 import SNEM7State

network = load_network('reply')
embeddings = load_embeddings(as_matrix=False)
test_df = pd.read_csv('../datasets/fandom_test_may2015.csv', dtype=str)

random.seed(42); np.random.seed(42)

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
test_cascades = random.sample(cascades, min(len(cascades), 100))

def jaccard(A, B): return len(set(A)&set(B))/max(1,len(set(A)|set(B)))
def ndcg_at_k(predicted_list, relevant, k=100):
    dcg=sum((1/np.log2(i+2)) if predicted_list[i] in relevant else 0 for i in range(min(k,len(predicted_list))))
    idcg=sum(1/np.log2(i+2) for i in range(min(k,len(relevant))))
    return dcg/idcg if idcg>0 else 0.0
def map_at_k(predicted_list, relevant, k=100):
    hits=0; prec_sum=0
    for i, u in enumerate(predicted_list[:k]):
        if u in relevant: hits+=1; prec_sum+=hits/(i+1)
    return prec_sum/max(1,min(k,len(relevant)))

agg = {'S-NEM 7-State': {'maes':[], 'jaccards':[], 'ndcgs':[], 'maps':[]}}

for i, cascade in enumerate(test_cascades):
    seed = cascade['seed']
    actual_parts = cascade['actual_participants']
    if not actual_parts: continue
    
    meme_vec = embeddings.get(seed, np.zeros(384))
    snem = SNEM7State(network, embeddings, meme_vec, beta_0=0.005)
    
    try:
        mc_res = snem.run_monte_carlo(seed, steps=20, n_sims=5)
        inf_probs = mc_res['user_inf_prob']
        
        pred_size = max(mc_res['I']) + max(mc_res['B']) + mc_res['R'][-1]
        pred_parts = {u for u, p in inf_probs.items() if p > 0.05}
        
        agg['S-NEM 7-State']['maes'].append(abs(pred_size - cascade['actual_size']))
        agg['S-NEM 7-State']['jaccards'].append(jaccard(pred_parts, actual_parts))
        
        ranked = [u for u, p in sorted(inf_probs.items(), key=lambda x: -x[1])]
        agg['S-NEM 7-State']['ndcgs'].append(ndcg_at_k(ranked, actual_parts))
        agg['S-NEM 7-State']['maps'].append(map_at_k(ranked, actual_parts))
    except Exception as e:
        pass

for k, v in agg.items():
    print(f"{k} MAE:{np.mean(v['maes']):.2f} Jac:{np.mean(v['jaccards']):.4f} NDCG:{np.mean(v['ndcgs']):.4f} MAP:{np.mean(v['maps']):.4f}")

