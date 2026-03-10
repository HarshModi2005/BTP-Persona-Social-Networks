
import os
import argparse
import numpy as np
import json
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigs

# Local imports
from data_utils import load_network, load_embeddings, sample_users

# === Configuration ===
MODEL_PATH = os.path.join(os.getcwd(), 'all-MiniLM-L6-v2')
# Disable parallel tokenization to avoid deadlocks (Critical for Mac)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# === 7-State S-NEM Class (Complex Contagion Update) ===
class SNEM7StatePredictor:
    """
    Advanced Movie Reception Predictor using Semantic Complex Contagion
    
    States:
    0: Susceptible (Unaware)
    1: Exposed (Aware but Undecided)
    2: Viewer (Watching)
    3: Fan (Positive Engagement)
    4: [Unused/Removed as per request]
    5: Booster (Super-spreader)
    6: Ignorer (Decided NOT to watch)
    
    Logic:
    - Awareness (S->E): Simple Contagion (1 exposure allows awareness)
    - Action (E->V): Complex Contagion (Needs Social Proof OR High Interest)
    - Reaction (V->3/5): Based on Resonance
    """
    
    def __init__(self, network, embeddings, plot_text, sample_size=5000):
        print("Initializing S-NEM Social Filter Engine...")
        
        # 1. Prepare Data
        self.full_network = network
        self.full_embeddings = embeddings
        
        # Sample for performance if needed
        active_users = list(set(network.keys()) & set(embeddings.keys()))
        if len(active_users) > sample_size:
            print(f"Sampling {sample_size} representative users from {len(active_users)} total...")
            self.users = sample_users(network, sample_size, strategy='diverse')
        else:
            self.users = active_users
            
        self.n_users = len(self.users)
        self.u2i = {u: i for i, u in enumerate(self.users)}
        self.i2u = {i: u for i, u in enumerate(self.users)}
        
        # 2. Encode Plot
        print("Encoding Plot Semantics...")
        self.meme_vector = self._get_embedding(plot_text)
        
        # 3. Build Matrices
        self._build_semantic_matrices()
        
    def _mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def _get_embedding(self, text):
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = AutoModel.from_pretrained(MODEL_PATH)
        encoded_input = tokenizer([text], padding=True, truncation=True, return_tensors='pt')
        with torch.no_grad():
            model_output = model(**encoded_input)
        sentence_embeddings = self._mean_pooling(model_output, encoded_input['attention_mask'])
        sentence_embeddings = F.normalize(sentence_embeddings, p=2, dim=1)
        return sentence_embeddings[0].numpy()

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def _build_semantic_matrices(self):
        print("Computing Semantic Resonance & Social Weights...")
        
        # A. User Matrix (U)
        U = np.zeros((self.n_users, 384))
        for i, u in enumerate(self.users):
            U[i] = self.full_embeddings[u]
            
        # B. Semantic Resonance (Psi)
        alpha, theta = 5.0, 0.2
        cos_sims = np.dot(U, self.meme_vector)
        self.psi = self._sigmoid(alpha * (cos_sims - theta))
        
        # C. Transmission Matrix (Beta)
        beta_0 = 0.15
        lambda_h = 0.5 
        
        rows, cols, data = [], [], []
        
        for u in self.users:
            if u not in self.full_network: continue
            i = self.u2i[u]
            
            neighbors = [n for n in self.full_network[u] if n in self.u2i]
            if not neighbors: continue
            
            n_indices = [self.u2i[n] for n in neighbors]
            n_vecs = U[n_indices]
            sims = np.dot(n_vecs, U[i]) 
            phi = 1.0 + lambda_h * np.maximum(0, sims)
            
            for k, v_idx in enumerate(n_indices):
                val = beta_0 * self.psi[v_idx] * phi[k]
                rows.append(v_idx) 
                cols.append(i)     
                data.append(val)
                
        self.adj_matrix = csr_matrix((data, (rows, cols)), shape=(self.n_users, self.n_users))
        self.binary_adj = self.adj_matrix.copy()
        self.binary_adj.data[:] = 1.0 # For counting neighbors
        
        try:
            eig_val = eigs(self.adj_matrix, k=1, which='LM', return_eigenvectors=False)
            self.R0 = np.real(eig_val[0])
        except:
            self.R0 = 0.0
            
    def run_simulation(self, steps=20):
        print(f"Running Social Filter Simulation (Complex Contagion)...")
        
        # Seeds: Top 1% by Resonance
        n_seeds = max(5, int(0.01 * self.n_users))
        seeds = np.argsort(self.psi)[-n_seeds:]
        
        # States: 0:S, 1:E, 2:V, 3:Fan, 5:Booster, 6:Ignorer
        states = np.zeros(self.n_users, dtype=int)
        states[:] = 0 
        states[seeds] = 5 
        
        history = {s: [] for s in [0, 1, 2, 3, 5, 6]}
        
        for t in range(steps):
            new_states = states.copy()
            
            # 1. S -> E (Awareness - Simple Contagion)
            active_mask = np.isin(states, [2, 3, 5]) 
            # Note: Viewers(2) also spread awareness, but maybe less effectively? let's assume yes.
            
            # Pressure calculation
            active_vec = active_mask.astype(float)
            pressure = self.adj_matrix @ active_vec
            prob_inf = 1 - np.exp(-pressure)
            
            susceptible = (states == 0)
            roll = np.random.random(self.n_users)
            new_states[susceptible & (roll < prob_inf)] = 1 
            
            # 2. E -> V OR E -> 6 (The Social Filter)
            # This is the "Bother to watch" step.
            # Requires: (Resonance > 0.6) OR (Fraction_Active_Neighbors > 0.1)
            # If not met -> State 6 (Ignorer)
            
            exposed = (states == 1)
            if np.any(exposed):
                # Count active neighbors
                n_active_neighbors = self.binary_adj @ active_vec
                n_total_neighbors = self.binary_adj @ np.ones(self.n_users)
                # Avoid div by zero
                n_total_neighbors[n_total_neighbors == 0] = 1
                frac_active = n_active_neighbors / n_total_neighbors
                
                # Filter Logic
                high_interest = (self.psi > 0.65) # Intrinsic motivation
                social_pressure = (frac_active > 0.05) # Social motivation (5% friends watching)
                
                will_watch = high_interest | social_pressure
                
                # Transition
                # Those who watch become Viewers (2)
                new_states[exposed & will_watch] = 2
                # Those who don't 'bother', become Ignorers (6)
                new_states[exposed & ~will_watch] = 6
                
            # 3. V -> Fan(3) or Booster(5)
            # Reaction step
            viewers = (states == 2)
            if np.any(viewers):
                # High resonance -> Booster
                new_states[viewers & (self.psi > 0.85)] = 5
                # Mid resonance -> Fan
                new_states[viewers & (self.psi > 0.5) & (self.psi <= 0.85)] = 3
                # Low resonance -> Stay Viewer (or mild fan)
            
            states = new_states
            
            for s in [0, 1, 2, 3, 5, 6]:
                history[s].append(np.sum(states == s))
                
        return history, states

    def analyze_results(self, history, final_states, output_plot=None):
        # Metrics
        total_reach = np.sum(np.isin(final_states, [2, 3, 5])) # Only active watchers
        peak_boosters = max(history[5])
        
        # Audience Score: Weighted Avg of Engaged Users
        # V(2)=5.0+Res, Fan(3)=Boosted, Booster(5)=Max Boost
        
        engaged_indices = np.where(np.isin(final_states, [2, 3, 5]))[0]
        if len(engaged_indices) == 0:
            return 0, 0, "FLOP (No Viewers)", 0
            
        final_ratings = []
        for i in engaged_indices:
            state = final_states[i]
            res = self.psi[i]
            
            base_score = 5.0 + (res * 5.0) # 0-10 based on pure taste
            
            # Modify by State Social Proof
            if state == 5: # Booster
                score = min(10, base_score + 1.5)
            elif state == 3: # Fan
                score = min(10, base_score + 0.5)
            else: # Viewer
                score = base_score * 0.95 # Passive consumption usually slightly less hype
                
            final_ratings.append(score)
            
        avg_rating = np.mean(final_ratings)
        variance = np.var(final_ratings)
        
        # Market Prediction
        if self.R0 > 2.0 and peak_boosters > 500:
            mkt = "BLOCKBUSTER (Viral)"
        elif avg_rating > 8.5:
            mkt = "CRITICAL ACCLAIM (Niche)"
        elif total_reach < 500:
            mkt = "FLOP (Low Engagement)"
        else:
            mkt = "AVERAGE PERFORMANCE"
            
        # Plotting
        if output_plot:
            try:
                import matplotlib.pyplot as plt
                plt.figure(figsize=(10, 6))
                plt.hist(final_ratings, bins=30, range=(1, 10), color='#2196F3', edgecolor='black', alpha=0.8)
                plt.title(f'Distribution of Predicted Ratings (Filtered Viewers)\nAvg: {avg_rating:.2f} | Reach: {total_reach} users')
                plt.xlabel('Rating (1-10)')
                plt.ylabel('Count of Users')
                plt.axvline(avg_rating, color='red', linestyle='dashed', linewidth=2, label=f'Mean: {avg_rating:.2f}')
                plt.grid(axis='y', alpha=0.3)
                plt.legend()
                plt.tight_layout()
                plt.savefig(output_plot)
                plt.close()
                print(f"📊 Visualization saved to: {output_plot}")
            except ImportError:
                print("Warning: matplotlib not installed, skipping plot.")
            except Exception as e:
                print(f"Error plotting: {e}")
            
        return avg_rating, variance, mkt, total_reach

# === Main Entry ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', type=str, required=True, help="Plot text file")
    args = parser.parse_args()
    
    with open(args.file, 'r') as f:
        plot_text = f.read()
    
    fname = os.path.basename(args.file)
    print(f"\n🎬 PREDICTING RECEPTION FOR: {fname}")
    print("-" * 50)
    
    # Load Data
    net = load_network('reply')
    emb = load_embeddings(as_matrix=False)
    
    # Run Engine
    engine = SNEM7StatePredictor(net, emb, plot_text, sample_size=10000)
    history, final_states = engine.run_simulation(steps=25)
    
    # Analyze
    plot_filename = fname.replace('.txt', '_complex_dist.png')
    rating, var, prediction, reach = engine.analyze_results(history, final_states, output_plot=plot_filename)
    
    print("\n" + "="*50)
    print(f"📊 S-NEM COMPLEX CONTAGION FORECAST")
    print("="*50)
    print(f"⭐ Predicted Rating:     {rating:.2f} / 10.0")
    print(f"📉 Polarization Factor:  {var:.2f} (Variance)")
    print(f"🦠 Viral R0 Score:       {engine.R0:.2f}")
    print(f"📢 Total Reach:          {reach} users (Filtered by Social Proof)")
    print("-" * 50)
    print(f"🚀 MARKET VERDICT:       {prediction}")
    print("="*50)
