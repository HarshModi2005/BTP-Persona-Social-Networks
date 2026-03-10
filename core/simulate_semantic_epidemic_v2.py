"""
Semantic Network Epidemic Model v2 (7-State)
=============================================
Full implementation with granular engagement states and influence weights.

States:
    S - Susceptible (not exposed)
    E - Exposed (content in feed)
    V - Viewer (passive consumption)
    P - Passive engager (likes/comments)
    I - Active sharer
    B - Booster/Influencer amplification
    R - Recovered/Immune
"""

import numpy as np
import json
import random
from typing import Dict, List, Tuple
from collections import defaultdict
import scipy.sparse as sp
from scipy.sparse.linalg import eigs
from scipy.integrate import solve_ivp

def cosine_similarity(v1, v2):
    """Cosine similarity for normalized vectors."""
    return np.dot(v1, v2)

class SNEM7State:
    """
    Full 7-state Semantic Network Epidemic Model with Influence.
    """
    def __init__(
        self,
        network_adj: Dict[str, List[str]],
        user_embeddings: Dict[str, np.ndarray],
        meme_vector: np.ndarray,
        influence_scores: Dict[str, float] = None,
        # Semantic parameters
        beta_0: float = 0.005,
        alpha: float = 5.0,
        theta: float = 0.2,
        lambda_h: float = 0.5,
        gamma_0: float = 0.1,
        kappa: float = 0.5,
        # Transition rates
        epsilon: float = 0.3,   # E → I (direct activation)
        rho: float = 0.2,       # E → P (passive engagement)
        mu: float = 0.05,       # E → B (direct boost)
        eta: float = 0.4,       # V → I (viewer to sharer)
        nu: float = 0.3,        # V → P (viewer to passive)
        zeta: float = 0.5,      # P → I (passive to active)
        tau: float = 0.1,       # P → R (passive drop-off)
        beta_boost: float = 0.1, # I → B (activation boost)
        gamma_B: float = 0.15,  # B → R (booster recovery)
        eta_B: float = 2.0      # Booster amplification factor
    ):
        self.network = network_adj
        self.embeddings = user_embeddings
        self.meme = meme_vector
        
        # Parameters
        self.beta_0 = beta_0
        self.alpha = alpha
        self.theta = theta
        self.lambda_h = lambda_h
        self.gamma_0 = gamma_0
        self.kappa = kappa
        
        # Transition rates
        self.epsilon = epsilon
        self.rho = rho
        self.mu = mu
        self.eta = eta
        self.nu = nu
        self.zeta = zeta
        self.tau = tau
        self.beta_boost = beta_boost
        self.gamma_B = gamma_B
        self.eta_B = eta_B
        
        # User mapping
        self.users = sorted(list(set(network_adj.keys()) & set(user_embeddings.keys())))
        self.n_users = len(self.users)
        self.u2i = {u: i for i, u in enumerate(self.users)}
        self.i2u = {i: u for i, u in enumerate(self.users)}
        
        print(f"7-State S-NEM Initialized: {self.n_users} users")
        
        # Compute influence scores
        if influence_scores is None:
            # Default: degree centrality (normalized)
            degrees = {u: len(network_adj[u]) for u in self.users}
            max_deg = max(degrees.values()) if degrees else 1
            self.influence = {u: degrees[u] / max_deg for u in self.users}
        else:
            # Normalize to mean = 1
            mean_inf = np.mean(list(influence_scores.values()))
            self.influence = {u: influence_scores.get(u, 1.0) / mean_inf 
                             for u in self.users}
        
        # Precompute rates
        self._compute_rates()
        
    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
        
    def _compute_rates(self):
        print("Computing semantic rates...")
        
        # Topic resonance
        U = np.array([self.embeddings[self.i2u[i]] for i in range(self.n_users)])
        cos_sim_meme = U @ self.meme
        self.psi = self._sigmoid(self.alpha * (cos_sim_meme - self.theta))
        
        # Recovery rate (semantic)
        cos_clamped = np.clip(cos_sim_meme, -1, 1)
        self.gamma = self.gamma_0 * (1.0 - self.kappa * cos_clamped)
        self.gamma = np.maximum(self.gamma, 0.01)
        
        # Transmission matrix (sparse, influence-weighted)
        rows, cols, data = [], [], []
        
        for u_name, neighbors in self.network.items():
            if u_name not in self.u2i:
                continue
            i = self.u2i[u_name]
            vec_i = self.embeddings[u_name]
            
            for v_name in neighbors:
                if v_name not in self.u2i:
                    continue
                j = self.u2i[v_name]
                vec_j = self.embeddings[v_name]
                
                # Influence weight
                ell_j = self.influence[v_name]
                
                # Homophily
                cos_ij = np.dot(vec_i, vec_j)
                phi_ij = 1.0 + self.lambda_h * max(0, cos_ij)
                
                # Beta with influence
                beta_val = ell_j * self.beta_0 * self.psi[j] * phi_ij
                
                rows.append(j)
                cols.append(i)
                data.append(beta_val)
        
        self.B = sp.csr_matrix((data, (rows, cols)), shape=(self.n_users, self.n_users))
        print(f"Computed influence-weighted B matrix with {len(data)} edges.")
    
    def run_ode(self, seed_user: str, max_time: float = 50.0):
        """
        Run deterministic 7N-dimensional ODE simulation.
        """
        if seed_user not in self.u2i:
            return None
        
        seed_idx = self.u2i[seed_user]
        
        # Initial conditions: 7 states per user
        y0 = np.zeros(7 * self.n_users)
        
        # S[i] = y[i]
        # E[i] = y[N + i]
        # V[i] = y[2N + i]
        # P[i] = y[3N + i]
        # I[i] = y[4N + i]
        # B[i] = y[5N + i]
        # R[i] = y[6N + i]
        
        # Initialize: everyone Susceptible except seed (Exposed)
        y0[:self.n_users] = 1.0
        y0[seed_idx] = 0.0
        y0[self.n_users + seed_idx] = 1.0  # Seed starts Exposed
        
        def deriv(t, y):
            S = y[:self.n_users]
            E = y[self.n_users : 2*self.n_users]
            V = y[2*self.n_users : 3*self.n_users]
            P = y[3*self.n_users : 4*self.n_users]
            I = y[4*self.n_users : 5*self.n_users]
            B = y[5*self.n_users : 6*self.n_users]
            R = y[6*self.n_users :]
            
            # Force of exposure: Λ_i = Σ A_ij β_ij (I_j + η_B * B_j)
            infectious = I + self.eta_B * B
            Lambda = self.B @ infectious
            
            # Transitions
            dS = -S * Lambda
            dE = S * Lambda - (self.epsilon + self.rho + self.mu) * E
            dV = self.epsilon * E - (self.eta + self.nu) * V
            dP = self.rho * E + self.nu * V - (self.zeta + self.tau) * P
            dI = self.eta * V + self.zeta * P - self.gamma * I
            dB = self.mu * E + self.beta_boost * I - self.gamma_B * B
            dR = self.gamma * I + self.gamma_B * B + self.tau * P
            
            return np.concatenate([dS, dE, dV, dP, dI, dB, dR])
        
        print("Solving 7-state ODE...")
        sol = solve_ivp(deriv, (0, max_time), y0, t_eval=np.linspace(0, max_time, 100))
        
        N = self.n_users
        results = {
            't': sol.t.tolist(),
            'S': np.sum(sol.y[:N], axis=0).tolist(),
            'E': np.sum(sol.y[N:2*N], axis=0).tolist(),
            'V': np.sum(sol.y[2*N:3*N], axis=0).tolist(),
            'P': np.sum(sol.y[3*N:4*N], axis=0).tolist(),
            'I': np.sum(sol.y[4*N:5*N], axis=0).tolist(),
            'B': np.sum(sol.y[5*N:6*N], axis=0).tolist(),
            'R': np.sum(sol.y[6*N:], axis=0).tolist(),
        }
        return results
    
    def run_monte_carlo(self, seed_user: str, steps: int = 50, n_sims: int = 10, return_set: bool = False, return_probs: bool = False):
        """
        Stochastic 7-state simulation.
        Options:
        - return_set: Returns set of users active in >50% of sims.
        - return_probs: Returns dict {user: probability} based on infection frequency.
        - Default: Returns average trajectory dict.
        """
        if seed_user not in self.u2i:
            if return_probs: return {}
            if return_set: return set()
            return None
        
        seed_idx = self.u2i[seed_user]
        all_trajectories = []
        infection_counts = defaultdict(int)
        
        for sim in range(n_sims):
            # States: 0=S, 1=E, 2=V, 3=P, 4=I, 5=B, 6=R
            states = np.zeros(self.n_users, dtype=int)
            states[seed_idx] = 1  # Seed starts Exposed
            
            ever_active = {seed_idx} # Track I or B
            
            trajectory = {s: [] for s in ['S', 'E', 'V', 'P', 'I', 'B', 'R']}
            
            for step in range(steps):
                # Count states
                counts = {s: np.sum(states == i) for i, s in enumerate(['S', 'E', 'V', 'P', 'I', 'B', 'R'])}
                for s, c in counts.items():
                    trajectory[s].append(c)
                
                new_states = states.copy()
                
                # Exposure: S → E
                # Optim: Iterate active nodes to find neighbors
                infectious_indices = np.where((states == 4) | (states == 5))[0]
                
                for j_idx in infectious_indices:
                    j_name = self.i2u[j_idx]
                    boost = self.eta_B if states[j_idx] == 5 else 1.0
                    
                    for i_name in self.network.get(j_name, []):
                        if i_name not in self.u2i: continue
                        i = self.u2i[i_name]
                        
                        if states[i] == 0: # Susceptible
                             beta_val = self.B[i, j_idx]
                             prob = 1 - np.exp(-beta_val * boost)
                             if random.random() < prob:
                                 new_states[i] = 1 # Exposed

                # [Transitions for E, V, P, I, B]
                # E->...
                exposed = np.where(states == 1)[0]
                for i in exposed:
                    r = random.random()
                    if r < self.epsilon: new_states[i] = 2
                    elif r < self.epsilon + self.rho: new_states[i] = 3
                    elif r < self.epsilon + self.rho + self.mu: new_states[i] = 5

                # V->...
                viewers = np.where(states == 2)[0]
                for i in viewers:
                    r = random.random()
                    if r < self.eta: new_states[i] = 4
                    elif r < self.eta + self.nu: new_states[i] = 3

                # P->...
                passive = np.where(states == 3)[0]
                for i in passive:
                    r = random.random()
                    if r < self.zeta: new_states[i] = 4
                    elif r < self.zeta + self.tau: new_states[i] = 6

                # I->...
                active = np.where(states == 4)[0]
                for i in active:
                    r = random.random()
                    if r < self.gamma[i]: new_states[i] = 6
                    elif r < self.gamma[i] + self.beta_boost: new_states[i] = 5

                # B->...
                boosters = np.where(states == 5)[0]
                for i in boosters:
                    if random.random() < self.gamma_B: new_states[i] = 6
                
                states = new_states
                
                # Track user engagement (I or B or P)
                active_now = np.where((states == 3) | (states == 4) | (states == 5))[0]
                for idx in active_now:
                    ever_active.add(idx)
                    
            all_trajectories.append(trajectory)
            for u in ever_active:
                infection_counts[u] += 1
        
        if return_probs:
            # Return dict {user_id: likelihood}
            return {self.i2u[u]: c / n_sims for u, c in infection_counts.items()}
            
        if return_set:
            threshold = n_sims / 2
            return {self.i2u[u] for u, c in infection_counts.items() if c >= threshold}

        # Average across simulations
        avg_trajectory = {}
        for state in ['S', 'E', 'V', 'P', 'I', 'B', 'R']:
            avg_trajectory[state] = np.mean([t[state] for t in all_trajectories], axis=0).tolist()
        
        return avg_trajectory

if __name__ == "__main__":
    print("7-State S-NEM Implementation Complete")
    print("Usage: from simulate_semantic_epidemic_v2 import SNEM7State")
