"""
Semantic Network Epidemic Model v2 (7-State)
=============================================
Full implementation with granular engagement states, influence weights,
and persona-dependent transitions at every stage.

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
from typing import Dict, List, Tuple, Optional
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

    All internal transitions are persona-dependent. Transmission includes
    receiver-side resonance. Exposure uses a saturating (diminishing returns)
    form. Optional content aging via temporal decay.
    """
    def __init__(
        self,
        network_adj: Dict[str, List[str]],
        user_embeddings: Dict[str, np.ndarray],
        meme_vector: np.ndarray,
        influence_scores: Dict[str, float] = None,
        edge_weights: Dict[str, Dict[str, float]] = None,
        # Semantic parameters
        beta_0: float = 0.005,
        alpha: float = 5.0,
        theta: float = 0.2,
        lambda_h: float = 0.5,
        gamma_0: float = 0.1,
        kappa: float = 0.5,
        # Base transition rates
        epsilon_0: float = 0.3,
        rho_0: float = 0.2,
        mu_0: float = 0.05,
        eta_0: float = 0.4,
        nu_0: float = 0.3,
        zeta_0: float = 0.5,
        tau_0: float = 0.1,
        beta_boost_0: float = 0.1,
        gamma_B_0: float = 0.15,
        eta_B: float = 2.0,
        # Persona modulation parameters
        lambda_epsilon: float = 0.5,
        lambda_nu: float = 0.2,
        lambda_zeta: float = 0.3,
        lambda_b: float = 0.2,
        kappa_tau: float = 0.4,
        kappa_B: float = 0.6,
        # Content aging
        lambda_t: float = 0.0,
        # Receiver resonance in beta
        use_receiver_resonance: bool = True,
    ):
        self.network = network_adj
        self.embeddings = user_embeddings
        self.meme = meme_vector
        self.edge_weights = edge_weights

        self.beta_0 = beta_0
        self.alpha = alpha
        self.theta = theta
        self.lambda_h = lambda_h
        self.gamma_0 = gamma_0
        self.kappa = kappa

        self.epsilon_0 = epsilon_0
        self.rho_0 = rho_0
        self.mu_0 = mu_0
        self.eta_0 = eta_0
        self.nu_0 = nu_0
        self.zeta_0 = zeta_0
        self.tau_0 = tau_0
        self.beta_boost_0 = beta_boost_0
        self.gamma_B_0 = gamma_B_0
        self.eta_B = eta_B

        self.lambda_epsilon = lambda_epsilon
        self.lambda_nu = lambda_nu
        self.lambda_zeta = lambda_zeta
        self.lambda_b = lambda_b
        self.kappa_tau = kappa_tau
        self.kappa_B = kappa_B

        self.lambda_t = lambda_t
        self.use_receiver_resonance = use_receiver_resonance

        # User mapping
        self.users = sorted(list(set(network_adj.keys()) & set(user_embeddings.keys())))
        self.n_users = len(self.users)
        self.u2i = {u: i for i, u in enumerate(self.users)}
        self.i2u = {i: u for i, u in enumerate(self.users)}

        print(f"7-State S-NEM Initialized: {self.n_users} users")

        if influence_scores is None:
            degrees = {u: len(network_adj[u]) for u in self.users}
            max_deg = max(degrees.values()) if degrees else 1
            self.influence = {u: degrees[u] / max_deg for u in self.users}
        else:
            mean_inf = np.mean(list(influence_scores.values()))
            self.influence = {u: influence_scores.get(u, 1.0) / mean_inf
                             for u in self.users}

        self._compute_rates()

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def _compute_rates(self):
        print("Computing semantic rates...")

        U = np.array([self.embeddings[self.i2u[i]] for i in range(self.n_users)])
        cos_sim_meme = U @ self.meme
        self.cos_sim_meme = np.clip(cos_sim_meme, -1, 1)
        self.psi = self._sigmoid(self.alpha * (self.cos_sim_meme - self.theta))

        influence_array = np.array([self.influence[self.i2u[i]] for i in range(self.n_users)])
        self.influence_array = influence_array

        # --- Per-user internal transition rates ---

        # Recovery: I → R
        self.gamma = np.maximum(
            self.gamma_0 * (1.0 - self.kappa * self.cos_sim_meme), 0.01)

        # Engagement deepening
        self.epsilon = self.epsilon_0 * (1.0 + self.lambda_epsilon * self.psi)
        self.rho = self.rho_0 * self.psi
        self.eta = self.eta_0 * self.psi
        self.nu = self.nu_0 * (1.0 + self.lambda_nu * self.psi)
        self.zeta = self.zeta_0 * (1.0 + self.lambda_zeta * self.psi)

        # Exit transitions
        self.tau = np.maximum(
            self.tau_0 * (1.0 - self.kappa_tau * self.cos_sim_meme), 0.01)
        self.gamma_B = np.maximum(
            self.gamma_B_0 * (1.0 - self.kappa_B * self.cos_sim_meme), 0.01)

        # Amplification (influence + persona)
        self.mu = self.mu_0 * self.psi * influence_array
        self.beta_boost = self.beta_boost_0 * influence_array * (1.0 + self.lambda_b * self.psi)

        # --- Safety clamp: outgoing rates per state must sum < 1 ---
        self._clamp_rate_sums()

        # --- Transmission matrix (sparse, influence-weighted) ---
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

                ell_j = self.influence[v_name]
                cos_ij = np.dot(vec_i, vec_j)
                phi_ij = 1.0 + self.lambda_h * max(0, cos_ij)

                beta_val = ell_j * self.beta_0 * self.psi[j] * phi_ij

                # Receiver-side resonance gate
                if self.use_receiver_resonance:
                    beta_val *= self.psi[i]

                # Edge weight from interaction history
                if self.edge_weights is not None:
                    w = self.edge_weights.get(u_name, {}).get(v_name, 1.0)
                    beta_val *= w

                rows.append(j)
                cols.append(i)
                data.append(beta_val)

        self.B = sp.csr_matrix((data, (rows, cols)), shape=(self.n_users, self.n_users))
        print(f"Computed B matrix: {len(data)} edges, receiver_psi={self.use_receiver_resonance}")

    def _clamp_rate_sums(self):
        """Ensure outgoing transition probabilities per state sum to < 1."""
        MAX_SUM = 0.95

        # E: epsilon + rho + mu
        e_sum = self.epsilon + self.rho + self.mu
        scale = np.where(e_sum > MAX_SUM, MAX_SUM / e_sum, 1.0)
        self.epsilon *= scale
        self.rho *= scale
        self.mu *= scale

        # V: eta + nu
        v_sum = self.eta + self.nu
        scale = np.where(v_sum > MAX_SUM, MAX_SUM / v_sum, 1.0)
        self.eta *= scale
        self.nu *= scale

        # P: zeta + tau
        p_sum = self.zeta + self.tau
        scale = np.where(p_sum > MAX_SUM, MAX_SUM / p_sum, 1.0)
        self.zeta *= scale
        self.tau *= scale

        # I: gamma + beta_boost
        i_sum = self.gamma + self.beta_boost
        scale = np.where(i_sum > MAX_SUM, MAX_SUM / i_sum, 1.0)
        self.gamma *= scale
        self.beta_boost *= scale

        # B: gamma_B (single outgoing)
        self.gamma_B = np.minimum(self.gamma_B, MAX_SUM)

    # ------------------------------------------------------------------
    # R0 computation
    # ------------------------------------------------------------------

    def _reach_through_probability(self):
        """
        Per-user probability that an Exposed individual eventually reaches
        an infectious state (I or B), absorbing through the E→V/P→I/B chain.
        Computed from the transition rates viewed as a discrete-time absorbing
        Markov chain per user.
        """
        eps = self.epsilon
        rho = self.rho
        mu = self.mu
        eta = self.eta
        nu = self.nu
        zeta = self.zeta
        tau = self.tau

        stay_E = 1.0 - eps - rho - mu
        stay_V = 1.0 - eta - nu
        stay_P = 1.0 - zeta - tau

        # Probability of eventually reaching I or B from E.
        # Direct path E→B with prob mu (immediate).
        # E→V path: prob eps, then from V, geometric series to reach I or P.
        #   V→I: eta / (eta + nu)  (conditional on leaving V)
        #   V→P: nu / (eta + nu)
        # E→P path: prob rho.
        # From P, reach I: zeta / (zeta + tau).

        p_leave_V = eta + nu
        p_V_to_I = np.where(p_leave_V > 0, eta / p_leave_V, 0.0)
        p_V_to_P = np.where(p_leave_V > 0, nu / p_leave_V, 0.0)

        p_leave_P = zeta + tau
        p_P_to_I = np.where(p_leave_P > 0, zeta / p_leave_P, 0.0)

        # From V: reach I directly, or go to P then maybe I
        p_infectious_from_V = p_V_to_I + p_V_to_P * p_P_to_I
        p_infectious_from_P = p_P_to_I

        p_leave_E = eps + rho + mu
        # Conditional on leaving E:
        p_E_to_V = np.where(p_leave_E > 0, eps / p_leave_E, 0.0)
        p_E_to_P = np.where(p_leave_E > 0, rho / p_leave_E, 0.0)
        p_E_to_B = np.where(p_leave_E > 0, mu / p_leave_E, 0.0)

        p_reach = p_E_to_B + p_E_to_V * p_infectious_from_V + p_E_to_P * p_infectious_from_P

        return np.clip(p_reach, 0, 1)

    def compute_R0(self):
        """
        Compute the basic reproduction number R₀ = ρ(Γ_eff⁻¹ B_eff).
        B_eff folds in the per-user reach-through probability.
        Returns the spectral radius (float).
        """
        p_reach = self._reach_through_probability()

        gamma_eff = self.gamma.copy()
        gamma_eff = np.maximum(gamma_eff, 1e-6)

        # Scale each column j of B by p_reach[j] / gamma_eff[j]
        # R0 = spectral_radius( diag(1/gamma) @ diag(p_reach) @ B )
        scale = p_reach / gamma_eff
        B_scaled = self.B.multiply(scale[np.newaxis, :])

        try:
            eigenvalues = eigs(B_scaled.tocsc(), k=min(6, self.n_users - 2),
                               which='LM', return_eigenvectors=False)
            R0 = float(np.max(np.abs(eigenvalues)))
        except Exception:
            # Fallback: power iteration estimate
            x = np.random.rand(self.n_users)
            for _ in range(200):
                x_new = B_scaled @ x
                norm = np.linalg.norm(x_new)
                if norm < 1e-15:
                    return 0.0
                x = x_new / norm
            R0 = float(np.linalg.norm(B_scaled @ x))

        return R0

    # ------------------------------------------------------------------
    # ODE simulation
    # ------------------------------------------------------------------

    def run_ode(self, seed_user: str, max_time: float = 50.0):
        if seed_user not in self.u2i:
            return None

        seed_idx = self.u2i[seed_user]
        N = self.n_users

        y0 = np.zeros(7 * N)
        y0[:N] = 1.0
        y0[seed_idx] = 0.0
        y0[N + seed_idx] = 1.0

        decay = self.lambda_t

        def deriv(t, y):
            S = y[:N]
            E = y[N:2*N]
            V = y[2*N:3*N]
            P = y[3*N:4*N]
            I = y[4*N:5*N]
            B_state = y[5*N:6*N]
            R = y[6*N:]

            # Content aging factor
            age = np.exp(-decay * t) if decay > 0 else 1.0

            # Saturating exposure: Λ_i = 1 - exp(-raw_sum)
            infectious = I + self.eta_B * B_state
            raw_lambda = self.B @ infectious * age
            Lambda = 1.0 - np.exp(-raw_lambda)

            dS = -S * Lambda
            dE = S * Lambda - (self.epsilon + self.rho + self.mu) * E
            dV = self.epsilon * E - (self.eta + self.nu) * V
            dP = self.rho * E + self.nu * V - (self.zeta + self.tau) * P
            dI = self.eta * V + self.zeta * P - self.gamma * I
            dB = self.mu * E + self.beta_boost * I - self.gamma_B * B_state
            dR = self.gamma * I + self.gamma_B * B_state + self.tau * P

            return np.concatenate([dS, dE, dV, dP, dI, dB, dR])

        sol = solve_ivp(deriv, (0, max_time), y0,
                        t_eval=np.linspace(0, max_time, 100),
                        method='RK45', max_step=1.0)

        return {
            't': sol.t.tolist(),
            'S': np.sum(sol.y[:N], axis=0).tolist(),
            'E': np.sum(sol.y[N:2*N], axis=0).tolist(),
            'V': np.sum(sol.y[2*N:3*N], axis=0).tolist(),
            'P': np.sum(sol.y[3*N:4*N], axis=0).tolist(),
            'I': np.sum(sol.y[4*N:5*N], axis=0).tolist(),
            'B': np.sum(sol.y[5*N:6*N], axis=0).tolist(),
            'R': np.sum(sol.y[6*N:], axis=0).tolist(),
        }

    # ------------------------------------------------------------------
    # Monte Carlo simulation
    # ------------------------------------------------------------------

    def run_monte_carlo(self, seed_user: str, steps: int = 50,
                        n_sims: int = 10, return_set: bool = False,
                        return_probs: bool = False):
        if seed_user not in self.u2i:
            if return_probs: return {}
            if return_set: return set()
            return None

        seed_idx = self.u2i[seed_user]
        all_trajectories = []
        infection_counts = defaultdict(int)
        decay = self.lambda_t

        for sim in range(n_sims):
            states = np.zeros(self.n_users, dtype=int)
            states[seed_idx] = 1
            ever_active = {seed_idx}
            trajectory = {s: [] for s in ['S', 'E', 'V', 'P', 'I', 'B', 'R']}

            for step in range(steps):
                counts = {s: int(np.sum(states == idx))
                          for idx, s in enumerate(['S', 'E', 'V', 'P', 'I', 'B', 'R'])}
                for s, c in counts.items():
                    trajectory[s].append(c)

                new_states = states.copy()
                age = np.exp(-decay * step) if decay > 0 else 1.0

                # --- S → E (network exposure with saturation) ---
                infectious_indices = np.where((states == 4) | (states == 5))[0]

                # Accumulate raw exposure pressure per susceptible user
                exposure_pressure = np.zeros(self.n_users)
                for j_idx in infectious_indices:
                    j_name = self.i2u[j_idx]
                    boost = self.eta_B if states[j_idx] == 5 else 1.0
                    for i_name in self.network.get(j_name, []):
                        if i_name not in self.u2i:
                            continue
                        i = self.u2i[i_name]
                        if states[i] == 0:
                            beta_val = self.B[i, j_idx]
                            exposure_pressure[i] += beta_val * boost * age

                # Apply saturating probability: p = 1 - exp(-accumulated_pressure)
                susceptible = np.where(states == 0)[0]
                for i in susceptible:
                    if exposure_pressure[i] > 0:
                        prob = 1.0 - np.exp(-exposure_pressure[i])
                        if random.random() < prob:
                            new_states[i] = 1

                # --- Internal transitions (rates used as direct probabilities) ---

                # E → V / P / B  (stay with prob 1 - sum)
                exposed = np.where(states == 1)[0]
                for i in exposed:
                    r = random.random()
                    if r < self.epsilon[i]:
                        new_states[i] = 2
                    elif r < self.epsilon[i] + self.rho[i]:
                        new_states[i] = 3
                    elif r < self.epsilon[i] + self.rho[i] + self.mu[i]:
                        new_states[i] = 5

                # V → I / P  (stay with prob 1 - sum)
                viewers = np.where(states == 2)[0]
                for i in viewers:
                    r = random.random()
                    if r < self.eta[i]:
                        new_states[i] = 4
                    elif r < self.eta[i] + self.nu[i]:
                        new_states[i] = 3

                # P → I / R  (stay with prob 1 - sum)
                passive = np.where(states == 3)[0]
                for i in passive:
                    r = random.random()
                    if r < self.zeta[i]:
                        new_states[i] = 4
                    elif r < self.zeta[i] + self.tau[i]:
                        new_states[i] = 6

                # I → R / B  (stay with prob 1 - sum)
                active = np.where(states == 4)[0]
                for i in active:
                    r = random.random()
                    if r < self.gamma[i]:
                        new_states[i] = 6
                    elif r < self.gamma[i] + self.beta_boost[i]:
                        new_states[i] = 5

                # B → R
                boosters = np.where(states == 5)[0]
                for i in boosters:
                    if random.random() < self.gamma_B[i]:
                        new_states[i] = 6

                states = new_states
                active_now = np.where((states == 3) | (states == 4) | (states == 5))[0]
                for idx in active_now:
                    ever_active.add(idx)

            all_trajectories.append(trajectory)
            for u in ever_active:
                infection_counts[u] += 1

        if return_probs:
            return {self.i2u[u]: c / n_sims for u, c in infection_counts.items()}

        if return_set:
            threshold = n_sims / 2
            return {self.i2u[u] for u, c in infection_counts.items() if c >= threshold}

        avg_trajectory = {}
        for state in ['S', 'E', 'V', 'P', 'I', 'B', 'R']:
            avg_trajectory[state] = np.mean(
                [t[state] for t in all_trajectories], axis=0).tolist()

        return avg_trajectory


if __name__ == "__main__":
    print("7-State S-NEM Implementation Complete")
    print("Usage: from simulate_semantic_epidemic_v2 import SNEM7State")
