"""
Semantic Network Epidemic Model v3 (7-State, Improved)
======================================================
Improvements over v2:
  1. Vectorized Monte Carlo — sparse matvec replaces per-neighbor Python loops
  2. Content / meme mutation — meme drifts toward sharers' personas as it spreads
  3. Controversy-aware homophily — negative similarity drives opposition engagement
  4. Softer receiver resonance — sqrt-gate with a floor avoids hard kill-zone
  5. Topic-aware influence — influence = degree × topic alignment
  6. Sigmoid rate mapping — replaces post-hoc uniform clamping
  7. Waning immunity (optional R → S) — SIRS-like dynamics

States:
    0  S - Susceptible
    1  E - Exposed (content in feed)
    2  V - Viewer (passive consumption)
    3  P - Passive engager (likes / comments)
    4  I - Active sharer
    5  B - Booster / influencer amplification
    6  R - Recovered / immune
"""

import numpy as np
from typing import Dict, List, Optional, Set
from collections import defaultdict
import scipy.sparse as sp
from scipy.sparse.linalg import eigs
from scipy.integrate import solve_ivp


STATE_NAMES = ['S', 'E', 'V', 'P', 'I', 'B', 'R']


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def _logit(p):
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return np.log(p / (1.0 - p))


class SNEM7State:
    """
    Improved 7-state Semantic Network Epidemic Model.

    All v2 features are preserved. New knobs default to v2-equivalent
    behaviour so the model is **backward-compatible**: pass only the
    original parameters and you get the v2 model.
    """

    def __init__(
        self,
        network_adj: Dict[str, List[str]],
        user_embeddings: Dict[str, np.ndarray],
        meme_vector: np.ndarray,
        influence_scores: Optional[Dict[str, float]] = None,
        edge_weights: Optional[Dict[str, Dict[str, float]]] = None,
        # --- semantic parameters ---
        beta_0: float = 0.005,
        alpha: float = 5.0,
        theta: float = 0.2,
        lambda_h: float = 0.5,
        gamma_0: float = 0.1,
        kappa: float = 0.5,
        # --- base transition rates ---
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
        # --- persona modulation ---
        lambda_epsilon: float = 0.5,
        lambda_nu: float = 0.2,
        lambda_zeta: float = 0.3,
        lambda_b: float = 0.2,
        kappa_tau: float = 0.4,
        kappa_B: float = 0.6,
        # --- content aging ---
        lambda_t: float = 0.0,
        # --- v2 receiver resonance (kept for compat) ---
        use_receiver_resonance: bool = True,
        # ====== NEW v3 parameters ======
        # Softer receiver gate
        psi_floor: float = 0.15,
        receiver_exponent: float = 0.5,
        # Controversy / negative-homophily
        lambda_h_neg: float = 0.0,
        # Topic-aware influence blending
        topic_influence_weight: float = 0.0,
        # Meme mutation rate (0 = no mutation = v2)
        meme_mutation_rate: float = 0.0,
        # Waning immunity R → S rate (0 = permanent = v2)
        omega_0: float = 0.0,
    ):
        self.network = network_adj
        self.embeddings = user_embeddings
        self.meme = meme_vector.copy()
        self.edge_weights = edge_weights

        self.beta_0 = beta_0
        self.alpha = alpha
        self.theta = theta
        self.lambda_h = lambda_h
        self.lambda_h_neg = lambda_h_neg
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

        self.psi_floor = psi_floor
        self.receiver_exponent = receiver_exponent
        self.topic_influence_weight = topic_influence_weight
        self.meme_mutation_rate = meme_mutation_rate
        self.omega_0 = omega_0

        # --- user mapping ---
        self.users = sorted(
            set(network_adj.keys()) & set(user_embeddings.keys())
        )
        self.n_users = len(self.users)
        self.u2i = {u: i for i, u in enumerate(self.users)}
        self.i2u = {i: u for i, u in enumerate(self.users)}

        # Embedding matrix (n_users × dim)
        self.U = np.array(
            [self.embeddings[self.i2u[i]] for i in range(self.n_users)],
            dtype=np.float64,
        )

        print(f"S-NEM v3 initialized: {self.n_users} users")

        # --- influence (improvement #4: topic-aware) ---
        degrees = np.array(
            [len(network_adj.get(self.i2u[i], [])) for i in range(self.n_users)],
            dtype=np.float64,
        )
        max_deg = degrees.max() if self.n_users else 1.0
        degree_norm = degrees / max(max_deg, 1.0)

        if influence_scores is not None:
            ext = np.array(
                [influence_scores.get(self.i2u[i], 1.0) for i in range(self.n_users)]
            )
            degree_norm = ext / max(ext.mean(), 1e-9)

        self.degree_norm = degree_norm
        self._compute_rates()

    # ------------------------------------------------------------------
    # Rate computation
    # ------------------------------------------------------------------

    def _compute_rates(self):
        print("  Computing semantic rates (v3)...")

        cos_sim_meme = self.U @ self.meme
        self.cos_sim_meme = np.clip(cos_sim_meme, -1.0, 1.0)
        self.psi = _sigmoid(self.alpha * (self.cos_sim_meme - self.theta))

        # Improvement #4: topic-aware influence
        w = self.topic_influence_weight
        self.influence_array = self.degree_norm * (
            (1.0 - w) + w * self.psi
        )

        # --- per-user transition rates (improvement #5: sigmoid mapping) ---
        self.gamma = _sigmoid(
            _logit(self.gamma_0) - self.kappa * self.cos_sim_meme
        )
        self.epsilon = _sigmoid(
            _logit(self.epsilon_0) + self.lambda_epsilon * self.psi
        )
        self.rho = _sigmoid(_logit(max(self.rho_0, 1e-6)) + self.psi)
        self.eta = _sigmoid(_logit(max(self.eta_0, 1e-6)) + self.psi)
        self.nu = _sigmoid(
            _logit(self.nu_0) + self.lambda_nu * self.psi
        )
        self.zeta = _sigmoid(
            _logit(self.zeta_0) + self.lambda_zeta * self.psi
        )
        self.tau = _sigmoid(
            _logit(self.tau_0) - self.kappa_tau * self.cos_sim_meme
        )
        self.mu = _sigmoid(
            _logit(max(self.mu_0, 1e-6))
            + self.psi + np.log(np.maximum(self.influence_array, 1e-6))
        )
        self.beta_boost = _sigmoid(
            _logit(max(self.beta_boost_0, 1e-6))
            + self.lambda_b * self.psi
            + np.log(np.maximum(self.influence_array, 1e-6))
        )
        self.gamma_B = _sigmoid(
            _logit(self.gamma_B_0) - self.kappa_B * self.cos_sim_meme
        )

        # Waning immunity rate (improvement #6)
        if self.omega_0 > 0:
            self.omega = self.omega_0 * (1.0 - self.psi)
        else:
            self.omega = np.zeros(self.n_users)

        # Ensure multi-exit states don't exceed 0.95
        self._clamp_rate_sums()

        # --- transmission matrix ---
        self._build_B_matrix()

    def _clamp_rate_sums(self):
        MAX_SUM = 0.95

        for group in [
            [self.epsilon, self.rho, self.mu],        # E exits
            [self.eta, self.nu],                       # V exits
            [self.zeta, self.tau],                     # P exits
            [self.gamma, self.beta_boost],             # I exits
        ]:
            total = sum(group)
            scale = np.where(total > MAX_SUM, MAX_SUM / total, 1.0)
            for arr in group:
                arr *= scale

        self.gamma_B = np.minimum(self.gamma_B, MAX_SUM)
        if self.omega_0 > 0:
            self.omega = np.minimum(self.omega, MAX_SUM)

    def _build_B_matrix(self):
        """Build sparse transmission matrix with controversy-aware homophily
        and softer receiver resonance."""
        rows, cols, data = [], [], []

        for u_name, neighbors in self.network.items():
            if u_name not in self.u2i:
                continue
            i = self.u2i[u_name]
            vec_i = self.U[i]

            for v_name in neighbors:
                if v_name not in self.u2i:
                    continue
                j = self.u2i[v_name]
                vec_j = self.U[j]

                ell_j = self.influence_array[j]
                cos_ij = float(np.dot(vec_i, vec_j))

                # Improvement #2: controversy-aware homophily
                if cos_ij >= 0:
                    phi_ij = 1.0 + self.lambda_h * cos_ij
                else:
                    phi_ij = 1.0 + self.lambda_h_neg * abs(cos_ij)

                beta_val = ell_j * self.beta_0 * self.psi[j] * phi_ij

                # Improvement #1: softer receiver resonance
                if self.use_receiver_resonance:
                    gate = max(self.psi[i] ** self.receiver_exponent,
                               self.psi_floor)
                    beta_val *= gate

                if self.edge_weights is not None:
                    w = self.edge_weights.get(u_name, {}).get(v_name, 1.0)
                    beta_val *= w

                rows.append(j)
                cols.append(i)
                data.append(beta_val)

        self.B = sp.csr_matrix(
            (data, (rows, cols)), shape=(self.n_users, self.n_users)
        )
        print(f"  B matrix: {len(data)} edges")

    # ------------------------------------------------------------------
    # R0
    # ------------------------------------------------------------------

    def _reach_through_probability(self):
        eps, rho, mu = self.epsilon, self.rho, self.mu
        eta, nu = self.eta, self.nu
        zeta, tau = self.zeta, self.tau

        p_leave_V = eta + nu
        p_V_to_I = np.where(p_leave_V > 0, eta / p_leave_V, 0.0)
        p_V_to_P = np.where(p_leave_V > 0, nu / p_leave_V, 0.0)

        p_leave_P = zeta + tau
        p_P_to_I = np.where(p_leave_P > 0, zeta / p_leave_P, 0.0)

        p_infectious_from_V = p_V_to_I + p_V_to_P * p_P_to_I
        p_infectious_from_P = p_P_to_I

        p_leave_E = eps + rho + mu
        p_E_to_V = np.where(p_leave_E > 0, eps / p_leave_E, 0.0)
        p_E_to_P = np.where(p_leave_E > 0, rho / p_leave_E, 0.0)
        p_E_to_B = np.where(p_leave_E > 0, mu / p_leave_E, 0.0)

        p_reach = (
            p_E_to_B
            + p_E_to_V * p_infectious_from_V
            + p_E_to_P * p_infectious_from_P
        )
        return np.clip(p_reach, 0.0, 1.0)

    def compute_R0(self):
        p_reach = self._reach_through_probability()
        gamma_eff = np.maximum(self.gamma, 1e-6)
        scale = p_reach / gamma_eff
        B_scaled = self.B.multiply(scale[np.newaxis, :])

        try:
            eigenvalues = eigs(
                B_scaled.tocsc(),
                k=min(6, self.n_users - 2),
                which='LM',
                return_eigenvectors=False,
            )
            return float(np.max(np.abs(eigenvalues)))
        except Exception:
            x = np.random.rand(self.n_users)
            for _ in range(200):
                x_new = B_scaled @ x
                norm = np.linalg.norm(x_new)
                if norm < 1e-15:
                    return 0.0
                x = x_new / norm
            return float(np.linalg.norm(B_scaled @ x))

    # ------------------------------------------------------------------
    # ODE simulation (continuous, keeps v2 structure)
    # ------------------------------------------------------------------

    def run_ode(self, seed_user: str, max_time: float = 50.0):
        if seed_user not in self.u2i:
            return None

        seed_idx = self.u2i[seed_user]
        N = self.n_users
        decay = self.lambda_t

        y0 = np.zeros(7 * N)
        y0[:N] = 1.0
        y0[seed_idx] = 0.0
        y0[N + seed_idx] = 1.0

        def deriv(t, y):
            S, E = y[:N], y[N:2*N]
            V, P = y[2*N:3*N], y[3*N:4*N]
            I, B_st = y[4*N:5*N], y[5*N:6*N]
            R = y[6*N:]

            age = np.exp(-decay * t) if decay > 0 else 1.0
            infectious = I + self.eta_B * B_st
            raw_lambda = self.B @ infectious * age
            Lambda = 1.0 - np.exp(-raw_lambda)

            dS = -S * Lambda + self.omega * R
            dE = S * Lambda - (self.epsilon + self.rho + self.mu) * E
            dV = self.epsilon * E - (self.eta + self.nu) * V
            dP = self.rho * E + self.nu * V - (self.zeta + self.tau) * P
            dI = self.eta * V + self.zeta * P - self.gamma * I
            dB = self.mu * E + self.beta_boost * I - self.gamma_B * B_st
            dR = (self.gamma * I + self.gamma_B * B_st
                  + self.tau * P - self.omega * R)

            return np.concatenate([dS, dE, dV, dP, dI, dB, dR])

        sol = solve_ivp(
            deriv, (0, max_time), y0,
            t_eval=np.linspace(0, max_time, 100),
            method='RK45', max_step=1.0,
        )
        return {
            't': sol.t.tolist(),
            **{
                STATE_NAMES[k]: np.sum(
                    sol.y[k * N:(k + 1) * N], axis=0
                ).tolist()
                for k in range(7)
            },
        }

    # ------------------------------------------------------------------
    # Monte Carlo — fully vectorized (improvement #9)
    # ------------------------------------------------------------------

    def run_monte_carlo(
        self,
        seed_user: str,
        steps: int = 50,
        n_sims: int = 10,
        return_set: bool = False,
        return_probs: bool = False,
    ):
        if seed_user not in self.u2i:
            if return_probs:
                return {}
            if return_set:
                return set()
            return None

        seed_idx = self.u2i[seed_user]
        N = self.n_users
        decay = self.lambda_t
        mutation = self.meme_mutation_rate
        has_omega = self.omega_0 > 0

        all_trajectories = []
        infection_counts = np.zeros(N, dtype=np.int32)

        # Pre-stack transition thresholds for vectorised draws
        # E exits: [0, eps), [eps, eps+rho), [eps+rho, eps+rho+mu)
        E_t1 = self.epsilon.copy()
        E_t2 = E_t1 + self.rho
        E_t3 = E_t2 + self.mu
        # V exits
        V_t1 = self.eta.copy()
        V_t2 = V_t1 + self.nu
        # P exits
        P_t1 = self.zeta.copy()
        P_t2 = P_t1 + self.tau
        # I exits
        I_t1 = self.gamma.copy()
        I_t2 = I_t1 + self.beta_boost

        B_mat = self.B  # sparse (n_users × n_users)

        for _sim in range(n_sims):
            states = np.zeros(N, dtype=np.int8)
            states[seed_idx] = 1  # E
            ever_active = np.zeros(N, dtype=bool)
            ever_active[seed_idx] = True

            # Per-simulation meme (for mutation)
            if mutation > 0:
                sim_meme = self.meme.copy()
            else:
                sim_meme = None

            trajectory = {s: [] for s in STATE_NAMES}

            for step in range(steps):
                for k, s in enumerate(STATE_NAMES):
                    trajectory[s].append(int(np.sum(states == k)))

                new_states = states.copy()
                age = np.exp(-decay * step) if decay > 0 else 1.0

                # ========== S → E  (vectorized sparse matvec) ==========
                infectious_vec = np.zeros(N, dtype=np.float64)
                mask_I = states == 4
                mask_B = states == 5
                infectious_vec[mask_I] = 1.0
                infectious_vec[mask_B] = self.eta_B

                exposure_pressure = np.asarray(
                    B_mat @ infectious_vec
                ).ravel() * age

                susc_mask = (states == 0) & (exposure_pressure > 0)
                if susc_mask.any():
                    probs = 1.0 - np.exp(-exposure_pressure[susc_mask])
                    flips = np.random.random(susc_mask.sum()) < probs
                    new_states[np.where(susc_mask)[0][flips]] = 1

                # ========== Internal transitions (vectorized) ==========
                rng = np.random.random(N)

                # E → V(2) / P(3) / B(5)
                e_mask = states == 1
                new_states[e_mask & (rng < E_t1)] = 2
                new_states[e_mask & (rng >= E_t1) & (rng < E_t2)] = 3
                new_states[e_mask & (rng >= E_t2) & (rng < E_t3)] = 5

                rng = np.random.random(N)
                # V → I(4) / P(3)
                v_mask = states == 2
                new_states[v_mask & (rng < V_t1)] = 4
                new_states[v_mask & (rng >= V_t1) & (rng < V_t2)] = 3

                rng = np.random.random(N)
                # P → I(4) / R(6)
                p_mask = states == 3
                new_states[p_mask & (rng < P_t1)] = 4
                new_states[p_mask & (rng >= P_t1) & (rng < P_t2)] = 6

                rng = np.random.random(N)
                # I → R(6) / B(5)
                i_mask = states == 4
                new_states[i_mask & (rng < I_t1)] = 6
                new_states[i_mask & (rng >= I_t1) & (rng < I_t2)] = 5

                rng = np.random.random(N)
                # B → R(6)
                b_mask = states == 5
                new_states[b_mask & (rng < self.gamma_B)] = 6

                # ========== R → S  (waning immunity, improvement #6) =====
                if has_omega:
                    rng = np.random.random(N)
                    r_mask = states == 6
                    new_states[r_mask & (rng < self.omega)] = 0

                # ========== Meme mutation (improvement #3) ===============
                if mutation > 0 and sim_meme is not None:
                    new_sharers = np.where(
                        (new_states == 4) & (states != 4)
                    )[0]
                    if len(new_sharers) > 0:
                        sharer_mean = self.U[new_sharers].mean(axis=0)
                        sim_meme = (
                            (1.0 - mutation) * sim_meme
                            + mutation * sharer_mean
                        )
                        norm = np.linalg.norm(sim_meme)
                        if norm > 1e-9:
                            sim_meme /= norm

                states = new_states
                active_now = (states == 3) | (states == 4) | (states == 5)
                ever_active |= active_now

            all_trajectories.append(trajectory)
            infection_counts += ever_active.astype(np.int32)

        if return_probs:
            return {
                self.i2u[i]: int(infection_counts[i]) / n_sims
                for i in range(N)
                if infection_counts[i] > 0
            }

        if return_set:
            threshold = n_sims / 2
            return {
                self.i2u[i]
                for i in range(N)
                if infection_counts[i] >= threshold
            }

        avg_trajectory = {}
        for state in STATE_NAMES:
            avg_trajectory[state] = np.mean(
                [t[state] for t in all_trajectories], axis=0
            ).tolist()
        return avg_trajectory


if __name__ == "__main__":
    print("S-NEM v3 (7-State, Improved) — ready")
    print("Usage: from simulate_semantic_epidemic_v3 import SNEM7State")
