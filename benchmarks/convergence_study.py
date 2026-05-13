"""
Convergence Study for S-NEM
============================
Runs targeted convergence experiments and outputs results as JSON.

Studies:
  1. ODE conservation law verification
  2. MC variance vs M (number of simulations)
  3. ODE vs MC trajectory agreement
  4. R0 computation and threshold sweep
  5. Sensitivity analysis (local, ±10%)
"""

import os, sys, json, time
import numpy as np
from collections import defaultdict

sys.path.insert(0, '..')
sys.path.insert(0, '../core')

from data_utils import load_network, load_embeddings
from simulate_semantic_epidemic_v3 import SNEM7State

# ---------- helpers ----------

def encode_topic(topic, model_path='/Users/harsh/Desktop/BTP/all-MiniLM-L6-v2'):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_path, device='cpu')
    vec = model.encode(topic)
    return vec / (np.linalg.norm(vec) + 1e-10)


def build_subgraph(network, embeddings, seed_users, depth=1):
    """Build a subgraph around seed_users to given BFS depth."""
    sub_users = set(seed_users)
    frontier = set(seed_users)
    for _ in range(depth):
        new_frontier = set()
        for u in frontier:
            new_frontier.update(network.get(u, []))
        sub_users.update(new_frontier)
        frontier = new_frontier

    sub_net = {u: [v for v in network.get(u, []) if v in sub_users]
               for u in sub_users if u in network}
    sub_emb = {u: embeddings[u] for u in sub_users if u in embeddings}
    return sub_net, sub_emb


# ====================================================================
# Study 1: ODE Conservation Law
# ====================================================================

def study_conservation(snem, seed_user, max_time=50.0):
    """Verify that sum of compartments = 1 for every user at every time."""
    print("\n[Study 1] ODE Conservation Law")
    result = snem.run_ode(seed_user, max_time=max_time)
    if result is None:
        return {"status": "SKIP", "reason": "seed_user not in model"}

    N = snem.n_users
    n_t = len(result['t'])

    # Reconstruct per-user sums at each time
    # The ODE returns aggregated sums over all users, not per-user.
    # But the ODE solver internally returns 7N-dim vector.
    # Let's re-run the ODE and check the raw solution instead.
    from scipy.integrate import solve_ivp

    seed_idx = snem.u2i[seed_user]
    y0 = np.zeros(7 * N)
    y0[:N] = 1.0
    y0[seed_idx] = 0.0
    y0[N + seed_idx] = 1.0
    decay = snem.lambda_t

    def deriv(t, y):
        S, E = y[:N], y[N:2*N]
        V, P = y[2*N:3*N], y[3*N:4*N]
        I, B_st = y[4*N:5*N], y[5*N:6*N]
        R = y[6*N:]
        age = np.exp(-decay * t) if decay > 0 else 1.0
        infectious = I + snem.eta_B * B_st
        raw_lambda = snem.B @ infectious * age
        Lambda = 1.0 - np.exp(-raw_lambda)
        dS = -S * Lambda + snem.omega * R
        dE = S * Lambda - (snem.epsilon + snem.rho + snem.mu) * E
        dV = snem.epsilon * E - (snem.eta + snem.nu) * V
        dP = snem.rho * E + snem.nu * V - (snem.zeta + snem.tau) * P
        dI = snem.eta * V + snem.zeta * P - snem.gamma * I
        dB = snem.mu * E + snem.beta_boost * I - snem.gamma_B * B_st
        dR = snem.gamma * I + snem.gamma_B * B_st + snem.tau * P - snem.omega * R
        return np.concatenate([dS, dE, dV, dP, dI, dB, dR])

    sol = solve_ivp(deriv, (0, max_time), y0,
                    t_eval=np.linspace(0, max_time, 200),
                    method='RK45', max_step=0.5, rtol=1e-8, atol=1e-10)

    # Check conservation for each user at each time
    max_violation = 0.0
    mean_violation = 0.0
    violations_over_time = []
    for t_idx in range(len(sol.t)):
        y_t = sol.y[:, t_idx]
        per_user_sums = np.zeros(N)
        for k in range(7):
            per_user_sums += y_t[k * N:(k + 1) * N]
        violation = np.abs(per_user_sums - 1.0)
        max_v = float(np.max(violation))
        mean_v = float(np.mean(violation))
        max_violation = max(max_violation, max_v)
        mean_violation += mean_v
        violations_over_time.append(max_v)

    mean_violation /= len(sol.t)

    # Check positivity
    min_val = float(np.min(sol.y))

    out = {
        "max_conservation_violation": max_violation,
        "mean_conservation_violation": mean_violation,
        "min_compartment_value": min_val,
        "positivity_preserved": min_val >= -1e-12,
        "n_time_points": len(sol.t),
        "n_users": N,
        "conservation_holds": max_violation < 1e-6,
    }
    print(f"  Max conservation violation: {max_violation:.2e}")
    print(f"  Min compartment value:      {min_val:.2e}")
    print(f"  Positivity preserved:       {out['positivity_preserved']}")
    print(f"  Conservation holds (<1e-6): {out['conservation_holds']}")
    return out


# ====================================================================
# Study 2: MC Variance vs M
# ====================================================================

def study_mc_variance(snem, seed_user, M_values=None, n_macro=15, steps=30):
    """Measure how MC variance decreases with the number of simulations M."""
    print("\n[Study 2] MC Variance vs M")
    if M_values is None:
        M_values = [1, 3, 5, 10, 20, 30, 50]

    results = {}
    for M in M_values:
        peak_IB_list = []
        final_R_list = []

        for macro in range(n_macro):
            traj = snem.run_monte_carlo(seed_user, steps=steps, n_sims=M)
            if traj is None:
                continue
            I_arr = np.array(traj['I'])
            B_arr = np.array(traj['B'])
            R_arr = np.array(traj['R'])
            peak_IB_list.append(float(np.max(I_arr + B_arr)))
            final_R_list.append(float(R_arr[-1]))

        if not peak_IB_list:
            continue

        results[str(M)] = {
            "peak_IB_mean": float(np.mean(peak_IB_list)),
            "peak_IB_std": float(np.std(peak_IB_list)),
            "peak_IB_cv": float(np.std(peak_IB_list) / max(np.mean(peak_IB_list), 1e-9)),
            "final_R_mean": float(np.mean(final_R_list)),
            "final_R_std": float(np.std(final_R_list)),
        }
        print(f"  M={M:3d}: peak I+B = {results[str(M)]['peak_IB_mean']:.1f} "
              f"± {results[str(M)]['peak_IB_std']:.1f}  "
              f"(CV={results[str(M)]['peak_IB_cv']:.3f})")

    # Check CLT scaling: fit log(std) vs log(M),  slope should be ~-0.5
    Ms = sorted([int(k) for k in results.keys() if results[k]['peak_IB_std'] > 0])
    if len(Ms) >= 3:
        log_M = np.log(np.array(Ms, dtype=float))
        log_std = np.log(np.array([results[str(m)]['peak_IB_std'] for m in Ms]))
        slope, intercept = np.polyfit(log_M, log_std, 1)
        results["clt_slope"] = float(slope)
        results["clt_expected_slope"] = -0.5
        results["clt_consistent"] = abs(slope + 0.5) < 0.3
        print(f"  CLT slope: {slope:.3f} (expected ≈ -0.5, consistent={results['clt_consistent']})")

    return results


# ====================================================================
# Study 3: ODE vs MC Trajectory Agreement
# ====================================================================

def study_ode_mc_agreement(snem, seed_user, n_sims_mc=50, steps=50, max_time=50.0):
    """Compare ODE trajectory with averaged MC trajectory."""
    print("\n[Study 3] ODE vs MC Agreement")

    # Run ODE
    ode_result = snem.run_ode(seed_user, max_time=max_time)
    if ode_result is None:
        return {"status": "SKIP"}

    # Run MC with high replication count
    mc_result = snem.run_monte_carlo(seed_user, steps=steps, n_sims=n_sims_mc)
    if mc_result is None:
        return {"status": "SKIP"}

    N = snem.n_users

    # ODE returns aggregate counts at 100 time points; MC at `steps` time points.
    # Interpolate ODE to MC time grid
    ode_t = np.array(ode_result['t'])
    mc_t = np.arange(steps)

    gaps = {}
    for state in ['S', 'E', 'V', 'P', 'I', 'B', 'R']:
        ode_curve = np.array(ode_result[state])
        mc_curve = np.array(mc_result[state])

        # Interpolate ODE to MC steps (scaling: ODE time 0..max_time -> MC step 0..steps-1)
        mc_times_scaled = mc_t * max_time / (steps - 1)
        ode_interp = np.interp(mc_times_scaled, ode_t, ode_curve)

        # Normalised gap (fraction of population)
        gap = np.abs(ode_interp - mc_curve) / max(N, 1)
        gaps[state] = {
            "max_gap_fraction": float(np.max(gap)),
            "mean_gap_fraction": float(np.mean(gap)),
        }

    # Composite gap (sum of all state gaps)
    all_gaps_max = max(g["max_gap_fraction"] for g in gaps.values())
    all_gaps_mean = np.mean([g["mean_gap_fraction"] for g in gaps.values()])

    out = {
        "per_state_gaps": gaps,
        "composite_max_gap": float(all_gaps_max),
        "composite_mean_gap": float(all_gaps_mean),
        "n_users": N,
        "mc_n_sims": n_sims_mc,
        "ode_time": max_time,
        "mc_steps": steps,
    }
    print(f"  Composite max gap (fraction of N): {all_gaps_max:.4f}")
    print(f"  Composite mean gap:                {all_gaps_mean:.4f}")
    for s in ['I', 'B', 'R']:
        print(f"    {s}: max={gaps[s]['max_gap_fraction']:.4f}, "
              f"mean={gaps[s]['mean_gap_fraction']:.4f}")
    return out


# ====================================================================
# Study 4: R0 and Threshold Sweep
# ====================================================================

def study_r0_threshold(network, embeddings, topic_vec, seed_user,
                       beta_values=None, n_sims=10, steps=30):
    """Sweep beta_0 and compare R0 with the observed attack rate."""
    print("\n[Study 4] R0 and Threshold Sweep")
    if beta_values is None:
        beta_values = [0.001, 0.002, 0.003, 0.005, 0.008, 0.01, 0.02, 0.05]

    results = {}
    for beta_0 in beta_values:
        snem = SNEM7State(
            network, embeddings, topic_vec,
            beta_0=beta_0, alpha=5.0, theta=0.3, lambda_h=0.3,
            psi_floor=0.15, receiver_exponent=0.5,
            lambda_h_neg=0.15, topic_influence_weight=0.3,
        )
        R0 = snem.compute_R0()

        # Run MC to measure attack rate (fraction ever I or B)
        traj = snem.run_monte_carlo(seed_user, steps=steps, n_sims=n_sims)
        N = snem.n_users
        if traj is not None:
            final_R = traj['R'][-1] / N
            peak_I = max(traj['I']) / N
        else:
            final_R = 0.0
            peak_I = 0.0

        results[str(beta_0)] = {
            "R0": float(R0),
            "attack_rate": float(final_R),
            "peak_infectious_fraction": float(peak_I),
        }
        print(f"  β₀={beta_0:.3f}: R₀={R0:.3f}, attack={final_R:.4f}, peak_I={peak_I:.4f}")

    return results


# ====================================================================
# Study 5: Local Sensitivity Analysis
# ====================================================================

def study_sensitivity(network, embeddings, topic_vec, seed_user,
                      perturbation=0.10, n_sims=10, steps=30):
    """±perturbation on each parameter, measure change in attack rate and peak I."""
    print("\n[Study 5] Local Sensitivity Analysis")

    base_params = dict(
        beta_0=0.003, alpha=5.0, theta=0.3, lambda_h=0.3,
        gamma_0=0.1, kappa=0.5, eta_B=2.0, epsilon_0=0.3, eta_0=0.4,
        psi_floor=0.15, receiver_exponent=0.5,
        lambda_h_neg=0.15, topic_influence_weight=0.3,
    )

    def _run(params):
        snem = SNEM7State(network, embeddings, topic_vec, **params)
        traj = snem.run_monte_carlo(seed_user, steps=steps, n_sims=n_sims)
        N = snem.n_users
        if traj is None:
            return 0.0, 0.0
        final_R = traj['R'][-1] / N
        peak_I = max(traj['I']) / N
        return final_R, peak_I

    # Baseline
    base_attack, base_peak = _run(base_params)
    print(f"  Baseline: attack={base_attack:.4f}, peak_I={base_peak:.4f}")

    params_to_test = ['beta_0', 'alpha', 'theta', 'lambda_h', 'gamma_0',
                      'kappa', 'eta_B', 'epsilon_0', 'eta_0']

    results = {"baseline": {"attack_rate": base_attack, "peak_I": base_peak}}

    for pname in params_to_test:
        base_val = base_params[pname]

        # +perturbation
        p_up = base_params.copy()
        p_up[pname] = base_val * (1 + perturbation)
        atk_up, pk_up = _run(p_up)

        # -perturbation
        p_dn = base_params.copy()
        p_dn[pname] = base_val * (1 - perturbation)
        atk_dn, pk_dn = _run(p_dn)

        # Normalised sensitivity
        if base_attack > 1e-6:
            S_attack = ((atk_up - atk_dn) / (2 * perturbation * base_val)) * (base_val / base_attack)
        else:
            S_attack = 0.0
        if base_peak > 1e-6:
            S_peak = ((pk_up - pk_dn) / (2 * perturbation * base_val)) * (base_val / base_peak)
        else:
            S_peak = 0.0

        results[pname] = {
            "base_value": base_val,
            "attack_up": atk_up, "attack_dn": atk_dn,
            "peak_up": pk_up, "peak_dn": pk_dn,
            "sensitivity_attack": float(S_attack),
            "sensitivity_peak": float(S_peak),
        }
        print(f"  {pname:20s}: S_attack={S_attack:+.3f}, S_peak={S_peak:+.3f}")

    return results


# ====================================================================
# Main
# ====================================================================

def main():
    print("=" * 70)
    print("S-NEM CONVERGENCE STUDY")
    print("=" * 70)

    # Load data
    network = load_network('reply')
    embeddings = load_embeddings(as_matrix=False)
    topic = 'Game of Thrones lore and fan theories'
    print(f"Encoding topic: '{topic}'")
    topic_vec = encode_topic(topic)

    # Pick a seed user: use a high-degree embedded user
    candidates = [(u, len(network.get(u, []))) for u in embeddings if u in network]
    candidates.sort(key=lambda x: -x[1])
    seed_user = candidates[0][0]
    print(f"Seed user: {seed_user} (degree={candidates[0][1]})")

    # Build a manageable subgraph (~2k-5k users)
    sub_net, sub_emb = build_subgraph(network, embeddings, [seed_user], depth=1)
    print(f"Subgraph: {len(sub_net)} users, {sum(len(v) for v in sub_net.values())} edges")

    # Create baseline S-NEM
    snem = SNEM7State(
        sub_net, sub_emb, topic_vec,
        beta_0=0.003, alpha=5.0, theta=0.3, lambda_h=0.3,
        psi_floor=0.15, receiver_exponent=0.5,
        lambda_h_neg=0.15, topic_influence_weight=0.3,
    )

    all_results = {}
    timings = {}

    # Study 1
    t0 = time.time()
    all_results['conservation'] = study_conservation(snem, seed_user)
    timings['conservation'] = time.time() - t0

    # Study 2
    t0 = time.time()
    all_results['mc_variance'] = study_mc_variance(
        snem, seed_user, M_values=[1, 3, 5, 10, 20, 30, 50], n_macro=15, steps=30
    )
    timings['mc_variance'] = time.time() - t0

    # Study 3
    t0 = time.time()
    all_results['ode_mc_agreement'] = study_ode_mc_agreement(
        snem, seed_user, n_sims_mc=50, steps=50
    )
    timings['ode_mc_agreement'] = time.time() - t0

    # Study 4
    t0 = time.time()
    all_results['r0_threshold'] = study_r0_threshold(
        sub_net, sub_emb, topic_vec, seed_user,
        beta_values=[0.001, 0.002, 0.003, 0.005, 0.008, 0.01, 0.02, 0.05],
        n_sims=10, steps=30
    )
    timings['r0_threshold'] = time.time() - t0

    # Study 5
    t0 = time.time()
    all_results['sensitivity'] = study_sensitivity(
        sub_net, sub_emb, topic_vec, seed_user,
        perturbation=0.10, n_sims=10, steps=30
    )
    timings['sensitivity'] = time.time() - t0

    # Save
    def convert(obj):
        if hasattr(obj, 'item'):
            return obj.item()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert(v) for v in obj]
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    payload = {
        "results": convert(all_results),
        "timings": timings,
        "seed_user": seed_user,
        "subgraph_users": len(sub_net),
    }

    out_path = 'convergence_results.json'
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"\nResults saved to {out_path}")

    print("\n" + "=" * 70)
    print("TIMING SUMMARY")
    print("=" * 70)
    for name, t in timings.items():
        print(f"  {name}: {t:.1f}s")
    print(f"  TOTAL: {sum(timings.values()):.1f}s")


if __name__ == "__main__":
    main()
