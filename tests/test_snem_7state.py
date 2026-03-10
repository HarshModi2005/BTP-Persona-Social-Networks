"""
Test and validate the 7-state S-NEM implementation.
"""
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from core.simulate_semantic_epidemic_v2 import SNEM7State

def test_7state():
    print("=== Testing 7-State S-NEM ===\n")
    
    # Load data
    print("Loading network...")
    with open('../datasets/fandom_reply_network.json') as f:
        network = json.load(f)
    
    print("Loading embeddings...")
    with open('../datasets/fandom_user_embeddings_v2.json') as f:
        embeddings = {k: np.array(v) for k, v in json.load(f).items()}
    
    # Meme vector
    print("Encoding meme...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    meme_vec = model.encode("Game of Thrones")
    meme_vec = meme_vec / np.linalg.norm(meme_vec)
    
    # Initialize model
    print("\nInitializing 7-State S-NEM...")
    snem7 = SNEM7State(network, embeddings, meme_vec, beta_0=0.005)
    
    # Find a good seed
    degrees = {u: len(n) for u, n in network.items() if u in embeddings}
    if degrees:
        seed = max(degrees, key=degrees.get)
        print(f"Using seed: {seed} (degree {degrees[seed]})")
        
        # Run ODE
        print("\n--- Running ODE Simulation ---")
        ode_results = snem7.run_ode(seed, max_time=30)
        
        if ode_results:
            print(f"Peak Exposed: {max(ode_results['E']):.1f}")
            print(f"Peak Viewers: {max(ode_results['V']):.1f}")
            print(f"Peak Passive: {max(ode_results['P']):.1f}")
            print(f"Peak Active: {max(ode_results['I']):.1f}")
            print(f"Peak Boosters: {max(ode_results['B']):.1f}")
            print(f"Final Recovered: {ode_results['R'][-1]:.1f}")
            
            # Total engaged (ever)
            total_engaged = ode_results['R'][-1]
            print(f"\nTotal Engaged: {total_engaged:.1f} / {snem7.n_users}")
        
        # Run Monte Carlo
        print("\n--- Running Monte Carlo Simulation ---")
        mc_results = snem7.run_monte_carlo(seed, steps=30, n_sims=5)
        
        if mc_results:
            print(f"Peak Active (MC): {max(mc_results['I']):.1f}")
            print(f"Peak Boosters (MC): {max(mc_results['B']):.1f}")
            print(f"Final Recovered (MC): {mc_results['R'][-1]:.1f}")
        
        # Save results
        print("\nSaving results...")
        output = {
            'ode': ode_results,
            'monte_carlo': mc_results
        }
        with open('snem_7state_results.json', 'w') as f:
            json.dump(output, f, indent=2)
        print("Results saved to snem_7state_results.json")

if __name__ == "__main__":
    test_7state()
