"""
Unified Benchmark Runner
========================
Run all benchmarks and generate a comprehensive comparison report.
"""

import os
import json
import time
import argparse
from datetime import datetime
from typing import Dict

# Import individual benchmarks
from benchmark_link_prediction import run_link_prediction_benchmark
from benchmark_community_detection import run_community_detection_benchmark
from benchmark_influence_maximization import run_influence_maximization_benchmark
from benchmark_cascade_prediction import run_cascade_prediction_benchmark
from benchmark_opinion_dynamics import run_opinion_dynamics_benchmark


def run_all_benchmarks(
    quick_mode: bool = False,
    seed: int = 42
) -> Dict:
    """
    Run all benchmarks and collect results.
    
    Args:
        quick_mode: If True, use smaller sample sizes for faster execution
        seed: Random seed for reproducibility
    
    Returns:
        Dict with all benchmark results
    """
    print("=" * 70)
    print("PERSONA MODEL COMPREHENSIVE BENCHMARK SUITE")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Mode: {'Quick (reduced samples)' if quick_mode else 'Full'}")
    print("=" * 70)
    
    all_results = {}
    timings = {}
    
    # === Benchmark 1: Link Prediction ===
    print("\n\n" + "█" * 70)
    print("█  BENCHMARK 1/5: LINK PREDICTION")
    print("█" * 70)
    
    start = time.time()
    try:
        all_results['link_prediction'] = run_link_prediction_benchmark(
            sample_size=5000 if quick_mode else None,
            split_type='random',
            train_ratio=0.8,
            seed=seed
        )
    except Exception as e:
        print(f"ERROR: {e}")
        all_results['link_prediction'] = {'error': str(e)}
    timings['link_prediction'] = time.time() - start
    
    # === Benchmark 2: Community Detection ===
    print("\n\n" + "█" * 70)
    print("█  BENCHMARK 2/5: COMMUNITY DETECTION")
    print("█" * 70)
    
    start = time.time()
    try:
        all_results['community_detection'] = run_community_detection_benchmark(
            n_clusters=50,
            sample_size=5000 if quick_mode else None,
            seed=seed
        )
    except Exception as e:
        print(f"ERROR: {e}")
        all_results['community_detection'] = {'error': str(e)}
    timings['community_detection'] = time.time() - start
    
    # === Benchmark 3: Influence Maximization ===
    print("\n\n" + "█" * 70)
    print("█  BENCHMARK 3/5: INFLUENCE MAXIMIZATION")
    print("█" * 70)
    
    start = time.time()
    try:
        all_results['influence_maximization'] = run_influence_maximization_benchmark(
            k=30 if quick_mode else 50,
            n_simulations=30 if quick_mode else 100,
            sample_size=3000 if quick_mode else 10000,
            seed=seed
        )
    except Exception as e:
        print(f"ERROR: {e}")
        all_results['influence_maximization'] = {'error': str(e)}
    timings['influence_maximization'] = time.time() - start
    
    # === Benchmark 4: Cascade Prediction ===
    print("\n\n" + "█" * 70)
    print("█  BENCHMARK 4/5: CASCADE PREDICTION")
    print("█" * 70)
    
    start = time.time()
    try:
        all_results['cascade_prediction'] = run_cascade_prediction_benchmark(
            n_cascades=50 if quick_mode else 200,
            n_simulations=20 if quick_mode else 50,
            seed=seed
        )
    except Exception as e:
        print(f"ERROR: {e}")
        all_results['cascade_prediction'] = {'error': str(e)}
    timings['cascade_prediction'] = time.time() - start
    
    # === Benchmark 5: Opinion Dynamics ===
    print("\n\n" + "█" * 70)
    print("█  BENCHMARK 5/5: OPINION DYNAMICS")
    print("█" * 70)
    
    start = time.time()
    try:
        all_results['opinion_dynamics'] = run_opinion_dynamics_benchmark(
            n_users=2000 if quick_mode else 5000,
            steps=50 if quick_mode else 100,
            n_runs=5 if quick_mode else 10,
            seed=seed
        )
    except Exception as e:
        print(f"ERROR: {e}")
        all_results['opinion_dynamics'] = {'error': str(e)}
    timings['opinion_dynamics'] = time.time() - start
    
    # === Final Summary ===
    print("\n\n" + "=" * 70)
    print("FINAL SUMMARY: ALL BENCHMARKS")
    print("=" * 70)
    
    print("\n[Execution Times]")
    total_time = 0
    for name, t in timings.items():
        print(f"  {name}: {t/60:.1f} min")
        total_time += t
    print(f"  TOTAL: {total_time/60:.1f} min")
    
    # Summarize key findings
    print("\n[Key Findings]")
    
    # Link Prediction
    if 'link_prediction' in all_results and 'error' not in all_results['link_prediction']:
        lp = all_results['link_prediction']
        best = max(lp.items(), key=lambda x: x[1].get('AUC-ROC', 0))
        print(f"  Link Prediction: Best method = {best[0]} (AUC={best[1]['AUC-ROC']:.4f})")
    
    # Community Detection
    if 'community_detection' in all_results and 'error' not in all_results['community_detection']:
        cd = all_results['community_detection']
        valid = [(k, v) for k, v in cd.items() if isinstance(v, dict) and 'NMI' in v]
        if valid:
            best = max(valid, key=lambda x: x[1]['NMI'])
            print(f"  Community Detection: Best method = {best[0]} (NMI={best[1]['NMI']:.4f})")
    
    # Influence Maximization
    if 'influence_maximization' in all_results and 'error' not in all_results['influence_maximization']:
        im = all_results['influence_maximization']
        valid = [(k, v) for k, v in im.items() if isinstance(v, dict) and 'Spread_Persona' in v]
        if valid:
            best = max(valid, key=lambda x: x[1]['Spread_Persona'])
            print(f"  Influence Max: Best for Persona = {best[0]} (spread={best[1]['Spread_Persona']:.1f})")
    
    # Cascade Prediction
    if 'cascade_prediction' in all_results and 'error' not in all_results['cascade_prediction']:
        cp = all_results['cascade_prediction']
        valid = [(k, v) for k, v in cp.items() if isinstance(v, dict) and 'MAE' in v]
        if valid:
            best = min(valid, key=lambda x: x[1]['MAE'])
            print(f"  Cascade Prediction: Best method = {best[0]} (MAE={best[1]['MAE']:.2f})")
    
    # Opinion Dynamics
    if 'opinion_dynamics' in all_results and 'error' not in all_results['opinion_dynamics']:
        od = all_results['opinion_dynamics']
        valid = [(k, v) for k, v in od.items() if isinstance(v, dict) and 'Avg_Final_Variance' in v]
        if valid:
            most_consensus = min(valid, key=lambda x: x[1]['Avg_Final_Variance'])
            most_diverse = max(valid, key=lambda x: x[1]['Avg_Clusters'])
            print(f"  Opinion Dynamics: Most consensus = {most_consensus[0]}, Most diverse = {most_diverse[0]}")
    
    # Persona vs Topology summary
    print("\n[Persona vs Topology Summary]")
    persona_wins = 0
    topology_wins = 0
    
    # Count wins per benchmark
    benchmarks_compared = 0
    
    for bname, bresults in all_results.items():
        if isinstance(bresults, dict) and 'error' not in bresults:
            persona_best = None
            topo_best = None
            
            for method, metrics in bresults.items():
                if not isinstance(metrics, dict):
                    continue
                
                # Determine score (different metrics per benchmark)
                if bname == 'link_prediction':
                    score = metrics.get('AUC-ROC', 0)
                elif bname == 'community_detection':
                    score = metrics.get('NMI', 0)
                elif bname == 'influence_maximization':
                    score = metrics.get('Spread_Persona', 0)
                elif bname == 'cascade_prediction':
                    score = -metrics.get('MAE', float('inf'))  # Lower is better
                elif bname == 'opinion_dynamics':
                    score = metrics.get('Avg_Clusters', 0)  # More diversity
                else:
                    continue
                
                if 'Persona' in method or 'persona' in method or 'Hybrid' in method:
                    if persona_best is None or score > persona_best[1]:
                        persona_best = (method, score)
                elif 'Topology' in method or 'topology' in method:
                    if topo_best is None or score > topo_best[1]:
                        topo_best = (method, score)
            
            if persona_best and topo_best:
                benchmarks_compared += 1
                if persona_best[1] > topo_best[1]:
                    persona_wins += 1
                    print(f"  {bname}: Persona wins ({persona_best[0]})")
                else:
                    topology_wins += 1
                    print(f"  {bname}: Topology wins ({topo_best[0]})")
    
    print(f"\n  OVERALL: Persona {persona_wins}/{benchmarks_compared}, Topology {topology_wins}/{benchmarks_compared}")
    
    return {
        'results': all_results,
        'timings': timings,
        'summary': {
            'persona_wins': persona_wins,
            'topology_wins': topology_wins,
            'benchmarks_compared': benchmarks_compared,
        },
        'timestamp': datetime.now().isoformat(),
    }


def generate_report(results: Dict, output_path: str = 'benchmark_report.md'):
    """Generate a markdown report from benchmark results."""
    
    with open(output_path, 'w') as f:
        f.write("# Persona Model Benchmark Report\n\n")
        f.write(f"**Generated:** {results.get('timestamp', 'Unknown')}\n\n")
        
        # Summary
        summary = results.get('summary', {})
        f.write("## Executive Summary\n\n")
        f.write(f"- **Benchmarks Compared:** {summary.get('benchmarks_compared', 0)}\n")
        f.write(f"- **Persona Model Wins:** {summary.get('persona_wins', 0)}\n")
        f.write(f"- **Topology Model Wins:** {summary.get('topology_wins', 0)}\n\n")
        
        # Timings
        f.write("## Execution Times\n\n")
        f.write("| Benchmark | Time (min) |\n")
        f.write("|-----------|------------|\n")
        for name, t in results.get('timings', {}).items():
            f.write(f"| {name} | {t/60:.1f} |\n")
        f.write("\n")
        
        # Detailed Results
        f.write("## Detailed Results\n\n")
        
        for bname, bresults in results.get('results', {}).items():
            f.write(f"### {bname.replace('_', ' ').title()}\n\n")
            
            if isinstance(bresults, dict) and 'error' not in bresults:
                f.write("| Method | Metrics |\n")
                f.write("|--------|--------|\n")
                
                for method, metrics in bresults.items():
                    if isinstance(metrics, dict):
                        metrics_str = ', '.join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" 
                                                for k, v in metrics.items() if k != 'Seeds')
                        f.write(f"| {method} | {metrics_str} |\n")
                f.write("\n")
            else:
                f.write(f"Error: {bresults.get('error', 'Unknown error')}\n\n")
    
    print(f"\nReport saved to {output_path}")


# === Entry Point ===

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all benchmarks")
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode with reduced samples')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--output', type=str, default='benchmark_results_all.json',
                        help='Output JSON file')
    
    args = parser.parse_args()
    
    results = run_all_benchmarks(
        quick_mode=args.quick,
        seed=args.seed
    )
    
    # Save full results
    with open(args.output, 'w') as f:
        # Convert numpy types to Python types for JSON
        def convert(obj):
            if hasattr(obj, 'item'):
                return obj.item()
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(v) for v in obj]
            return obj
        
        json.dump(convert(results), f, indent=2)
    
    print(f"\nFull results saved to {args.output}")
    
    # Generate markdown report
    generate_report(results, 'benchmark_report.md')
