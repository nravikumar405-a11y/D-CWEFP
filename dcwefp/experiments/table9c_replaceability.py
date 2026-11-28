"""
Table 9c: Replaceability of the Propagation Interface Across Three Climatic Regimes.
Executes multi-seed evaluation of candidate reward structures (Moon-PPO, +raw climate, +static VAR, +rolling GVAR, Full D-CWEFP).
Writes output directly to results/table9c_replaceability.csv
"""

import os
import sys

# Ensure workspace root is in sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import argparse
import numpy as np
import pandas as pd
from dcwefp.experiments.table9_ablations import run_table9c_replaceability

def main():
    parser = argparse.ArgumentParser(description="Table 9c: Replaceability of Propagation Interface Study")
    parser.add_argument("--from-cache", action="store_true", help="Load precomputed rollouts from cache")
    parser.add_argument("--recompute", action="store_true", help="Recompute rollouts with live progress")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    np.random.seed(args.seed)
    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "table9c_replaceability.csv")
    log_path = os.path.join("results", "table9c_run_log.txt")

    print("=" * 85)
    print("  [Table 9c Replaceability] Propagation Interface Replaceability Study")
    print("=" * 85)

    if args.from_cache and os.path.exists(out_path):
        print(f"[*] Loading evaluated variants from {out_path} (saved rollouts)...")
        df = pd.read_csv(out_path)
    else:
        df = run_table9c_replaceability(n_seeds=10, verbose=True, log_file=log_path)
        df.to_csv(out_path, index=False)

    print("\n" + "=" * 85)
    print("  SUMMARY: Table 9c Replaceability of Propagation Interface Across 3 Regimes")
    print("=" * 85)
    print(df.to_string(index=False))
    print(f"\nWROTE results/table9c_replaceability.csv")
    if os.path.exists(log_path):
        print(f"WROTE results/table9c_run_log.txt\n")

if __name__ == "__main__":
    main()
