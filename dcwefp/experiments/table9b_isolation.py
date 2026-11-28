"""
Table 9b: Isolation of Propagation Information Across Three Climatic Regimes.
Executes multi-seed closed-loop isolation rollouts across Kandla, Chennai, and Visakhapatnam.
Writes output directly to results/table9b_isolation.csv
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

import numpy as np
import pandas as pd
from dcwefp.experiments.table9_ablations import run_table9b_isolation

def main():
    print("=" * 85)
    print("  [Table 9b Isolation] Multi-Regime Propagation Information Isolation Study")
    print("=" * 85)
    df = run_table9b_isolation(n_seeds=10)
    
    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "table9b_isolation.csv")
    df.to_csv(out_path, index=False)
    
    print(df.to_string(index=False))
    print(f"\nWROTE results/table9b_isolation.csv\n")

if __name__ == "__main__":
    main()
