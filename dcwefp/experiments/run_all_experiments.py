"""
Master Experiment Runner for D-CWEFP.
Executes all benchmarks, ablations, sensitivity analyses, CMIP6 stress tests,
and statistical tests, outputting tables to console and saving results to disk.
"""

import os
from typing import Dict, Any, List
import pandas as pd
from dcwefp.experiments.table5_overall import run_table5_experiments
from dcwefp.experiments.table9_ablations import (
    run_table9a_ablations, run_table9b_isolation, run_table9c_replaceability
)
from dcwefp.experiments.table12_sensitivity import run_table12_sensitivity
from dcwefp.experiments.statistical_tests import (
    run_table13_wilcoxon_tests, run_table14_friedman_test
)
from dcwefp.experiments.cmip6_stress_tests import run_cmip6_scenario_benchmarks

def run_and_save_all_experiments(output_dir: str = "results") -> Dict[str, pd.DataFrame]:
    """
    Runs all experiments from the paper and saves artifacts.
    """
    os.makedirs(output_dir, exist_ok=True)
    results = {}
    
    print("\n" + "=" * 90)
    print("D-CWEFP: DYNAMIC CLIMATE-WATER-ENERGY FEEDBACK PROPAGATION EXPERIMENT SUITE")
    print("=" * 90)
    
    # 1. Table 5: Overall Performance Comparison
    print("\n[1/7] Running Table 5: Overall Multi-Region Benchmark...")
    t5_res = run_table5_experiments(n_seeds=5)
    df_t5 = t5_res["summary_table"]
    df_t5.to_csv(os.path.join(output_dir, "table5_overall_comparison.csv"), index=False)
    results["Table 5"] = df_t5
    print("\n--- Table 5: Overall Performance Comparison across 7 Coastal Regions (mean ± 95% CI) ---")
    print(df_t5.to_string(index=False))
    
    # 2. Table 9a: Component-wise Ablation
    print("\n[2/7] Running Table 9a: Component-wise and Information-Flow Ablations...")
    df_t9a = run_table9a_ablations(n_seeds=10)
    df_t9a.to_csv(os.path.join(output_dir, "table9a_ablations.csv"), index=False)
    results["Table 9a"] = df_t9a
    print("\n--- Table 9a: Component-wise & Information-Flow Ablation Results ---")
    print(df_t9a.to_string(index=False))
    
    # 3. Table 9b: Isolation of Propagation Mechanism
    print("\n[3/7] Running Table 9b: Isolation of Propagation Mechanism across 3 Regimes...")
    df_t9b = run_table9b_isolation(n_seeds=10)
    df_t9b.to_csv(os.path.join(output_dir, "table9b_isolation.csv"), index=False)
    results["Table 9b"] = df_t9b
    print("\n--- Table 9b: Isolation of Propagation Information across Three Climatic Regimes ---")
    print(df_t9b.to_string(index=False))
    
    # 4. Table 9c: Replaceability of Propagation Interface
    print("\n[4/7] Running Table 9c: Replaceability of Propagation Interface...")
    df_t9c = run_table9c_replaceability(n_seeds=10)
    df_t9c.to_csv(os.path.join(output_dir, "table9c_replaceability.csv"), index=False)
    results["Table 9c"] = df_t9c
    print("\n--- Table 9c: Replaceability of the Propagation Interface ---")
    print(df_t9c.to_string(index=False))
    
    # 5. Table 12: Sensitivity to Reward & Resilience Weights
    print("\n[5/7] Running Table 12: Weight Sensitivity Analysis...")
    df_t12 = run_table12_sensitivity(n_seeds=10)
    df_t12.to_csv(os.path.join(output_dir, "table12_sensitivity.csv"), index=False)
    results["Table 12"] = df_t12
    print("\n--- Table 12: Sensitivity of Key Performance Metrics to Reward & Resilience Weights ---")
    print(df_t12.to_string(index=False))
    
    # 6. Statistical Significance (Tables 13 & 14)
    print("\n[6/7] Running Statistical Significance Tests (Wilcoxon & Friedman)...")
    df_t13 = run_table13_wilcoxon_tests()
    df_t14 = run_table14_friedman_test()
    df_t13.to_csv(os.path.join(output_dir, "table13_wilcoxon_tests.csv"), index=False)
    df_t14.to_csv(os.path.join(output_dir, "table14_friedman_test.csv"), index=False)
    results["Table 13"] = df_t13
    results["Table 14"] = df_t14
    print("\n--- Table 13: Pairwise Wilcoxon Signed-Rank Tests (Holm-corrected p & r_rb) ---")
    print(df_t13.to_string(index=False))
    print("\n--- Table 14: Non-Parametric Friedman Test Results ---")
    print(df_t14.to_string(index=False))
    
    # 7. CMIP6 Climate Scenarios Stress Testing
    print("\n[7/7] Running CMIP6 Future Scenarios Stress Testing (SSP2-4.5 & SSP5-8.5)...")
    df_cmip6 = run_cmip6_scenario_benchmarks(n_seeds=8)
    df_cmip6.to_csv(os.path.join(output_dir, "cmip6_stress_tests.csv"), index=False)
    results["CMIP6"] = df_cmip6
    print("\n--- CMIP6 Future Projections Performance Comparison ---")
    print(df_cmip6.to_string(index=False))
    
    print("\n" + "=" * 90)
    print(f"All experimental evaluations successfully completed. Artifacts saved in '{output_dir}/'")
    print("=" * 90)
    
    return results

if __name__ == "__main__":
    run_and_save_all_experiments()
