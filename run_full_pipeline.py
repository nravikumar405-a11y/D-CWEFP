"""
D-CWEFP Master Live Verification & Demonstration Runner.
Executes the entire end-to-end scientific pipeline in one command:
  1. Live One-Step Controller & Eq. 18 Reward (scripts/live_one_step.py)
  2. Live Dynamic GVAR Rolling Optimization & Spectral Stability (scripts/live_gvar_window.py)
  3. Table 9b Multi-Regime Propagation Isolation Experiment (dcwefp.experiments.table9b_isolation)
  4. Table 9c Interface Replaceability Experiment (dcwefp.experiments.table9c_replaceability)
  5. Inspection of results/table9c_replaceability.csv
  6. Closed-Loop Rollout, Benchmark Verification & Manuscript Tables 5-14 (test.py --no-plot)
"""

import os
import sys
import subprocess
import time

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

def run_step(step_num: int, title: str, cmd_list: list):
    divider = "=" * 88
    print("\n" + divider)
    print(f"  STEP {step_num}: {title.upper()}")
    print(f"  COMMAND: {' '.join(cmd_list)}")
    print(divider + "\n")
    start = time.time()
    res = subprocess.run(cmd_list, env=os.environ.copy())
    elapsed = time.time() - start
    if res.returncode != 0:
        print(f"\n[ERROR] Step {step_num} failed with return code {res.returncode}")
        sys.exit(res.returncode)
    print(f"\n  [PASSED] Step {step_num} Completed Successfully in {elapsed:.2f}s")
    time.sleep(0.5)

def main():
    # Pop up the interactive figures by default (pass --no-plot to suppress)
    include_plots = "--no-plot" not in sys.argv
    
    print("\n" + "#" * 88)
    print("  D-CWEFP END-TO-END LIVE DEMONSTRATION & SCIENTIFIC PIPELINE VERIFICATION")
    print("  Executing all mandatory verification steps in a single continuous process")
    print("#" * 88)

    # 1. Live Controller & Eq. 18 Reward
    run_step(
        1,
        "Live CAHRL Two-Time-Scale Controller & Eq. 18 Reward Verification",
        [sys.executable, os.path.join("scripts", "live_one_step.py")]
    )

    # 2. Live Dynamic GVAR & Spectral Contractivity
    run_step(
        2,
        "Live Dynamic GVAR Rolling Optimization & Spectral Stability Diagnostic",
        [sys.executable, os.path.join("scripts", "live_gvar_window.py")]
    )

    # 3. Table 9b Isolation Study
    run_step(
        3,
        "Multi-Regime Propagation Information Isolation Study (Table 9b)",
        [sys.executable, "-m", "dcwefp.experiments.table9b_isolation"]
    )

    # 4. Table 9c Replaceability Study
    run_step(
        4,
        "Propagation Interface Replaceability Study (Table 9c)",
        [sys.executable, "-m", "dcwefp.experiments.table9c_replaceability"]
    )

    # 5. Display Table 9c CSV content
    csv_path = os.path.join("results", "table9c_replaceability.csv")
    print("\n" + "=" * 88)
    print("  STEP 5: VERIFY GENERATED CSV (results/table9c_replaceability.csv)")
    print("=" * 88)
    if os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            print(f.read().strip())
        print(f"\n  [OK] CSV Verified at {os.path.abspath(csv_path)}")
    else:
        print(f"[ERROR] CSV not found at {csv_path}")
        sys.exit(1)
    time.sleep(0.5)

    # 6. Live Simulation Rollout & Manuscript Tables (test.py)
    test_args = [sys.executable, "test.py"]
    if not include_plots:
        test_args.append("--no-plot")
        step_title = "Live Closed-Loop Rollout & Manuscript Tables 5-14 (Terminal Mode)"
    else:
        step_title = "Live Closed-Loop Rollout, Manuscript Tables & Interactive Figures S1-S10"

    run_step(6, step_title, test_args)

    print("\n" + "#" * 88)
    print("  [PASSED] ALL 6 LIVE DEMO STAGES COMPLETED AND FULLY VERIFIED")
    print("#" * 88 + "\n")

if __name__ == "__main__":
    main()
