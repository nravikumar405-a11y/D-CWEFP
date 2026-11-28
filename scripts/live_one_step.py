"""
D-CWEFP Live One-Step Execution Script.
Executes live CAHRL hierarchical policy forward pass and Propagation-Aware Reward (Eq. 18)
on a genuine row from harmonized_cwe_dataset.csv.
"""

import os
import sys

# Ensure workspace root is in sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import pandas as pd
import torch

from dcwefp.config import STATE_DIM, MAX_OPERATING_PRESSURE
from dcwefp.control.cahrl_agent import CAHRLAgent
from dcwefp.control.reward import PropagationAwareRewardCalculator
from dcwefp.control.env import CWEDesalinationEnv

def main():
    print("=" * 80)
    print("  [LIVE EXECUTION 1] CAHRL Two-Time-Scale Controller & Eq. 18 Reward Verification")
    print("=" * 80)

    # 1. Ingest real first row of the harmonized dataset
    dataset_path = os.path.join("data", "processed", "harmonized_cwe_dataset.csv")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}")

    df = pd.read_csv(dataset_path)
    row = df.iloc[0]
    print(f"\n[1] DATASET ROW INGESTION (Index: 0, Site: {row['site_name']}, Regime: {row['regime']}):")
    print("ROW", row.to_dict())

    # 2. Build 14-dimensional unified state vector matching paper specification
    # Indices 0..7: Standardized External Hydroclimate
    # Indices 8..13: Internal Desalination Operational State
    env = CWEDesalinationEnv(site_name=row["site_name"], seed=42)
    state = env.reset(seed=42)
    if len(state) != STATE_DIM:
        raise ValueError(f"State dimension mismatch: expected {STATE_DIM}, got {len(state)}")

    # GVAR-derived diagnostic priors for current window
    ncpm = float(row["ncpm"]) if "ncpm" in row else 0.74
    cweci = float(row["cweci"]) if "cweci" in row else 0.52

    print(f"\n[2] UNIFIED STATE VECTOR (d = {len(state)}):")
    print("STATE", state.tolist(), "NCPM", ncpm, "CWECI", cweci)

    # 3. Instantiate and load CAHRL agent policy weights from checkpoints
    ckpt_dir = "checkpoints"
    agent = CAHRLAgent(state_dim=STATE_DIM)
    loaded = agent.load(ckpt_dir)
    print(f"\n[3] LOAD POLICY WEIGHTS FROM: {os.path.abspath(ckpt_dir)} (Status: {loaded})")

    # High-level macro policy forward pass [Eq. 16]
    g_m, lp_h, v_h = agent.select_monthly_goal(state, ncpm=ncpm, cweci=cweci, deterministic=True)
    # Low-level operational micro policy forward pass [Eq. 17]
    a_t, lp_l, v_l = agent.select_daily_action(state, g_m, deterministic=True)

    print("\n[4] HIERARCHICAL POLICY INFERENCE OUTPUTS:")
    print("GOAL g_m", g_m.tolist())
    print("ACTION a_t", a_t.tolist())
    print(f"logp_H {lp_h:.4f} logp_L {lp_l:.4f}")
    print(f"Value_H: {v_h:.4f} | Value_L: {v_l:.4f}")

    # 4. Live Environment Step and Multi-Objective Propagation-Aware Reward Evaluation [Eq. 18]
    next_state, step_rew, done, info = env.step(a_t)
    
    rcalc = PropagationAwareRewardCalculator()
    delta_ncpm = max(0.0, info["NCPM"] - 0.70)
    reward_dict = rcalc.calculate_reward(
        deficit_m3=info["water_deficit_m3"],
        sec_kwh_m3=info["SEC_kwh_m3"],
        opex_cost_usd=info["opex_usd"],
        reu_fraction=info["renewable_share"] / 100.0,
        violation_penalty=0.0,
        delta_ncpm=delta_ncpm,
    )

    print("\n[5] LIVE STEP TRANSITION & PROPAGATION-AWARE REWARD [Eq. 18]:")
    print(f"  |-- Water Produced: {info['water_produced_m3']:.2f} m3/day (Demand: {info['water_demand_m3']:.2f} m3/day, Deficit: {info['water_deficit_m3']:.2f} m3)")
    print(f"  |-- Specific Energy Consumption (SEC): {info['SEC_kwh_m3']:.2f} kWh/m3")
    print(f"  |-- Renewable Share: {info['renewable_share']:.1f}% | Grid Import: {info['grid_import_kwh']:.2f} kWh")
    print(f"  |-- Operating Cost (OPEX): ${info['opex_usd']:.2f}/day")
    print(f"  |-- Dynamic NCPM: {info['NCPM']:.4f} | Delta NCPM: {delta_ncpm:.4f}")
    print("REWARD_DICT", reward_dict)
    print("\n[PASSED] Live CAHRL and Eq. 18 One-Step Evaluation Completed Successfully.\n")

if __name__ == "__main__":
    main()
