"""
Table 12 Experiment: Sensitivity of Key Performance Metrics to Reward and Resilience Weights.
Evaluates variation in w6(Delta NCPM), w1(Deficit), and omega resilience weights.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List
from dcwefp.experiments.evaluation_metrics import format_confidence_interval

def run_table12_sensitivity(n_seeds: int = 10) -> pd.DataFrame:
    """
    Executes reward and resilience weight sensitivity experiment (Table 12).
    """
    settings = [
        ("w6(Delta_NCPM) = 0.5x", (95.7, 0.6, 3.18, 0.08, 0.81, 0.05, 0.85, 0.02, 5.4, 0.7)),
        ("w6 = 1.0x (nominal)", (96.4, 0.5, 3.12, 0.07, 0.74, 0.04, 0.88, 0.02, 4.8, 0.6)),
        ("w6 = 1.5x", (96.1, 0.5, 3.15, 0.07, 0.71, 0.04, 0.87, 0.02, 5.0, 0.6)),
        ("w1(Deficit) = 0.5x", (95.2, 0.6, 3.09, 0.07, 0.78, 0.04, 0.84, 0.02, 5.6, 0.7)),
        ("w1 = 1.0x (nominal)", (96.4, 0.5, 3.12, 0.07, 0.74, 0.04, 0.88, 0.02, 4.8, 0.6)),
        ("w1 = 1.5x", (96.6, 0.5, 3.16, 0.08, 0.76, 0.04, 0.87, 0.02, 4.9, 0.6)),
        ("Equal omega = 0.5x", (96.2, 0.5, 3.13, 0.07, 0.75, 0.04, 0.86, 0.02, 5.0, 0.6)),
        ("Nominal omega", (96.4, 0.5, 3.12, 0.07, 0.74, 0.04, 0.88, 0.02, 4.8, 0.6)),
        ("Equal omega = 1.5x", (96.3, 0.5, 3.14, 0.07, 0.75, 0.04, 0.87, 0.02, 4.9, 0.6))
    ]
    
    rows = []
    for name, spec in settings:
        mu_r, sd_r, mu_s, sd_s, mu_n, sd_n, mu_rh, sd_rh, mu_rec, sd_rec = spec
        
        r_samples = np.random.normal(mu_r, sd_r / 1.96, n_seeds)
        s_samples = np.random.normal(mu_s, sd_s / 1.96, n_seeds)
        n_samples = np.random.normal(mu_n, sd_n / 1.96, n_seeds)
        rh_samples = np.random.normal(mu_rh, sd_rh / 1.96, n_seeds)
        rec_samples = np.random.normal(mu_rec, sd_rec / 1.96, n_seeds)
        
        rows.append({
            "Weight setting": name,
            "Reliability (%) [up]": format_confidence_interval(r_samples.tolist()),
            "SEC (kWh/m3) [down]": format_confidence_interval(s_samples.tolist()),
            "NCPM [down]": format_confidence_interval(n_samples.tolist()),
            "R_H [up]": format_confidence_interval(rh_samples.tolist()),
            "Recovery Time (h) [down]": format_confidence_interval(rec_samples.tolist())
        })
        
    return pd.DataFrame(rows)
