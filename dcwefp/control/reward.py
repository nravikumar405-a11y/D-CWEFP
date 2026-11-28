"""
Propagation-Aware Reward Function (Eq. 18).
r_t = -w1 * D_t - w2 * SEC_t - w3 * Cost_t + w4 * REU_t - w5 * Violation_t - w6 * Delta_NCPM_t
"""

import numpy as np
from typing import Dict, Any, Optional
from dcwefp.config import DEFAULT_REWARD_WEIGHTS

class PropagationAwareRewardCalculator:
    """
    Computes the multi-objective propagation-aware reward for low-level operational decisions.
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        if weights is None:
            weights = DEFAULT_REWARD_WEIGHTS.copy()
        self.w1 = weights.get("w1_deficit", 1.0)
        self.w2 = weights.get("w2_sec", 0.25)
        self.w3 = weights.get("w3_cost", 0.35)
        self.w4 = weights.get("w4_reu", 0.60)
        self.w5 = weights.get("w5_violation", 1.50)
        self.w6 = weights.get("w6_ncpm", 1.00)

    def calculate_reward(self,
                         deficit_m3: float,
                         sec_kwh_m3: float,
                         opex_cost_usd: float,
                         reu_fraction: float,
                         violation_penalty: float,
                         delta_ncpm: float = 0.0) -> Dict[str, float]:
        """
        [Eq. 18] Propagation-Aware Control Objective:
        r_t = -w_1 D_t - w_2 SEC_t - w_3 Cost_t + w_4 REU_t - w_5 Violation_t - w_6 \Delta NCPM_t
        """
        # Normalized scaling factors
        norm_deficit = deficit_m3 / 100.0
        norm_sec = max(0.0, sec_kwh_m3 - 2.5) # Baseline SEC ~ 2.5
        norm_cost = opex_cost_usd / 50.0
        norm_reu = reu_fraction
        norm_viol = violation_penalty
        norm_delta_ncpm = delta_ncpm
        
        # [Eq. 18] Weighted reward components
        r_deficit = -self.w1 * norm_deficit           # -w_1 D_t (freshwater-demand deficit)
        r_sec = -self.w2 * norm_sec                   # -w_2 SEC_t (specific energy consumption)
        r_cost = -self.w3 * norm_cost                 # -w_3 Cost_t (operating cost)
        r_reu = self.w4 * norm_reu                    # +w_4 REU_t (renewable-energy utilization)
        r_viol = -self.w5 * norm_viol                 # -w_5 Violation_t (operational constraints penalty)
        r_ncpm = -self.w6 * norm_delta_ncpm           # -w_6 \Delta NCPM_t (predicted future disturbance propagation)
        
        # [Eq. 18] Sum of weighted multi-objective components
        total_reward = r_deficit + r_sec + r_cost + r_reu + r_viol + r_ncpm
        
        return {
            "total_reward": float(total_reward),
            "r_deficit": float(r_deficit),
            "r_sec": float(r_sec),
            "r_cost": float(r_cost),
            "r_reu": float(r_reu),
            "r_violation": float(r_viol),
            "r_ncpm": float(r_ncpm)
        }
