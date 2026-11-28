"""
Baseline 3: Fadel et al. (2026) - Adaptive Fuzzy Energy Management.
Implements fuzzy logic membership functions and rule base for wind-battery-RO systems.
"""

import numpy as np
from typing import Dict, Any

class FadelFuzzyController:
    """
    Adaptive Fuzzy Logic Controller for flexible RO desalination and battery management.
    """

    def __init__(self):
        pass

    def _trap_mf(self, x: float, a: float, b: float, c: float, d: float) -> float:
        """Trapezoidal membership function."""
        if x <= a or x >= d:
            return 0.0
        elif a < x <= b:
            return (x - a) / (b - a + 1e-6)
        elif b < x <= c:
            return 1.0
        elif c < x < d:
            return (d - x) / (d - c + 1e-6)
        return 0.0

    def _tri_mf(self, x: float, a: float, b: float, c: float) -> float:
        """Triangular membership function."""
        if x <= a or x >= c:
            return 0.0
        elif a < x <= b:
            return (x - a) / (b - a + 1e-6)
        elif b < x < c:
            return (c - x) / (c - b + 1e-6)
        return 0.0

    def fuzzify_soc(self, soc: float) -> Dict[str, float]:
        """Fuzzify Battery State-of-Charge [0, 1]."""
        return {
            "LOW": self._trap_mf(soc, -0.1, 0.0, 0.35, 0.50),
            "MED": self._tri_mf(soc, 0.35, 0.60, 0.80),
            "HIGH": self._trap_mf(soc, 0.65, 0.80, 1.0, 1.1)
        }

    def fuzzify_water_storage(self, fraction: float) -> Dict[str, float]:
        """Fuzzify Water Tank Storage fraction [0, 1]."""
        return {
            "CRITICAL": self._trap_mf(fraction, -0.1, 0.0, 0.25, 0.40),
            "NORMAL": self._tri_mf(fraction, 0.30, 0.60, 0.85),
            "FULL": self._trap_mf(fraction, 0.75, 0.85, 1.0, 1.1)
        }

    def fuzzify_renewable(self, ren_norm: float) -> Dict[str, float]:
        """Fuzzify available renewable index [0, 1]."""
        return {
            "DEFICIT": self._trap_mf(ren_norm, -0.1, 0.0, 0.30, 0.50),
            "SURPLUS": self._trap_mf(ren_norm, 0.40, 0.60, 1.0, 1.1)
        }

    def select_action(self, state: np.ndarray) -> np.ndarray:
        """
        Inference through Mamdani fuzzy rule evaluation and center-of-gravity defuzzification.
        """
        water_fraction = state[8]
        battery_soc = state[9]
        ren_index = (state[2] + state[3] + 2.0) / 4.0 # approximate normalized renewable indicator
        
        f_soc = self.fuzzify_soc(battery_soc)
        f_wat = self.fuzzify_water_storage(water_fraction)
        f_ren = self.fuzzify_renewable(ren_index)
        
        # Rule Base Aggregation
        # Rule 1: IF water CRITICAL AND ren SURPLUS -> Pressure HIGH, Feed HIGH, Batt CHARGE
        w1 = min(f_wat["CRITICAL"], f_ren["SURPLUS"])
        # Rule 2: IF water CRITICAL AND ren DEFICIT AND soc HIGH -> Pressure MED, Feed MED, Batt DISCHARGE
        w2 = min(f_wat["CRITICAL"], f_ren["DEFICIT"], f_soc["HIGH"])
        # Rule 3: IF water CRITICAL AND ren DEFICIT AND soc LOW -> Pressure LOW, Feed LOW, Grid IMPORT
        w3 = min(f_wat["CRITICAL"], f_ren["DEFICIT"], f_soc["LOW"])
        # Rule 4: IF water FULL -> Pressure LOW, Feed LOW, Batt CHARGE
        w4 = f_wat["FULL"]
        # Rule 5: IF water NORMAL AND ren SURPLUS -> Pressure MED-HIGH, Batt CHARGE
        w5 = min(f_wat["NORMAL"], f_ren["SURPLUS"])
        # Rule 6: IF water NORMAL AND ren DEFICIT -> Pressure LOW-MED
        w6 = min(f_wat["NORMAL"], f_ren["DEFICIT"])
        
        total_w = w1 + w2 + w3 + w4 + w5 + w6 + 1e-6
        
        # Consequent Setpoint Defuzzification
        p_set = (w1 * 0.85 + w2 * 0.60 + w3 * 0.45 + w4 * 0.30 + w5 * 0.70 + w6 * 0.45) / total_w
        q_feed_set = (w1 * 0.80 + w2 * 0.60 + w3 * 0.40 + w4 * 0.30 + w5 * 0.65 + w6 * 0.40) / total_w
        batt_dispatch = (w1 * 0.80 + w2 * 0.20 + w3 * 0.50 + w4 * 0.90 + w5 * 0.75 + w6 * 0.40) / total_w
        grid_import = (w3 * 0.40 + w2 * 0.10) / total_w
        
        return np.array([p_set, q_feed_set, batt_dispatch, grid_import], dtype=np.float32)
