"""
Baseline 2: Qudah et al. (2025) - Techno-Economic PV/WT + Water Tank Optimization.
Rule-based heuristic dispatch optimizing for capital cost and buffer reliability.
"""

import numpy as np
from typing import Dict, Any

class QudahTechnoEconomicBaseline:
    """
    Rule-based techno-economic dispatch baseline controller.
    """

    def __init__(self,
                 target_tank_fraction: float = 0.70,
                 target_battery_soc: float = 0.65):
        self.target_tank_fraction = target_tank_fraction
        self.target_battery_soc = target_battery_soc

    def select_action(self, state: np.ndarray) -> np.ndarray:
        """
        Determines daily operational setpoint based on heuristic rules:
        - state[8]: water storage fraction
        - state[9]: battery SOC
        - state[2]: solar DNI (normalized)
        - state[3]: wind speed (normalized)
        """
        water_fraction = state[8]
        battery_soc = state[9]
        solar_norm = state[2]
        wind_norm = state[3]
        
        # Determine renewable surplus estimation
        ren_index = (solar_norm + wind_norm) / 2.0
        
        # Rule 1: Pressure Setpoint
        # If water is low and renewable power is abundant, boost RO pressure
        if water_fraction < self.target_tank_fraction:
            if ren_index > 0.4:
                p_set = 0.85 # High pressure
                q_feed_set = 0.80
            else:
                p_set = 0.55 # Moderate pressure
                q_feed_set = 0.50
        else:
            p_set = 0.40 # Eco-mode pressure
            q_feed_set = 0.45
            
        # Rule 2: Battery Dispatch
        # Charge if SOC is low and renewables exist; discharge if water is low
        if battery_soc < self.target_battery_soc:
            batt_dispatch = 0.75 # Favor charging
        else:
            batt_dispatch = 0.35 # Favor discharging
            
        # Rule 3: Grid Import
        grid_import = 0.15 if water_fraction < 0.25 else 0.0
        
        return np.array([p_set, q_feed_set, batt_dispatch, grid_import], dtype=np.float32)
