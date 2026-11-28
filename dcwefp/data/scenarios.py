"""
Climate and Disturbance Scenarios: Historical, CMIP6 SSP2-4.5, CMIP6 SSP5-8.5,
and High-Impact Extreme Disturbance Event Generators.
"""

import numpy as np
from typing import Dict, Any, List, Optional

class ScenarioGenerator:
    """
    Generates temporal environmental forcing sequences under historical,
    SSP2-4.5, and SSP5-8.5 climate pathways with optional disturbance injection.
    """

    def __init__(self, site_name: str, seed: int = 42):
        self.site_name = site_name
        self.seed = seed
        np.random.seed(seed)

    def apply_cmip6_shifts(self,
                           base_data: Dict[str, np.ndarray],
                           scenario: str = "historical",
                           time_horizon: str = "end_century") -> Dict[str, np.ndarray]:
        """
        Applies CMIP6 climate model projections (warming, salinity rise, wind shift, demand escalation).
        """
        shifted = {k: v.copy() for k, v in base_data.items()}
        
        if scenario == "historical":
            return shifted
            
        # Scenario factors
        if scenario == "ssp245": # Moderate forcing
            temp_delta = 1.8 if time_horizon == "mid_century" else 2.6
            salinity_delta = 0.8 if time_horizon == "mid_century" else 1.4
            solar_delta_mult = 0.98
            wind_variability_mult = 1.15
            demand_growth = 1.20 if time_horizon == "mid_century" else 1.40
        elif scenario == "ssp585": # High forcing
            temp_delta = 2.9 if time_horizon == "mid_century" else 4.6
            salinity_delta = 1.6 if time_horizon == "mid_century" else 2.8
            solar_delta_mult = 0.95
            wind_variability_mult = 1.35
            demand_growth = 1.35 if time_horizon == "mid_century" else 1.75
        else:
            raise ValueError(f"Unknown scenario '{scenario}'")
            
        shifted["temp_c"] += temp_delta
        shifted["seawater_temp_c"] += (temp_delta * 0.85)
        shifted["salinity_ppt"] += salinity_delta
        shifted["solar_dni"] *= solar_delta_mult
        shifted["wind_speed"] *= (1.0 + np.random.normal(0, 0.1 * wind_variability_mult, len(shifted["wind_speed"])))
        shifted["wind_speed"] = np.clip(shifted["wind_speed"], 0.0, 30.0)
        shifted["water_demand"] *= demand_growth
        
        return shifted

    def inject_extreme_disturbance(self,
                                  data: Dict[str, np.ndarray],
                                  disturbance_type: str = "cyclone",
                                  start_day: int = 150,
                                  duration_days: int = 7) -> Dict[str, np.ndarray]:
        """
        Injects sudden high-impact extreme disturbance into the time-series.
        
        Types:
        - 'cyclone': Storm surge (salinity surge +4 ppt), extreme gust > 25 m/s causing wind turbine cut-out shutdown, cloud cover (solar -80%), sea surface height surge.
        - 'heatwave': Ambient temp +6°C, seawater temp +4°C, water demand surge +40%, solar high, wind lull.
        - 'salinity_shock': Sudden estuarine / tidal salinity intrusion (+6 ppt) lasting multiple days.
        - 'renewable_drought': Concurrent low solar (-70%) and calm wind (<2 m/s) lasting 5-10 days.
        """
        disturbed = {k: v.copy() for k, v in data.items()}
        n_days = len(data["temp_c"])
        end_day = min(n_days, start_day + duration_days)
        idx = np.arange(start_day, end_day)
        
        if disturbance_type == "cyclone":
            disturbed["wind_speed"][idx] = np.random.uniform(26.0, 32.0, len(idx)) # Cut-out triggers shutdown
            disturbed["solar_dni"][idx] *= 0.15                                    # Heavy cloud cover
            disturbed["salinity_ppt"][idx] += 4.5                                  # Storm surge salinity
            disturbed["ssh"][idx] += 1.8                                           # Sea surge height
            disturbed["precipitation"][idx] += 120.0                               # Heavy rainfall
        elif disturbance_type == "heatwave":
            disturbed["temp_c"][idx] += 6.5
            disturbed["seawater_temp_c"][idx] += 3.8
            disturbed["solar_dni"][idx] = np.clip(disturbed["solar_dni"][idx] * 1.15, 0.0, 8.5)
            disturbed["wind_speed"][idx] *= 0.45
            disturbed["water_demand"][idx] *= 1.45
        elif disturbance_type == "salinity_shock":
            disturbed["salinity_ppt"][idx] += 6.0
        elif disturbance_type == "renewable_drought":
            disturbed["solar_dni"][idx] *= 0.25
            disturbed["wind_speed"][idx] = np.random.uniform(1.0, 2.5, len(idx))
            
        return disturbed
