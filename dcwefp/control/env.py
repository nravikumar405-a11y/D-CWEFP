"""
Coupled Climate-Water-Energy Reverse-Osmosis Desalination Simulation Environment.
Integrates physics engines, dynamic GVAR propagation, NCPM/CWECI diagnostics,
storage dynamics, and two-time-scale hierarchical control interfaces.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional, List
from dcwefp.config import (
    STATE_DIM, STATE_DIM_EXTERNAL, STATE_DIM_OPERATIONAL,
    ACTION_DIM_LOW, ACTION_DIM_HIGH,
    MAX_OPERATING_PRESSURE, MIN_OPERATING_PRESSURE,
    MAX_FEED_FLOW, MIN_FEED_FLOW, TARGET_PERMEATE_MAX_TDS,
    DEFAULT_REWARD_WEIGHTS
)
from dcwefp.physics.ro_model import ReverseOsmosisPhysicsModel
from dcwefp.physics.renewable_models import RenewableEnergySystem
from dcwefp.physics.storage_models import BatteryStorageSystem, WaterStorageTank
from dcwefp.physics.economic_model import TechnoEconomicEvaluator
from dcwefp.physics.piros_surrogate import PIROSurrogate
from dcwefp.data.cwe_data_engine import CWEDataHarmonizer
from dcwefp.data.scenarios import ScenarioGenerator
from dcwefp.models.gvar import DynamicGVAR
from dcwefp.models.counterfactual import CounterfactualPropagator
from dcwefp.models.cweci import CWECICalculator
from dcwefp.models.stability import compute_spectral_radius
from dcwefp.control.reward import PropagationAwareRewardCalculator

class CWEDesalinationEnv:
    """
    Two-Time-Scale Controlled Dynamical CWE Desalination Environment.
    """

    def __init__(self,
                 site_name: str = "Chennai",
                 scenario: str = "historical",
                 use_surrogate: bool = True,
                 enable_gvar: bool = True,
                 reward_weights: Optional[Dict[str, float]] = None,
                 seed: int = 42):
        self.site_name = site_name
        self.scenario = scenario
        self.use_surrogate = use_surrogate
        self.enable_gvar = enable_gvar
        self.seed = seed
        
        # Subsystems
        self.data_engine = CWEDataHarmonizer(site_name=site_name, seed=seed)
        self.scenario_gen = ScenarioGenerator(site_name=site_name, seed=seed)
        self.ro_physics = ReverseOsmosisPhysicsModel()
        self.piros_surrogate = PIROSurrogate() if use_surrogate else None
        self.renewable_sys = RenewableEnergySystem()
        self.battery_sys = BatteryStorageSystem()
        self.water_tank = WaterStorageTank()
        self.econ_eval = TechnoEconomicEvaluator()
        
        # Propagation and diagnostic models
        self.gvar = DynamicGVAR()
        self.propagator = CounterfactualPropagator(self.gvar)
        self.cweci_calc = CWECICalculator()
        self.reward_calc = PropagationAwareRewardCalculator(reward_weights)
        
        # State tracking
        self.current_day = 0
        self.current_month = 0
        self.total_days = len(self.data_engine.daily_df)
        self.history_states: List[np.ndarray] = []
        self.history_external: List[np.ndarray] = []
        
        # Operational buffers
        self.monthly_target = np.array([0.60, 0.65, 0.85, 0.95], dtype=np.float32) # High-level goal
        self.fouling_factor = 1.0
        
        # Metrics accumulator
        self.metrics_log = []
        self.reset()

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset environment to initial state."""
        if seed is not None:
            self.seed = seed
        np.random.seed(self.seed)
        
        self.current_day = 0
        self.current_month = 0
        self.battery_sys.reset(initial_soc=0.65)
        self.water_tank.reset(initial_fraction=0.60)
        self.fouling_factor = 1.0
        self.history_states = []
        self.history_external = []
        self.metrics_log = []
        
        # Initialize historical state buffer with baseline values
        init_row = self.data_engine.daily_df.iloc[0]
        z_e = self.data_engine.get_external_state(init_row, standardize=True)
        z_p = np.array([0.60, 0.65, 0.85, 55.0 / MAX_OPERATING_PRESSURE, 0.42, 3.20 / 6.0], dtype=np.float32)
        z_init = np.concatenate([z_e, z_p])
        
        self.cached_diag = {"NCPM": 0.74, "CWECI": 0.52, "spectral_radius": 0.74, "is_contractive": True}
        
        for _ in range(self.gvar.p + 2):
            self.history_states.append(z_init.copy())
            self.history_external.append(z_e.copy())
            
        return z_init

    def set_monthly_target(self, high_level_goal: np.ndarray):
        """
        Sets strategic goals issued by high-level planning policy pi^H:
        g_m = [target_storage_reserve, target_renewable_util, target_reliability, water_allocation]
        """
        self.monthly_target = np.clip(high_level_goal, 0.0, 1.0)

    def compute_ncpm_diagnostics(self) -> Dict[str, float]:
        """Calculates current NCPM and CWECI from recent trajectory history."""
        if not self.enable_gvar or len(self.history_states) < self.gvar.p + 2:
            return {"NCPM": 0.80, "CWECI": 0.50, "spectral_radius": 0.75, "is_contractive": True}
            
        # Update GVAR on rolling history window
        w_len = min(len(self.history_states), self.gvar.w * 30)
        z_win = np.array(self.history_states[-w_len:])
        self.gvar.fit_window(z_win, max_iter=15)
        
        # Compute stability diagnostic
        rho, is_contr = compute_spectral_radius(self.gvar.Phi, self.gvar.A_t)
        
        # Compute CWECI
        cweci_res = self.cweci_calc.compute_cweci(self.gvar.Phi, self.gvar.A_t, z_win)
        
        # Compute NCPM under typical disturbance vector
        test_delta = np.zeros(STATE_DIM, dtype=np.float32)
        test_delta[0] = 2.0  # +2°C temp disturbance
        test_delta[6] = 2.5  # +2.5 ppt salinity disturbance
        ncpm_res = self.propagator.compute_ncpm(
            initial_history=np.array(self.history_states[-self.gvar.p:]),
            disturbance_delta=test_delta
        )
        
        return {
            "NCPM": ncpm_res["NCPM"],
            "CWECI": cweci_res["CWECI"],
            "spectral_radius": rho,
            "is_contractive": is_contr
        }

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        [Eq. 19] Closed-Loop Dynamical State Transition Operator:
        z_{t+1} = \mathcal{F}(z_t, a_t, \text{NCPM}_t, \text{CWECI}_t, \delta_t)
        Applies daily operational action a_t: [delta_P_norm, Q_feed_norm, batt_dispatch_norm, grid_import_norm]
        """
        # Map normalized action to physical units
        # a0: Operating pressure in [MIN_P, MAX_P] bar
        # a1: Feed flow in [MIN_FEED, MAX_FEED] m3/h
        # a2: Battery dispatch power in [-max_power, +max_power] kW
        # a3: Grid power import in [0, 800] kW
        act = np.clip(action, 0.0, 1.0)
        delta_P = MIN_OPERATING_PRESSURE + act[0] * (MAX_OPERATING_PRESSURE - MIN_OPERATING_PRESSURE)
        Q_feed = MIN_FEED_FLOW + act[1] * (MAX_FEED_FLOW - MIN_FEED_FLOW)
        
        # Read current environmental day
        row = self.data_engine.daily_df.iloc[self.current_day % self.total_days]
        t_amb = float(row["t_air_c"])
        solar_dni = float(row["solar_dni_kwh_m2"])
        wind_speed = float(row["wind_speed_m_s"])
        t_sw = float(row["t_seawater_c"])
        salinity = float(row["salinity_ppt"])
        water_demand_day = float(row["water_demand_m3"])
        
        # 1. Renewable Generation (Hourly integrated to 24h daily)
        # Solar PV (operating ~8h equivalent peak) and Wind (24h)
        pv_res = self.renewable_sys.calculate_pv_power(solar_dni / 6.0, t_amb) * 8.0 # kWh/day
        wind_res = self.renewable_sys.calculate_wind_power(wind_speed) * 24.0          # kWh/day
        total_renewable_energy_kwh = pv_res + wind_res
        
        # 2. Reverse Osmosis Operation (24h continuous daily production)
        # Membrane fouling progression
        self.fouling_factor = max(0.80, self.fouling_factor - 0.00005) # Gradual natural fouling
        
        if self.use_surrogate and self.piros_surrogate is not None:
            ro_res = self.piros_surrogate.predict(
                delta_P_bar=delta_P,
                Q_feed_m3_h=Q_feed,
                salinity_ppt=salinity,
                temp_c=t_sw,
                fouling=self.fouling_factor
            )
        else:
            ro_res = self.ro_physics.simulate(
                delta_P_bar=delta_P,
                Q_feed_m3_h=Q_feed,
                salinity_ppt=salinity,
                temp_c=t_sw,
                fouling_factor=self.fouling_factor
            )
            
        q_permeate_h = ro_res["Q_permeate_m3_h"]
        water_produced_day = q_permeate_h * 24.0 # m3 / day
        sec_kwh_m3 = ro_res["SEC_kwh_m3"]
        ro_energy_required_kwh = water_produced_day * sec_kwh_m3
        
        # 3. Energy Balance and Battery Storage Coordination
        net_energy_surplus_kwh = total_renewable_energy_kwh - ro_energy_required_kwh
        batt_request_kw = (net_energy_surplus_kwh / 24.0) * (act[2] * 2.0 - 1.0) # Modulated by action
        batt_res = self.battery_sys.step(batt_request_kw * 24.0, dt_hours=24.0)
        batt_supplied_kwh = -batt_res["battery_power_actual_kw"] if batt_res["battery_power_actual_kw"] < 0 else 0.0
        
        # Grid import required if remaining deficit
        unmet_energy_kwh = max(0.0, ro_energy_required_kwh - total_renewable_energy_kwh - batt_supplied_kwh)
        grid_import_kwh = unmet_energy_kwh
        
        # Renewable energy utilization ratio
        renewable_consumed_kwh = min(total_renewable_energy_kwh, ro_energy_required_kwh + max(0.0, batt_res["battery_power_actual_kw"]))
        reu_ratio = renewable_consumed_kwh / (total_renewable_energy_kwh + 1e-6)
        
        # 4. Water Storage & Demand Satisfaction
        water_res = self.water_tank.step(
            production_m3=water_produced_day,
            demand_m3=water_demand_day,
            dt_hours=24.0
        )
        water_deficit = water_res["water_deficit_m3"]
        water_supplied = water_res["supplied_water_m3"]
        
        # 5. Economics
        opex_res = self.econ_eval.calculate_operating_cost(
            grid_energy_import_kwh=grid_import_kwh,
            water_produced_m3=water_produced_day
        )
        
        # 6. Operational Violations Penalty
        violation_penalty = 0.0
        if ro_res["permeate_tds_ppm"] > TARGET_PERMEATE_MAX_TDS:
            violation_penalty += (ro_res["permeate_tds_ppm"] - TARGET_PERMEATE_MAX_TDS) / 100.0
        if self.battery_sys.soc <= self.battery_sys.min_soc + 0.01:
            violation_penalty += 0.5
        if self.water_tank.volume_m3 <= self.water_tank.min_volume_m3:
            violation_penalty += 1.0
            
        # Target divergence penalty from high-level goal
        storage_goal_error = abs(water_res["storage_fraction"] - self.monthly_target[0])
        reu_goal_error = abs(reu_ratio - self.monthly_target[1])
        violation_penalty += 0.4 * (storage_goal_error + reu_goal_error)
        
        # 7. Dynamic Diagnostics & Propagation Look-ahead (updated monthly)
        if self.current_day % 30 == 0:
            self.cached_diag = self.compute_ncpm_diagnostics()
        diag = self.cached_diag
        delta_ncpm = max(0.0, diag["NCPM"] - 0.70) # Penalty for elevated propagation
        
        # 8. Compute Reward ([Eq. 18])
        reward_dict = self.reward_calc.calculate_reward(
            deficit_m3=water_deficit,
            sec_kwh_m3=sec_kwh_m3,
            opex_cost_usd=opex_res["total_opex_usd"],
            reu_fraction=reu_ratio,
            violation_penalty=violation_penalty,
            delta_ncpm=delta_ncpm
        )
        
        # 9. Next Unified State z_{t+1} ([Eq. 3])
        # [Eq. 1, 2] External State vector z_{t+1}^e in R^8
        z_e_next = self.data_engine.get_external_state(row, standardize=True)
        # Endogenous Operational State vector z_{t+1}^p in R^6
        z_p_next = np.array([
            water_res["storage_fraction"],
            batt_res["battery_soc"],
            reu_ratio,
            delta_P / MAX_OPERATING_PRESSURE,
            ro_res["recovery_ratio"],
            sec_kwh_m3 / 6.0
        ], dtype=np.float32)
        # [Eq. 3] Concatenated Complete State: z_{t+1} = [z_{t+1}^e, z_{t+1}^p]^T in R^14
        z_next = np.concatenate([z_e_next, z_p_next])
        
        self.history_states.append(z_next.copy())
        self.history_external.append(z_e_next.copy())
        
        self.current_day += 1
        done = bool(self.current_day >= 365) # 1 year episode
        
        step_info = {
            "day": self.current_day,
            "solar_dni_kwh_m2": solar_dni,
            "t_air_c": t_amb,
            "wind_speed_m_s": wind_speed,
            "t_seawater_c": t_sw,
            "salinity_ppt": salinity,
            "water_produced_m3": water_produced_day,
            "water_demand_m3": water_demand_day,
            "water_deficit_m3": water_deficit,
            "freshwater_reliability": 1.0 if water_deficit <= 1e-4 else (water_supplied / (water_demand_day + 1e-6)),
            "SEC_kwh_m3": sec_kwh_m3,
            "renewable_share": reu_ratio * 100.0,
            "total_renewable_kwh": total_renewable_energy_kwh,
            "grid_import_kwh": grid_import_kwh,
            "battery_soc": batt_res["battery_soc"],
            "battery_health": batt_res["battery_health"],
            "water_storage_fraction": water_res["storage_fraction"],
            "NCPM": diag["NCPM"],
            "CWECI": diag["CWECI"],
            "spectral_radius": diag["spectral_radius"],
            "opex_usd": opex_res["total_opex_usd"],
            "reward_breakdown": reward_dict
        }
        self.metrics_log.append(step_info)
        
        return z_next, reward_dict["total_reward"], done, step_info
