"""
Energy and Water Storage Dynamics.
Implements Li-ion battery storage (SOC dynamics, C-rate limits, degradation) and
freshwater storage tank (volume dynamics, deficit, spill, buffer satisfaction).
"""

import numpy as np
from typing import Dict, Any, Tuple
from dcwefp.config import (
    BATTERY_CAPACITY_KWH, BATTERY_MIN_SOC, BATTERY_MAX_SOC,
    BATTERY_CHARGE_EFF, BATTERY_DISCHARGE_EFF, BATTERY_MAX_C_RATE,
    WATER_TANK_CAPACITY_M3, WATER_TANK_MIN_FRACTION, WATER_TANK_MAX_FRACTION
)

class BatteryStorageSystem:
    """
    Electrochemical Battery Energy Storage System (BESS).
    """

    def __init__(self,
                 capacity_kwh: float = BATTERY_CAPACITY_KWH,
                 initial_soc: float = 0.65,
                 min_soc: float = BATTERY_MIN_SOC,
                 max_soc: float = BATTERY_MAX_SOC,
                 charge_eff: float = BATTERY_CHARGE_EFF,
                 discharge_eff: float = BATTERY_DISCHARGE_EFF):
        self.capacity_kwh = capacity_kwh
        self.soc = initial_soc
        self.min_soc = min_soc
        self.max_soc = max_soc
        self.charge_eff = charge_eff
        self.discharge_eff = discharge_eff
        self.max_power_kw = capacity_kwh * BATTERY_MAX_C_RATE
        self.cycle_count = 0.0
        self.health_factor = 1.0 # 1.0 = 100% SOH

    def step(self, power_demand_kw: float, dt_hours: float = 1.0) -> Dict[str, float]:
        """
        Step battery storage:
        power_demand_kw > 0 -> Charge battery (excess renewable energy)
        power_demand_kw < 0 -> Discharge battery (supply deficit)
        
        Returns actual power transferred, new SOC, and health degradation.
        """
        max_charge_power = min(self.max_power_kw, ((self.max_soc - self.soc) * self.capacity_kwh) / (self.charge_eff * dt_hours + 1e-6))
        max_discharge_power = min(self.max_power_kw, ((self.soc - self.min_soc) * self.capacity_kwh * self.discharge_eff) / (dt_hours + 1e-6))
        
        actual_power_kw = 0.0
        energy_change_kwh = 0.0
        
        if power_demand_kw > 0: # Charging
            actual_power_kw = min(power_demand_kw, max(0.0, max_charge_power))
            energy_change_kwh = actual_power_kw * dt_hours * self.charge_eff
            self.soc += energy_change_kwh / self.capacity_kwh
        elif power_demand_kw < 0: # Discharging
            requested_discharge = abs(power_demand_kw)
            actual_power_kw = -min(requested_discharge, max(0.0, max_discharge_power))
            energy_change_kwh = (abs(actual_power_kw) * dt_hours) / self.discharge_eff
            self.soc -= energy_change_kwh / self.capacity_kwh
            
        self.soc = float(np.clip(self.soc, self.min_soc, self.max_soc))
        
        # Degradation / health tracking
        throughput_kwh = abs(energy_change_kwh)
        self.cycle_count += throughput_kwh / (2.0 * self.capacity_kwh)
        # SOH decays ~20% after 4000 full cycles
        self.health_factor = float(max(0.70, 1.0 - (self.cycle_count / 4000.0) * 0.20))
        
        return {
            "battery_power_actual_kw": float(actual_power_kw),
            "battery_soc": float(self.soc),
            "battery_health": float(self.health_factor),
            "battery_energy_kwh": float(self.soc * self.capacity_kwh)
        }

    def reset(self, initial_soc: float = 0.65):
        self.soc = initial_soc
        self.cycle_count = 0.0
        self.health_factor = 1.0


class WaterStorageTank:
    """
    Freshwater Storage Tank System.
    """

    def __init__(self,
                 capacity_m3: float = WATER_TANK_CAPACITY_M3,
                 initial_volume_m3: float = WATER_TANK_CAPACITY_M3 * 0.60,
                 min_fraction: float = WATER_TANK_MIN_FRACTION,
                 max_fraction: float = WATER_TANK_MAX_FRACTION):
        self.capacity_m3 = capacity_m3
        self.volume_m3 = initial_volume_m3
        self.min_volume_m3 = capacity_m3 * min_fraction
        self.max_volume_m3 = capacity_m3 * max_fraction
        self.evap_leak_rate_per_hour = 0.0001 # 0.01% loss per hour

    def step(self,
             production_m3: float,
             demand_m3: float,
             dt_hours: float = 1.0) -> Dict[str, float]:
        """
        Step water storage volume:
        V_{t+1} = V_t + Production - Demand - Losses
        
        Returns supplied volume, deficit, spill, and new storage fraction.
        """
        # Losses
        losses = self.volume_m3 * self.evap_leak_rate_per_hour * dt_hours
        available_volume = max(0.0, self.volume_m3 + production_m3 - losses)
        
        if available_volume >= demand_m3:
            supplied_m3 = demand_m3
            deficit_m3 = 0.0
            remaining_volume = available_volume - demand_m3
        else:
            supplied_m3 = available_volume
            deficit_m3 = demand_m3 - available_volume
            remaining_volume = 0.0
            
        spill_m3 = max(0.0, remaining_volume - self.max_volume_m3)
        self.volume_m3 = float(np.clip(remaining_volume - spill_m3, 0.0, self.capacity_m3))
        storage_fraction = self.volume_m3 / self.capacity_m3
        
        return {
            "supplied_water_m3": float(supplied_m3),
            "water_deficit_m3": float(deficit_m3),
            "water_spill_m3": float(spill_m3),
            "storage_volume_m3": float(self.volume_m3),
            "storage_fraction": float(storage_fraction),
            "reliability_step": float(1.0 if deficit_m3 <= 1e-4 else supplied_m3 / (demand_m3 + 1e-6))
        }

    def reset(self, initial_fraction: float = 0.60):
        self.volume_m3 = self.capacity_m3 * initial_fraction
