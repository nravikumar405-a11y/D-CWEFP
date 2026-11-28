"""
Economic and LCOW (Levelized Cost of Water) Model.
Calculates annualized capital expenditure (CAPEX), operational expenditure (OPEX),
energy costs, consumable costs, and per-m3 freshwater production costs ($ / m3).
"""

import numpy as np
from typing import Dict, Any
from dcwefp.config import (
    CAPEX_PV_PER_KW, CAPEX_WIND_PER_KW, CAPEX_BATT_PER_KWH,
    CAPEX_RO_PER_M3_DAY, GRID_ELECTRICITY_TARIFF,
    MEMBRANE_REPLACEMENT_COST, CHEMICAL_DOSING_COST,
    DISCOUNT_RATE, PLANT_LIFETIME_YEARS,
    PV_RATED_CAPACITY_KW, WIND_RATED_CAPACITY_KW,
    BATTERY_CAPACITY_KWH
)

class TechnoEconomicEvaluator:
    """
    Computes Levelized Cost of Water (LCOW) and hourly/daily operational expenditure.
    """

    def __init__(self,
                 pv_kw: float = PV_RATED_CAPACITY_KW,
                 wind_kw: float = WIND_RATED_CAPACITY_KW,
                 battery_kwh: float = BATTERY_CAPACITY_KWH,
                 ro_capacity_m3_day: float = 2400.0,
                 discount_rate: float = DISCOUNT_RATE,
                 lifetime_years: int = PLANT_LIFETIME_YEARS):
        self.pv_kw = pv_kw
        self.wind_kw = wind_kw
        self.battery_kwh = battery_kwh
        self.ro_capacity_m3_day = ro_capacity_m3_day
        self.r = discount_rate
        self.n = lifetime_years
        
        # Capital Recovery Factor (CRF)
        # CRF = r * (1 + r)^n / ((1 + r)^n - 1)
        self.crf = (self.r * ((1.0 + self.r) ** self.n)) / (((1.0 + self.r) ** self.n) - 1.0)
        
        # Total CAPEX ($)
        self.capex_pv = self.pv_kw * CAPEX_PV_PER_KW
        self.capex_wind = self.wind_kw * CAPEX_WIND_PER_KW
        self.capex_battery = self.battery_kwh * CAPEX_BATT_PER_KWH
        self.capex_ro = self.ro_capacity_m3_day * CAPEX_RO_PER_M3_DAY
        self.total_capex = self.capex_pv + self.capex_wind + self.capex_battery + self.capex_ro
        
        # Annualized CAPEX ($/year and $/hour)
        self.annualized_capex = self.total_capex * self.crf
        self.hourly_capex = self.annualized_capex / 8760.0

    def calculate_operating_cost(self,
                                grid_energy_import_kwh: float,
                                water_produced_m3: float,
                                chemical_factor: float = 1.0) -> Dict[str, float]:
        """
        Computes operational expenditure for a time step:
        Cost_opex = Grid_electricity + Membrane_amortization + Chemicals + Fixed_O&M
        """
        grid_cost = max(0.0, grid_energy_import_kwh) * GRID_ELECTRICITY_TARIFF
        membrane_cost = water_produced_m3 * MEMBRANE_REPLACEMENT_COST
        chemical_cost = water_produced_m3 * CHEMICAL_DOSING_COST * chemical_factor
        # Fixed O&M estimated at 2.5% of CAPEX per year
        fixed_om_hourly = (self.total_capex * 0.025) / 8760.0
        
        total_opex = grid_cost + membrane_cost + chemical_cost + fixed_om_hourly
        
        return {
            "grid_cost_usd": float(grid_cost),
            "membrane_cost_usd": float(membrane_cost),
            "chemical_cost_usd": float(chemical_cost),
            "fixed_om_usd": float(fixed_om_hourly),
            "total_opex_usd": float(total_opex)
        }

    def calculate_lcow(self,
                       total_annual_opex_usd: float,
                       total_annual_water_m3: float) -> float:
        """
        LCOW ($ / m3) = (Annualized_CAPEX + Annual_OPEX) / Annual_Water_Production
        """
        if total_annual_water_m3 <= 1.0:
            return 5.0 # penalty high cost
        lcow = (self.annualized_capex + total_annual_opex_usd) / total_annual_water_m3
        return float(np.clip(lcow, 0.40, 4.00))
