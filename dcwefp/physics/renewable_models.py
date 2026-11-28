"""
Renewable Energy Models: Solar PV and Wind Turbine Generation.
Calculates power generation as functions of atmospheric forcing (solar irradiance,
ambient temperature, wind speed).
"""

import numpy as np
from typing import Dict, Any
from dcwefp.config import (
    PV_RATED_CAPACITY_KW, PV_TEMP_COEFF, PV_NOCT, PV_PR,
    WIND_RATED_CAPACITY_KW, WIND_V_CUT_IN, WIND_V_RATED, WIND_V_CUT_OUT
)

class RenewableEnergySystem:
    """
    Hybrid Solar PV and Wind Turbine Generation Model.
    """

    def __init__(self,
                 pv_capacity_kw: float = PV_RATED_CAPACITY_KW,
                 wind_capacity_kw: float = WIND_RATED_CAPACITY_KW):
        self.pv_capacity_kw = pv_capacity_kw
        self.wind_capacity_kw = wind_capacity_kw

    def calculate_pv_power(self,
                           solar_irradiance_kw_m2: float,
                           ambient_temp_c: float) -> float:
        """
        Calculates Solar PV output with temperature derating:
        T_cell = T_amb + G * (NOCT - 20) / 0.8
        P_pv = P_rated * (G / 1.0) * [1 + gamma * (T_cell - 25)] * PR
        """
        if solar_irradiance_kw_m2 <= 0.001:
            return 0.0
            
        # Cell temperature calculation
        t_cell = ambient_temp_c + solar_irradiance_kw_m2 * ((PV_NOCT - 20.0) / 0.8)
        
        # Temperature derating factor
        temp_factor = 1.0 + PV_TEMP_COEFF * (t_cell - 25.0)
        temp_factor = max(0.60, min(1.05, temp_factor))
        
        # Output power (kW)
        p_pv = self.pv_capacity_kw * (solar_irradiance_kw_m2 / 1.0) * temp_factor * PV_PR
        return float(max(0.0, p_pv))

    def calculate_wind_power(self, wind_speed_m_s: float) -> float:
        """
        Piecewise wind turbine power curve:
        - v < v_cut_in: 0
        - v_cut_in <= v < v_rated: P_rated * (v^3 - v_cin^3) / (v_rat^3 - v_cin^3)
        - v_rated <= v < v_cut_out: P_rated
        - v >= v_cut_out: 0 (storm pitch-out protection)
        """
        v = max(0.0, wind_speed_m_s)
        
        if v < WIND_V_CUT_IN or v >= WIND_V_CUT_OUT:
            return 0.0
        elif WIND_V_CUT_IN <= v < WIND_V_RATED:
            num = (v ** 3) - (WIND_V_CUT_IN ** 3)
            den = (WIND_V_RATED ** 3) - (WIND_V_CUT_IN ** 3)
            return float(self.wind_capacity_kw * (num / den))
        else: # WIND_V_RATED <= v < WIND_V_CUT_OUT
            return float(self.wind_capacity_kw)

    def calculate_total_generation(self,
                                  solar_irradiance_kw_m2: float,
                                  ambient_temp_c: float,
                                  wind_speed_m_s: float) -> Dict[str, float]:
        """
        Computes total hybrid renewable generation (kW).
        """
        p_pv = self.calculate_pv_power(solar_irradiance_kw_m2, ambient_temp_c)
        p_wind = self.calculate_wind_power(wind_speed_m_s)
        p_total = p_pv + p_wind
        
        return {
            "p_pv_kw": p_pv,
            "p_wind_kw": p_wind,
            "p_total_renewable_kw": p_total
        }
