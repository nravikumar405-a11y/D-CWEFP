"""
High-Fidelity Physics-Based Reverse Osmosis (RO) Model.
Implements solution-diffusion transport equations, temperature-dependent viscosity,
van 't Hoff osmotic pressure calculation, concentration polarization, and
isobaric energy recovery device (ERD) dynamics.
"""

import numpy as np
from typing import Dict, Any, Tuple
from dcwefp.config import (
    RO_MEMBRANE_A, RO_MEMBRANE_B, RO_MEMBRANE_AREA,
    VAN_T_HOFF_I, GAS_CONSTANT_R, MOLAR_MASS_NACL,
    PUMP_EFFICIENCY, ERD_EFFICIENCY, MAX_OPERATING_PRESSURE,
    MIN_OPERATING_PRESSURE, MAX_FEED_FLOW, MIN_FEED_FLOW,
    TARGET_PERMEATE_MAX_TDS
)

class ReverseOsmosisPhysicsModel:
    """
    High-fidelity physical model for Seawater Reverse Osmosis (SWRO).
    """

    def __init__(self,
                 membrane_area: float = RO_MEMBRANE_AREA,
                 A_0: float = RO_MEMBRANE_A,
                 B_0: float = RO_MEMBRANE_B,
                 pump_eff: float = PUMP_EFFICIENCY,
                 erd_eff: float = ERD_EFFICIENCY):
        self.area = membrane_area
        self.A_0 = A_0 # m / (s * Pa) at 25°C
        self.B_0 = B_0 # m / s at 25°C
        self.pump_eff = pump_eff
        self.erd_eff = erd_eff
        self.k_mtc = 1.5e-4 # Mass transfer coefficient (m/s) for SWRO feed channels

    def water_viscosity(self, temp_c: float) -> float:
        """Dynamic viscosity of water as a function of temperature (Pa*s)."""
        # Vogel-Fulcher-Tammann equation for water viscosity
        temp_k = temp_c + 273.15
        return 2.414e-5 * (10.0 ** (247.8 / (temp_k - 140.0)))

    def temp_correction_factor(self, temp_c: float) -> float:
        """Membrane temperature correction factor based on viscosity ratio at 25°C."""
        mu_25 = self.water_viscosity(25.0)
        mu_t = self.water_viscosity(temp_c)
        return mu_25 / (mu_t + 1e-12)

    def calculate_osmotic_pressure(self, salinity_ppt: float, temp_c: float) -> float:
        """
        [Eq. 13] van 't Hoff equation for osmotic pressure:
        \Delta \pi = i R T c_f
        """
        temp_k = temp_c + 273.15
        # salinity_ppt is in g/L = kg/m3. Molar concentration c_mol = (salinity_ppt * 1000) / M_NaCl (mol/m3)
        c_mol_m3 = (salinity_ppt * 1000.0) / MOLAR_MASS_NACL
        # [Eq. 13] \pi = i * R * T * c_f
        pi_pa = VAN_T_HOFF_I * c_mol_m3 * GAS_CONSTANT_R * temp_k
        return pi_pa

    def simulate(self,
                 delta_P_bar: float,
                 Q_feed_m3_h: float,
                 salinity_ppt: float,
                 temp_c: float,
                 fouling_factor: float = 1.0) -> Dict[str, Any]:
        """
        [Eq. 12] Solution-Diffusion transport simulation:
        J_w = A (\Delta P - \Delta \pi),  J_s = B (c_f - c_p)
        """
        # Constrain inputs to physical ranges
        delta_P = np.clip(delta_P_bar, MIN_OPERATING_PRESSURE, MAX_OPERATING_PRESSURE)
        Q_feed = np.clip(Q_feed_m3_h, MIN_FEED_FLOW, MAX_FEED_FLOW)
        
        # Temperature-adjusted membrane permeability
        tcf = self.temp_correction_factor(temp_c)
        A = self.A_0 * tcf * fouling_factor
        B = self.B_0 * (1.0 + 0.03 * (temp_c - 25.0)) # Solute permeability increases ~3%/°C
        
        # [Eq. 13] Feed osmotic pressure (Pa)
        pi_feed_pa = self.calculate_osmotic_pressure(salinity_ppt, temp_c)
        delta_P_pa = delta_P * 1e5 # bar to Pa
        
        # Iterative solver for concentration polarization and coupled flux
        Jw = 1.0e-5 # initial guess (m/s)
        cp_ppt = 0.25 # initial permeate salinity guess (g/L)
        
        for _ in range(8):
            # Recovery estimate
            Qp_est = Jw * self.area * 3600.0 # m3/h
            Y_est = np.clip(Qp_est / (Q_feed + 1e-6), 0.05, 0.55)
            
            # Average brine concentration across element
            cf_avg = salinity_ppt * np.log(1.0 / (1.0 - Y_est + 1e-6)) / (Y_est + 1e-6)
            
            # Concentration polarization factor
            cp_factor = np.exp(np.clip(Jw / self.k_mtc, 0.0, 3.0))
            cm_ppt = cf_avg * cp_factor # Membrane wall concentration
            
            # [Eq. 13] Osmotic pressure difference across active layer: \Delta \pi = \pi_m - \pi_p
            pi_m_pa = self.calculate_osmotic_pressure(cm_ppt, temp_c)
            pi_p_pa = self.calculate_osmotic_pressure(cp_ppt, temp_c)
            delta_pi_pa = max(0.0, pi_m_pa - pi_p_pa)
            
            # Net driving pressure (\Delta P - \Delta \pi)
            ndp = delta_P_pa - delta_pi_pa
            if ndp <= 0:
                Jw = 0.0
                break
            
            # [Eq. 12] Water flux: J_w = A * (\Delta P - \Delta \pi)
            Jw_next = A * ndp
            # [Eq. 12] Salt flux: J_s = B * (c_m - c_p)
            Js = B * max(0.0, cm_ppt - cp_ppt) # g / (m2 * s)
            
            if Jw_next > 1e-8:
                cp_ppt = (Js / Jw_next) # g/L
            else:
                cp_ppt = salinity_ppt
                
            Jw = 0.5 * Jw + 0.5 * Jw_next
        
        # Permeate production
        Q_permeate_m3_h = max(0.0, Jw * self.area * 3600.0)
        recovery_ratio = np.clip(Q_permeate_m3_h / (Q_feed + 1e-6), 0.0, 0.60)
        
        # Power & Specific Energy Consumption (SEC)
        # Hydraulic power of high-pressure pump without ERD
        # P_pump = (Q_feed * delta_P * 10^5) / (3600 * 1000 * eta_pump) (kW)
        Q_brine = max(0.0, Q_feed - Q_permeate_m3_h)
        P_pump_gross_kw = (Q_feed * delta_P * 1e5) / (3600.0 * 1000.0 * self.pump_eff)
        
        # ERD recovers energy from high-pressure brine
        P_erd_recovered_kw = (Q_brine * (delta_P - 2.0) * 1e5 * self.erd_eff) / (3600.0 * 1000.0 * self.pump_eff)
        P_net_kw = max(0.0, P_pump_gross_kw - P_erd_recovered_kw)
        
        if Q_permeate_m3_h > 0.1:
            sec_kwh_m3 = P_net_kw / Q_permeate_m3_h
        else:
            sec_kwh_m3 = 10.0 # High penalty for zero production
            
        permeate_tds_ppm = cp_ppt * 1000.0 # g/L to ppm
        
        return {
            "Q_permeate_m3_h": float(Q_permeate_m3_h),
            "Q_feed_m3_h": float(Q_feed),
            "recovery_ratio": float(recovery_ratio),
            "SEC_kwh_m3": float(sec_kwh_m3),
            "power_net_kw": float(P_net_kw),
            "power_gross_kw": float(P_pump_gross_kw),
            "permeate_tds_ppm": float(permeate_tds_ppm),
            "osmotic_pressure_bar": float(pi_feed_pa / 1e5),
            "water_flux_Jw": float(Jw),
            "membrane_temp_factor": float(tcf)
        }
