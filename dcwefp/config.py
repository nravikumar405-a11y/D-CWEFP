# D-CWEFP Core Configuration and Hyper-parameters
"""
Configuration parameters for the Dynamic Climate-Water-Energy Feedback Propagation
(D-CWEFP) framework across Indian coastal climatic zones.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# System Dimensions
STATE_DIM_EXTERNAL = 8   # [T_air, P_precip, G_solar, v_wind, RH_humidity, T_sw, S_sw, SSH]
STATE_DIM_OPERATIONAL = 6 # [S_water, S_battery, REU, P_operating, Y_recovery, SEC]
STATE_DIM = STATE_DIM_EXTERNAL + STATE_DIM_OPERATIONAL # Total state d = 14

ACTION_DIM_LOW = 4       # [delta_P_set (bar), Q_feed_set (m3/h), P_batt_dispatch (kW), P_grid_import (kW)]
ACTION_DIM_HIGH = 4      # Strategic goals: [target_storage_reserve, target_renewable_util, target_reliability, water_allocation_target]

# Physical Constants for Reverse Osmosis (RO)
RO_MEMBRANE_A = 1.2e-11  # Pure water permeability coefficient (m / (s * Pa))
RO_MEMBRANE_B = 1.8e-8   # Solute (salt) permeability coefficient (m / s)
RO_MEMBRANE_AREA = 500.0 # Total membrane active area (m2)
VAN_T_HOFF_I = 1.85      # Dissociation factor for NaCl/seawater
GAS_CONSTANT_R = 8.314   # Universal gas constant (J / (mol * K))
MOLAR_MASS_NACL = 58.44  # g / mol
PUMP_EFFICIENCY = 0.82   # High-pressure pump mechanical/electrical efficiency
ERD_EFFICIENCY = 0.95    # Isobaric Pressure Exchanger (PX) energy recovery efficiency
MAX_OPERATING_PRESSURE = 75.0 # bar
MIN_OPERATING_PRESSURE = 40.0 # bar
MAX_FEED_FLOW = 120.0    # m3 / h
MIN_FEED_FLOW = 30.0     # m3 / h
TARGET_PERMEATE_MAX_TDS = 500.0 # ppm (WHO standard)

# Renewable Energy Specs
PV_RATED_CAPACITY_KW = 1200.0 # kWp
PV_TEMP_COEFF = -0.004       # % / °C above 25°C
PV_NOCT = 45.0               # Nominal Operating Cell Temp (°C)
PV_PR = 0.82                 # Performance ratio

WIND_RATED_CAPACITY_KW = 800.0 # kW
WIND_V_CUT_IN = 3.0          # m/s
WIND_V_RATED = 11.5          # m/s
WIND_V_CUT_OUT = 25.0        # m/s

# Storage Systems
BATTERY_CAPACITY_KWH = 3000.0 # kWh
BATTERY_MIN_SOC = 0.20
BATTERY_MAX_SOC = 0.95
BATTERY_CHARGE_EFF = 0.96
BATTERY_DISCHARGE_EFF = 0.96
BATTERY_MAX_C_RATE = 0.5     # 0.5C max charge/discharge

WATER_TANK_CAPACITY_M3 = 5000.0 # m3
WATER_TANK_MIN_FRACTION = 0.15
WATER_TANK_MAX_FRACTION = 0.98

# Economic Cost Parameters (USD)
CAPEX_PV_PER_KW = 850.0       # $/kW
CAPEX_WIND_PER_KW = 1200.0    # $/kW
CAPEX_BATT_PER_KWH = 220.0    # $/kWh
CAPEX_RO_PER_M3_DAY = 900.0   # $/m3/day capacity
GRID_ELECTRICITY_TARIFF = 0.08 # $/kWh
MEMBRANE_REPLACEMENT_COST = 0.03 # $/m3 permeate
CHEMICAL_DOSING_COST = 0.02   # $/m3 permeate
DISCOUNT_RATE = 0.06          # 6% annual discount rate
PLANT_LIFETIME_YEARS = 20

# GVAR Model Parameters
GVAR_ORDER_P = 2             # Temporal lag order p = 2
GVAR_WINDOW_W = 36           # Rolling window length (months)
GVAR_REFRESH_R = 1           # Estimation refresh interval
GVAR_LAMBDA_L1 = 0.08        # Sparse graph penalty lambda1
GVAR_LAMBDA_FROB = 0.05      # Baseline temporal coefficient penalty lambda2
GVAR_LAMBDA_TEMP = 0.12      # Temporal smoothness penalty lambda3
GVAR_HORIZON_H = 12          # Forward prediction horizon H

# Reward Weights (Eq. 18 in paper)
DEFAULT_REWARD_WEIGHTS = {
    "w1_deficit": 1.0,        # Freshwater deficit penalty
    "w2_sec": 0.25,           # Specific energy consumption penalty
    "w3_cost": 0.35,          # Economic operating cost penalty
    "w4_reu": 0.60,           # Renewable energy utilization bonus
    "w5_violation": 1.50,     # Operational constraint violation penalty
    "w6_ncpm": 1.00           # Propagation look-ahead penalty (Delta NCPM)
}

# Resilience Score Weights (Eq. 20: R_H = 1 - sum(omega_k * D_k))
RESILIENCE_WEIGHTS = {
    "service": 0.45,  # w_S (Freshwater service deficit)
    "energy": 0.25,   # w_E (Energy stress & grid reliance)
    "water": 0.30     # w_W (Storage depletion & recovery time)
}

# CWECI Weights (Eq. 15: CWECI = alpha*||S|| + beta*||M|| + gamma*||G||)
CWECI_WEIGHTS = {
    "alpha_sensitivity": 0.40,
    "beta_mutual_info": 0.35,
    "gamma_granger": 0.25
}

# 7 Indian Coastal Study Regions
INDIAN_COASTAL_SITES = {
    "Kandla": {
        "state": "Gujarat",
        "regime": "Arid / Semi-Arid",
        "latitude": 23.00,
        "longitude": 70.22,
        "base_salinity_ppt": 39.2,
        "base_seawater_temp": 27.5,
        "base_daily_demand_m3": 1200.0,
        "solar_dni_avg": 5.8,
        "wind_speed_avg": 6.2,
        "cyclone_risk": "Moderate",
        "monsoon_intensity": "Low"
    },
    "Mumbai": {
        "state": "Maharashtra",
        "regime": "West Coast Tropical Wet/Dry",
        "latitude": 18.96,
        "longitude": 72.82,
        "base_salinity_ppt": 35.5,
        "base_seawater_temp": 28.0,
        "base_daily_demand_m3": 1800.0,
        "solar_dni_avg": 5.2,
        "wind_speed_avg": 5.8,
        "cyclone_risk": "Moderate",
        "monsoon_intensity": "High"
    },
    "Kochi": {
        "state": "Kerala",
        "regime": "Southwest Humid Tropical",
        "latitude": 9.93,
        "longitude": 76.26,
        "base_salinity_ppt": 34.0,
        "base_seawater_temp": 29.0,
        "base_daily_demand_m3": 1100.0,
        "solar_dni_avg": 4.9,
        "wind_speed_avg": 4.5,
        "cyclone_risk": "Low",
        "monsoon_intensity": "Very High"
    },
    "Chennai": {
        "state": "Tamil Nadu",
        "regime": "Southeast Humid Tropical (Water-Stressed)",
        "latitude": 13.08,
        "longitude": 80.27,
        "base_salinity_ppt": 35.8,
        "base_seawater_temp": 28.8,
        "base_daily_demand_m3": 1600.0,
        "solar_dni_avg": 5.5,
        "wind_speed_avg": 5.2,
        "cyclone_risk": "High",
        "monsoon_intensity": "High (NE Monsoon)"
    },
    "Visakhapatnam": {
        "state": "Andhra Pradesh",
        "regime": "East Coast Cyclone-Prone Tropical",
        "latitude": 17.68,
        "longitude": 83.21,
        "base_salinity_ppt": 34.8,
        "base_seawater_temp": 28.5,
        "base_daily_demand_m3": 1400.0,
        "solar_dni_avg": 5.3,
        "wind_speed_avg": 5.5,
        "cyclone_risk": "Very High",
        "monsoon_intensity": "High"
    },
    "Bhubaneswar": {
        "state": "Odisha",
        "regime": "East Coast Sub-Humid / Cyclone-Prone",
        "latitude": 20.29,
        "longitude": 85.82,
        "base_salinity_ppt": 33.2,
        "base_seawater_temp": 28.2,
        "base_daily_demand_m3": 1300.0,
        "solar_dni_avg": 5.1,
        "wind_speed_avg": 5.0,
        "cyclone_risk": "Severe",
        "monsoon_intensity": "Very High"
    },
    "Kolkata": {
        "state": "West Bengal",
        "regime": "Deltaic Humid Tropical / Tidal",
        "latitude": 22.57,
        "longitude": 88.36,
        "base_salinity_ppt": 29.5,
        "base_seawater_temp": 27.8,
        "base_daily_demand_m3": 1500.0,
        "solar_dni_avg": 4.8,
        "wind_speed_avg": 4.2,
        "cyclone_risk": "High",
        "monsoon_intensity": "High"
    }
}
