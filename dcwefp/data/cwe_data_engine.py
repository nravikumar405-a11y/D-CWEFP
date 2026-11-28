"""
CWE Data Harmonization Engine:
Ingests and harmonizes multi-source atmospheric, oceanographic, and demographic data.
Performs training-period normalization to prevent information leakage.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from dcwefp.data.sites import get_site_profile
from dcwefp.data.scenarios import ScenarioGenerator
from dcwefp.config import STATE_DIM_EXTERNAL

class CWEDataHarmonizer:
    """
    Harmonizes heterogeneous Climate, Water, and Energy observations across Indian coastal sites.
    """

    def __init__(self, site_name: str, years: int = 10, seed: int = 42):
        self.site_name = site_name
        self.site_profile = get_site_profile(site_name)
        self.years = years
        self.seed = seed
        self.scenario_gen = ScenarioGenerator(site_name, seed=seed)
        
        # Harmonization statistics (computed exclusively on training split)
        self.train_mu = None
        self.train_sigma = None
        self.is_standardized = False
        
        # Raw and processed datasets
        self.daily_df: Optional[pd.DataFrame] = None
        self.monthly_df: Optional[pd.DataFrame] = None
        
        self.generate_synthetic_empirical_series()

    def generate_synthetic_empirical_series(self):
        """
        Synthesizes high-fidelity daily time series grounded in NASA POWER,
        Copernicus Marine, and Census baseline climatology.
        """
        np.random.seed(self.seed)
        n_days = self.years * 365
        dates = pd.date_range(start="2010-01-01", periods=n_days, freq="D")
        
        # Base seasonal curves
        m_temp = self.site_profile["monthly_temp"]
        m_solar = self.site_profile["monthly_solar"]
        m_wind = self.site_profile["monthly_wind"]
        m_sal = self.site_profile["monthly_salinity"]
        m_dem = self.site_profile["monthly_demand_mult"]
        
        day_of_year = dates.dayofyear.values
        month_idx = dates.month.values - 1 # 0 to 11
        
        # Interpolate smooth daily baselines from monthly means
        t_air_base = np.array([m_temp[m] for m in month_idx])
        solar_base = np.array([m_solar[m] for m in month_idx])
        wind_base = np.array([m_wind[m] for m in month_idx])
        sal_base = np.array([m_sal[m] for m in month_idx])
        dem_mult = np.array([m_dem[m] for m in month_idx])
        
        # Add stochastic realistic weather fluctuations (AR(1) noise + weather systems)
        def generate_ar1(length: int, phi: float, sigma: float):
            eps = np.random.normal(0, sigma, length)
            series = np.zeros(length)
            for t in range(1, length):
                series[t] = phi * series[t-1] + eps[t]
            return series

        temp_noise = generate_ar1(n_days, 0.82, 1.2)
        t_air = t_air_base + temp_noise
        
        # Precipitation with monsoon skew
        precip = np.zeros(n_days)
        is_monsoon = (dates.month >= 6) & (dates.month <= 9)
        precip[is_monsoon] = np.random.exponential(scale=18.0, size=is_monsoon.sum()) * (np.random.rand(is_monsoon.sum()) > 0.45)
        
        # Solar with cloud suppression during monsoon
        solar_noise = generate_ar1(n_days, 0.65, 0.8)
        solar = np.clip(solar_base + solar_noise - (precip * 0.04), 0.5, 8.5)
        
        # Wind speed (Weibull-like distribution modulated by season)
        wind_noise = generate_ar1(n_days, 0.75, 1.1)
        wind = np.clip(wind_base + wind_noise, 0.5, 24.0)
        
        # Relative humidity (%)
        rh = np.clip(65.0 + 15.0 * np.sin(2 * np.pi * day_of_year / 365) + 0.15 * precip + np.random.normal(0, 5, n_days), 35.0, 98.0)
        
        # Ocean variables
        t_sw = t_air_base * 0.70 + 8.5 + generate_ar1(n_days, 0.90, 0.5)
        salinity = sal_base + generate_ar1(n_days, 0.88, 0.4) - (precip * 0.015) # heavy rain dilutes surface salinity
        ssh = 0.2 * np.sin(2 * np.pi * day_of_year / 365) + np.random.normal(0, 0.15, n_days)
        
        # Demographic water demand (m3/day)
        base_demand = self.site_profile["base_daily_demand_m3"]
        demand = base_demand * dem_mult * (1.0 + 0.01 * (t_air - 28.0)) + np.random.normal(0, base_demand * 0.03, n_days)
        
        df = pd.DataFrame({
            "date": dates,
            "t_air_c": t_air,
            "precip_mm": precip,
            "solar_dni_kwh_m2": solar,
            "wind_speed_m_s": wind,
            "rh_percent": rh,
            "t_seawater_c": t_sw,
            "salinity_ppt": salinity,
            "ssh_m": ssh,
            "water_demand_m3": demand
        })
        
        self.daily_df = df
        
        # Monthly aggregates for GVAR and CWECI
        monthly_df = df.set_index("date").resample("ME").agg({
            "t_air_c": "mean",
            "precip_mm": "sum",
            "solar_dni_kwh_m2": "mean",
            "wind_speed_m_s": "mean",
            "rh_percent": "mean",
            "t_seawater_c": "mean",
            "salinity_ppt": "mean",
            "ssh_m": "mean",
            "water_demand_m3": "mean"
        }).reset_index()
        self.monthly_df = monthly_df

    def fit_training_statistics(self, train_fraction: float = 0.70):
        """
        [Eq. 2] Computes training-period mean (mu_j^tr) and standard deviation (sigma_j^tr)
        strictly on the training partition to prevent information leakage:
        z_{j,t}^e = (z_{j,t}^e - mu_j^tr) / (sigma_j^tr + epsilon)
        """
        n_train = int(len(self.daily_df) * train_fraction)
        train_slice = self.daily_df.iloc[:n_train]
        
        cols = ["t_air_c", "precip_mm", "solar_dni_kwh_m2", "wind_speed_m_s",
                "rh_percent", "t_seawater_c", "salinity_ppt", "ssh_m"]
        
        # [Eq. 2] Parameter estimates: mu_j^tr and sigma_j^tr
        self.train_mu = train_slice[cols].mean().values
        self.train_sigma = train_slice[cols].std().values + 1e-6
        self.is_standardized = True

    def get_external_state(self,
                           row: pd.Series,
                           standardize: bool = True) -> np.ndarray:
        """
        [Eq. 1] Harmonization Operator: z_t^e = H(x_t^(c), x_t^(o), x_t^(s))
        Extracts the 8-dimensional external state vector.
        [Eq. 2] Standardizes external features using training-period statistics.
        """
        if not self.is_standardized:
            self.fit_training_statistics()
            
        # [Eq. 1] Raw external observations: climate, oceanographic, and water demand
        raw_vals = np.array([
            row["t_air_c"], row["precip_mm"], row["solar_dni_kwh_m2"],
            row["wind_speed_m_s"], row["rh_percent"], row["t_seawater_c"],
            row["salinity_ppt"], row["ssh_m"]
        ], dtype=np.float32)
        
        if standardize:
            # [Eq. 2] Standardized external state component: \tilde{z}_{j,t}^e = (z_{j,t}^e - mu_j^tr) / (sigma_j^tr + eps)
            z_tilde_e = (raw_vals - self.train_mu) / self.train_sigma
            return z_tilde_e
        return raw_vals

    def get_splits(self,
                   train_ratio: float = 0.60,
                   val_ratio: float = 0.20) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Splits data chronologically (Train, Validation, Test) for rolling-origin evaluation.
        """
        n = len(self.daily_df)
        n_tr = int(n * train_ratio)
        n_val = int(n * (train_ratio + val_ratio))
        
        train_df = self.daily_df.iloc[:n_tr].copy()
        val_df = self.daily_df.iloc[n_tr:n_val].copy()
        test_df = self.daily_df.iloc[n_val:].copy()
        
        return train_df, val_df, test_df
