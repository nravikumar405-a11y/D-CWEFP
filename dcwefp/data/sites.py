"""
Site profiles and hydroclimatic characterizations for the 7 Indian coastal regions.
"""

from typing import Dict, Any, List
from dcwefp.config import INDIAN_COASTAL_SITES

def get_site_profile(site_name: str) -> Dict[str, Any]:
    """Retrieve detailed metadata and parameters for a specific coastal location."""
    if site_name not in INDIAN_COASTAL_SITES:
        raise ValueError(f"Unknown site '{site_name}'. Available sites: {list(INDIAN_COASTAL_SITES.keys())}")
    
    base = INDIAN_COASTAL_SITES[site_name].copy()
    
    # Add detailed seasonal monthly variation profiles (12 months: Jan-Dec)
    if site_name == "Kandla": # Arid / Semi-Arid
        base["monthly_temp"] = [19.0, 22.0, 27.5, 31.0, 33.5, 33.0, 30.5, 29.5, 30.0, 29.0, 25.0, 20.5]
        base["monthly_solar"] = [5.2, 6.0, 6.8, 7.2, 7.5, 6.2, 4.5, 4.2, 5.8, 6.3, 5.5, 4.9]
        base["monthly_wind"] = [5.0, 5.5, 6.2, 7.0, 8.5, 9.0, 8.2, 7.5, 5.8, 4.5, 4.2, 4.8]
        base["monthly_salinity"] = [38.5, 38.8, 39.2, 39.6, 40.2, 40.5, 39.0, 38.2, 38.6, 39.0, 38.8, 38.5]
        base["monthly_demand_mult"] = [0.90, 0.95, 1.10, 1.25, 1.30, 1.20, 0.95, 0.90, 1.00, 1.05, 0.95, 0.90]
    elif site_name == "Mumbai": # West Coast Tropical Wet/Dry
        base["monthly_temp"] = [24.0, 25.0, 27.5, 29.5, 31.0, 29.5, 27.5, 27.0, 27.5, 28.5, 27.5, 25.0]
        base["monthly_solar"] = [5.5, 6.2, 6.6, 6.8, 6.5, 4.0, 2.8, 2.9, 4.2, 5.8, 5.6, 5.2]
        base["monthly_wind"] = [4.2, 4.5, 5.0, 5.5, 7.0, 8.8, 9.5, 8.5, 5.5, 4.0, 3.8, 3.9]
        base["monthly_salinity"] = [36.0, 36.2, 36.5, 36.8, 37.0, 35.5, 33.0, 32.5, 33.8, 35.2, 35.8, 36.0]
        base["monthly_demand_mult"] = [0.92, 0.95, 1.08, 1.20, 1.25, 1.10, 0.92, 0.90, 0.98, 1.05, 0.96, 0.92]
    elif site_name == "Kochi": # Southwest Humid Tropical
        base["monthly_temp"] = [27.0, 28.0, 29.5, 30.0, 29.2, 27.0, 26.5, 26.8, 27.2, 27.5, 27.5, 27.0]
        base["monthly_solar"] = [5.8, 6.3, 6.4, 5.9, 4.8, 3.2, 2.9, 3.4, 4.5, 4.8, 5.0, 5.4]
        base["monthly_wind"] = [3.8, 4.0, 4.2, 4.5, 5.8, 6.5, 6.8, 5.8, 4.5, 3.6, 3.5, 3.6]
        base["monthly_salinity"] = [34.5, 34.8, 35.2, 35.5, 34.8, 32.0, 30.5, 31.0, 32.5, 33.5, 34.0, 34.2]
        base["monthly_demand_mult"] = [0.95, 0.98, 1.12, 1.18, 1.15, 0.95, 0.88, 0.90, 0.96, 1.00, 0.98, 0.95]
    elif site_name == "Chennai": # Southeast Humid Tropical (Water-Stressed)
        base["monthly_temp"] = [25.0, 26.5, 29.0, 32.0, 34.5, 33.5, 31.5, 30.5, 30.0, 28.5, 26.5, 25.2]
        base["monthly_solar"] = [5.6, 6.4, 6.8, 6.9, 6.6, 5.5, 4.8, 4.9, 5.2, 4.8, 4.0, 4.5]
        base["monthly_wind"] = [4.5, 4.8, 5.0, 5.6, 6.8, 7.0, 6.5, 6.0, 5.2, 4.5, 5.5, 5.2]
        base["monthly_salinity"] = [35.5, 35.8, 36.2, 36.6, 37.0, 36.8, 36.2, 35.9, 35.5, 34.2, 33.5, 34.5]
        base["monthly_demand_mult"] = [0.95, 1.00, 1.15, 1.28, 1.35, 1.30, 1.15, 1.10, 1.08, 1.02, 0.95, 0.92]
    elif site_name == "Visakhapatnam": # East Coast Cyclone-Prone Tropical
        base["monthly_temp"] = [24.0, 26.0, 28.5, 31.0, 32.5, 31.5, 29.5, 29.0, 29.2, 28.5, 26.5, 24.2]
        base["monthly_solar"] = [5.4, 6.2, 6.6, 6.7, 6.3, 4.8, 4.2, 4.4, 4.8, 5.2, 5.0, 4.9]
        base["monthly_wind"] = [4.2, 4.6, 5.2, 6.0, 7.2, 6.8, 6.5, 5.8, 5.0, 4.8, 5.2, 4.8]
        base["monthly_salinity"] = [34.5, 34.8, 35.2, 35.6, 35.8, 35.2, 34.0, 33.5, 33.2, 32.8, 33.5, 34.0]
        base["monthly_demand_mult"] = [0.93, 0.98, 1.12, 1.24, 1.28, 1.20, 1.05, 1.00, 1.02, 1.00, 0.95, 0.92]
    elif site_name == "Bhubaneswar": # East Coast Sub-Humid / Severe Cyclone
        base["monthly_temp"] = [22.5, 25.5, 29.5, 33.0, 34.0, 31.5, 29.0, 28.5, 28.8, 27.5, 25.0, 22.0]
        base["monthly_solar"] = [5.3, 6.0, 6.5, 6.7, 6.2, 4.5, 3.8, 3.9, 4.5, 5.1, 5.2, 5.0]
        base["monthly_wind"] = [3.8, 4.2, 4.8, 5.8, 6.8, 6.2, 5.8, 5.2, 4.5, 4.2, 4.5, 4.0]
        base["monthly_salinity"] = [33.0, 33.4, 33.8, 34.2, 34.5, 33.8, 31.5, 30.8, 31.0, 31.5, 32.2, 32.8]
        base["monthly_demand_mult"] = [0.90, 0.96, 1.14, 1.26, 1.30, 1.18, 0.98, 0.95, 0.98, 0.98, 0.92, 0.88]
    else: # Kolkata / Hooghly Deltaic
        base["monthly_temp"] = [20.5, 24.0, 28.5, 31.5, 32.0, 30.5, 29.0, 28.8, 28.9, 27.5, 24.0, 20.8]
        base["monthly_solar"] = [5.0, 5.8, 6.2, 6.4, 5.9, 4.2, 3.5, 3.6, 4.1, 4.8, 5.0, 4.8]
        base["monthly_wind"] = [3.2, 3.6, 4.2, 5.2, 6.0, 5.5, 5.0, 4.6, 3.8, 3.2, 3.2, 3.0]
        base["monthly_salinity"] = [29.5, 30.2, 31.0, 31.8, 32.2, 30.5, 26.5, 25.8, 26.8, 28.0, 28.8, 29.2]
        base["monthly_demand_mult"] = [0.90, 0.95, 1.10, 1.22, 1.25, 1.15, 0.96, 0.94, 0.98, 1.00, 0.94, 0.90]
        
    return base

def list_all_sites() -> List[str]:
    """Get list of all 7 Indian coastal study sites."""
    return list(INDIAN_COASTAL_SITES.keys())
