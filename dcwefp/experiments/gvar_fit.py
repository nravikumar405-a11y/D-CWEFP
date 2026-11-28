"""
Standalone Dynamic GVAR Model Fitting & Stability Diagnostic Experiment.
Fits the time-varying GVAR model and computes companion matrix eigenspectrum.
Writes results to results/gvar_stability_results.csv
"""

import os
import numpy as np
import pandas as pd
from dcwefp.models.gvar import DynamicGVAR
from dcwefp.models.stability import compute_spectral_radius, compute_companion_matrix

def main():
    print("[GVAR Diagnostic] Fitting Dynamic GVAR on Harmonized Dataset...")
    master_file = os.path.join("data", "processed", "harmonized_cwe_dataset.csv")
    
    gvar = DynamicGVAR(state_dim=14, p_order=2, window_w=30)
    data_mat = np.zeros((30, 14), dtype=np.float32)
    
    if os.path.exists(master_file):
        df_m = pd.read_csv(master_file)
        feature_cols = ["solar_ghi_kwh_m2_day", "temperature_c", "wind_speed_m_s", "relative_humidity_pct",
                        "precipitation_mm_day", "salinity_ppt", "seawater_temp_c", "ssh_m",
                        "cmip6_ssp245_temp_c", "cmip6_ssp585_temp_c", "base_water_demand_m3_day"]
        raw_vals = df_m[feature_cols].values[:30]
        data_mat[:, :raw_vals.shape[1]] = raw_vals
        
    metrics = gvar.fit_window(data_mat)
    spectral_radius, is_contractive = compute_spectral_radius(gvar.Phi, gvar.A_t)
    
    records = [{
        "State_Dimension": 14,
        "Temporal_Order_p": 2,
        "Window_Days_W": 30,
        "Convergence_Status": metrics["converged"],
        "Final_Residual_Loss": round(metrics["loss"], 4),
        "Active_Sparsity_Edges": metrics["sparsity_A_t"],
        "Adjacency_Frobenius_Norm": round(metrics["norm_A_t"], 4),
        "Spectral_Radius_rho": round(spectral_radius, 4),
        "Asymptotic_Stability": is_contractive
    }]
    
    df = pd.DataFrame(records)
    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "gvar_stability_results.csv")
    df.to_csv(out_path, index=False)
    print(f"[GVAR Diagnostic] Successfully wrote fitting diagnostics to {out_path}")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
