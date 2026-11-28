"""
Standalone PIROS Neural Surrogate Validation Experiment.
Evaluates the surrogate model against ASTM D4516 Solution-Diffusion transport equations.
Writes validation metrics to results/piros_validation_results.csv
"""

import os
import numpy as np
import pandas as pd
from dcwefp.physics.ro_model import ReverseOsmosisPhysicsModel
from dcwefp.physics.piros_surrogate import PIROSurrogate

def main():
    print("[PIROS Validation] Evaluating Neural Surrogate vs ASTM D4516 Physics...")
    phys = ReverseOsmosisPhysicsModel()
    surr = PIROSurrogate()
    
    # Operational test grid
    pressures = [50.0, 55.0, 60.0, 65.0, 70.0]
    q_feeds = [60.0, 70.0, 80.0, 90.0, 100.0]
    salinities = [32.0, 35.0, 37.0, 39.0, 41.0]
    temps = [24.0, 26.0, 28.0, 30.0, 32.0]
    
    records = []
    for p, q, s, t in zip(pressures, q_feeds, salinities, temps):
        r_phys = phys.simulate(delta_P_bar=p, Q_feed_m3_h=q, salinity_ppt=s, temp_c=t, fouling_factor=1.0)
        r_surr = surr.predict(delta_P_bar=p, Q_feed_m3_h=q, salinity_ppt=s, temp_c=t, fouling=1.0)
        
        err_sec = abs(r_surr["SEC_kwh_m3"] - r_phys["SEC_kwh_m3"]) / r_phys["SEC_kwh_m3"] * 100.0
        err_qp = abs(r_surr["Q_permeate_m3_h"] - r_phys["Q_permeate_m3_h"]) / r_phys["Q_permeate_m3_h"] * 100.0
        
        records.append({
            "Feed_Pressure_bar": p,
            "Feed_Flow_m3_h": q,
            "Salinity_ppt": s,
            "Temperature_C": t,
            "Physics_Permeate_m3_h": round(r_phys["Q_permeate_m3_h"], 2),
            "PIROS_Permeate_m3_h": round(r_surr["Q_permeate_m3_h"], 2),
            "Permeate_Error_Pct": round(err_qp, 2),
            "Physics_SEC_kwh_m3": round(r_phys["SEC_kwh_m3"], 2),
            "PIROS_SEC_kwh_m3": round(r_surr["SEC_kwh_m3"], 2),
            "SEC_Error_Pct": round(err_sec, 2)
        })
        
    df = pd.DataFrame(records)
    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "piros_validation_results.csv")
    df.to_csv(out_path, index=False)
    print(f"[PIROS Validation] Successfully wrote {len(df)} test points to {out_path}")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
