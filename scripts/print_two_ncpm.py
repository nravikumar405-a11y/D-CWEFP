import os
import sys
import numpy as np

# Ensure root directory is in sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from dcwefp.models.gvar import DynamicGVAR

# Load the SAME series used for Table 9c Chennai
z_path = os.path.join(root_dir, "results", "chennai_Z.npy")
if not os.path.exists(z_path):
    import pandas as pd
    dataset_path = os.path.join(root_dir, "data", "processed", "harmonized_cwe_dataset.csv")
    df = pd.read_csv(dataset_path)
    df_site = df[df["site_name"] == "Chennai"].reset_index(drop=True)
    cols = [
        "solar_ghi_kwh_m2_day", "temperature_c", "wind_speed_m_s", "relative_humidity_pct",
        "precipitation_mm_day", "salinity_ppt", "seawater_temp_c", "ssh_m"
    ]
    Z = np.zeros((len(df_site), 14), dtype=np.float32)
    Z[:, :8] = df_site[cols].values
    Z[:, 8] = 0.65   # storage fraction
    Z[:, 9] = 0.70   # battery soc
    Z[:, 10] = 0.82  # reu fraction
    Z[:, 11] = 0.73  # delta p norm
    Z[:, 12] = 0.42  # recovery ratio
    Z[:, 13] = 0.52  # sec norm
    os.makedirs(os.path.join(root_dir, "results"), exist_ok=True)
    np.save(z_path, Z)
else:
    Z = np.load(z_path)

g = DynamicGVAR()
g.fit_window(Z[:30])                   # fit baseline window (W = 30 days)

ncpm_window = g.compute_ncpm(Z[:30])   # 7-day shock window diagnostic metric
mean_c, std_c, _ = g.compute_ncpm_campaign(Z)

print("NCPM_WINDOW   =", round(float(ncpm_window), 4))
print("NCPM_CAMPAIGN =", round(mean_c, 4), "+/-", round(std_c, 4))
print("RULE: campaign = mean of daily/window NCPM over the evaluation horizon")
print("Table 9c NCPM column uses NCPM_CAMPAIGN, not NCPM_WINDOW")
