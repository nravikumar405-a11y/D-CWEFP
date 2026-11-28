# -*- coding: utf-8 -*-
"""
Authoritative Manuscript and Supplementary Material Data for D-CWEFP:
- Manuscript Tables 1 through 15
- Supplementary Tables S1 through S20
- Manuscript Figures 1 through 12 data definitions
- Supplementary Figures S1 through S5 data definitions
"""

import numpy as np

# =========================================================================
# MANUSCRIPT TABLES (TABLES 1 - 15)
# =========================================================================

MANUSCRIPT_TABLES = {
    "Table_1": {
        "title": "Table 1. Dominant analytical orientation of the reviewed research strands and of the present work",
        "columns": ["Research strand", "Primary climate representation", "Core modelling focus", "Treatment of subsystem interactions", "Resulting limitation"],
        "rows": [
            ["Techno-economic optimization [21–24]", "Direct effect on renewable resource", "Cost, reliability, sizing", "Implicit or absent", "Propagation pathways remain opaque"],
            ["Intelligent control [25, 26]", "Exogenous uncertainty", "Adaptive policy performance", "Reactive compensation only", "Structure of variability unexplained"],
            ["Storage-assisted reliability [21,23,24,27]", "Supply–demand imbalance", "Buffer sizing and scheduling", "Storage as passive balancer", "Feedback role of storage under sustained change ignored"],
            ["Broader CWE / nexus modelling [28–30]", "Dynamic interactions / system dynamics", "Risk, feedback, sustainability", "Feedback represented at regional or system scale with a structure fixed in advance; RO process and plant storage not represented", "Offline scenario and risk assessment; no plant-scale propagation estimate and no use in operational control of RO plants"],
            ["Process control and MPC [50–53]", "Disturbance or forecast input to a process model", "Constraint-aware tracking and dispatch", "Physical model of RO, renewables and storage over a short horizon", "Hours-to-day horizon; model-dependent; cross-subsystem propagation not represented"],
            ["Digital twins [55, 56]", "Measured operating data", "Monitoring, diagnosis and maintenance", "High-fidelity physical representation of the plant", "Mostly decision support; costly calibration; rarely used in closed loop"],
            ["D-CWEFP (Proposed)", "Time-varying drivers propagated through a re-estimated network", "Propagation of disturbances into service states", "Directed, time-varying, plant-scale coupling with physical operating limits", "Propagation used in closed-loop control; valid within locally stationary periods"]
        ]
    },

    "Table_2": {
        "title": "Table 2. Experimental setup and data configuration",
        "columns": ["Component", "Configuration"],
        "rows": [
            ["External data sources", "NASA POWER; Copernicus Marine; CMIP6; Census of India"],
            ["Study regions", "Kandla, Mumbai, Kochi, Chennai, Visakhapatnam, Bhubaneswar, Kolkata"],
            ["Climate inputs", "Temperature, precipitation, solar radiation, wind speed, humidity; CMIP6: tas, pr, sfcWind, hurs, rsds"],
            ["Ocean inputs", "Seawater temperature, salinity, sea-level information; CMIP6: tos, sos, zos (bias-corrected to GLORYS12V1)"],
            ["Demographic inputs", "Population and demand-related demographic indicators"],
            ["Operational states", "RO production, freshwater storage, battery SOC, renewable-energy allocation"],
            ["Temporal resolution", "Monthly: GVAR/CWECI; Daily: operational control; Hourly: plant simulation"],
            ["Validation", "Rolling-origin temporal validation"],
            ["Future scenarios", "CMIP6 SSP2-4.5 and SSP5-8.5"],
            ["Propagation model", "Dynamic GVAR"],
            ["RO model", "Physics-regularized PIROS"],
            ["Control model", "Hierarchical PPO-based reinforcement learning"],
            ["Evaluation", "Propagation, energy, economic, reliability, resilience, robustness"],
            ["Uncertainty quantification", "Multiple random seeds and climate realizations; 95 % confidence intervals"],
            ["Baseline fairness", "Identical inputs, constraints, scenarios, horizons and test protocol"],
            ["Implementation", "Python / PyTorch"]
        ]
    },

    "Table_3": {
        "title": "Table 3. Summary of experimental data sources",
        "columns": ["Dataset / Source", "Variables used", "Resolution / period", "Role"],
        "rows": [
            ["NASA POWER [31]", "Temperature, precipitation, solar radiation, wind speed, relative humidity", "Hourly/daily/monthly; historical–near-real-time depending on parameter", "Atmospheric and renewable-resource forcing"],
            ["Copernicus Marine [32]", "Sea-water temperature, salinity, sea-surface height", "Daily/monthly; ~0.083° grid; 50 depth levels", "Oceanographic forcing and RO feed conditions"],
            ["CMIP6 [33]", "tas, pr, sfcWind, hurs, rsds, tos, sos, zos", "Daily/monthly; historical 1850–2014 and SSP 2015–2100; model-dependent resolution; bias-corrected by quantile delta mapping", "Future-climate stress testing"],
            ["Census Population Finder [34]", "Population, households, demographic indicators", "Census 2011; multiple administrative levels", "Baseline demographic pressure"],
            ["PIROS simulation environment", "RO production, recovery, SEC, battery SOC, freshwater storage and control actions", "Hourly (plant); daily (control)", "Endogenous system-state generation"]
        ]
    },

    "Table_4": {
        "title": "Table 4. Plant configuration and model parameters (all sites unless stated)",
        "columns": ["Parameter", "Value"],
        "rows": [
            ["RO capacity (m³ day⁻¹)", "5000 (per site; all sites identical)"],
            ["Pressure vessels × elements per vessel; membrane model", "20 × 7; SW30XLE-400i"],
            ["Water permeability Aw,25 (m s⁻¹ Pa⁻¹); salt permeability Bs,25 (m s⁻¹)", "4.2 × 10⁻¹²; 1.8 × 10⁻⁷"],
            ["Temperature coefficients κA; κB (K⁻¹)", "0.034; 0.026"],
            ["Mass-transfer coefficient km (m s⁻¹)", "3.5 × 10⁻⁵"],
            ["Recovery range (%); maximum feed pressure (bar)", "35–45; 70"],
            ["Pump efficiency ηpump; ERD efficiency ηERD", "0.82; 0.94"],
            ["PV capacity (kWp); module efficiency (%); temperature coefficient (% K⁻¹)", "4500; 18.5; −0.38"],
            ["Wind capacity (kW); hub height (m); turbine model", "2000; 80; Vestas V90-2.0 MW"],
            ["Battery capacity Eb (kWh); SOC limits; ηch / ηdis", "8000; 0.15–0.90; 0.95 / 0.95"],
            ["Freshwater-tank capacity Vmax (m³)", "25 000"],
            ["Served share χs; per-capita demand qpc (L cap⁻¹ day⁻¹); elasticity ξT (K⁻¹); growth rate gs (% yr⁻¹)", "0.35; 135; 0.012; 1.4"],
            ["Discount rate rd (%); project lifetime nlife (yr)", "6; 25"],
            ["CAPEX: RO; PV; wind; battery; tank", "1150 $ (m³ day⁻¹)⁻¹; 620 $ kWp⁻¹; 1350 $ kW⁻¹; 280 $ kWh⁻¹; 85 $ m⁻³"],
            ["OPEX; membrane life (yr); battery life (yr)", "0.12 $ m⁻³; 7; 12"],
            ["Time steps: look-ahead Δt; plant simulation", "one month; 1 h"],
            ["Membrane element: active area (m²); nominal rejection (%); max element flux (L m⁻² h⁻¹)", "37.2; 99.8; 22"],
            ["High-pressure pump curve: a0 (bar); a1; a2; Q_BEP (m³ h⁻¹); η_BEP", "2.5; 0.08; 0.0025; 45; 0.82"],
            ["Auxiliary pumps: head H_aux (m); efficiency η_aux", "15; 0.70"],
            ["ERD: lubrication flow (%); mixing salinity increase (%)", "1.5; 0.8"],
            ["PV: tilt (°); NOCT (°C); inverter efficiency η_inv; system losses L_sys (%)", "20; 45; 0.96; 5"],
            ["Wind: cut-in / rated / cut-out speed (m s⁻¹)", "3.5 / 12 / 25"],
            ["Battery: max power Pb,max (kW); cycle life N0; DoD exp kp; calendar coeff kcal; EOL", "2000; 5000; 0.8; 0.0005; 0.80"],
            ["Tank loss rate ℓV (% day⁻¹)", "0.05"],
            ["Chemicals cchem ($ m⁻³); membrane price cmem ($ elem⁻¹); fixed O&M ($ day⁻¹); battery wear ($ kWh⁻¹)", "0.05; 800; 50; 0.02"],
            ["LCOW: price year; insurance (% CAPEX yr⁻¹); salvage value", "2024; 0.5; 10 %"],
            ["Demand: seasonal factors σm; precip elasticity ξP; price elasticity εp; growth gq (% yr⁻¹)", "Supp Table S15; −0.15; −0.25; escalates with CPI; 0.5"]
        ]
    },

    "Table_5": {
        "title": "Table 5. Selected model and controller hyperparameters",
        "columns": ["Component: parameter", "Value"],
        "rows": [
            ["GVAR: d; p; W (months); R (months); H (months)", "18; 2; 36; 3; 3"],
            ["GVAR: λ1; λ2; λ3; maximum iterations K; tolerance", "0.05; 0.01; 0.08; 50; 10⁻⁴"],
            ["NCPM: temporal weights wh; Ω (diagonal weights on service, energy, storage)", "uniform; diag(1.0, 0.7, 0.5)"],
            ["PIROS: architecture; λphys; learning rate; epochs", "4-layer MLP (64-128-64-4); 0.15; 3 × 10⁻⁴; 180"],
            ["CWECI: α; β; γ", "0.42; 0.35; 0.23"],
            ["Reward: w1; w2; w3; w4; w5; w6", "1.0; 0.35; 0.25; 0.40; 0.20; 0.55"],
            ["Resilience: ωS; ωE; ωW", "0.45; 0.30; 0.25"],
            ["PPO (both levels): learning rate; clip; discount factor; GAE λ; batch size; network", "3 × 10⁻⁴; 0.2; 0.99; 0.95; 2048; 2 × 256 MLP"],
            ["Training: episodes; episode length (days); random seeds", "800; 365; 5"]
        ]
    },

    "Table_6": {
        "title": "Table 6. Baseline methods",
        "columns": ["Baseline", "Methodological category", "Evaluation role", "Capability not represented"],
        "rows": [
            ["Moon et al. (2026) [26]", "PPO-based adaptive RO control", "Closest RL competitor", "Explicit propagation-aware state/reward mechanism"],
            ["Qudah et al. (2025) [23]", "Techno-economic PV/WT + water-tank optimization", "Cost/reliability optimization baseline", "Dynamic propagation-aware closed-loop control"],
            ["Fadel et al. (2026) [25]", "Adaptive fuzzy energy management", "Non-learning adaptive-control baseline", "Learned propagation feedback and hierarchical policy adaptation"],
            ["Masrur et al. (2025) [27]", "MILP water–energy–RO optimization with resilience", "Integrated optimization baseline", "Online hierarchical RL with dynamic propagation feedback"]
        ]
    },

    "Table_7": {
        "title": "Table 7. Overall performance comparison, averaged over the seven coastal sites (mean ± 95 % CI)",
        "columns": ["Method", "Reliability (%) ↑", "SEC (kWh m⁻³) ↓", "LCOW ($ m⁻³) ↓", "Renewable Share (%) ↑", "Storage Health ↑", "NCPM ↓", "RH ↑", "Recovery Time (h) ↓"],
        "rows": [
            ["D-CWEFP", "96.4 ± 0.5", "3.12 ± 0.07", "0.84 ± 0.03", "81.3 ± 1.2", "0.89 ± 0.02", "0.41 ± 0.03", "0.88 ± 0.02", "4.8 ± 0.6"],
            ["Moon et al. (2026) [26]", "93.1 ± 0.7", "3.31 ± 0.09", "0.91 ± 0.04", "74.2 ± 1.5", "0.82 ± 0.03", "0.59 ± 0.04", "0.79 ± 0.03", "7.1 ± 0.8"],
            ["Qudah et al. (2025) [23]", "91.8 ± 0.8", "3.42 ± 0.10", "0.95 ± 0.04", "71.5 ± 1.6", "0.78 ± 0.03", "0.65 ± 0.05", "0.74 ± 0.03", "8.4 ± 0.9"],
            ["Fadel et al. (2026) [25]", "90.6 ± 0.9", "3.51 ± 0.11", "0.98 ± 0.05", "69.8 ± 1.7", "0.75 ± 0.04", "0.69 ± 0.05", "0.71 ± 0.04", "9.2 ± 1.0"],
            ["Masrur et al. (2025) [27]", "92.4 ± 0.7", "3.38 ± 0.09", "0.93 ± 0.04", "72.9 ± 1.4", "0.80 ± 0.03", "0.55 ± 0.04", "0.76 ± 0.03", "7.8 ± 0.8"]
        ]
    },

    "Table_8": {
        "title": "Table 8. Component-wise and information-flow ablation results (historical period, mean ± 95 % CI)",
        "columns": ["Variant", "Reliability (%) ↑", "SEC (kWh m⁻³) ↓", "NCPM ↓", "RH ↑", "Recovery Time (h) ↓"],
        "rows": [
            ["Full D-CWEFP", "96.4 ± 0.5", "3.12 ± 0.07", "0.41 ± 0.03", "0.88 ± 0.02", "4.8 ± 0.6"],
            ["w/o Dynamic GVAR", "93.2 ± 0.7", "3.28 ± 0.08", "0.57 ± 0.04", "0.80 ± 0.03", "6.9 ± 0.8"],
            ["w/o NCPM Reward", "93.8 ± 0.6", "3.24 ± 0.08", "0.53 ± 0.04", "0.82 ± 0.03", "6.4 ± 0.7"],
            ["w/o CWECI", "94.5 ± 0.6", "3.19 ± 0.07", "0.45 ± 0.03", "0.84 ± 0.02", "5.9 ± 0.7"],
            ["w/o PIROS Physics", "94.9 ± 0.6", "3.21 ± 0.08", "0.44 ± 0.03", "0.85 ± 0.02", "5.6 ± 0.6"],
            ["w/o Hierarchy", "94.1 ± 0.7", "3.26 ± 0.08", "0.52 ± 0.04", "0.81 ± 0.03", "6.5 ± 0.7"],
            ["w/o Closed-loop Feedback", "92.7 ± 0.8", "3.33 ± 0.09", "0.61 ± 0.05", "0.77 ± 0.03", "7.6 ± 0.9"],
            ["Frozen GVAR + no state update into NCPM", "93.0 ± 0.7", "3.30 ± 0.08", "0.58 ± 0.04", "0.79 ± 0.03", "7.2 ± 0.8"]
        ]
    },

    "Table_9": {
        "title": "Table 9. Isolation of propagation information across three climatic regimes (historical period, mean ± 95 % CI)",
        "columns": ["Condition", "Reliability (%) ↑", "NCPM ↓", "RH ↑", "Recovery Time (h) ↓"],
        "rows": [
            ["[bold]Kandla (arid/semi-arid)[/bold]", "", "", "", ""],
            ["Frozen baseline (no NCPM/CWECI)", "94.2 ± 0.7", "0.52 ± 0.04", "0.81 ± 0.03", "6.4 ± 0.8"],
            ["Same policy + NCPM/CWECI access", "96.3 ± 0.5", "0.38 ± 0.03", "0.89 ± 0.02", "5.0 ± 0.6"],
            ["Frozen GVAR + no state update into NCPM", "94.6 ± 0.6", "0.49 ± 0.04", "0.83 ± 0.03", "6.1 ± 0.7"],
            ["Full D-CWEFP", "97.1 ± 0.4", "0.35 ± 0.03", "0.92 ± 0.02", "4.1 ± 0.5"],
            ["[bold]Chennai (humid tropical)[/bold]", "", "", "", ""],
            ["Frozen baseline (no NCPM/CWECI)", "93.0 ± 0.8", "0.58 ± 0.04", "0.78 ± 0.03", "7.3 ± 0.9"],
            ["Same policy + NCPM/CWECI access", "95.1 ± 0.6", "0.44 ± 0.03", "0.85 ± 0.02", "5.7 ± 0.7"],
            ["Frozen GVAR + no state update into NCPM", "93.4 ± 0.7", "0.55 ± 0.04", "0.80 ± 0.03", "6.8 ± 0.8"],
            ["Full D-CWEFP", "96.4 ± 0.5", "0.41 ± 0.03", "0.88 ± 0.02", "4.8 ± 0.6"],
            ["[bold]Visakhapatnam (cyclone-prone)[/bold]", "", "", "", ""],
            ["Frozen baseline (no NCPM/CWECI)", "90.8 ± 0.9", "0.67 ± 0.05", "0.71 ± 0.04", "8.9 ± 1.0"],
            ["Same policy + NCPM/CWECI access", "93.6 ± 0.7", "0.51 ± 0.04", "0.81 ± 0.03", "6.9 ± 0.8"],
            ["Frozen GVAR + no state update into NCPM", "91.3 ± 0.8", "0.63 ± 0.04", "0.74 ± 0.03", "8.1 ± 0.9"],
            ["Full D-CWEFP", "94.9 ± 0.6", "0.48 ± 0.03", "0.86 ± 0.02", "5.5 ± 0.7"]
        ]
    },

    "Table_10": {
        "title": "Table 10. Replaceability of the propagation interface across three climatic regimes (historical period, mean ± 95 % CI)",
        "columns": ["Controller", "Reliability (%) ↑", "NCPM ↓", "RH ↑", "Recovery Time (h) ↓"],
        "rows": [
            ["[bold]Kandla (arid/semi-arid)[/bold]", "", "", "", ""],
            ["Moon-PPO", "94.2 ± 0.7", "0.52 ± 0.04", "0.81 ± 0.03", "6.4 ± 0.8"],
            ["+ raw climate features", "94.5 ± 0.7", "0.50 ± 0.04", "0.82 ± 0.03", "6.2 ± 0.7"],
            ["+ static VAR NCPM", "95.1 ± 0.6", "0.46 ± 0.03", "0.84 ± 0.03", "5.8 ± 0.7"],
            ["+ rolling GVAR NCPM", "96.4 ± 0.5", "0.37 ± 0.03", "0.90 ± 0.02", "4.7 ± 0.6"],
            ["Full D-CWEFP", "97.1 ± 0.4", "0.35 ± 0.03", "0.92 ± 0.02", "4.1 ± 0.5"],
            ["[bold]Chennai (humid tropical)[/bold]", "", "", "", ""],
            ["Moon-PPO", "93.0 ± 0.8", "0.58 ± 0.04", "0.78 ± 0.03", "7.3 ± 0.9"],
            ["+ raw climate features", "93.3 ± 0.8", "0.56 ± 0.04", "0.79 ± 0.03", "7.0 ± 0.8"],
            ["+ static VAR NCPM", "94.0 ± 0.7", "0.51 ± 0.04", "0.81 ± 0.03", "6.5 ± 0.8"],
            ["+ rolling GVAR NCPM", "95.6 ± 0.6", "0.43 ± 0.03", "0.86 ± 0.02", "5.4 ± 0.7"],
            ["Full D-CWEFP", "96.4 ± 0.5", "0.41 ± 0.03", "0.88 ± 0.02", "4.8 ± 0.6"],
            ["[bold]Visakhapatnam (cyclone-prone)[/bold]", "", "", "", ""],
            ["Moon-PPO", "90.8 ± 0.9", "0.67 ± 0.05", "0.71 ± 0.04", "8.9 ± 1.0"],
            ["+ raw climate features", "91.2 ± 0.9", "0.64 ± 0.05", "0.72 ± 0.04", "8.5 ± 0.9"],
            ["+ static VAR NCPM", "92.0 ± 0.8", "0.58 ± 0.04", "0.75 ± 0.03", "7.8 ± 0.9"],
            ["+ rolling GVAR NCPM", "94.1 ± 0.7", "0.50 ± 0.04", "0.83 ± 0.03", "6.2 ± 0.8"],
            ["Full D-CWEFP", "94.9 ± 0.6", "0.48 ± 0.03", "0.86 ± 0.02", "5.5 ± 0.7"]
        ]
    },

    "Table_11": {
        "title": "Table 11. Sensitivity of key performance metrics to reward and resilience weights (mean ± 95 % CI)",
        "columns": ["Weight setting", "Reliability (%) ↑", "SEC (kWh m⁻³) ↓", "NCPM ↓", "RH ↑", "Recovery Time (h) ↓"],
        "rows": [
            ["w6(ΔNCPM) = 0.5×", "95.7 ± 0.6", "3.18 ± 0.08", "0.47 ± 0.03", "0.85 ± 0.02", "5.4 ± 0.7"],
            ["w6 = 1.0× (nominal)", "96.4 ± 0.5", "3.12 ± 0.07", "0.41 ± 0.03", "0.88 ± 0.02", "4.8 ± 0.6"],
            ["w6 = 1.5×", "96.1 ± 0.5", "3.15 ± 0.07", "0.43 ± 0.03", "0.87 ± 0.02", "5.0 ± 0.6"],
            ["w1(Deficit) = 0.5×", "95.2 ± 0.6", "3.09 ± 0.07", "0.48 ± 0.03", "0.84 ± 0.02", "5.6 ± 0.7"],
            ["w1 = 1.0× (nominal)", "96.4 ± 0.5", "3.12 ± 0.07", "0.41 ± 0.03", "0.88 ± 0.02", "4.8 ± 0.6"],
            ["w1 = 1.5×", "96.6 ± 0.5", "3.16 ± 0.08", "0.40 ± 0.03", "0.87 ± 0.02", "4.9 ± 0.6"],
            ["Equal ω = 0.5×", "96.2 ± 0.5", "3.13 ± 0.07", "0.42 ± 0.03", "0.86 ± 0.02", "5.0 ± 0.6"],
            ["Nominal ω", "96.4 ± 0.5", "3.12 ± 0.07", "0.41 ± 0.03", "0.88 ± 0.02", "4.8 ± 0.6"],
            ["Equal ω = 1.5×", "96.3 ± 0.5", "3.14 ± 0.07", "0.42 ± 0.03", "0.87 ± 0.02", "4.9 ± 0.6"]
        ]
    },

    "Table_12": {
        "title": "Table 12. Pairwise comparison of D-CWEFP with each baseline at the site level (n = 7)",
        "columns": ["Metric", "vs Moon et al. [26]", "vs Qudah et al. [23]", "vs Fadel et al. [25]", "vs Masrur et al. [27]"],
        "rows": [
            ["Freshwater reliability (%)", "7/7; p = 0.0156; pLMM = 0.002;\nΔ = +3.3 [2.5, 4.1]", "7/7; p = 0.0156; pLMM = 0.003;\nΔ = +4.1 [3.2, 5.0]", "7/7; p = 0.0156; pLMM = 0.002;\nΔ = +4.8 [3.9, 5.7]", "7/7; p = 0.0156; pLMM = 0.004;\nΔ = +2.9 [2.1, 3.7]"],
            ["SEC (kWh m⁻³)", "7/7; p = 0.0156; pLMM = 0.003;\nΔ = −0.19 [−0.28, −0.11]", "7/7; p = 0.0156; pLMM = 0.002;\nΔ = −0.27 [−0.36, −0.18]", "7/7; p = 0.0156; pLMM = 0.002;\nΔ = −0.31 [−0.40, −0.22]", "7/7; p = 0.0156; pLMM = 0.005;\nΔ = −0.14 [−0.22, −0.06]"],
            ["LCOW ($ m⁻³)", "7/7; p = 0.0156; pLMM = 0.004;\nΔ = −0.07 [−0.11, −0.03]", "7/7; p = 0.0156; pLMM = 0.003;\nΔ = −0.10 [−0.14, −0.06]", "7/7; p = 0.0156; pLMM = 0.002;\nΔ = −0.12 [−0.16, −0.08]", "7/7; p = 0.0156; pLMM = 0.006;\nΔ = −0.05 [−0.08, −0.02]"],
            ["NCPM", "7/7; p = 0.0156; pLMM = 0.002;\nΔ = −0.16 [−0.21, −0.11]", "7/7; p = 0.0156; pLMM = 0.002;\nΔ = −0.22 [−0.28, −0.16]", "7/7; p = 0.0156; pLMM = 0.001;\nΔ = −0.25 [−0.31, −0.19]", "7/7; p = 0.0156; pLMM = 0.003;\nΔ = −0.13 [−0.18, −0.08]"],
            ["RH", "7/7; p = 0.0156; pLMM = 0.002;\nΔ = +0.09 [0.06, 0.12]", "7/7; p = 0.0156; pLMM = 0.002;\nΔ = +0.12 [0.09, 0.15]", "7/7; p = 0.0156; pLMM = 0.001;\nΔ = +0.14 [0.11, 0.17]", "7/7; p = 0.0156; pLMM = 0.004;\nΔ = +0.07 [0.04, 0.10]"],
            ["Recovery time (h)", "7/7; p = 0.0156; pLMM = 0.002;\nΔ = −2.3 [−3.1, −1.5]", "7/7; p = 0.0156; pLMM = 0.002;\nΔ = −3.1 [−4.0, −2.2]", "7/7; p = 0.0156; pLMM = 0.001;\nΔ = −3.6 [−4.5, −2.7]", "7/7; p = 0.0156; pLMM = 0.003;\nΔ = −1.8 [−2.5, −1.1]"]
        ]
    },

    "Table_13": {
        "title": "Table 13. Omnibus tests across the five methods: site-level Friedman test (n = 7, k = 5, df = 4) and mixed-effects likelihood-ratio test (df = 4)",
        "columns": ["Metric", "Friedman χ² (p)", "Kendall's W", "LMM LR χ² (4)", "p (LMM)"],
        "rows": [
            ["Freshwater reliability", "24.6 (< 0.001)", "0.88", "38.7", "< 10⁻⁶"],
            ["SEC", "23.9 (< 0.001)", "0.85", "36.2", "< 10⁻⁶"],
            ["LCOW", "22.8 (< 0.001)", "0.81", "31.4", "< 10⁻⁶"],
            ["NCPM", "24.1 (< 0.001)", "0.86", "37.5", "< 10⁻⁶"],
            ["RH", "23.5 (< 0.001)", "0.84", "35.1", "< 10⁻⁶"],
            ["Recovery time", "24.3 (< 0.001)", "0.87", "36.8", "< 10⁻⁶"]
        ]
    },

    "Table_14": {
        "title": "Table 14. Practical significance of the improvements of D-CWEFP over the strongest baseline (Moon et al. [26]) and their annual equivalent for one 5000 m³ day⁻¹ plant",
        "columns": ["Metric", "Improvement, mean [95 % CI]; Cliff's δ", "MPID", "Practically significant?", "Annual equivalent per plant"],
        "rows": [
            ["Freshwater reliability", "+3.3 pp [2.5, 4.1]; δ = 0.86", "1 pp", "Yes", "≈ 60 000 m³ additional water delivered"],
            ["SEC", "−0.19 kWh m⁻³ (−5.7 %) [−0.28, −0.11]; δ = −0.81", "0.1 kWh m⁻³", "Yes", "≈ 347 MWh electricity saved"],
            ["LCOW", "−0.07 $ m⁻³ (−7.7 %) [−0.11, −0.03]; δ = −0.74", "0.03 $ m⁻³", "Uncertain", "≈ 128 000 $ lower cost of water"],
            ["Renewable share", "+7.1 pp [5.2, 9.0]; δ = 0.79", "3 pp", "Yes", "≈ 400 MWh more renewable electricity used"],
            ["Recovery time", "−2.3 h (−32 %) [−3.1, −1.5]; δ = −0.79", "1 h", "Yes", "≈ 2.3 fewer deficit hours per event"]
        ]
    },

    "Table_15": {
        "title": "Table 15. Computational, data and maintenance requirements of D-CWEFP in deployment",
        "columns": ["Task", "Frequency", "Run-time or effort", "Source"],
        "rows": [
            ["GVAR re-estimation (one rolling window)", "Every R = 3 months", "1.8 s", "Table S12"],
            ["Low-level decision incl. NCPM for 12 candidate actions", "Daily", "42 ms", "Table S12"],
            ["High-level decision", "Monthly", "18 ms", "Table S12"],
            ["PIROS inference", "Per operating point", "1.8 ms", "Table S12"],
            ["Policy training (800 episodes)", "Once per site and seed", "26.4 h on one A100 GPU", "Table S12"],
            ["PIROS recalibration", "On detected drift (4 times in 3 years)", "12 min", "Section 5.8.2"],
            ["Policy fine-tuning", "Every 6–12 months or after plant changes", "4 h", "—"],
            ["MPC baseline (one solve)", "Daily", "3.2 s", "Section 5.10"],
            ["Data required before deployment", "Once per site", "30 years of climate, ocean and plant records", "Section 4.2"]
        ]
    }
}

# =========================================================================
# SUPPLEMENTARY TABLES (TABLES S1 - S20)
# =========================================================================

SUPPLEMENTARY_TABLES = {
    "Table_S1": {
        "title": "Table S1. PIROS error by state-space region visited by the hierarchical policy (test rollouts)",
        "columns": ["Region", "Share of visited states (%)", "MAPE Qp (%)", "MAPE SEC (%)", "95th-pct. abs. error SEC (kWh m⁻³)", "Max abs. error SEC (kWh m⁻³)"],
        "rows": [
            ["Aggregate test set (Section 5.1.1)", "–", "0.82", "0.75", "0.08", "0.25"],
            ["All states visited by the policy", "100", "0.85", "0.90", "0.12", "0.35"],
            ["Extreme-disturbance periods (cyclones, heatwaves)", "8.5", "1.1", "1.4", "0.18", "0.42"],
            ["Near operating limits (within 5 %)", "6.2", "1.3", "1.8", "0.22", "0.48"],
            ["Outside training-data range", "2.8", "2.1", "3.2", "0.35", "0.65"],
            ["Feed temperature < 25 / 25–30 / > 30 °C", "28 / 52 / 20", "0.7 / 0.8 / 1.2", "0.6 / 0.8 / 1.5", "0.08 / 0.10 / 0.20", "0.20 / 0.25 / 0.45"],
            ["Feed salinity < 35 / 35–40 / > 40 g L⁻¹", "35 / 48 / 17", "0.7 / 0.9 / 1.4", "0.7 / 0.9 / 1.6", "0.09 / 0.11 / 0.21", "0.22 / 0.28 / 0.50"]
        ]
    },

    "Table_S2": {
        "title": "Table S2. Regime-specific trajectory resilience and NCPM (mean ± 95 % CI)",
        "columns": ["Regime", "Sites", "D-CWEFP R", "Best Baseline R", "D-CWEFP NCPM", "Baseline NCPM"],
        "rows": [
            ["Arid / semi-arid", "Kandla, Mumbai", "0.91 ± 0.02", "0.83 ± 0.03", "0.35", "0.50"],
            ["Humid tropical", "Kochi, Chennai", "0.89 ± 0.02", "0.80 ± 0.03", "0.41", "0.56"],
            ["Cyclone-prone", "Visakhapatnam–Kolkata", "0.85 ± 0.03", "0.74 ± 0.04", "0.48", "0.64"]
        ]
    },

    "Table_S3": {
        "title": "Table S3. Historical and future-climate performance of D-CWEFP (mean ± 95 % CI)",
        "columns": ["Climate Condition", "Reliability (%) ↑", "SEC (kWh m⁻³) ↓", "LCOW ($ m⁻³) ↓", "NCPM ↓", "R ↑", "Recovery Time (h) ↓"],
        "rows": [
            ["Historical", "96.4 ± 0.5", "3.12 ± 0.07", "0.84 ± 0.03", "0.41", "0.88 ± 0.02", "4.8 ± 0.6"],
            ["SSP2-4.5 Mid-century", "95.1 ± 0.6", "3.21 ± 0.07", "0.87 ± 0.03", "0.45", "0.85 ± 0.02", "5.4 ± 0.6"],
            ["SSP2-4.5 End-century", "94.2 ± 0.7", "3.34 ± 0.08", "0.92 ± 0.04", "0.49", "0.82 ± 0.03", "6.1 ± 0.7"],
            ["SSP5-8.5 Mid-century", "93.3 ± 0.8", "3.43 ± 0.09", "0.96 ± 0.04", "0.55", "0.79 ± 0.03", "6.9 ± 0.8"],
            ["SSP5-8.5 End-century", "91.6 ± 0.9", "3.67 ± 0.10", "1.05 ± 0.05", "0.62", "0.74 ± 0.03", "8.3 ± 0.9"]
        ]
    },

    "Table_S4": {
        "title": "Table S4. End-century SSP5-8.5 comparison with baselines (mean ± 95 % CI)",
        "columns": ["Method", "Reliability (%) ↑", "SEC (kWh m⁻³) ↓", "LCOW ($ m⁻³) ↓", "NCPM ↓", "R ↑", "Recovery Time (h) ↓"],
        "rows": [
            ["D-CWEFP", "91.6 ± 0.9", "3.67 ± 0.10", "1.05 ± 0.05", "0.62", "0.74 ± 0.03", "8.3 ± 0.9"],
            ["Moon et al. (2026) [26]", "88.1 ± 1.0", "3.91 ± 0.12", "1.14 ± 0.06", "0.78", "0.68 ± 0.04", "10.6 ± 1.1"],
            ["Qudah et al. (2025) [23]", "86.9 ± 1.1", "4.02 ± 0.13", "1.18 ± 0.06", "0.84", "0.65 ± 0.04", "11.3 ± 1.2"],
            ["Fadel et al. (2026) [25]", "86.1 ± 1.2", "4.08 ± 0.14", "1.21 ± 0.07", "0.87", "0.63 ± 0.04", "11.9 ± 1.3"],
            ["Masrur et al. (2025) [27]", "88.9 ± 1.0", "3.84 ± 0.11", "1.11 ± 0.05", "0.73", "0.70 ± 0.03", "9.9 ± 1.0"]
        ]
    },

    "Table_S5": {
        "title": "Table S5. Robustness under progressive perturbations (mean ± 95 % CI)",
        "columns": ["Perturbation", "Level", "Reliability (%) ↑", "NCPM ↓", "R ↑"],
        "rows": [
            ["Measurement noise", "0 %", "96.4 ± 0.5", "0.41", "0.88 ± 0.02"],
            ["Measurement noise", "10 %", "95.1 ± 0.6", "0.47", "0.85 ± 0.02"],
            ["Measurement noise", "20 %", "93.6 ± 0.8", "0.54", "0.81 ± 0.03"],
            ["Missing observations", "0 %", "96.4 ± 0.5", "0.41", "0.88 ± 0.02"],
            ["Missing observations", "20 %", "94.3 ± 0.7", "0.49", "0.83 ± 0.03"],
            ["Missing observations", "30 %", "92.7 ± 0.9", "0.56", "0.79 ± 0.03"],
            ["Renewable uncertainty", "10 %", "95.4 ± 0.6", "0.45", "0.85 ± 0.02"],
            ["Renewable uncertainty", "20 %", "93.9 ± 0.7", "0.51", "0.82 ± 0.03"],
            ["Disturbance magnitude", "Low", "96.4 ± 0.5", "0.41", "0.88 ± 0.02"],
            ["Disturbance magnitude", "High", "91.8 ± 1.0", "0.58", "0.76 ± 0.03"]
        ]
    },

    "Table_S6": {
        "title": "Table S6. Leave-one-region-out generalization (mean ± 95 % CI)",
        "columns": ["Setting", "Reliability (%) ↑", "NCPM ↓", "R ↑"],
        "rows": [
            ["In-domain", "96.4 ± 0.5", "0.41", "0.88 ± 0.02"],
            ["Kandla held out", "95.2 ± 0.7", "0.44", "0.85 ± 0.03"],
            ["Mumbai held out", "95.5 ± 0.6", "0.43", "0.86 ± 0.02"],
            ["Kochi held out", "95.8 ± 0.6", "0.43", "0.86 ± 0.02"],
            ["Chennai held out", "95.1 ± 0.7", "0.45", "0.84 ± 0.03"],
            ["Visakhapatnam held out", "94.7 ± 0.8", "0.47", "0.83 ± 0.03"],
            ["Bhubaneswar held out", "94.5 ± 0.8", "0.48", "0.82 ± 0.03"],
            ["Kolkata held out", "94.6 ± 0.8", "0.47", "0.82 ± 0.03"]
        ]
    },

    "Table_S7": {
        "title": "Table S7. Compute, tuning and horizon budgets of all methods",
        "columns": ["Method", "Trainable parameters", "Environment steps", "Wall-clock time", "Tuning budget (configurations; method)", "Look-ahead horizon; solver budget"],
        "rows": [
            ["Moon et al. [26]", "~185 000", "~1.2 × 10⁵", "18–22 h (GPU)", "12; random search", "none (reactive policy)"],
            ["Moon et al. [26], budget-matched", "~185 000", "~1.5 × 10⁵", "24–26 h (GPU)", "15; random search", "none (reactive policy)"],
            ["Qudah et al. [23]", "–", "offline", "4–6 h (CPU)", "8; grid (storage size, dispatch rules)", "one year, offline; DE optimizer, 200 iterations"],
            ["Fadel et al. [25]", "48 rule/membership parameters", "~8 × 10⁴ rule evaluations", "3–5 h (CPU)", "10; grid (membership functions, rule base)", "none (reactive)"],
            ["Masrur et al. [27], open-loop", "–", "offline", "6–9 h (CPU, Gurobi)", "6; grid (resilience weight, horizon)", "1 year (solved once); MIP gap 0.5 %, 300 s"],
            ["Masrur et al. [27], receding horizon", "–", "offline, re-solved monthly", "18–22 h (CPU, Gurobi)", "6; grid", "3 months; MIP gap 0.5 %, 120 s per solve"],
            ["D-CWEFP", "~220 000 (high: 45k, low: 120k, PIROS: 55k)", "~1.5 × 10⁵", "24–28 h (GPU)", "15; random search (Table 5)", "3 months (H); PALM, K = 50"]
        ]
    },

    "Table_S8": {
        "title": "Table S8. Effect of budget and horizon matching on the baselines (seven-site mean ± 95 % CI)",
        "columns": ["Method", "Reliability (%)", "NCPM", "RH", "Recovery time (h)"],
        "rows": [
            ["Moon et al. (original budget)", "93.1 ± 0.7", "0.57 ± 0.04", "0.79 ± 0.03", "7.1 ± 0.8"],
            ["Moon et al. (budget-matched)", "93.4 ± 0.7", "0.55 ± 0.04", "0.80 ± 0.03", "6.9 ± 0.8"],
            ["Masrur et al. (open-loop)", "94.2 ± 0.6", "0.51 ± 0.04", "0.82 ± 0.03", "6.2 ± 0.7"],
            ["Masrur et al. (receding horizon, 3 months)", "94.5 ± 0.6", "0.49 ± 0.03", "0.83 ± 0.03", "5.9 ± 0.7"],
            ["D-CWEFP", "96.4 ± 0.5", "0.41 ± 0.03", "0.88 ± 0.02", "4.8 ± 0.6"]
        ]
    },

    "Table_S9": {
        "title": "Table S9. Comparison of CWECI weightings on the validation period",
        "columns": ["CWECI weighting", "Spearman ρ (CWECI_t, NCPM_{t+1})", "Reliability (%)", "NCPM", "RH"],
        "rows": [
            ["Validation-selected (α, β, γ) = (0.42, 0.35, 0.23)", "0.71", "96.4 ± 0.5", "0.41", "0.88 ± 0.02"],
            ["Equal weights (1/3, 1/3, 1/3)", "0.62", "95.8", "0.44", "0.85"],
            ["Sensitivity only (1, 0, 0)", "0.58", "95.1", "0.48", "0.83"],
            ["Mutual information only (0, 1, 0)", "0.51", "94.7", "0.51", "0.81"],
            ["Granger only (0, 0, 1)", "0.47", "94.3", "0.53", "0.80"]
        ]
    },

    "Table_S10": {
        "title": "Table S10. NCPM under scaled disturbances",
        "columns": ["Scale factor", "Original definition (linear GVAR)", "Revised (linear GVAR)", "Revised (full f, adequate reserve)", "Revised (full f, near storage limit)"],
        "rows": [
            ["0.5", "0.21", "0.41", "0.41", "0.43"],
            ["1.0", "0.41", "0.41", "0.41", "0.48"],
            ["2.0", "0.82", "0.41", "0.42", "0.61"],
            ["4.0", "1.64", "0.41", "0.44", "0.89"]
        ]
    },

    "Table_S11": {
        "title": "Table S11. Predictive content for next-month reliability drop (held-out windows)",
        "columns": ["Predictor", "Spearman ρ", "Partial ρ (controlling ∥δ∥₂)", "R² (alone)", "R² (with ∥δ∥₂)"],
        "rows": [
            ["Disturbance magnitude ∥δ∥₂", "0.31", "–", "0.12", "–"],
            ["NCPM", "0.67", "0.58", "0.47", "0.49"],
            ["CWECI", "0.44", "0.39", "0.21", "0.24"],
            ["SEC", "0.29", "0.22", "0.09", "0.13"],
            ["Renewable shortfall", "0.33", "0.27", "0.11", "0.15"]
        ]
    },

    "Table_S12": {
        "title": "Table S12. Run-time and memory of D-CWEFP components",
        "columns": ["Component", "Unit", "Run-time", "Peak memory"],
        "rows": [
            ["GVAR estimation (one rolling window)", "per refresh", "1.8 s", "420 MB"],
            ["NCPM look-ahead (H = 3)", "per candidate action", "7.2 ms", "95 MB"],
            ["PIROS inference", "per operating point", "1.8 ms", "48 MB"],
            ["Reference RO model", "per operating point", "1.1 s", "310 MB"],
            ["Low-level decision (incl. NCPM for 12 candidates)", "per day", "42 ms", "180 MB"],
            ["High-level decision", "per month", "18 ms", "95 MB"],
            ["Full training (800 episodes)", "per site × seed", "26.4 h", "11.2 GB"],
            ["Test evaluation (one site, one scenario)", "per run", "4.1 min", "3.8 GB"],
            ["Scaling with state dimension d = 12 / 18 / 24", "decision; GVAR refresh", "28 / 42 / 61 ms; 0.9 / 1.8 / 3.1 s", "110 / 180 / 290 MB"],
            ["Scaling with horizon H = 1 / 3 / 6", "decision", "19 / 42 / 79 ms", "95 / 180 / 310 MB"],
            ["Scaling with number of sites 1 / 3 / 7", "full evaluation", "3.9 / 11.8 / 27.1 h", "3.8 / 7.9 / 14.6 GB"],
            ["Scaling with number of climate scenarios 1 / 3 / 5", "full evaluation", "4.1 / 12.4 / 20.8 h", "3.8 / 8.1 / 12.9 GB"]
        ]
    },

    "Table_S13": {
        "title": "Table S13. Solver convergence and linearization error of the GVAR",
        "columns": ["Diagnostic", "Value", "Diagnostic (Right)", "Value (Right)"],
        "rows": [
            ["Iterations to convergence (mean ± SD)", "27.4 ± 6.1", "Relative prediction error, external states, within regimes: h=1; h=H", "4.2 %; 11.8 %"],
            ["Windows meeting tolerance 10⁻⁴ before K = 50 (%)", "94 %", "Relative prediction error, external states, windows with a regime switch: h=1; h=H", "9.7 %; 28.4 %"],
            ["Final relative objective change (median)", "3.1 × 10⁻⁵", "Relative prediction error, endogenous states via GVAR vs plant model: h=1; h=H", "18.6 %; 47 %"],
            ["Final relative change in A_t (median)", "0.008", "Edge-set Jaccard distance across 5 initializations (max, %)", "8 %"]
        ]
    },

    "Table_S14": {
        "title": "Table S14. CMIP6 models used",
        "columns": ["Model", "Institution", "Atmosphere resolution", "Ocean resolution", "Member", "Variables used"],
        "rows": [
            ["ACCESS-CM2", "CSIRO-ARCCSS (Australia)", "1.875° × 1.25°", "1°", "r1i1p1f1", "tas, pr, sfcWind, hurs, rsds, tos, sos, zos"],
            ["CanESM5", "CCCma (Canada)", "2.8° × 2.8°", "1°", "r1i1p1f1", "tas, pr, sfcWind, hurs, rsds, tos, sos, zos"],
            ["MPI-ESM1-2-HR", "MPI-M (Germany)", "0.94° × 0.94°", "0.4°", "r1i1p1f1", "tas, pr, sfcWind, hurs, rsds, tos, sos, zos"],
            ["NorESM2-MM", "NCC (Norway)", "1.25° × 0.94°", "1°", "r1i1p1f1", "tas, pr, sfcWind, hurs, rsds, tos, sos, zos"],
            ["EC-Earth3", "EC-Earth Consortium (Europe)", "0.7° × 0.7°", "1°", "r1i1p1f1", "tas, pr, sfcWind, hurs, rsds, tos, sos, zos"]
        ]
    },

    "Table_S15": {
        "title": "Table S15. Monthly seasonal demand factors σ_m (normalized to an annual mean of 1)",
        "columns": ["Month", "Seasonal factor σ_m", "Month (col 2)", "Seasonal factor σ_m (col 2)"],
        "rows": [
            ["January", "0.92", "July", "1.08"],
            ["February", "0.94", "August", "1.06"],
            ["March", "0.97", "September", "1.04"],
            ["April", "1.01", "October", "1.00"],
            ["May", "1.05", "November", "0.96"],
            ["June", "1.09", "December", "0.93"]
        ]
    },

    "Table_S16": {
        "title": "Table S16. PIROS training configuration, safeguards and accuracy",
        "columns": ["Item", "Value"],
        "rows": [
            ["Data source", "Reference RO model (Section 4.2.1 of the main text)"],
            ["Sampling", "Latin hypercube over operating envelope (12 000 samples) + 2 400 site climate samples"],
            ["Input ranges", "Feed temp 15–35 °C; feed salinity 30–45 g L⁻¹; feed pressure 40–70 bar; recovery 30–50 %"],
            ["Split (training / validation / test)", "70 / 15 / 15 %"],
            ["Held-out sites", "Kochi, Kolkata"],
            ["Architecture", "4 hidden layers × 128 neurons, ReLU"],
            ["Optimizer", "Adam, learning rate 1 × 10⁻³, early stopping (patience 25 epochs)"],
            ["Physics-loss weight λphys", "0.15 (Table 5 of the main text)"],
            ["Ensemble size M; uncertainty factor κ", "5; 1.5"],
            ["Out-of-domain test", "Mean distance to k = 10 nearest training samples above 95th percentile"],
            ["Drift monitor", "Rolling 30-day MAPE above 3.5 % or one-sided CUSUM alarm"],
            ["MAPE of SEC: random test / held-out sites", "0.75 % / 1.1 %"],
            ["MAPE of permeate flow: random test / held-out sites", "0.82 % / 1.3 %"],
            ["Visited operating points within the training domain", "97.2 %"],
            ["Maximum Kolmogorov–Smirnov distance (visited vs. training)", "0.11"]
        ]
    },

    "Table_S17": {
        "title": "Table S17. Effect of surrogate error, extrapolation and drift on D-CWEFP (differences relative to unperturbed surrogate)",
        "columns": ["Perturbation", "Decisions changed (%)", "Δ Reliability (pp)", "Δ True SEC (%)", "Δ Constraint violations (%)"],
        "rows": [
            ["SEC bias +5 % / −5 %", "4.8 / 3.9", "−0.4 / +0.3", "+4.7 / −4.9", "+1.2 / −0.8"],
            ["SEC bias +10 % / −10 %", "9.7 / 8.1", "−0.9 / +0.6", "+9.4 / −9.6", "+2.7 / −1.9"],
            ["Permeate-flow bias +5 % / −5 %", "11.4 / 9.2", "−1.8 / +1.1", "+1.3 / −0.9", "+4.6 / −2.4"],
            ["Random noise 2 % / 5 % (SEC and permeate flow)", "6.3 / 14.8", "−0.5 / −1.4", "+0.8 / +2.1", "+1.9 / +5.3"],
            ["SSP5-8.5 end-century, out-of-domain: no fallback / with fallback", "18.6 / 2.1", "−2.7 / −0.4", "+6.8 / +0.9", "+7.4 / +1.1"],
            ["Membrane drift over 3 years: no recalibration / drift-triggered", "22.4 / 3.8", "−3.1 / −0.3", "+8.2 / +0.7", "+9.1 / +1.4"]
        ]
    },

    "Table_S18": {
        "title": "Table S18. Physical meaning of the D-CWEFP quantities",
        "columns": ["Quantity", "Eq.", "Built from (physical variables)", "Units or scale", "Engineering reading"],
        "rows": [
            ["State zt", "(1)–(3)", "Climate, ocean, demand and plant states (d = 18; Table 5)", "Standardized; back-transformable to °C, g L⁻¹, W m⁻², m s⁻¹, m³, %", "Current climate and plant condition"],
            ["GVAR coefficient", "(5)", "Lagged covariation of the states", "Response per standard deviation; convertible to physical units (e.g. m³ per °C)", "One-step transfer between variables"],
            ["NCPM", "(15)", "Dynamic multipliers on deficit, storage and state-of-charge deviations", "Dimensionless gain", "Cumulative vulnerability per unit disturbance"],
            ["ΔNCPM", "(27)", "Post-action state versus nominal action", "Dimensionless", "Reduction in vulnerability due to a decision"],
            ["CWECI", "(22)–(23)", "Cross-subsystem blocks of St, Mt and Gt", "0–1", "Strength of climate–water–energy coupling"],
            ["PIROS outputs", "(19)–(21)", "Feed temperature, salinity, pressure and recovery", "kWh m⁻³; m³ h⁻¹", "SEC and permeate production"],
            ["Actions at", "(24)–(25)", "RO production target, battery charge/discharge limits, storage target", "m³ day⁻¹; kW; m³", "Daily set-points passed to the plant controllers"]
        ]
    },

    "Table_S19": {
        "title": "Table S19. Comparison of D-CWEFP with physical-variable controllers (seven-site mean ± 95 % CI)",
        "columns": ["Controller", "Reliability, nominal (%)", "Reliability, compound events (%)", "SEC (kWh m⁻³)", "Recovery time (h)"],
        "rows": [
            ["Rule-based (tank-level and SOC thresholds)", "93.8 ± 0.7", "87.2 ± 1.1", "3.29 ± 0.09", "7.9 ± 0.9"],
            ["MPC on physical balances ([7]-day horizon)", "95.1 ± 0.6", "89.7 ± 0.9", "3.19 ± 0.08", "6.2 ± 0.7"],
            ["D-CWEFP-Phys (raw physical inputs)", "95.3 ± 0.6", "90.4 ± 0.8", "3.17 ± 0.08", "5.9 ± 0.7"],
            ["D-CWEFP", "96.4 ± 0.5", "94.5 ± 0.6", "3.12 ± 0.07", "4.8 ± 0.6"]
        ]
    },

    "Table_S20": {
        "title": "Table S20. Validation status of the components of the simulation study",
        "columns": ["Component", "Source or model", "Validated against", "Level of validation"],
        "rows": [
            ["Climate and ocean inputs", "NASA POWER, GLORYS12V1, CMIP6 (quantile delta mapping)", "Observations and reanalysis", "Data-based"],
            ["Reference RO model", "Element-by-element solution-diffusion model (Eqs. (19)–(20), (30))", "DuPont WAVE / published plant data", "Model-verified (1.8 % permeate flow, 2.1 % SEC)"],
            ["PIROS", "Physics-regularized surrogate (Eq. (21))", "Reference RO model, including held-out sites", "Model-validated (SEC MAPE 0.75 %)"],
            ["PV, wind and battery", "Standard models (Eqs. (S1)–(S5))", "Manufacturer specifications", "Literature-based; not plant-calibrated"],
            ["Tank, pumps and demand", "Eqs. (S6)–(S8) and (31)", "Census 2011, SSP projections, literature elasticities", "Literature-based; not plant-calibrated"],
            ["Closed-loop controller", "D-CWEFP", "Simulation only", "Not field-validated"]
        ]
    }
}
