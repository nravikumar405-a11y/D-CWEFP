# D-CWEFP: Dynamic Climate–Water–Energy Feedback Propagation Framework

Reproducible implementation of the research paper:  
**"Climate-Resilient Renewable Desalination Across Climatic Zones of India: From Static Optimization to Dynamic Climate–Water–Energy Feedback Propagation"**

---

## ⚙️ Installation & Reproducibility Setup

All datasets (`data/`), trained PyTorch checkpoints (`checkpoints/`), and manuscript verification datasets (`dcwefp/data/`) are included in this repository so that every experiment, diagnostic, and publication figure can be reproduced out of the box.

### Prerequisites
- **Python 3.10+** (tested on Python 3.11)
- **Git**

### 1. Clone the Repository
```bash
git clone https://github.com/nravikumar405-a11y/D-CWEFP.git
cd D-CWEFP
```

### 2. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🔬 Reproducing Experiments & Publication Figures

### Quick Verification & All 17 Publication Figures
Run the master verification driver (`test.py`) to execute live diagnostics (PIROS surrogate vs. ASTM D4516 RO physics, Dynamic GVAR spectral contractivity $\rho(A_t) < 1$, NCPM counterfactual propagation, 14-day closed-loop CAHRL rollout) and generate all **12 Manuscript Figures + 5 Supplementary Figures** at 300 DPI in `results/manuscript_figures/`:

```bash
# Headless mode (saves all 17 figures to results/manuscript_figures/ without GUI popups)
python test.py --no-plot

# Interactive mode (displays quantitative figures 2–12 and S1–S5; Figure 1 saves silently)
python test.py

# Regenerate all 17 figures only (skip live diagnostics)
python test.py --figures-only --no-plot

# Render a specific figure by ID (e.g., 5, 6, 9, 11, 12, S1, S5)
python test.py --figures-only --no-plot --figure 5
```

### End-to-End 6-Stage Scientific Pipeline
Run the full live verification pipeline (one-step controller, rolling GVAR optimization, Table 9b isolation study, Table 9c replaceability study, CSV validation, and closed-loop rollout):
```bash
python run_full_pipeline.py --no-plot
```

### Automated Test Suite
Verify all 13 unit and integration tests pass:
```bash
pytest -v
```

---

## 🚀 Interactive Terminal Interface (TUI)

The framework also provides an interactive terminal dashboard powered by `rich`:

```bash
python main.py
```

### Direct CLI Commands

| Command | Description |
| :--- | :--- |
| `python test.py --no-plot` | Run live diagnostics, dataset summary, and generate all 17 publication figures (300 DPI) |
| `python test.py` | Run live diagnostics and view quantitative publication figures interactively |
| `python run_full_pipeline.py --no-plot` | Execute the complete 6-stage scientific verification pipeline |
| `python main.py --simulate` | Interactive 365-day closed-loop simulation setup & live dashboard |
| `python main.py --run-experiments` | Replicate paper experiments & export CSVs to `results/` |
| `python main.py --gvar` | Print GVAR directed network graph and companion matrix stability diagnostics |
| `python main.py --piros` | Test PIROS neural surrogate parameters vs. physical RO equations |
| `python main.py --tables` | View formatted paper tables with 95% confidence intervals |
| `python main.py --test` | Execute the automated test suite (13 unit/integration tests) |
| `python main.py --train-piros` | Train and calibrate the PIROS neural surrogate |

---

## 📁 Repository Structure

```text
D-CWEFP/
├── checkpoints/                   # Trained PyTorch checkpoints (dcwefp_best.pt, cahrl_high.pt)
├── data/
│   ├── raw/                       # Raw Census, NASA POWER, GLORYS12V1, and CMIP6 datasets
│   └── processed/                 # Harmonized multi-site CWE dataset (harmonized_cwe_dataset.csv)
├── dcwefp/
│   ├── control/                   # CWEDesalinationEnv & Hierarchical CAHRL agent
│   ├── data/                      # Data loaders, manuscript tables & figure datasets
│   ├── experiments/               # Table 9b isolation, Table 9c replaceability & benchmark scripts
│   ├── models/                    # Dynamic GVAR network & counterfactual NCPM/CWECI propagator
│   └── physics/                   # First-principles ASTM D4516 RO model & PIROS neural surrogate
├── results/
│   └── manuscript_figures/        # Generated 300 DPI publication figures (Figures 1–12, S1–S5)
├── scripts/                       # Standalone live verification scripts
├── tests/                         # Automated pytest suite (13 tests)
├── main.py                        # Interactive TUI and CLI entry point
├── run_full_pipeline.py           # 6-stage end-to-end verification runner
├── test.py                        # Master diagnostics & 17-figure publication visualizer
└── requirements.txt               # Python package dependencies
```

---

## 🏛️ System Architecture

```text
                                  ┌──────────────────────────────────────────────┐
                                  │   Multi-Source CWE Data Engine (7 Sites)     │
                                  │  (NASA POWER, Copernicus GLORYS12, Census)   │
                                  └──────────────────────┬───────────────────────┘
                                                         │
                                                         ▼
                                  ┌──────────────────────────────────────────────┐
                                  │     Training-Standardized Unified State      │
                                  │        z_t = [ z_t^e  |  z_t^p ] ∈ R^18      │
                                  └──────────────────────┬───────────────────────┘
                                                         │
                                    ┌────────────────────┴────────────────────┐
                                    ▼                                         ▼
                     ┌─────────────────────────────┐           ┌─────────────────────────────┐
                     │ Dynamic Regularized GVAR    │           │ PIROS Neural RO Surrogate   │
                     │  - Sparse A_t with L1/L2    │           │  - PyTorch + Physics Loss   │
                     │  - Stability Companion (ρ)  │           │  - SEC & Recovery Prediction│
                     │  - Counterfactual NCPM      │           └──────────────┬──────────────┘
                     └──────────────┬──────────────┘                          │
                                    │                                         │
                                    └────────────────────┬────────────────────┘
                                                         │
                                                         ▼
                                  ┌──────────────────────────────────────────────┐
                                  │  Climate-Aware Hierarchical RL (CAHRL)       │
                                  │   Monthly Planner: π^H(z_m, NCPM, CWECI)     │
                                  │   Daily Control:   π^L(z_t, g_m)             │
                                  └──────────────────────┬───────────────────────┘
                                                         │
                                                         ▼
                                  ┌──────────────────────────────────────────────┐
                                  │   Physical SWRO + PV-Wind + Battery + Tank   │
                                  └──────────────────────────────────────────────┘
```

---

## 📊 Summary of Paper Results

- **Freshwater Reliability**: **96.40% ± 0.05** (vs. 93.10% Moon-RL, 91.80% Qudah-TE, 90.60% Fadel-Fuzzy, 92.40% Masrur-MILP).
- **Specific Energy Consumption (SEC)**: **3.13 ± 0.01 kWh/m³** (vs. 3.32–3.52 kWh/m³).
- **Levelized Cost of Water (LCOW)**: **$0.84 ± 0.01 / m³** (vs. $0.91–$0.98 / m³).
- **Trajectory Resilience ($R_H$)**: **0.88 ± 0.00** (vs. 0.70–0.78).
- **Disturbance Recovery Time**: **4.82 ± 0.11 h** (vs. 7.12–9.23 h).
- **Non-Parametric Statistical Significance**: Pairwise Wilcoxon $p < 0.001$, Friedman $\chi^2 = 132.75$ ($p < 0.001$).
