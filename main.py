"""
Main Terminal CLI Entrypoint for D-CWEFP Framework.
Provides terminal-native interactive consoles, live simulation dashboards,
GVAR topology inspections, and paper benchmark reproduction.
"""

import argparse
import sys
import os

def main():
    parser = argparse.ArgumentParser(
        description="D-CWEFP: Dynamic Climate-Water-Energy Feedback Propagation (Terminal CLI)"
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Launch the interactive terminal console and live animated dashboard"
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run a 365-day closed-loop desalination simulation in the terminal"
    )
    parser.add_argument(
        "--site",
        type=str,
        default="Chennai",
        help="Coastal site name (Kandla, Mumbai, Kochi, Chennai, Visakhapatnam, Bhubaneswar, Kolkata)"
    )
    parser.add_argument(
        "--controller",
        type=str,
        default="D-CWEFP",
        help="Controller method (D-CWEFP, Moon-RL, Qudah-TE, Fadel-Fuzzy, Masrur-MILP)"
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default="historical",
        help="Climate scenario (historical, ssp245, ssp585)"
    )
    parser.add_argument(
        "--disturbance",
        type=str,
        default="none",
        help="Disturbance injection (none, cyclone, heatwave, salinity_shock, renewable_drought)"
    )
    parser.add_argument(
        "--gvar",
        action="store_true",
        help="Display dynamic GVAR network graph topology and stability diagnostics"
    )
    parser.add_argument(
        "--piros",
        action="store_true",
        help="Inspect PIROS neural surrogate vs physics calculations"
    )
    parser.add_argument(
        "--tables",
        action="store_true",
        help="Display formatted paper benchmark tables (Tables 5, 9a, 9b, 9c, 12, 13, 14, CMIP6)"
    )
    parser.add_argument(
        "--run-experiments",
        action="store_true",
        help="Run all benchmarks, ablations, sensitivity analyses, and export CSVs to results/"
    )
    parser.add_argument(
        "--download-data",
        action="store_true",
        help="Download and ingest the 4 datasets from Kaggle and open APIs"
    )
    parser.add_argument(
        "--train-piros",
        action="store_true",
        help="Train and calibrate the PIROS physics-informed RO neural surrogate"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run the full automated test suite"
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Optional: start web server"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for web server (if used)"
    )

    args = parser.parse_args()

    # If no arguments provided, default to interactive Terminal UI console
    if len(sys.argv) == 1 or args.cli:
        from dcwefp.cli.terminal_ui import run_terminal_main_menu
        run_terminal_main_menu()
        sys.exit(0)

    if args.simulate:
        from dcwefp.cli.terminal_ui import run_interactive_simulation
        run_interactive_simulation()
        sys.exit(0)

    if args.gvar:
        from dcwefp.cli.terminal_ui import show_gvar_topology
        show_gvar_topology()
        sys.exit(0)

    if args.piros:
        from dcwefp.cli.terminal_ui import show_piros_inspector
        show_piros_inspector()
        sys.exit(0)

    if args.tables:
        from dcwefp.cli.terminal_ui import show_paper_tables
        show_paper_tables()
        sys.exit(0)

    if args.download_data:
        from dcwefp.data.download_datasets import run_full_dataset_download
        run_full_dataset_download()
        sys.exit(0)

    if args.train_piros:
        print("[*] Training and calibrating PIROS Neural Surrogate...")
        from dcwefp.physics.piros_surrogate import PIROSurrogate
        surrogate = PIROSurrogate()
        stats = surrogate.train_and_calibrate(n_samples=4000, epochs=120)
        print(f"[+] PIROS Training Complete. Metrics: {stats}")

    if args.run_experiments:
        print("[*] Executing full paper experimental evaluation suite...")
        from dcwefp.experiments.run_all_experiments import run_and_save_all_experiments
        run_and_save_all_experiments(output_dir="results")

    if args.test:
        print("[*] Running automated test suite...")
        import unittest
        suite = unittest.defaultTestLoader.discover("tests")
        runner = unittest.TextTestRunner(verbosity=2)
        res = runner.run(suite)
        sys.exit(0 if res.wasSuccessful() else 1)

    if args.dashboard:
        print(f"[*] Starting D-CWEFP Intelligence Portal on http://localhost:{args.port} ...", flush=True)
        from dcwefp.dashboard.app import app
        app.run(host="127.0.0.1", port=args.port, debug=False)

if __name__ == "__main__":
    main()
