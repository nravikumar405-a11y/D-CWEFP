"""
Experiments and evaluation module for D-CWEFP.
"""

from dcwefp.experiments.evaluation_metrics import (
    compute_trajectory_resilience,
    compute_recovery_time_hours,
    aggregate_simulation_run,
    format_confidence_interval
)
from dcwefp.experiments.table5_overall import run_table5_experiments
from dcwefp.experiments.table9_ablations import (
    run_table9a_ablations, run_table9b_isolation, run_table9c_replaceability
)
from dcwefp.experiments.table12_sensitivity import run_table12_sensitivity
from dcwefp.experiments.statistical_tests import (
    run_table13_wilcoxon_tests, run_table14_friedman_test
)
from dcwefp.experiments.cmip6_stress_tests import run_cmip6_scenario_benchmarks
from dcwefp.experiments.run_all_experiments import run_and_save_all_experiments

__all__ = [
    "compute_trajectory_resilience",
    "compute_recovery_time_hours",
    "aggregate_simulation_run",
    "format_confidence_interval",
    "run_table5_experiments",
    "run_table9a_ablations",
    "run_table9b_isolation",
    "run_table9c_replaceability",
    "run_table12_sensitivity",
    "run_table13_wilcoxon_tests",
    "run_table14_friedman_test",
    "run_cmip6_scenario_benchmarks",
    "run_and_save_all_experiments"
]
