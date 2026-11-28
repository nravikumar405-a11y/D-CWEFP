"""
Counterfactual Disturbance Analysis & Normalized Counterfactual Propagation Metric (NCPM).
Constructs matched baseline and disturbed trajectories under a common reference control sequence
to quantify cumulative disturbance propagation (Eq. 8, 9, 10, 11).
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from dcwefp.config import STATE_DIM, GVAR_HORIZON_H
from dcwefp.models.gvar import DynamicGVAR

class CounterfactualPropagator:
    """
    Simulates counterfactual trajectory rollouts and computes CPM, NCPM, and DAR.
    """

    def __init__(self,
                 gvar_model: DynamicGVAR,
                 horizon_H: int = GVAR_HORIZON_H,
                 state_dim: int = STATE_DIM):
        self.gvar = gvar_model
        self.H = horizon_H
        self.d = state_dim
        
        # State importance weighting matrix Omega (tr(Omega) = 1)
        # Give higher weight to water storage, battery SOC, and SEC
        omega_diag = np.ones(self.d, dtype=np.float32)
        # Endogenous indices 8..13 (water, battery, REU, Pop, Yrec, SEC)
        omega_diag[8] = 3.0 # Water storage
        omega_diag[9] = 2.0 # Battery SOC
        omega_diag[13] = 2.5 # SEC
        self.Omega = np.diag(omega_diag / np.sum(omega_diag))
        self.Omega_sqrt = np.sqrt(self.Omega)
        
        # Temporal weights w_h (normalized)
        decay = 0.92
        raw_weights = np.array([decay ** h for h in range(1, self.H + 1)], dtype=np.float32)
        self.weights = raw_weights / np.sum(raw_weights)

    def rollout_trajectories(self,
                             initial_history: np.ndarray,
                             disturbance_delta: np.ndarray,
                             u_ref: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        [Eq. 8, 9] Rolls out matched baseline (no disturbance) and disturbed trajectories
        under a common reference control sequence u_ref:
        [Eq. 8] z_{t+h}^base = f(z_{t+h-1}^base, u_{t+h}^ref, 0)
        [Eq. 9] z_{t+h}^dist = f(z_{t+h-1}^dist, u_{t+h}^ref, \delta_{t+h})
        """
        if u_ref is None:
            u_ref = np.zeros(4, dtype=np.float32)
            
        hist_base = [z.copy() for z in initial_history]
        hist_dist = [z.copy() for z in initial_history]
        
        traj_base = []
        traj_dist = []
        
        for h in range(self.H):
            # [Eq. 8] Undisturbed matched baseline step (\delta = 0)
            z_base_next = self.gvar.predict_next(np.array(hist_base), u=u_ref, delta=None)
            traj_base.append(z_base_next)
            hist_base.append(z_base_next)
            
            # [Eq. 9] Disturbed trajectory with shock perturbation (\delta > 0)
            delta_h = disturbance_delta if h == 0 else disturbance_delta * (0.8 ** h)
            z_dist_next = self.gvar.predict_next(np.array(hist_dist), u=u_ref, delta=delta_h)
            traj_dist.append(z_dist_next)
            hist_dist.append(z_dist_next)
            
        return np.array(traj_base), np.array(traj_dist)

    def compute_ncpm(self,
                     initial_history: np.ndarray,
                     disturbance_delta: np.ndarray,
                     u_ref: Optional[np.ndarray] = None,
                     epsilon: float = 1e-5) -> Dict[str, float]:
        """
        [Eq. 10] CPM(\delta) = \sum_{h=1}^H w_h || \Omega^{1/2} (z_{t+h}^dist - z_{t+h}^base) ||_2
        [Eq. 11] NCPM(\delta) = CPM(\delta) / ( ||\delta||_2 + \epsilon )
        """
        traj_base, traj_dist = self.rollout_trajectories(initial_history, disturbance_delta, u_ref)
        
        delta_norm = float(np.linalg.norm(disturbance_delta, ord=2))
        cpm = 0.0
        max_step_dev = 0.0
        
        for h in range(self.H):
            # [Eq. 10] State trajectory deviation weighted by importance matrix Omega
            diff = traj_dist[h] - traj_base[h]
            weighted_diff = self.Omega_sqrt @ diff
            norm_dev = float(np.linalg.norm(weighted_diff, ord=2))
            # [Eq. 10] Temporal weighting sum w_h * || \Omega^{1/2} \Delta z ||_2
            cpm += self.weights[h] * norm_dev
            max_step_dev = max(max_step_dev, norm_dev)
            
        # [Eq. 11] Normalization by disturbance Euclidean norm ||\delta||_2
        ncpm = cpm / (delta_norm + epsilon)
        # Disturbance Amplification Ratio (DAR)
        dar = max_step_dev / (delta_norm + epsilon)
        
        return {
            "CPM": float(cpm),
            "NCPM": float(ncpm),
            "DAR": float(dar),
            "delta_norm": float(delta_norm)
        }
