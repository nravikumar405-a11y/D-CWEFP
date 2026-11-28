"""
Local Stability Diagnostics for Dynamic GVAR.
Constructs the companion matrix of the linearized transition and computes
its spectral radius rho. A value rho < 1 indicates local contractivity.
"""

import numpy as np
from typing import Dict, Any, Tuple

def compute_companion_matrix(Phi: np.ndarray, A_t: np.ndarray) -> np.ndarray:
    """
    [Section 3.11] Constructs 28x28 companion transition matrix F_t of order p for state dimension d:
    F_t = [ [Phi_1 * A_t, Phi_2 * A_t, ..., Phi_p * A_t],
            [    I_d    ,      0     , ...,      0     ],
            [     0     ,     I_d    , ...,      0     ] ]
    """
    p, d, _ = Phi.shape
    comp_dim = p * d
    F = np.zeros((comp_dim, comp_dim), dtype=np.float32)
    
    # [Section 3.11] Top block row: effective transition matrices Phi_k \odot A_t
    for k in range(p):
        F[0:d, k*d:(k+1)*d] = Phi[k] * A_t
        
    # [Section 3.11] Lower identity sub-blocks I_{(p-1)d}
    if p > 1:
        F[d:comp_dim, 0:(p-1)*d] = np.eye((p - 1) * d, dtype=np.float32)
        
    return F

def compute_spectral_radius(Phi: np.ndarray, A_t: np.ndarray) -> Tuple[float, bool]:
    """
    [Section 3.11] Local Stability Diagnostics:
    Computes spectral radius \rho(A_t) = \max_i |\lambda_i(F_t)|.
    A value \rho < 1.0 indicates local contractivity of the fixed-window GVAR approximation.
    Returns (rho, is_contractive).
    """
    F = compute_companion_matrix(Phi, A_t)
    eigenvalues = np.linalg.eigvals(F)
    spectral_radius = float(np.max(np.abs(eigenvalues)))
    is_contractive = bool(spectral_radius < 1.0)
    return spectral_radius, is_contractive

def compute_trajectory_resilience(D_S: float, D_E: float, D_W: float,
                                  weights: Tuple[float, float, float] = (0.40, 0.30, 0.30)) -> float:
    """
    [Eq. 20] Trajectory-Level Resilience Assessment Score:
    R_H = 1 - \sum_{k \in \{S, E, W\}} \omega_k D_k
    where \sum \omega_k = 1, and D_S, D_E, D_W are normalized service, energy, and water degradations.
    """
    omega_S, omega_E, omega_W = weights
    degradation = omega_S * D_S + omega_E * D_E + omega_W * D_W
    R_H = float(np.clip(1.0 - degradation, 0.0, 1.0))
    return R_H

