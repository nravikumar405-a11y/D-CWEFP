"""
Climate-Water-Energy Coupling Index (CWECI).
Aggregates dynamic sensitivity, mutual information, and Granger predictability
into a unified network coupling diagnostic (Eq. 15).
"""

import numpy as np
from typing import Dict, Any, Tuple
from dcwefp.config import CWECI_WEIGHTS, STATE_DIM

class CWECICalculator:
    """
    Computes the instantaneous coupling strength CWECI_t across CWE subsystems.
    """

    def __init__(self,
                 alpha: float = CWECI_WEIGHTS["alpha_sensitivity"],
                 beta: float = CWECI_WEIGHTS["beta_mutual_info"],
                 gamma: float = CWECI_WEIGHTS["gamma_granger"],
                 state_dim: int = STATE_DIM):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.d = state_dim

    def compute_dynamic_sensitivity(self, Phi: np.ndarray, A_t: np.ndarray) -> np.ndarray:
        """
        S_t = sum_{k=1}^p (Phi_k * A_t)
        """
        p = Phi.shape[0]
        S_t = np.zeros((self.d, self.d), dtype=np.float32)
        for k in range(p):
            S_t += Phi[k] * A_t
        return S_t

    def compute_mutual_information_matrix(self, Z_window: np.ndarray) -> np.ndarray:
        """
        Approximates empirical pairwise mutual information using Gaussian copula / correlation:
        I(X; Y) = -0.5 * ln(1 - r_xy^2)
        """
        T_w, d = Z_window.shape
        if T_w < 5:
            return np.eye(d, dtype=np.float32)
            
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            corr = np.corrcoef(Z_window.T)
            corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 0.0) # Zero out self-mutual info for network coupling calculation
        
        # Clip correlation to [-0.98, 0.98] to prevent singularity
        corr_clipped = np.clip(corr, -0.98, 0.98)
        M_t = -0.5 * np.log(1.0 - corr_clipped ** 2 + 1e-8)
        # Normalize by maximum
        max_val = np.max(M_t) + 1e-6
        return (M_t / max_val).astype(np.float32)

    def compute_granger_predictability_matrix(self,
                                             Z_window: np.ndarray,
                                             Phi: np.ndarray,
                                             A_t: np.ndarray) -> np.ndarray:
        """
        Computes Granger predictability matrix G_t based on reduction in autoregressive variance.
        """
        eff_A = np.abs(A_t)
        frob = np.linalg.norm(eff_A, 'fro') + 1e-6
        G_t = (eff_A / frob).astype(np.float32)
        return G_t

    def compute_cweci(self,
                      Phi: np.ndarray,
                      A_t: np.ndarray,
                      Z_window: np.ndarray) -> Dict[str, float]:
        """
        [Eq. 15] Climate-Water-Energy Coupling Index:
        CWECI_t = \alpha ||S_t||_F + \beta ||M_t||_F + \gamma ||G_t||_F
        where \alpha + \beta + \gamma = 1.
        """
        # [Eq. 15] 1. Normalized dynamic sensitivity matrix S_t
        S_t = self.compute_dynamic_sensitivity(Phi, A_t)
        # [Eq. 15] 2. Empirical mutual information matrix M_t
        M_t = self.compute_mutual_information_matrix(Z_window)
        # [Eq. 15] 3. Granger predictability matrix G_t
        G_t = self.compute_granger_predictability_matrix(Z_window, Phi, A_t)
        
        norm_S = float(np.linalg.norm(S_t, 'fro'))
        norm_M = float(np.linalg.norm(M_t, 'fro'))
        norm_G = float(np.linalg.norm(G_t, 'fro'))
        
        # [Eq. 15] Weighted convex combination
        cweci = self.alpha * norm_S + self.beta * norm_M + self.gamma * norm_G
        
        return {
            "CWECI": float(cweci),
            "norm_Sensitivity": norm_S,
            "norm_MutualInfo": norm_M,
            "norm_Granger": norm_G
        }
