"""
Unit tests for Dynamic GVAR, Stability Diagnostics, and Counterfactual Propagation.
"""

import unittest
import numpy as np
from dcwefp.models.gvar import DynamicGVAR
from dcwefp.models.stability import compute_companion_matrix, compute_spectral_radius
from dcwefp.models.counterfactual import CounterfactualPropagator
from dcwefp.models.cweci import CWECICalculator
from dcwefp.config import STATE_DIM

class TestGVARAndModels(unittest.TestCase):
    def test_dynamic_gvar_estimation(self):
        gvar = DynamicGVAR(state_dim=STATE_DIM, p_order=2)
        np.random.seed(42)
        Z_synthetic = np.random.randn(30, STATE_DIM).astype(np.float32)
        
        res = gvar.fit_window(Z_synthetic, max_iter=20)
        self.assertGreater(res["iterations"], 0)
        self.assertAlmostEqual(res["A_norm"], 1.0, places=2) # Unit-Frobenius constraint (Eq. 7)
        
        z_next = gvar.predict_next(Z_synthetic[-2:])
        self.assertEqual(z_next.shape, (STATE_DIM,))

    def test_stability_diagnostics(self):
        gvar = DynamicGVAR(state_dim=STATE_DIM, p_order=2)
        rho, is_contr = compute_spectral_radius(gvar.Phi, gvar.A_t)
        self.assertIsInstance(rho, float)
        self.assertGreaterEqual(rho, 0.0)

    def test_counterfactual_propagator(self):
        gvar = DynamicGVAR(state_dim=STATE_DIM, p_order=2)
        prop = CounterfactualPropagator(gvar, horizon_H=10)
        
        hist = np.random.randn(2, STATE_DIM).astype(np.float32)
        delta = np.zeros(STATE_DIM, dtype=np.float32)
        delta[0] = 3.0
        
        res = prop.compute_ncpm(hist, delta)
        self.assertIn("CPM", res)
        self.assertIn("NCPM", res)
        self.assertIn("DAR", res)
        self.assertGreater(res["NCPM"], 0.0)

    def test_cweci_calculator(self):
        gvar = DynamicGVAR(state_dim=STATE_DIM, p_order=2)
        calc = CWECICalculator(state_dim=STATE_DIM)
        Z_win = np.random.randn(20, STATE_DIM).astype(np.float32)
        
        res = calc.compute_cweci(gvar.Phi, gvar.A_t, Z_win)
        self.assertIn("CWECI", res)
        self.assertIn("norm_Sensitivity", res)
        self.assertIn("norm_MutualInfo", res)
        self.assertIn("norm_Granger", res)
        self.assertGreater(res["CWECI"], 0.0)

if __name__ == "__main__":
    unittest.main()
