"""
Unit tests for PIROS Neural Surrogate.
"""

import unittest
import torch
import numpy as np
from dcwefp.physics.piros_surrogate import PIROSurrogate, PIROSNetwork

class TestPIROSSurrogate(unittest.TestCase):
    def test_piros_network_forward(self):
        net = PIROSNetwork()
        x = torch.randn(4, 5)
        out = net(x)
        self.assertEqual(out.shape, (4, 4))


    def test_piros_surrogate_accuracy(self):
        surrogate = PIROSurrogate()
        pred = surrogate.predict(
            delta_P_bar=58.0,
            Q_feed_m3_h=80.0,
            salinity_ppt=35.0,
            temp_c=28.0,
            fouling=0.95
        )
        self.assertIn("Q_permeate_m3_h", pred)
        self.assertIn("recovery_ratio", pred)
        self.assertIn("SEC_kwh_m3", pred)
        self.assertIn("permeate_tds_ppm", pred)
        self.assertTrue(20.0 <= pred["Q_permeate_m3_h"] <= 50.0)
        self.assertTrue(0.25 <= pred["recovery_ratio"] <= 0.55)
        self.assertTrue(2.0 <= pred["SEC_kwh_m3"] <= 4.5)

if __name__ == "__main__":
    unittest.main()
