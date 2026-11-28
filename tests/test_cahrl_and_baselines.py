"""
Unit tests for CAHRL Hierarchical Controller and the Four Baselines.
"""

import unittest
import numpy as np
from dcwefp.control.env import CWEDesalinationEnv
from dcwefp.control.cahrl_agent import CAHRLAgent
from dcwefp.baselines.moon_ppo import MoonPPOAgent
from dcwefp.baselines.qudah_techno_econ import QudahTechnoEconomicBaseline
from dcwefp.baselines.fadel_fuzzy import FadelFuzzyController
from dcwefp.baselines.masrur_milp import MasrurMILPBaseline
from dcwefp.config import STATE_DIM, ACTION_DIM_LOW, ACTION_DIM_HIGH

class TestCAHRLAndBaselines(unittest.TestCase):
    def test_cahrl_agent_action(self):
        agent = CAHRLAgent()
        state = np.random.randn(STATE_DIM).astype(np.float32)
        
        # Monthly goal
        goal, logp_h, val_h = agent.select_monthly_goal(state, ncpm=0.75, cweci=0.52)
        self.assertEqual(goal.shape, (ACTION_DIM_HIGH,))
        self.assertTrue((goal >= 0.0).all() and (goal <= 1.0).all())
        
        # Daily action
        act, logp_l, val_l = agent.select_daily_action(state, goal)
        self.assertEqual(act.shape, (ACTION_DIM_LOW,))
        self.assertTrue((act >= 0.0).all() and (act <= 1.0).all())

    def test_baselines_execution(self):
        state = np.random.randn(STATE_DIM).astype(np.float32)
        state[8] = 0.60 # water storage
        state[9] = 0.65 # battery soc
        state[2] = 1.0  # solar
        state[3] = 1.0  # wind
        
        # 1. Moon PPO
        moon = MoonPPOAgent()
        act_moon, _, _ = moon.select_action(state)
        self.assertEqual(act_moon.shape, (ACTION_DIM_LOW,))
        
        # 2. Qudah TE
        qudah = QudahTechnoEconomicBaseline()
        act_qudah = qudah.select_action(state)
        self.assertEqual(act_qudah.shape, (ACTION_DIM_LOW,))
        
        # 3. Fadel Fuzzy
        fadel = FadelFuzzyController()
        act_fadel = fadel.select_action(state)
        self.assertEqual(act_fadel.shape, (ACTION_DIM_LOW,))
        
        # 4. Masrur MILP
        masrur = MasrurMILPBaseline()
        act_masrur = masrur.select_action(state)
        self.assertEqual(act_masrur.shape, (ACTION_DIM_LOW,))

    def test_environment_step(self):
        env = CWEDesalinationEnv(site_name="Chennai", seed=42)
        s0 = env.reset()
        self.assertEqual(s0.shape, (STATE_DIM,))
        
        dummy_act = np.array([0.5, 0.5, 0.5, 0.1], dtype=np.float32)
        s1, r, done, info = env.step(dummy_act)
        
        self.assertEqual(s1.shape, (STATE_DIM,))
        self.assertIsInstance(r, float)
        self.assertIn("freshwater_reliability", info)
        self.assertIn("SEC_kwh_m3", info)
        self.assertIn("NCPM", info)

if __name__ == "__main__":
    unittest.main()
