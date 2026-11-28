"""
Baseline 1: Moon et al. (2026) - PPO-Based Adaptive RO Control.
Flat (non-hierarchical) Proximal Policy Optimization without explicit
propagation-aware state/reward mechanisms.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from typing import Dict, Any, Tuple, Optional
from dcwefp.config import STATE_DIM, ACTION_DIM_LOW
from dcwefp.control.cahrl_agent import ActorCriticNetwork

class MoonPPOAgent:
    """
    Standard Flat PPO baseline controller without dynamic propagation feedback.
    """

    def __init__(self,
                 state_dim: int = STATE_DIM,
                 action_dim: int = ACTION_DIM_LOW,
                 lr: float = 3e-4,
                 clip_eps: float = 0.20,
                 device: str = "cpu"):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.clip_eps = clip_eps
        self.network = ActorCriticNetwork(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)

    def select_action(self,
                      state: np.ndarray,
                      deterministic: bool = False) -> Tuple[np.ndarray, float, float]:
        """Direct policy forward pass on system state."""
        s_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            dist, val = self.network(s_tensor)
            if deterministic:
                action = dist.mean
            else:
                action = dist.sample()
            act_clamped = torch.clamp(action, 0.0, 1.0)
            log_prob = dist.log_prob(act_clamped).sum(dim=-1)
            
        return act_clamped.cpu().numpy()[0], float(log_prob.item()), float(val.item())

    def train_step(self,
                   states: np.ndarray,
                   actions: np.ndarray,
                   old_log_probs: np.ndarray,
                   returns: np.ndarray,
                   advantages: np.ndarray,
                   epochs: int = 4,
                   batch_size: int = 32):
        """PPO update on trajectory batch."""
        s_t = torch.tensor(states, dtype=torch.float32, device=self.device)
        a_t = torch.tensor(actions, dtype=torch.float32, device=self.device)
        old_lp_t = torch.tensor(old_log_probs, dtype=torch.float32, device=self.device)
        ret_t = torch.tensor(returns, dtype=torch.float32, device=self.device).unsqueeze(1)
        adv_t = torch.tensor(advantages, dtype=torch.float32, device=self.device).unsqueeze(1)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        
        dataset = torch.utils.data.TensorDataset(s_t, a_t, old_lp_t, ret_t, adv_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        for _ in range(epochs):
            for b_s, b_a, b_old_lp, b_ret, b_adv in loader:
                self.optimizer.zero_grad()
                dist, val = self.network(b_s)
                new_lp = dist.log_prob(b_a).sum(dim=-1)
                
                ratio = torch.exp(new_lp - b_old_lp)
                surr1 = ratio * b_adv.squeeze(1)
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * b_adv.squeeze(1)
                policy_loss = -torch.min(surr1, surr2).mean()
                val_loss = nn.functional.mse_loss(val, b_ret)
                entropy_loss = -dist.entropy().sum(dim=-1).mean()
                
                loss = policy_loss + 0.5 * val_loss + 0.01 * entropy_loss
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()
