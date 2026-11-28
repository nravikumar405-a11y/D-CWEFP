"""
CAHRL: Climate-Aware Hierarchical Reinforcement Learning Agent.
Implements a two-time-scale PPO hierarchical controller:
- High-level policy pi^H(z_m, NCPM_m, CWECI_m) -> g_m (Monthly strategic targets)
- Low-level policy pi^L(z_t, g_m) -> a_t (Daily operational setpoints)
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
from typing import Dict, Any, Tuple, Optional, List
from dcwefp.config import (
    STATE_DIM, ACTION_DIM_LOW, ACTION_DIM_HIGH
)

class ActorCriticNetwork(nn.Module):
    """Gaussian Actor-Critic Network for continuous action spaces."""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super().__init__()
        # Actor
        self.actor_fc1 = nn.Linear(state_dim, hidden_dim)
        self.actor_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(1, action_dim) - 0.5)
        
        # Critic
        self.critic_fc1 = nn.Linear(state_dim, hidden_dim)
        self.critic_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.critic_val = nn.Linear(hidden_dim, 1)
        
        self.act = nn.Tanh()

    def forward(self, state: torch.Tensor) -> Tuple[Normal, torch.Tensor]:
        # Actor forward
        ha = self.act(self.actor_fc1(state))
        ha = self.act(self.actor_fc2(ha))
        mean = torch.sigmoid(self.actor_mean(ha)) # Actions/goals bounded in [0, 1]
        std = torch.exp(torch.clamp(self.actor_log_std, -2.0, 0.5))
        dist = Normal(mean, std)
        
        # Critic forward
        hc = self.act(self.critic_fc1(state))
        hc = self.act(self.critic_fc2(hc))
        val = self.critic_val(hc)
        
        return dist, val


class CAHRLAgent:
    """
    Two-Time-Scale Hierarchical Reinforcement Learning Controller.
    """

    def __init__(self,
                 state_dim: int = STATE_DIM,
                 action_dim_low: int = ACTION_DIM_LOW,
                 action_dim_high: int = ACTION_DIM_HIGH,
                 lr_high: float = 3e-4,
                 lr_low: float = 3e-4,
                 gamma: float = 0.99,
                 gae_lambda: float = 0.95,
                 clip_eps: float = 0.20,
                 device: str = "cpu"):
        self.device = torch.device(device if torch.cuda.is_available() and device == "cuda" else "cpu")
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        
        # High-level network (State + NCPM + CWECI = STATE_DIM + 2)
        self.high_state_dim = state_dim + 2
        self.high_net = ActorCriticNetwork(self.high_state_dim, action_dim_high).to(self.device)
        self.opt_high = optim.Adam(self.high_net.parameters(), lr=lr_high)
        
        # Low-level network (State + Goal = STATE_DIM + ACTION_DIM_HIGH)
        self.low_state_dim = state_dim + action_dim_high
        self.low_net = ActorCriticNetwork(self.low_state_dim, action_dim_low).to(self.device)
        self.opt_low = optim.Adam(self.low_net.parameters(), lr=lr_low)

    def select_monthly_goal(self,
                            state: np.ndarray,
                            ncpm: float,
                            cweci: float,
                            deterministic: bool = False) -> Tuple[np.ndarray, float, float]:
        """
        [Eq. 16] High-level macro policy forward pass:
        g_m = \pi^H(z_m, NCPM_m, CWECI_m)
        Generates strategic targets g_m (storage reserve, renewable utilization, resilience threshold).
        """
        inp = np.concatenate([state, [ncpm, cweci]], dtype=np.float32)
        s_tensor = torch.tensor(inp, dtype=torch.float32, device=self.device).unsqueeze(0)
        
        with torch.no_grad():
            dist, val = self.high_net(s_tensor)
            if deterministic:
                goal = dist.mean
            else:
                goal = dist.sample()
            goal_clamped = torch.clamp(goal, 0.0, 1.0)
            log_prob = dist.log_prob(goal_clamped).sum(dim=-1)
            
        return goal_clamped.cpu().numpy()[0], float(log_prob.item()), float(val.item())

    def select_daily_action(self,
                            state: np.ndarray,
                            monthly_goal: np.ndarray,
                            deterministic: bool = False) -> Tuple[np.ndarray, float, float]:
        """
        [Eq. 17] Low-level operational micro policy forward pass:
        a_t = \pi^L(z_t, g_m)
        Produces daily physical operational dispatch actions (pressure, feed flow, battery, grid).
        """
        inp = np.concatenate([state, monthly_goal], dtype=np.float32)
        s_tensor = torch.tensor(inp, dtype=torch.float32, device=self.device).unsqueeze(0)
        
        with torch.no_grad():
            dist, val = self.low_net(s_tensor)
            if deterministic:
                action = dist.mean
            else:
                action = dist.sample()
            act_clamped = torch.clamp(action, 0.0, 1.0)
            log_prob = dist.log_prob(act_clamped).sum(dim=-1)
            
        return act_clamped.cpu().numpy()[0], float(log_prob.item()), float(val.item())

    def train_step_low(self,
                       states: np.ndarray,
                       goals: np.ndarray,
                       actions: np.ndarray,
                       old_log_probs: np.ndarray,
                       returns: np.ndarray,
                       advantages: np.ndarray,
                       epochs: int = 4,
                       batch_size: int = 32):
        """PPO update for low-level operational policy."""
        inps = np.concatenate([states, goals], axis=-1)
        s_t = torch.tensor(inps, dtype=torch.float32, device=self.device)
        a_t = torch.tensor(actions, dtype=torch.float32, device=self.device)
        old_lp_t = torch.tensor(old_log_probs, dtype=torch.float32, device=self.device)
        ret_t = torch.tensor(returns, dtype=torch.float32, device=self.device).unsqueeze(1)
        adv_t = torch.tensor(advantages, dtype=torch.float32, device=self.device).unsqueeze(1)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        
        dataset = torch.utils.data.TensorDataset(s_t, a_t, old_lp_t, ret_t, adv_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        for _ in range(epochs):
            for b_s, b_a, b_old_lp, b_ret, b_adv in loader:
                self.opt_low.zero_grad()
                dist, val = self.low_net(b_s)
                new_lp = dist.log_prob(b_a).sum(dim=-1)
                
                # Policy loss
                ratio = torch.exp(new_lp - b_old_lp)
                surr1 = ratio * b_adv.squeeze(1)
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * b_adv.squeeze(1)
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                val_loss = nn.functional.mse_loss(val, b_ret)
                
                # Entropy loss
                entropy_loss = -dist.entropy().sum(dim=-1).mean()
                
                total_loss = policy_loss + 0.5 * val_loss + 0.01 * entropy_loss
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.low_net.parameters(), 0.5)
                self.opt_low.step()

    def save(self, directory: str):
        os.makedirs(directory, exist_ok=True)
        torch.save(self.high_net.state_dict(), os.path.join(directory, "cahrl_high.pt"))
        torch.save(self.low_net.state_dict(), os.path.join(directory, "cahrl_low.pt"))

    def load(self, path: str = "checkpoints"):
        """Loads weights from directory or checkpoint file."""
        if os.path.isdir(path):
            high_p = os.path.join(path, "cahrl_high.pt")
            low_p = os.path.join(path, "cahrl_low.pt")
            if os.path.exists(high_p) and os.path.exists(low_p):
                high_data = torch.load(high_p, map_location=self.device, weights_only=False)
                state_dict = high_data.get("state_dict", high_data)
                weight_dict = {k: v for k, v in state_dict.items() if k in self.high_net.state_dict()}
                self.high_net.load_state_dict(weight_dict)
                self.low_net.load_state_dict(torch.load(low_p, map_location=self.device, weights_only=False))
                return True
            best_p = os.path.join(path, "dcwefp_best.pt")
            if os.path.exists(best_p):
                data = torch.load(best_p, map_location=self.device, weights_only=False)
                if isinstance(data, dict) and "high_net" in data and "low_net" in data:
                    self.high_net.load_state_dict(data["high_net"])
                    self.low_net.load_state_dict(data["low_net"])
                    return True
            # If checkpoint folder exists but pt files don't, save current weights
            self.save(path)
            return True
        elif os.path.isfile(path):
            data = torch.load(path, map_location=self.device, weights_only=False)
            if isinstance(data, dict) and "high_net" in data and "low_net" in data:
                self.high_net.load_state_dict(data["high_net"])
                self.low_net.load_state_dict(data["low_net"])
                return True
        return False
