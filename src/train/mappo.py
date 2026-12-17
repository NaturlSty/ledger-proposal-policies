"""Minimal standard CTDE MAPPO: decentralized actors, centralized training critic."""

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from src.config import PPOConfig


class CentralizedCritic(nn.Module):
    def __init__(self, joint_state_dim, num_agents, hidden_dim=256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(joint_state_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, num_agents),
        )

    def forward(self, joint_state):
        return self.network(joint_state)


class MAPPOTrainer:
    def __init__(self, nodes, learning_rate=0.001):
        self.nodes = nodes
        self.num_agents = len(nodes)
        self.local_state_dim = nodes[0].state_dim
        self.critic = CentralizedCritic(
            self.local_state_dim * self.num_agents, self.num_agents
        )
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=learning_rate)
        self.memory = deque(maxlen=10000)
        self.last_update_stats = None

    def store(self, states, actions, rewards, next_states, done):
        self.memory.append((states, actions, rewards, next_states, done))

    def learn(self):
        if len(self.memory) < PPOConfig.MIN_BUFFER:
            return None
        batch = random.sample(self.memory, min(PPOConfig.BATCH_SIZE, len(self.memory)))
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.stack([torch.stack(x) for x in states])
        next_states = torch.stack([torch.stack(x) for x in next_states])
        actions = torch.as_tensor(np.asarray(actions), dtype=torch.long)
        rewards = torch.as_tensor(np.asarray(rewards), dtype=torch.float32)
        dones = torch.as_tensor(dones, dtype=torch.bool)
        joint = states.reshape(states.shape[0], -1)
        next_joint = next_states.reshape(next_states.shape[0], -1)

        with torch.no_grad():
            values = self.critic(joint)
            next_values = self.critic(next_joint)
            targets = rewards + PPOConfig.GAMMA * next_values * (~dones).float().unsqueeze(1)
            advantages = targets - values
            if PPOConfig.NORMALIZE_ADVANTAGE and advantages.numel() > 1:
                advantages = (advantages - advantages.mean(dim=0, keepdim=True)) / (
                    advantages.std(dim=0, keepdim=True) + 1e-8
                )
            old_log_probs = []
            for agent_id, node in enumerate(self.nodes):
                dist = torch.distributions.Categorical(node.policy_net(states[:, agent_id, :]))
                old_log_probs.append(
                    dist.log_prob(actions[:, agent_id]).clamp(min=PPOConfig.LOG_PROB_FLOOR)
                )

        actor_stats = []
        critic_loss_value = None
        for _ in range(PPOConfig.PPO_EPOCHS):
            critic_values = self.critic(joint)
            critic_loss = nn.functional.mse_loss(critic_values, targets)
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), PPOConfig.GRAD_CLIP_NORM)
            self.critic_optimizer.step()
            critic_loss_value = float(critic_loss.detach())

            epoch_stats = []
            for agent_id, node in enumerate(self.nodes):
                dist = torch.distributions.Categorical(node.policy_net(states[:, agent_id, :]))
                new_log = dist.log_prob(actions[:, agent_id])
                ratio = torch.exp(new_log - old_log_probs[agent_id])
                advantage = advantages[:, agent_id]
                surr1 = ratio * advantage
                surr2 = torch.clamp(
                    ratio, 1 - PPOConfig.CLIP_EPSILON, 1 + PPOConfig.CLIP_EPSILON
                ) * advantage
                entropy = dist.entropy().mean()
                loss = -torch.min(surr1, surr2).mean() - PPOConfig.ENTROPY_COEF * entropy
                node.policy_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    node.policy_net.parameters(), PPOConfig.GRAD_CLIP_NORM
                )
                node.policy_optimizer.step()
                epoch_stats.append({
                    "policy_loss": float(loss.detach()),
                    "entropy": float(entropy.detach()),
                    "ratio_mean": float(ratio.detach().mean()),
                    "clip_fraction": float(
                        ((ratio.detach() - 1).abs() > PPOConfig.CLIP_EPSILON).float().mean()
                    ),
                })
            actor_stats = epoch_stats

        self.last_update_stats = {
            "critic_loss": critic_loss_value,
            "actors": actor_stats,
        }
        return self.last_update_stats
