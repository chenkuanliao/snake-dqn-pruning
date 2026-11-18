"""Replay storage, exploration, and the DQN optimizer step."""

from copy import deepcopy
from random import Random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


Transition = tuple[np.ndarray, int, float, np.ndarray, bool]


class ReplayBuffer:
    """Keep the most recent transitions and sample uniformly without replacement."""

    def __init__(self, capacity: int, rng: Random) -> None:
        self.capacity = capacity
        self.rng = rng
        self.transitions: list[Transition] = []
        self.position = 0

    def __len__(self) -> int:
        return len(self.transitions)

    def append(self, transition: Transition) -> None:
        if len(self.transitions) < self.capacity:
            self.transitions.append(transition)
        else:
            self.transitions[self.position] = transition
        self.position = (self.position + 1) % self.capacity

    def sample(self, size: int) -> list[Transition]:
        return self.rng.sample(self.transitions, size)


class DQN:
    def __init__(self, model: nn.Sequential, *, lr: float, gamma: float) -> None:
        self.model = model
        self.target = deepcopy(model).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.gamma = gamma

    @torch.no_grad()
    def act(self, state: np.ndarray, epsilon: float, rng: Random) -> int:
        if rng.random() < epsilon:
            return rng.randrange(3)
        return int(self.model(torch.from_numpy(state)).argmax().item())

    def sync_target(self) -> None:
        self.target.load_state_dict(self.model.state_dict())

    def update(self, batch: list[Transition], *, diagnostics: bool) -> dict[str, float]:
        states, actions, rewards, next_states, terminals = zip(*batch)
        q_values = self.model(torch.from_numpy(np.stack(states)))
        chosen_q = q_values.gather(1, torch.tensor(actions, device="cpu").unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target(torch.from_numpy(np.stack(next_states))).amax(dim=1)
            reward = torch.tensor(rewards, dtype=torch.float32, device="cpu")
            terminal = torch.tensor(terminals, dtype=torch.bool, device="cpu")
            expected_q = reward + self.gamma * next_q.masked_fill(terminal, 0.0)

        loss = F.smooth_l1_loss(chosen_q, expected_q)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        metrics = {}
        if diagnostics:
            gradients = torch.cat([parameter.grad.flatten() for parameter in self.model.parameters()])
            metrics = {
                "loss": loss.item(),
                "mean_q": q_values.detach().mean().item(),
                "max_q": q_values.detach().amax().item(),
                "td_error_mean": (expected_q - chosen_q.detach()).abs().mean().item(),
                "grad_norm": torch.linalg.vector_norm(gradients).item(),
                "lr": self.optimizer.param_groups[0]["lr"],
            }
        self.optimizer.step()
        return metrics
