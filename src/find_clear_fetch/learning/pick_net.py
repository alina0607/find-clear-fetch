"""The policy that picks up snacks, and one round of its training with PPO (Schulman et al., 2017)."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .pick_env import ACTIONS, CELLS, STATE


class PickNet(nn.Module):
    def __init__(self, width: int = 128):
        super().__init__()
        self.actor, self.critic = body(width, ACTIONS), body(width, 1)
        self.spread = nn.Parameter(torch.full((ACTIONS,), -1.4))

    def forward(self, seen: torch.Tensor) -> tuple[torch.distributions.Normal, torch.Tensor]:
        return torch.distributions.Normal(self.actor(seen), self.spread.exp()), self.critic(seen).squeeze(-1)


class Eye(nn.Module):
    """Reads the snack patch with convolutions and appends the state of the hand."""

    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(1, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(), nn.Flatten()]
        self.look = nn.Sequential(*layers)

    def forward(self, seen: torch.Tensor) -> torch.Tensor:
        patch, state = seen[:, : CELLS * CELLS], seen[:, CELLS * CELLS :]
        return torch.cat([self.look(patch.view(-1, 1, CELLS, CELLS)), state], dim=1)


def body(width: int, outputs: int) -> nn.Sequential:
    features = 32 * (CELLS // 4) ** 2 + STATE
    last = nn.Linear(width, outputs)
    nn.init.orthogonal_(last.weight, 0.01)
    nn.init.zeros_(last.bias)
    return nn.Sequential(
        Eye(), nn.Linear(features, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), last
    )


class Learned:
    """A trained policy, used like `Rule`."""

    def __init__(self, net: PickNet):
        self.net = net.eval()

    @classmethod
    def load(cls, path: Path) -> "Learned":
        net = PickNet()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return cls(net)

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def __call__(self, seen: np.ndarray) -> np.ndarray:
        return self.net.actor(torch.from_numpy(seen).float()[None])[0].clamp(-1, 1).numpy()


def advantages(rewards, values, dones, last_value, discount: float = 0.985, trust: float = 0.95):
    """Generalised advantage estimates; arrays are [time, attempt]."""
    result, running = np.zeros_like(rewards), np.zeros_like(last_value)
    for t in reversed(range(len(rewards))):
        going = 1.0 - dones[t]
        following = last_value if t == len(rewards) - 1 else values[t + 1]
        error = rewards[t] + discount * following * going - values[t]
        running = error + discount * trust * going * running
        result[t] = running
    return result


def improve(net, optimiser, batch, epochs=4, size=512, clip=0.2, entropy=0.001, only_critic=False) -> dict:
    """One PPO update from (seen, actions, log-probabilities, advantages, returns)."""
    seen, actions, before, gain, returns = batch
    gain = (gain - gain.mean()) / (gain.std() + 1e-8)
    drift = []
    for _ in range(epochs):
        for pick in torch.randperm(len(seen)).split(size):
            chances, value = net(seen[pick])
            now = chances.log_prob(actions[pick]).sum(-1)
            ratio = (now - before[pick]).exp()
            wins = torch.min(ratio * gain[pick], ratio.clamp(1 - clip, 1 + clip) * gain[pick])
            loss = 0.5 * (value - returns[pick]).square().mean()
            if not only_critic:
                loss = loss - wins.mean() - entropy * chances.entropy().sum(-1).mean()
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimiser.step()
            drift.append(((ratio - 1) - ratio.log()).mean().item())
        if np.mean(drift[-4:]) > 0.03:
            break
    return {"drift": float(np.mean(drift)), "spread": net.spread.exp().mean().item()}
