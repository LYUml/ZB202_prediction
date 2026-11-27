"""Effective local CO2 balances under the historical operating regime."""

import torch
from torch import nn


class Persistence(nn.Module):
    def __init__(self, input_features, targets, config):
        super().__init__()
        self.horizon = config['horizon_steps']

    def forward(self, x, current):
        return current[:, None, :].expand(-1, self.horizon, -1)


class MassBalance(nn.Module):
    """Exact constant-coefficient solution, with history-conditioned latent rates."""
    def __init__(self, input_features, targets, config):
        super().__init__()
        self.register_buffer('mean', torch.tensor(config['target_mean']))
        self.register_buffer('scale', torch.tensor(config['target_scale']))
        self.dt = config['step_seconds'] / 3600
        self.outdoor = config['outdoor_assumption_ppm']
        self.horizon = config['horizon_steps']
        self.context = nn.Sequential(nn.Flatten(), nn.Linear(input_features * config['lookback_steps'], 16),
                                     nn.Tanh(), nn.Linear(16, 2 * targets))
        nn.init.zeros_(self.context[-1].weight)
        nn.init.constant_(self.context[-1].bias, -2.)

    def trajectory(self, x, current):
        exchange, source = self.context(x).chunk(2, dim=-1)
        rate = 0.1 + 5.9 * torch.sigmoid(exchange)  # effective air exchanges/hour
        generation = 600 * torch.sigmoid(source)  # ppm/hour
        equilibrium = self.outdoor + generation / rate
        start = current * self.scale + self.mean
        steps = torch.arange(1, self.horizon+1, device=x.device)[None, :, None]
        weight = -torch.expm1(-rate[:, None] * self.dt * steps)
        return start[:, None] + (equilibrium - start)[:, None] * weight, rate

    def forward(self, x, current):
        trajectory, _ = self.trajectory(x, current)
        return (trajectory - self.mean) / self.scale


class ResidualBalance(nn.Module):
    """Integrate a bounded learned tendency on top of a frozen mass balance."""
    def __init__(self, input_features, targets, config):
        super().__init__()
        self.base = MassBalance(input_features, targets, config)
        self.base.requires_grad_(False)
        self.targets = targets
        self.correction = nn.Sequential(nn.Flatten(), nn.Linear(input_features * config['lookback_steps'], 16),
                                        nn.Tanh(), nn.Linear(16, self.base.horizon * targets))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, x, current):
        trajectory, rate = self.base.trajectory(x, current)
        raw = self.correction(x).reshape_as(trajectory)
        tendency = 120 * torch.tanh(raw)  # signed unmodelled ppm/hour
        decay = torch.exp(-rate * self.base.dt)
        gain = -torch.expm1(-rate * self.base.dt) / rate
        delta = torch.zeros_like(current)
        corrections = []
        for term in tendency.unbind(1):
            delta = decay * delta + gain * term
            corrections.append(delta)
        return (trajectory + torch.stack(corrections, dim=1) - self.base.mean) / self.base.scale
