"""ODE-RNN core module (adapted from Rubanova et al., NeurIPS 2019, "Latent ODEs").

Missing-aware autoregressive forecaster: the hidden state evolves in continuous time via a
neural ODE (fixed-step RK4, no torchdiffeq dependency) and is updated by a GRU cell whenever
observations arrive. Missing entries are handled through an observed mask, so no imputation
is required.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _ODEFunc(nn.Module):
    """Neural ODE dynamics for the hidden state: dh/dt = f(h)."""

    def __init__(self, hidden_dim: int, ode_hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, ode_hidden),
            nn.Tanh(),
            nn.Linear(ode_hidden, hidden_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


def _rk4_evolve(func: _ODEFunc, h: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Integrate dh/dt = func(h) over a unit interval with `n_steps` RK4 sub-steps."""
    dt = 1.0 / n_steps
    for _ in range(n_steps):
        k1 = func(h)
        k2 = func(h + 0.5 * dt * k1)
        k3 = func(h + 0.5 * dt * k2)
        k4 = func(h + dt * k3)
        h = h + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return h


class ODERNNModel(nn.Module):
    """Standalone autoregressive ODE-RNN for missing-aware multivariate forecasting."""

    def __init__(
        self,
        *,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        hidden_dim: int = 64,
        ode_hidden: int = 64,
        n_ode_steps: int = 2,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.hidden_dim = hidden_dim
        self.n_ode_steps = n_ode_steps

        self.ode_func = _ODEFunc(hidden_dim, ode_hidden)
        self.gru_cell = nn.GRUCell(input_size=2 * enc_in, hidden_size=hidden_dim)
        self.head = nn.Linear(hidden_dim, pred_len * enc_in)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # values / mask: (batch, seq_len, enc_in); mask uses 1 for observed positions
        batch_size = values.shape[0]

        # masked instance normalization over observed positions (per channel)
        counts = mask.sum(dim=1).clamp(min=1.0)
        mean = (values * mask).sum(dim=1) / counts
        var = (((values - mean.unsqueeze(1)) ** 2) * mask).sum(dim=1) / counts
        std = torch.sqrt(var + 1e-5)
        mean = mean.unsqueeze(1)
        std = std.unsqueeze(1)
        values_norm = (values - mean) / std * mask

        step_inputs = torch.cat([values_norm, mask], dim=-1)
        h = values.new_zeros(batch_size, self.hidden_dim)
        for t in range(self.seq_len):
            h = _rk4_evolve(self.ode_func, h, self.n_ode_steps)
            h = self.gru_cell(step_inputs[:, t, :], h)

        out = self.head(h).reshape(batch_size, self.pred_len, self.enc_in)
        return out * std + mean
