"""Educational selective diagonal state-space recurrence.

This is a readable reference component, not the full optimized Mamba block.
Input and output shapes: [batch, sequence, d_model].
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class SelectiveSSM(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16) -> None:
        super().__init__()
        if d_model <= 0 or d_state <= 0:
            raise ValueError("d_model and d_state must be positive")
        self.d_model = d_model
        self.d_state = d_state

        self.input_projection = nn.Linear(d_model, d_model * 2)
        self.delta_projection = nn.Linear(d_model, d_model)
        self.B_projection = nn.Linear(d_model, d_state)
        self.C_projection = nn.Linear(d_model, d_state)

        # Negative diagonal dynamics encourage stable decaying state transitions.
        self.log_A = nn.Parameter(torch.zeros(d_model, d_state))
        self.D = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"x must have shape [B, L, {self.d_model}]")

        content, gate = self.input_projection(x).chunk(2, dim=-1)
        delta = F.softplus(self.delta_projection(content))  # [B, L, D]
        B_t = self.B_projection(content)                    # [B, L, N]
        C_t = self.C_projection(content)                    # [B, L, N]
        A = -torch.exp(self.log_A)                           # [D, N]

        state = x.new_zeros(x.shape[0], self.d_model, self.d_state)
        outputs = []
        for t in range(x.shape[1]):
            dt = delta[:, t, :, None]
            transition = torch.exp(dt * A[None, :, :])
            input_term = dt * B_t[:, t, None, :] * content[:, t, :, None]
            state = transition * state + input_term
            y_t = (state * C_t[:, t, None, :]).sum(dim=-1)
            outputs.append(y_t + self.D * content[:, t, :])

        y = torch.stack(outputs, dim=1)
        return y * F.silu(gate)
