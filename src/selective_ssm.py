"""Educational Mamba-style selective state-space block.

Input/output shape: [batch, sequence, d_model]. The associative scan is a
pure-PyTorch parallel-prefix reference, not the fused CUDA/Triton kernel.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .selective_scan import selective_scan_associative, selective_scan_sequential


class SelectiveSSM(nn.Module):
    """Input-dependent diagonal SSM with sequential or associative scan."""

    def __init__(
        self, d_model: int, d_state: int = 16, scan_backend: str = "associative"
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_state <= 0:
            raise ValueError("d_model and d_state must be positive")
        if scan_backend not in {"sequential", "associative"}:
            raise ValueError("scan_backend must be 'sequential' or 'associative'")
        self.d_model = d_model
        self.d_state = d_state
        self.scan_backend = scan_backend

        self.input_projection = nn.Linear(d_model, d_model * 2)
        self.delta_projection = nn.Linear(d_model, d_model)
        self.B_projection = nn.Linear(d_model, d_state)
        self.C_projection = nn.Linear(d_model, d_state)
        self.log_A = nn.Parameter(torch.zeros(d_model, d_state))
        self.D = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"x must have shape [B, L, {self.d_model}]")
        if x.shape[1] == 0:
            return x.new_empty(x.shape[0], 0, self.d_model)

        content, gate = self.input_projection(x).chunk(2, dim=-1)
        delta = F.softplus(self.delta_projection(content))
        B_t = self.B_projection(content)
        C_t = self.C_projection(content)
        A = -torch.exp(self.log_A)

        dtA = delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0)
        transition = torch.exp(dtA)
        # Exact zero-order-hold discretization for diagonal A.
        input_scale = torch.expm1(dtA) / A.unsqueeze(0).unsqueeze(0)
        input_term = (
            input_scale
            * B_t.unsqueeze(2)
            * content.unsqueeze(-1)
        )

        scan = (
            selective_scan_associative
            if self.scan_backend == "associative"
            else selective_scan_sequential
        )
        states = scan(transition, input_term)
        y = (states * C_t.unsqueeze(2)).sum(dim=-1)
        y = y + self.D * content
        return y * F.silu(gate)


class MambaBlock(nn.Module):
    """Mamba-inspired block with causal depthwise convolution and gating.

    This educational block is not a drop-in implementation of the full paper.
    """

    def __init__(
        self, d_model: int, d_state: int = 16, d_conv: int = 4,
        expand: int = 2, scan_backend: str = "associative"
    ) -> None:
        super().__init__()
        if min(d_model, d_state, d_conv, expand) <= 0:
            raise ValueError("all dimensions and expansion factors must be positive")
        if scan_backend not in {"sequential", "associative"}:
            raise ValueError("scan_backend must be 'sequential' or 'associative'")
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            groups=self.d_inner, padding=d_conv - 1
        )
        self.ssm = SelectiveSSM(self.d_inner, d_state, scan_backend=scan_backend)
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"x must have shape [B, L, {self.d_model}]")
        if x.shape[1] == 0:
            return x.new_empty(x.shape[0], 0, self.d_model)
        content, gate = self.in_proj(x).chunk(2, dim=-1)
        content = self.conv1d(content.transpose(1, 2))[..., :x.shape[1]]
        content = F.silu(content.transpose(1, 2))
        y = self.ssm(content)
        return self.out_proj(y * F.silu(gate))
