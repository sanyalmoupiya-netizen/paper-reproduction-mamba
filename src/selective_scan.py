"""Reference and parallel associative scans for diagonal selective SSMs."""
from __future__ import annotations

import torch


def selective_scan_sequential(
    transition: torch.Tensor, input_term: torch.Tensor
) -> torch.Tensor:
    """Compute h_t = a_t * h_(t-1) + b_t with a sequential reference loop.

    Args:
        transition: Per-token diagonal transitions, shape [B, L, D, N].
        input_term: Per-token additive terms, shape [B, L, D, N].
    Returns:
        All states, shape [B, L, D, N].
    """
    if transition.shape != input_term.shape or transition.ndim != 4:
        raise ValueError("transition and input_term must share shape [B, L, D, N]")
    batch, length, channels, state_size = transition.shape
    state = transition.new_zeros(batch, channels, state_size)
    states = []
    for t in range(length):
        state = transition[:, t] * state + input_term[:, t]
        states.append(state)
    if length == 0:
        return transition.new_empty(batch, 0, channels, state_size)
    return torch.stack(states, dim=1)


def selective_scan_associative(
    transition: torch.Tensor, input_term: torch.Tensor
) -> torch.Tensor:
    """Compute the same recurrence using a work-efficient associative prefix scan.

    Affine updates (a, b): h -> a*h+b compose associatively:
      (a2, b2) o (a1, b1) = (a2*a1, a2*b1+b2).

    This Hillis-Steele-style implementation uses O(log L) Python iterations.
    It is a clear PyTorch reference, not the fused CUDA/Triton kernel from Mamba.
    """
    if transition.shape != input_term.shape or transition.ndim != 4:
        raise ValueError("transition and input_term must share shape [B, L, D, N]")
    length = transition.shape[1]
    if length == 0:
        return transition.new_empty(transition.shape)
    a = transition
    b = input_term
    offset = 1
    while offset < length:
        # Every position i combines its current prefix with prefix i-offset.
        a_prev = a[:, :-offset]
        b_prev = b[:, :-offset]
        a_tail = a[:, offset:]
        b_tail = b[:, offset:]
        a = torch.cat((a[:, :offset], a_tail * a_prev), dim=1)
        b = torch.cat((b[:, :offset], a_tail * b_prev + b_tail), dim=1)
        offset *= 2
    return b
