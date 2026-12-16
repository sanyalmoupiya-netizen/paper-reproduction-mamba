# Mamba: Linear-Time Sequence Modeling with Selective State Spaces

An educational PyTorch reference for selective state-space recurrences and a Mamba-inspired block.

**Paper:** Gu and Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*.  
https://arxiv.org/abs/2312.00752

## Research question
Can input-dependent state-space dynamics selectively propagate useful information through long sequences while enabling hardware-efficient linear-time sequence processing?

## Mathematics
A continuous state-space model is:
`dh/dt=Ah+Bu, \quad y=Ch+Du`.
Under zero-order-hold discretization:
`A_bar=exp(Delta A)` and `B_bar=A^{-1}(exp(Delta A)-I)B`.
The discrete recurrence is:
`h_t=A_bar,t h_{t-1}+B_bar,t x_t; y_t=C_t h_t+D x_t`.
Mamba makes Delta, B and C input-dependent. Its selective scan uses an associative composition of affine state updates to parallelize the recurrence.

## Implementation
- `SelectiveSSM`: transparent diagonal selective recurrence with input-dependent Delta/B/C and exact diagonal zero-order-hold input discretization.
- `MambaBlock`: adds input projection, causal depthwise convolution, SiLU activation, gating and output projection.

## Repository status
- [x] Educational selective diagonal SSM
- [x] Mamba-inspired block with causal depthwise convolution
- [x] Shape, gradient and invalid-dimension tests
- [ ] Parallel associative selective scan
- [ ] Full reference architecture and pretrained/training experiment
- [ ] Transformer baseline and sequence-length scaling study
- [ ] Reproduction report

## Setup and tests
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

## Reproduce correctness checks
The tests verify output shape, gradient propagation to the input and state-transition parameters, empty-sequence handling, Mamba-inspired block shape and invalid constructor dimensions.

## Next experimental protocol
Implement and validate an associative selective scan, then train a parameter-matched Mamba and Transformer on the same tokenized dataset, with identical token budgets, optimizer policy and evaluation split. Measure validation perplexity, throughput, peak memory and scaling over increasing sequence lengths.

The current implementation uses a sequential Python scan for readability. It is not the fused parallel selective-scan kernel and is not a complete reproduction of the original Mamba model or reported results.

## Citation
Gu and Dao (2023). https://arxiv.org/abs/2312.00752
