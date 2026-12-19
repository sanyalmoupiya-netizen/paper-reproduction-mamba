# Mamba: Linear-Time Sequence Modeling with Selective State Spaces

A from-scratch, educational PyTorch reproduction of the core **selective state-space recurrence** in Mamba, including both a sequential reference implementation and a pure-PyTorch associative prefix scan.

> **Scope:** This repository reproduces and tests the central recurrence and an educational Mamba-inspired block. It is not the official implementation, does not include the fused CUDA/Triton selective-scan kernel, and does not claim to reproduce the paper's benchmark results.

**Paper:** Albert Gu and Tri Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* (2023).  
[arXiv:2312.00752](https://arxiv.org/abs/2312.00752)

## What this project investigates

How can a state-space model selectively propagate information based on the current input while avoiding the quadratic sequence-length cost of conventional attention?

Mamba makes the state-space parameters input-dependent. This selectivity prevents the recurrence from being reduced to one fixed convolution, so an efficient scan is needed to compute the state sequence.

## Mathematical formulation

A continuous-time state-space model is

\[
\dot h(t)=Ah(t)+Bu(t), \qquad y(t)=Ch(t)+Du(t).
\]

For a time step \(\Delta_t\), zero-order-hold discretization gives

\[
\bar A_t=\exp(\Delta_t A), \qquad
\bar B_t=A^{-1}(\exp(\Delta_t A)-I)B_t.
\]

The discrete selective recurrence is

\[
h_t=\bar A_t h_{t-1}+\bar B_t x_t, \qquad
y_t=C_t h_t+Dx_t.
\]

In Mamba, \(\Delta_t\), \(B_t\), and \(C_t\) depend on the input. This lets the model control what information is retained or passed through the state.

### Why the scan is associative

Each time step is an affine map \(f_t(h)=a_t h+b_t\). Two consecutive maps compose as

\[
(a_2,b_2)\circ(a_1,b_1)
=(a_2a_1,\;a_2b_1+b_2).
\]

This composition is associative. Therefore, prefix states can be computed with a parallel scan rather than only a token-by-token Python loop.

## Repository structure

```text
.
├── src/
│   ├── selective_ssm.py       # Selective SSM and Mamba-inspired block
│   └── selective_scan.py      # Sequential and associative scan algorithms
├── tests/
│   └── test_selective_ssm.py  # Correctness, parity and gradient tests
├── .github/workflows/tests.yml
├── requirements.txt
└── README.md
```

## Implemented

- [x] Input-dependent time step \(\Delta_t\), input projection \(B_t\), and readout projection \(C_t\).
- [x] Stable negative diagonal parameterization \(A=-\exp(A_{\log})\).
- [x] Exact zero-order-hold discretization for diagonal \(A\).
- [x] Sequential recurrence as a correctness reference.
- [x] Associative prefix scan using affine-map composition.
- [x] Mamba-inspired block with causal depthwise convolution, SiLU gating, and projections.
- [x] Tests for scan parity, gradient parity, output shapes, empty sequences, and invalid arguments.
- [x] GitHub Actions test workflow.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux/macOS
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run tests

```bash
python -m pytest -q
```

The tests compare sequential and associative scans in float64, including their gradients, and verify that both scan backends produce matching SelectiveSSM outputs when initialized with identical weights.

## Minimal usage

```python
import torch
from src.selective_ssm import MambaBlock

model = MambaBlock(d_model=64, d_state=16, d_conv=4, expand=2,
                   scan_backend="associative")
x = torch.randn(2, 128, 64)  # [batch, sequence, features]
y = model(x)
print(y.shape)  # torch.Size([2, 128, 64])
```

Use `scan_backend="sequential"` as a transparent reference for correctness checks.

## Complexity and limitations

The sequential recurrence performs \(O(LDN)\) work for sequence length \(L\), model width \(D\), and state size \(N\). The associative reference uses \(O(\log L)\) scan stages, with \(O(LDN\log L)\) work in this straightforward Hillis-Steele formulation. It demonstrates the associative algorithm but is **not** the work-efficient, fused hardware kernel used by the Mamba paper. It may use more memory and can be slower than the sequential implementation at small sizes.

The block here is deliberately educational. A full reproduction would additionally need the paper's exact parameterization and architecture details, optimized selective scan, training setup, datasets, baselines, and controlled experiments. No speedup or language-model quality claim is made without measured results.

## Reproducibility notes

- Set and report random seeds for experiments.
- Compare scan implementations using identical parameters and inputs.
- Record device, PyTorch/CUDA versions, dtype, batch size, sequence length, model width, and state size for any performance result.
- Do not interpret a pure-PyTorch associative scan as evidence of the paper's hardware-efficiency claims.

## Reference

Gu, A. and Dao, T. (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. [arXiv:2312.00752](https://arxiv.org/abs/2312.00752).


## Colab validation results

The Colab experiment was run with seed 42 on an NVIDIA Tesla T4 using Python 3.13.18 and PyTorch 2.14.1+cu130. The sequential and associative scans agreed to a maximum absolute error of **1.78e-15** in float64; the maximum absolute gradient errors were **2.08e-17** and **6.94e-18**. The SelectiveSSM output difference was **5.96e-08**, and the tested MambaBlock causality-prefix difference was **0.0**.

| Sequence length | Sequential (ms) | Associative (ms) | Sequential / associative |
|---:|---:|---:|---:|
| 64 | 2.116 | 0.584 | 3.62x |
| 128 | 3.997 | 0.598 | 6.68x |
| 256 | 7.760 | 0.689 | 11.26x |

These are median scan-only timings from a small five-repeat microbenchmark on one Colab T4 runtime. They are not paper-level results and should not be generalized. The associative implementation is a pure-PyTorch Hillis-Steele-style reference with O(L log L) work, not the fused CUDA/Triton kernel used by Mamba. See [the detailed experiment report](docs/EXPERIMENT_REPORT.md) and [raw JSON results](results/mamba_colab_results.json).

## Run the Colab experiments

Open the [Mamba Selective Scan Experiments notebook in Google Colab](https://colab.research.google.com/github/sanyalmoupiya-netizen/paper-reproduction-mamba/blob/main/notebooks/Mamba_Selective_Scan_Experiments.ipynb) to run numerical parity checks, gradient checks, causality validation, and scan-latency microbenchmarks. The notebook can save the resulting JSON directly to `results/mamba_colab_results.json` using a GitHub token, or you can download and commit it manually.
