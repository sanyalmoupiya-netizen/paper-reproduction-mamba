# Mamba selective-scan experiment report

## Summary

This experiment validates the repository's educational PyTorch implementation of the selective state-space recurrence. On a Colab Tesla T4, the sequential and associative scan implementations produced numerically matching states and gradients. A small latency microbenchmark also measured lower median latency for the associative implementation at the three tested sequence lengths.

This is **not** a reproduction of the Mamba paper's model-quality or hardware-throughput results. The repository uses a pure-PyTorch Hillis-Steele-style scan, not the paper's fused hardware-aware CUDA/Triton selective-scan kernel.

## Environment

| Setting | Value |
|---|---|
| Random seed | 42 |
| Python | 3.13.18 |
| PyTorch | 2.14.1+cu130 |
| Device | CUDA |
| GPU | NVIDIA Tesla T4 |
| Scan parity dtype | float64 |
| Scan parity shape | [B=2, L=37, D=8, N=4] |

## Correctness results

| Check | Maximum absolute error | Interpretation |
|---|---:|---|
| Sequential vs associative scan | 1.7763568394002505e-15 | Numerically matching in float64 |
| Transition gradient | 2.0816681711721685e-17 | Numerically matching |
| Additive-input gradient | 6.938893903907228e-18 | Numerically matching |
| SelectiveSSM output parity | 5.960464477539063e-08 | Matching within test tolerance |
| MambaBlock unchanged-prefix causality | 0.0 | No observed future-token influence |

The scan parity test uses the same transition and additive-input tensors for both algorithms. The module parity test loads identical parameters into the sequential and associative SelectiveSSM instances. The causality test perturbs only future input positions and compares the earlier output prefix.

## Scan latency microbenchmark

Median forward-pass latency measured in milliseconds on the Colab Tesla T4:

| Sequence length | Sequential (ms) | Associative (ms) | Associative / sequential | Measured associative speed ratio |
|---:|---:|---:|---:|---:|
| 64 | 2.115638 | 0.584278 | 0.2762× | 3.62× |
| 128 | 3.996519 | 0.598488 | 0.1498× | 6.68× |
| 256 | 7.759774 | 0.688914 | 0.0888× | 11.26× |

The speed ratio is calculated as sequential median latency divided by associative median latency. These measurements are from a small benchmark with two warm-up calls and five timed repeats per implementation/shape, using tensors of shape [1, L, 16, 8]. CUDA synchronization is used around timed calls.

### Interpretation and caveats

- In this run, sequential latency increased with sequence length, while associative latency increased more modestly across the three tested lengths.
- The result demonstrates that this particular vectorized PyTorch implementation can outperform a Python token loop for these shapes on this GPU.
- It does **not** establish an asymptotic speedup or general performance advantage. The implementations have different launch and intermediate-allocation overheads, and results can change with hardware, dtype, dimensions, warm-up, compilation, and repeat count.
- The Hillis-Steele-style scan has O(log L) scan stages but O(L log L) work and intermediate tensor traffic in this implementation. It is not the work-efficient fused scan kernel used in the Mamba paper.
- The experiment benchmarks only the scan recurrence, not end-to-end language-model training or inference.

## Reproduction

Open the [Google Colab notebook](https://colab.research.google.com/github/sanyalmoupiya-netizen/paper-reproduction-mamba/blob/main/notebooks/Mamba_Selective_Scan_Experiments.ipynb), run all cells, and save the output JSON. The checked-in machine-readable result is [results/mamba_colab_results.json](../results/mamba_colab_results.json).

## Conclusion

The tested implementations agree numerically in both forward computation and gradients. The educational MambaBlock also passes the tested causality check. On this specific Colab T4 run, the associative reference scan had lower measured latency for L = 64, 128, and 256.

The project should therefore be described as a **validated educational reproduction of the selective recurrence and an associative-scan experiment**, not a full reproduction of Mamba's model architecture, training experiments, or published performance claims.
