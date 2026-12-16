# Mamba: Linear-Time Sequence Modeling with Selective State Spaces

An educational selective state-space reference inspired by Gu and Dao (2023).

**Paper:** Gu and Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*.  
**Paper:** https://arxiv.org/abs/2312.00752

## Research question
Can input-dependent state-space dynamics model long sequences with linear scaling in sequence length?

## Repository status
- [x] Minimal selective state-space recurrence
- [ ] Add causal depthwise convolution and full Mamba block
- [ ] Add language-modeling dataset and training loop
- [ ] Compare with a parameter-matched Transformer
- [ ] Sequence-length scaling and quality report

## Setup
```bash
python -m venv .venv
pip install -r requirements.txt
```

## Core implementation
`src/selective_ssm.py` demonstrates an input-dependent diagonal state-space recurrence. It is deliberately small and readable. It is not the complete optimized Mamba architecture: the original also includes a causal convolution, gating, projections and an efficient selective scan.

## Reproduction protocol
Build the full block before claiming paper reproduction. Compare a parameter-matched Transformer and selective SSM on the same dataset, tokenizer, token budget and evaluation split. Measure validation loss, throughput, memory and performance as sequence length increases.

## Citation
Gu and Dao (2023). https://arxiv.org/abs/2312.00752
