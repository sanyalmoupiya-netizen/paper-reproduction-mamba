import pytest
import torch

from src.selective_ssm import MambaBlock, SelectiveSSM


def test_output_shape_matches_input():
    model = SelectiveSSM(d_model=8, d_state=4)
    x = torch.randn(2, 6, 8)
    assert model(x).shape == x.shape


def test_gradients_flow_to_parameters():
    model = SelectiveSSM(d_model=8, d_state=4)
    x = torch.randn(2, 5, 8, requires_grad=True)
    model(x).square().mean().backward()
    assert x.grad is not None
    assert model.log_A.grad is not None


def test_empty_sequence_preserves_shape():
    model = SelectiveSSM(d_model=8, d_state=4)
    x = torch.randn(2, 0, 8)
    assert model(x).shape == x.shape


def test_mamba_block_shape_and_causal_convolution():
    torch.manual_seed(4)
    model = MambaBlock(d_model=8, d_state=4, d_conv=3)
    x = torch.randn(1, 6, 8)
    assert model(x).shape == x.shape


@pytest.mark.parametrize("d_model,d_state", [(0, 4), (8, 0)])
def test_invalid_dimensions_raise(d_model, d_state):
    with pytest.raises(ValueError):
        SelectiveSSM(d_model=d_model, d_state=d_state)
