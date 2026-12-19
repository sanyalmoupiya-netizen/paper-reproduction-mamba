import pytest
import torch

from src.selective_scan import selective_scan_associative, selective_scan_sequential
from src.selective_ssm import MambaBlock, SelectiveSSM


def test_output_shape_matches_input():
    model = SelectiveSSM(d_model=8, d_state=4)
    x = torch.randn(2, 6, 8)
    assert model(x).shape == x.shape


def test_scan_backends_match_outputs_and_gradients():
    torch.manual_seed(7)
    transition = torch.rand(2, 9, 3, 4, dtype=torch.float64, requires_grad=True)
    input_term = torch.randn(2, 9, 3, 4, dtype=torch.float64, requires_grad=True)
    sequential = selective_scan_sequential(transition, input_term)
    associative = selective_scan_associative(transition, input_term)
    torch.testing.assert_close(associative, sequential, rtol=1e-10, atol=1e-10)
    grad_seq = torch.autograd.grad(sequential.square().sum(), (transition, input_term), retain_graph=True)
    grad_ass = torch.autograd.grad(associative.square().sum(), (transition, input_term))
    for actual, expected in zip(grad_ass, grad_seq):
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-9)


def test_selective_ssm_backends_match():
    torch.manual_seed(11)
    sequential = SelectiveSSM(8, 4, scan_backend="sequential")
    associative = SelectiveSSM(8, 4, scan_backend="associative")
    associative.load_state_dict(sequential.state_dict())
    x = torch.randn(2, 7, 8)
    torch.testing.assert_close(associative(x), sequential(x), rtol=1e-5, atol=1e-6)


def test_gradients_flow_to_input_and_parameters():
    model = SelectiveSSM(d_model=8, d_state=4)
    x = torch.randn(2, 5, 8, requires_grad=True)
    model(x).square().mean().backward()
    assert x.grad is not None
    assert model.log_A.grad is not None
    assert model.delta_projection.weight.grad is not None


def test_empty_sequence_preserves_shape():
    model = SelectiveSSM(d_model=8, d_state=4)
    x = torch.randn(2, 0, 8)
    assert model(x).shape == x.shape


def test_mamba_block_shape():
    model = MambaBlock(d_model=8, d_state=4, d_conv=3)
    x = torch.randn(1, 6, 8)
    assert model(x).shape == x.shape


@pytest.mark.parametrize("d_model,d_state", [(0, 4), (8, 0)])
def test_invalid_dimensions_raise(d_model, d_state):
    with pytest.raises(ValueError):
        SelectiveSSM(d_model=d_model, d_state=d_state)


def test_invalid_scan_backend_raises():
    with pytest.raises(ValueError):
        SelectiveSSM(8, 4, scan_backend="unknown")
