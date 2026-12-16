import torch
from src.selective_ssm import SelectiveSSM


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
