"""Spatial bins, initialization, and trainability of the Places365 pooling heads."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train import build_model, GlobalRegionalPool


@pytest.mark.parametrize("grid, regions", [((2, 1), [3.5, 11.5]), ((2, 2), [2.5, 4.5, 10.5, 12.5])])
def test_pool_concatenates_global_and_spatial_averages(grid, regions):
    features = torch.arange(16, dtype=torch.float32).view(1, 1, 4, 4)
    pooled = GlobalRegionalPool(grid)(features)
    torch.testing.assert_close(pooled, torch.tensor([[7.5, *regions]]))


@pytest.mark.parametrize("pooling, bins", [("global-2x1", 2), ("global-2x2", 4)])
def test_spatial_heads_start_like_control_and_learn_regional_weights(pooling, bins):
    torch.manual_seed(0)
    control = build_model(False).eval()
    control_rng = torch.get_rng_state()
    torch.manual_seed(0)
    model = build_model(False, pooling=pooling).eval()
    assert torch.equal(torch.get_rng_state(), control_rng)
    assert model.fc.in_features == 2048 * (bins + 1)
    image = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        torch.testing.assert_close(model(image), control(image))
    features = torch.randn(2, 2048, 7, 7)
    model.fc(model.avgpool(features)).sum().backward()
    assert model.fc.weight.grad[:, 2048:].abs().sum() > 0
