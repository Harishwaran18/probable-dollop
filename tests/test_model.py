import numpy as np
import torch

from knee_mri.explain import gradcam
from knee_mri.labels import NUM_LABELS, NUM_SEQUENCES
from knee_mri.models import build_model, count_parameters


def test_forward_shapes_and_attention_normalisation():
    model = build_model(width=8, dropout=0.0)
    images = torch.rand(2, NUM_SEQUENCES, 5, 32, 32)
    outputs = model(images)
    assert outputs["logits"].shape == (2, NUM_LABELS)
    assert outputs["slice_logits"].shape == (2, NUM_SEQUENCES, 5, NUM_LABELS)
    attention = outputs["attention"]
    assert attention.shape == (2, NUM_SEQUENCES, 5)
    sums = attention.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_missing_sequence_is_ignored():
    torch.manual_seed(0)
    model = build_model(width=8, dropout=0.0).eval()
    images = torch.rand(1, NUM_SEQUENCES, 4, 32, 32)
    mask = torch.tensor([[1.0, 1.0, 0.0]])

    baseline = model(images, mask)["logits"]
    modified = images.clone()
    modified[:, 2] = 5.0  # content of an absent sequence must not matter
    changed = model(modified, mask)["logits"]

    assert torch.allclose(baseline, changed, atol=1e-5)
    assert model(images, mask)["attention"][0, 2].abs().sum().item() == 0.0


def test_parameter_count_is_positive():
    assert count_parameters(build_model(width=8)) > 0


def test_gradcam_shape_and_range():
    torch.manual_seed(0)
    model = build_model(width=8, dropout=0.0).eval()
    images = torch.rand(1, NUM_SEQUENCES, 4, 32, 32)
    cam = gradcam(model, images, label_index=0, seq_index=0, slice_index=1)
    assert cam.shape == (32, 32)
    assert np.isfinite(cam).all()
    assert cam.min() >= 0.0 and cam.max() <= 1.0 + 1e-6
