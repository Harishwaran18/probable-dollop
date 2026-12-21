"""Pretrained backbone wiring: shapes, freezing, Grad-CAM target, bad names."""

from __future__ import annotations

import pytest
import torch

from knee_mri.labels import NUM_LABELS
from knee_mri.models import TORCHVISION_BACKBONES, TorchvisionEncoder, build_model


def test_torchvision_encoder_adapts_first_conv_to_one_channel():
    encoder = TorchvisionEncoder("resnet18", pretrained=False)
    assert encoder.out_dim == 512
    features = encoder(torch.rand(2, 1, 64, 64))
    assert features.shape == (2, 512)
    first = next(m for m in encoder.modules() if isinstance(m, torch.nn.Conv2d))
    assert first.in_channels == 1


def test_backbone_model_forward_matches_scratch_contract():
    model = build_model(width=8, backbone="resnet18")
    image = torch.rand(2, 3, 4, 64, 64)
    seq_mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    outputs = model(image, seq_mask)
    assert outputs["logits"].shape == (2, NUM_LABELS)
    assert outputs["attention"].shape == (2, 3, 4)
    # absent sequences get exactly zero attention, as with the scratch encoder
    assert torch.allclose(outputs["attention"][0, 2], torch.zeros(4))
    assert torch.allclose(outputs["attention"].sum(dim=-1)[1], torch.ones(3), atol=1e-5)


def test_gradcam_target_is_a_module_inside_the_backbone():
    model = build_model(width=8, backbone="resnet18")
    target = model.gradcam_target_layer()
    assert isinstance(target, torch.nn.Module)
    names = {name for name, module in model.named_modules() if module is target}
    assert names, "Grad-CAM target must be reachable from the model"


def test_state_dict_has_no_duplicate_target_layer_entries():
    """Grad-CAM target must be a property, not a second registration."""
    for backbone in ("scratch", "resnet18"):
        model = build_model(width=8, backbone=backbone)
        keys = list(model.state_dict())
        assert not [k for k in keys if "target_layer" in k]
        assert len(keys) == len(set(keys))


def test_state_dict_round_trips_into_a_fresh_model():
    model = build_model(width=8, backbone="resnet18")
    clone = build_model(width=8, backbone="resnet18")
    clone.load_state_dict(model.state_dict())
    model.eval()
    clone.eval()  # train mode would update BatchNorm statistics between forwards
    image = torch.rand(1, 3, 2, 32, 32)
    with torch.no_grad():
        assert torch.allclose(model(image)["logits"], clone(image)["logits"], atol=1e-5)


def test_freezing_the_encoder_stops_its_gradients():
    model = build_model(width=8, backbone="resnet18")
    model.set_encoder_trainable(False)
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.study_head.parameters())

    image = torch.rand(2, 3, 2, 32, 32)
    model(image)["logits"].sum().backward()
    assert all(p.grad is None for p in model.encoder.parameters())

    model.set_encoder_trainable(True)
    assert all(p.requires_grad for p in model.encoder.parameters())


def test_unknown_backbone_is_rejected_with_the_supported_list():
    with pytest.raises(ValueError, match="unknown backbone"):
        build_model(backbone="not-a-backbone")


def test_supported_backbones_are_importable():
    assert "resnet18" in TORCHVISION_BACKBONES
    assert "efficientnet_b0" in TORCHVISION_BACKBONES
