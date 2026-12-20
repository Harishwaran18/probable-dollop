import pytest
import torch

from knee_mri.losses import AsymmetricLoss, WeightedBCE, build_loss, study_loss


def test_asymmetric_loss_prefers_correct_predictions():
    criterion = AsymmetricLoss()
    targets = torch.tensor([[1.0, 0.0]])
    good = criterion(torch.tensor([[4.0, -4.0]]), targets)
    bad = criterion(torch.tensor([[-4.0, 4.0]]), targets)
    assert float(good) < float(bad)


def test_weighted_bce_pos_weight_increases_positive_penalty():
    targets = torch.tensor([[1.0, 1.0]])
    logits = torch.zeros(1, 2)
    plain = WeightedBCE()(logits, targets)
    weighted = WeightedBCE(torch.tensor([5.0, 5.0]))(logits, targets)
    assert float(weighted) > float(plain)


def test_build_loss_variants():
    assert isinstance(build_loss("asymmetric"), AsymmetricLoss)
    assert isinstance(build_loss("bce"), WeightedBCE)
    with pytest.raises(ValueError):
        build_loss("not_a_loss")


def test_study_loss_adds_slice_supervision():
    criterion = AsymmetricLoss()
    outputs = {
        "logits": torch.zeros(2, 3),
        "slice_logits": torch.zeros(2, 2, 3),
        "attention": torch.zeros(2, 1, 2),
    }
    batch = {
        "labels": torch.zeros(2, 3),
        "slice_labels": torch.zeros(2, 2, 3),
        "has_slice_labels": torch.tensor([1.0, 0.0]),
    }
    plain, parts = study_loss(outputs, batch, criterion, aux_weight=0.0)
    with_aux, aux_parts = study_loss(outputs, batch, criterion, aux_weight=0.5)
    assert "slice" not in parts
    assert "slice" in aux_parts
    assert float(with_aux) > float(plain)
