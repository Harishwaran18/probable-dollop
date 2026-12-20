import pytest

from knee_mri.config import Config


def test_defaults_are_usable():
    config = Config()
    assert config.data.image_size > 0
    assert config.train.epochs > 0


def test_override_returns_new_object():
    config = Config()
    updated = config.override(train__epochs=3, data__cache_dir="elsewhere")
    assert updated.train.epochs == 3
    assert updated.data.cache_dir == "elsewhere"
    assert config.train.epochs != 3


def test_roundtrip_yaml(tmp_path):
    config = Config().override(train__lr=0.5)
    path = tmp_path / "config.yaml"
    config.save(path)
    assert Config.load(path).train.lr == 0.5


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError):
        Config.from_dict({"train": {"not_a_field": 1}})
