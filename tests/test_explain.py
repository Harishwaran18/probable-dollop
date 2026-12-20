import base64

import numpy as np

from knee_mri.explain import (
    attention_figure,
    figure_to_base64,
    gradcam_figure,
    save_attention_strips,
)


def test_attention_figure_and_base64():
    rng = np.random.default_rng(0)
    volume = rng.random((8, 24, 24))
    attention = rng.random(8)
    figure = attention_figure(volume, attention, title="sag pd fs", max_slices=4)
    payload = figure_to_base64(figure)
    assert len(payload) > 500
    assert base64.b64decode(payload)[:8] == b"\x89PNG\r\n\x1a\n"


def test_save_attention_strips(tmp_path):
    volume = np.random.default_rng(1).random((6, 16, 16))
    attention = np.linspace(0, 1, 18).reshape(3, 6)
    paths = save_attention_strips(
        {"sag_pd_fs": volume, "cor_pd_fs": volume}, attention, tmp_path, max_slices=3
    )
    assert set(paths) == {"sag_pd_fs", "cor_pd_fs"}
    assert all(path.exists() for path in paths.values())


def test_gradcam_figure():
    volume = np.random.default_rng(2).random((5, 20, 20))
    heatmap = np.random.default_rng(3).random((20, 20))
    figure = gradcam_figure(volume, heatmap, slice_index=2, label="acl_tear")
    assert len(figure_to_base64(figure)) > 500
