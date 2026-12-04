"""Lineage check: same model despite float32 rounding, different model when re-run."""
import json
import sys
import types

import numpy as np
import pytest

from augenblick.eval.metric_mesh import camera_centres_agree


def fake_pycolmap(monkeypatch, centres):
    """A pycolmap whose Reconstruction holds images IMG_0..IMG_n at the given centres."""
    class Image:
        def __init__(self, i, centre):
            self.name = f"IMG_{i}.JPG"
            self._centre = centre

        def projection_center(self):
            return self._centre

    class Reconstruction:
        def __init__(self, _path):
            self.images = {i: Image(i, c) for i, c in enumerate(centres)}

    monkeypatch.setitem(sys.modules, "pycolmap", types.SimpleNamespace(Reconstruction=Reconstruction))


def write_cameras(tmp_path, centres):
    path = tmp_path / "cameras.json"
    path.write_text(json.dumps([{"img_name": f"IMG_{i}", "position": list(map(float, c))}
                                for i, c in enumerate(centres)]))
    return path


CENTRES = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 1.0]])


@pytest.mark.parametrize("offset, agree", [
    (0.0, True),
    (7e-7, True),    # float32-quaternion rounding seen on VGGT/DVLT models
    (1e-3, False),   # a re-run SfM
])
def test_lineage_tolerance_scales_with_camera_spread(tmp_path, monkeypatch, offset, agree):
    fake_pycolmap(monkeypatch, CENTRES)
    ok, detail = camera_centres_agree(write_cameras(tmp_path, CENTRES + offset), tmp_path)
    assert ok is agree, detail


def test_lineage_tolerance_follows_the_model_gauge(tmp_path, monkeypatch):
    # The same relative error passes at any model scale.
    big = CENTRES * 1000.0
    fake_pycolmap(monkeypatch, big)
    assert camera_centres_agree(write_cameras(tmp_path, big + 7e-4), tmp_path)[0]
