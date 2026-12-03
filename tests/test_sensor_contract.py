import copy
from pathlib import Path

import pytest
import torch
import yaml

from robofinals_lite.sensor_buffers import ImageSampleHold
from robofinals_lite.sensor_contract import intrinsic_matrix, load_profiles

PATH = Path(__file__).resolve().parents[1] / "configs/sensors/profiles.yaml"


def test_partial_render_preserves_pixels_with_unchanged_stamp():
    frames = torch.arange(36, dtype=torch.uint8).reshape(2, 2, 3, 3)
    stamps = torch.tensor([0.04, 0.04])
    cache = ImageSampleHold(frames, stamps)
    saved = cache.sample(frames, stamps)
    cache.reset(torch.tensor([0]))
    overwritten = frames + 10
    result = cache.sample(overwritten, torch.tensor([0.0, 0.04]))
    assert torch.equal(result[0], overwritten[0])
    assert torch.equal(result[1], frames[1])
    # A normal capture refreshes each world; previously returned observations survive.
    assert torch.equal(cache.sample(overwritten, torch.tensor([0.04, 0.08])), overwritten)
    assert torch.equal(saved, frames)
    # Reset at time zero is still a new image, despite an identical timestamp.
    cache.reset(torch.tensor([0, 1]))
    assert torch.equal(cache.sample(frames, torch.tensor([0.04, 0.08])), frames)


def test_manager_owned_copy_survives_reuse_of_sample_buffer():
    pixels = torch.zeros((2, 3, 4, 3), dtype=torch.uint8)
    stamps = torch.zeros(2)
    cache = ImageSampleHold(pixels, stamps)
    # The pinned Isaac Lab manager clones each observation term on receipt.
    published = cache.sample(pixels, stamps, copy=False).clone()
    cache.sample(pixels + 20, stamps + 0.04, copy=False)
    assert not published.any()


def test_current_camera_contract():
    data = load_profiles(PATH)
    assert data["profiles"]["head-right-wrist"] == ["head", "right_wrist"]
    matrix = intrinsic_matrix(data["cameras"]["head"])
    assert matrix[0][0] == pytest.approx(146.61297, abs=1e-4)
    assert matrix[0][2] == 160 and matrix[1][2] == 120


@pytest.mark.parametrize("key,value", [
    ("quaternion_xyzw", [0, 0, 0, 0]),
    ("position_m", [0, float("nan"), 0]),
    ("parent", "/World/Camera"),
    ("observation_key", "proprio"),
    ("width", True),
    ("period_s", 0.03),
    ("clipping_range_m", [1, 0.1]),
    ("focal_length", 0),
])
def test_reject_ambiguous_camera_edits(tmp_path, key, value):
    data = copy.deepcopy(yaml.safe_load(PATH.read_text()))
    data["cameras"]["head"][key] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        load_profiles(path)
