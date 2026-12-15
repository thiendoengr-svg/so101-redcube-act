import math

import numpy as np
import pytest

from so101_redcube import leader


def test_home_maps_to_zero():
    # LeRobot calibration writes homing offsets so the pose held during calibration reads 2047 on every servo,
    # and that pose is the sim's zero pose.
    raw = np.full(6, 2047)
    np.testing.assert_allclose(leader.raw_to_sim(raw, jaw_min_deg=0.0), np.zeros(6), atol=1e-6)


def test_quarter_turn_is_half_pi():
    raw = np.array([2047 + 1024, 2047 - 1024, 2047, 2047, 2047, 2047])
    q = leader.raw_to_sim(raw, jaw_min_deg=0.0)
    assert q[0] == pytest.approx(math.pi / 2, abs=1e-3)
    assert q[1] == pytest.approx(-math.pi / 2, abs=1e-3)


def test_jaw_clamped_to_minimum():
    raw = np.full(6, 2047)
    raw[5] = 1500  # squeezed further than the sim jaw can close on a 4 cm cube
    assert leader.raw_to_sim(raw, jaw_min_deg=18.5)[5] == pytest.approx(math.radians(18.5))


def test_missing_calibration_explains_fix(tmp_path):
    with pytest.raises(SystemExit, match="lerobot-calibrate"):
        leader.calibration_file("my_leader", root=tmp_path)


def test_existing_calibration_found(tmp_path):
    f = tmp_path / "teleoperators" / "so101_leader" / "my_leader.json"
    f.parent.mkdir(parents=True)
    f.write_text("{}")
    assert leader.calibration_file("my_leader", root=tmp_path) == f
