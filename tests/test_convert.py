"""Step 04: HDF5 (from step 03) -> LeRobotDataset."""
import h5py
import numpy as np
import pytest

lerobot = pytest.importorskip("lerobot")

from so101_redcube.convert import convert  # noqa: E402

T = 5


def _make_hdf5(path, n_demos=2, drop=None):
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        data = f.create_group("data")
        for i in range(n_demos):
            obs = data.create_group(f"demo_{i}/obs")
            obs["joint_pos"] = rng.normal(size=(T, 6)).astype(np.float32)
            obs["joint_vel"] = rng.normal(size=(T, 6)).astype(np.float32)
            obs["ee_pos"] = rng.normal(size=(T, 3)).astype(np.float32)
            obs["ee_quat"] = rng.normal(size=(T, 4)).astype(np.float32)
            obs["table_cam"] = rng.integers(0, 255, size=(T, 128, 224, 3), dtype=np.uint8)
            obs["wrist_cam"] = rng.integers(0, 255, size=(T, 128, 128, 3), dtype=np.uint8)
            if drop:
                del obs[drop]
            data[f"demo_{i}/actions"] = rng.normal(size=(T, 6)).astype(np.float32)


def test_convert_counts_episodes_and_frames(tmp_path):
    src = tmp_path / "gen.hdf5"
    _make_hdf5(src)
    n = convert(src, tmp_path / "ds")
    assert n == 2

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/so101_redcube", root=tmp_path / "ds")
    assert ds.num_frames == 2 * T
    item = ds[0]
    assert item["action"].shape == (6,)
    assert item["observation.state"].shape == (19,)
    assert item["observation.images.table_cam"].shape == (3, 128, 224)
    assert item["observation.images.wrist_cam"].shape == (3, 128, 128)


def test_convert_max_demos(tmp_path):
    src = tmp_path / "gen.hdf5"
    _make_hdf5(src, n_demos=3)
    assert convert(src, tmp_path / "ds", max_demos=1) == 1


def test_convert_missing_camera_names_key(tmp_path):
    src = tmp_path / "gen.hdf5"
    _make_hdf5(src, drop="wrist_cam")
    with pytest.raises(ValueError, match="wrist_cam"):
        convert(src, tmp_path / "ds")


def test_convert_empty_file_says_no_demos(tmp_path):
    src = tmp_path / "empty.hdf5"
    with h5py.File(src, "w") as f:
        f.create_group("data")
    with pytest.raises(ValueError, match="no demos"):
        convert(src, tmp_path / "ds")
