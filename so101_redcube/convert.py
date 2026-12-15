"""Convert a generated Mimic HDF5 (step 03) into a LeRobotDataset (step 04).

Only what the real robot can observe goes into the dataset:
    observation.state              (19) = joint_pos 6 | joint_vel 6 | ee_pos 3 | ee_quat 4
    observation.images.table_cam   (128, 224, 3) video
    observation.images.wrist_cam   (128, 128, 3) video
    action                         (6)  absolute joint targets
The cube pose stays in the HDF5 (it was only needed by Mimic) and is never shown to the policy.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

STATE_KEYS = ("joint_pos", "joint_vel", "ee_pos", "ee_quat")
IMAGE_KEYS = ("table_cam", "wrist_cam")
REPO_ID = "local/so101_redcube"
TASK = "Pick up the red cube and place it on the target."


def _demo_keys(data: h5py.Group) -> list[str]:
    return sorted(data.keys(), key=lambda k: int(k.split("_")[-1]))


def _check(name: str, demo: h5py.Group) -> None:
    for key in (*(f"obs/{k}" for k in STATE_KEYS + IMAGE_KEYS), "actions"):
        if key not in demo:
            raise ValueError(f"{name}: missing '{key}' (was step 03 run with cameras enabled?)")


def _features(first: h5py.Group) -> dict:
    state_dim = sum(first["obs"][k].shape[1] for k in STATE_KEYS)
    features = {
        "observation.state": {"dtype": "float32", "shape": (state_dim,), "names": None},
        "action": {"dtype": "float32", "shape": (first["actions"].shape[1],), "names": None},
    }
    for cam in IMAGE_KEYS:
        features[f"observation.images.{cam}"] = {
            "dtype": "video", "shape": first["obs"][cam].shape[1:], "names": ["height", "width", "channels"]}
    return features


def convert(hdf5: Path, out: Path, fps: int = 20, max_demos: int | None = None) -> int:
    """Write every demo of `hdf5` (or the first `max_demos`) to a new LeRobotDataset at `out`.

    Returns the number of episodes written. Raises ValueError naming the demo and key if a demo lacks a
    state, image or action array.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # heavy import, keep it local

    with h5py.File(hdf5, "r") as f:
        data = f["data"]
        names = _demo_keys(data)[:max_demos]
        if not names:
            raise ValueError(f"{hdf5}: no demos under /data (did step 03 generate any successful demo?)")
        for name in names:  # validate everything before writing anything
            _check(name, data[name])
        ds = LeRobotDataset.create(repo_id=REPO_ID, fps=fps, features=_features(data[names[0]]), root=Path(out),
                                   robot_type="so101", use_videos=True, image_writer_threads=8)
        for name in names:
            obs = data[name]["obs"]
            state = np.concatenate([obs[k][:] for k in STATE_KEYS], axis=1).astype(np.float32)
            actions = data[name]["actions"][:].astype(np.float32)
            images = {cam: obs[cam][:] for cam in IMAGE_KEYS}
            for t in range(len(actions)):
                frame = {"observation.state": state[t], "action": actions[t], "task": TASK}
                frame.update({f"observation.images.{cam}": images[cam][t] for cam in IMAGE_KEYS})
                ds.add_frame(frame)
            ds.save_episode()
        ds.finalize()
    return len(names)
