"""Read an SO-101 leader arm and convert it to sim joint angles.

`lerobot-calibrate` writes homing offsets into the servos so that the pose held during calibration (arm in the
middle of its range, which is also the sim zero pose) reads 2047 on every servo. After that, sim angle is simply
(raw - 2047) * pi / 2048 for each joint.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

MOTORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]  # LeRobot names
HOME_RAW = 2047
RAD_PER_TICK = math.pi / 2048.0
CALIBRATE_HINT = ("lerobot-calibrate --teleop.type=so101_leader --teleop.port=<PORT> --teleop.id={id}")


def raw_to_sim(raw: np.ndarray, jaw_min_deg: float = 18.5) -> np.ndarray:
    """Raw servo positions (6,) -> sim joint angles in rad (6,), same order as `robot.JOINTS`.

    The jaw is clamped at `jaw_min_deg`: squeezing the leader harder than the sim jaw can close on the 4 cm cube
    would only push the fingers into the cube.
    """
    q = (np.asarray(raw, dtype=np.float64) - HOME_RAW) * RAD_PER_TICK
    q[5] = max(q[5], math.radians(jaw_min_deg))
    return q.astype(np.float32)


def calibration_file(leader_id: str, root: Path | None = None) -> Path:
    """Path of the LeRobot calibration JSON for this leader; exits with the command to create it if missing."""
    if root is None:
        from lerobot.utils.constants import HF_LEROBOT_CALIBRATION as root
    path = Path(root) / "teleoperators" / "so101_leader" / f"{leader_id}.json"
    if not path.is_file():
        raise SystemExit(f"No calibration for leader '{leader_id}' ({path}). Run first:\n  "
                         + CALIBRATE_HINT.format(id=leader_id))
    return path


class LeaderArm:
    """SO-101 leader read through LeRobot's Feetech bus (calibration from `lerobot-calibrate`)."""

    def __init__(self, port: str, leader_id: str, jaw_min_deg: float = 18.5):
        from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig

        calibration_file(leader_id)
        self.jaw_min_deg = jaw_min_deg
        self.dev = SO101Leader(SO101LeaderConfig(port=port, id=leader_id))
        self.dev.connect(calibrate=False)
        # connect() applies LeRobot's standard servo setup (torque off, acceleration, operating mode), exactly as
        # lerobot-teleoperate does. Calibration/homing offsets are never rewritten here: on mismatch we stop.
        if not self.dev.is_calibrated:
            self.dev.disconnect()
            raise SystemExit(f"Leader '{leader_id}' on {port} does not match its calibration file. Re-run:\n  "
                             + CALIBRATE_HINT.format(id=leader_id))

    def read(self) -> np.ndarray:
        raw = self.dev.bus.sync_read("Present_Position", normalize=False)
        return raw_to_sim(np.array([raw[m] for m in MOTORS]), self.jaw_min_deg)

    def close(self) -> None:
        self.dev.disconnect()
