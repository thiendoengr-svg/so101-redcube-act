"""Smoke test for one task (needs Isaac Sim + GPU; not collected by pytest). One task per process:
Isaac Sim cannot create a second simulation after closing the first.

    for t in SO101-RedCube-Teleop-v0 SO101-RedCube-Mimic-Camera-v0 SO101-RedCube-Camera-v0; do
        python tests/smoke_envs.py --task $t --headless; done
"""
import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import so101_redcube  # noqa: E402,F401

out = Path("outputs"); out.mkdir(exist_ok=True)
for task in [args.task]:
    cfg = parse_env_cfg(task, num_envs=2)
    env = gym.make(task, cfg=cfg).unwrapped
    obs, _ = env.reset()
    pol = obs["policy"]
    q = env.scene["robot"].data.joint_pos.clone()
    for _ in range(20):
        obs, _, term, trunc, _ = env.step(q)
    pol = obs["policy"]
    shapes = {k: tuple(v.shape) for k, v in pol.items()}
    print(task, shapes)
    assert shapes["joint_pos"] == (2, 6) and shapes["joint_vel"] == (2, 6)
    assert shapes["ee_pos"] == (2, 3) and shapes["ee_quat"] == (2, 4)
    assert not bool(term.any()), "success must be False right after reset"
    if "Camera" in task:
        assert shapes["table_cam"] == (2, 128, 224, 3), shapes["table_cam"]
        assert shapes["wrist_cam"] == (2, 128, 128, 3), shapes["wrist_cam"]
        assert pol["table_cam"].dtype == torch.uint8
        import cv2

        img = np.hstack([pol["table_cam"][0].cpu().numpy(), pol["wrist_cam"][0].cpu().numpy()])
        cv2.imwrite(str(out / f"smoke_{task}.png"), img[..., ::-1])
    sig = env.get_subtask_term_signals()
    assert set(sig) == {"grasp", "place"} and not bool(sig["grasp"].any())
    env.close()
print("SMOKE OK")
app.close()
