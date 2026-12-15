"""Step 01 - record teleoperation demos with an SO-101 leader arm.

The leader's joint angles are sent as joint targets to the simulated arm (task SO101-RedCube-Teleop-v0).
A demo is saved automatically once the task succeeds (cube on the target, jaw open, gripper pulled back) and has
stayed successful for 10 steps. Keys in the terminal: [r] discard this attempt and reset, [q] quit.

    python scripts/01_record_teleop.py --port /dev/ttyACM0 --leader_id my_leader --num_demos 10
    python scripts/01_record_teleop.py --dry_run --headless          # no hardware: checks that everything starts
"""

import argparse
import select
import sys
import termios
import time
import tty
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--port", help="serial port of the leader arm, e.g. /dev/ttyACM0")
parser.add_argument("--leader_id", default="my_leader", help="id used with lerobot-calibrate")
parser.add_argument("--num_demos", type=int, default=10)
parser.add_argument("--out", default="datasets/teleop.hdf5")
parser.add_argument("--jaw_min_deg", type=float, default=18.5, help="sim jaw never closes further than this")
parser.add_argument("--dry_run", action="store_true", help="fake leader holding the home pose, 30 steps, no saving")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.dry_run and not args.port:
    parser.error("--port is required (or use --dry_run)")
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg  # noqa: E402
from isaaclab.managers import DatasetExportMode  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import so101_redcube  # noqa: E402,F401
from so101_redcube.leader import LeaderArm  # noqa: E402

TASK = "SO101-RedCube-Teleop-v0"
CONTROL_DT = 0.05  # 20 Hz, same as the env
HOLD_STEPS = 10  # success must hold this long, so a cube still sliding is not counted


class FakeLeader:
    def read(self) -> np.ndarray:
        return np.zeros(6, dtype=np.float32)

    def close(self) -> None:
        pass


def poll_key() -> str | None:
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.read(1).lower()
    return None


def main() -> None:
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = parse_env_cfg(TASK, num_envs=1)
    cfg.terminations.time_out = None
    success = cfg.terminations.success
    cfg.terminations.success = None  # we decide when an episode ends
    cfg.recorders = ActionStateRecorderManagerCfg()
    cfg.recorders.dataset_export_dir_path = str(out.parent)
    cfg.recorders.dataset_filename = out.stem
    cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    env = gym.make(TASK, cfg=cfg).unwrapped

    def reset() -> None:
        env.sim.reset()
        env.recorder_manager.reset()
        env.reset()

    leader = FakeLeader() if args.dry_run else LeaderArm(args.port, args.leader_id, args.jaw_min_deg)
    reset()
    saved, held, steps = 0, 0, 0
    tty_state = None
    if sys.stdin.isatty():
        tty_state = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin)
    print(f"[INFO] Recording to {out}. Keys: [r] discard + reset, [q] quit.")
    try:
        while app.is_running() and saved < args.num_demos:
            t0 = time.time()
            key = poll_key()
            if key == "q":
                break
            if key == "r":
                print("[INFO] Discarded, new cube pose.")
                reset()
                held = 0
                continue
            action = torch.as_tensor(leader.read(), device=env.device).unsqueeze(0)
            env.recorder_manager.record_pre_step()
            env.step(action)
            env.recorder_manager.record_post_step()
            steps += 1
            if args.dry_run and steps >= 30:
                print("[DRY RUN OK] 30 steps with a fake leader.")
                break

            held = held + 1 if bool(success.func(env, **success.params)[0]) else 0
            if held >= HOLD_STEPS:
                env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
                env.recorder_manager.set_success_to_episodes([0], torch.tensor([[True]], device=env.device))
                env.recorder_manager.export_episodes([0])
                saved = env.recorder_manager.exported_successful_episode_count
                print(f"[SAVED] demo {saved}/{args.num_demos}. Bring the leader back to the home pose.")
                reset()
                held = 0
            time.sleep(max(0.0, CONTROL_DT - (time.time() - t0)))
    finally:
        if tty_state is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, tty_state)
        leader.close()
        env.close()
    print(f"[DONE] {saved} demos in {out}")


if __name__ == "__main__":
    main()
    app.close()
