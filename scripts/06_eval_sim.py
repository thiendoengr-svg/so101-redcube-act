"""Step 06 - evaluate a trained ACT checkpoint in simulation, from camera images only.

Runs `--num_envs` envs in parallel until `--num_rollouts` episodes are done. An episode succeeds when the cube is
on the target (<= 2 cm), released, and the gripper has pulled back - the same success term used to keep demos.
Domain randomisation (lights, colours, camera pose noise) is on, as during data generation.

    python scripts/06_eval_sim.py --checkpoint outputs/act_redcube/checkpoints/last/pretrained_model \
        --num_rollouts 50 --num_envs 10 --headless
"""

import argparse
import json
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True, help="directory with config.json + model.safetensors")
parser.add_argument("--task", default="SO101-RedCube-Camera-v0")
parser.add_argument("--num_rollouts", type=int, default=50)
parser.add_argument("--num_envs", type=int, default=10)
parser.add_argument("--n_action_steps", type=int, default=None, help="execute N actions of each chunk (default: as trained)")
parser.add_argument("--horizon", type=int, default=2200, help="max env steps per episode (20 Hz -> 110 s)")
parser.add_argument("--seed", type=int, default=0, help="same seed = same cube poses, so checkpoints are comparable")
parser.add_argument("--out", default=None, help="optional JSON file with per-episode results")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import so101_redcube  # noqa: E402,F401  (registers the tasks)
from so101_redcube.policy import ActRunner  # noqa: E402


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.recorders = None
    cfg.terminations.time_out = None  # the horizon is counted here
    success_term = cfg.terminations.success
    cfg.terminations.success = None  # check success ourselves so the env does not auto-reset
    env = gym.make(args.task, cfg=cfg).unwrapped
    runner = ActRunner(args.checkpoint, env.device, args.n_action_steps)
    n = env.num_envs

    results, errors_mm, t0 = [], [], time.time()
    while len(results) < args.num_rollouts:
        obs, _ = env.reset()
        runner.reset()
        success = torch.zeros(n, dtype=torch.bool, device=env.device)
        done = torch.zeros_like(success)
        err = torch.full((n,), float("nan"), device=env.device)
        for _ in range(args.horizon):
            obs, _, terminated, truncated, _ = env.step(runner.act(obs["policy"]))
            done |= (terminated | truncated) & ~success  # only if you re-enable a termination term
            new = success_term.func(env, **success_term.params).bool() & ~done
            err = torch.where(new, env.place_error, err)
            success |= new
            done |= success
            if done.all():
                break
        take = min(n, args.num_rollouts - len(results))
        results += success[:take].tolist()
        errors_mm += [e * 1000 for e in err[:take].tolist() if e == e]
        print(f"{len(results)}/{args.num_rollouts} episodes | success {sum(results)} | {time.time() - t0:.0f} s",
              flush=True)

    print(f"\nsuccess {sum(results)}/{len(results)} ({100 * sum(results) / len(results):.0f}%)")
    if errors_mm:
        errors_mm.sort()
        print(f"placement error of successful episodes: median {errors_mm[len(errors_mm) // 2]:.1f} mm")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"success": results, "place_error_mm": errors_mm, "seed": args.seed,
                                              "checkpoint": args.checkpoint}))
    env.close()


if __name__ == "__main__":
    main()
    app.close()
