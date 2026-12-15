"""Step 05 - train an ACT policy on camera images + robot state (no privileged cube pose).

Hyper-parameters live in configs/act_redcube.json (one key = one `lerobot-train` option); anything given on the
command line after `--` overrides them. Training uses the real-camera-like augmentations of
so101_redcube/transforms.py (photometric only, no shifts).

    python scripts/05_train_act.py --dataset datasets/lerobot/redcube --output outputs/act_redcube
    python scripts/05_train_act.py --steps 200 --output outputs/act_smoke -- --batch_size=8   # quick check
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def train_argv(cfg: dict, dataset: str, output: str, steps: int | None, extra: list[str]) -> list[str]:
    """Build the `lerobot-train` argv: config values, then dataset/output, then user overrides (last wins)."""
    if steps is not None:
        cfg = {**cfg, "steps": steps}
    argv = [f"--{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in cfg.items()]
    argv += ["--dataset.repo_id=local/so101_redcube", f"--dataset.root={dataset}", f"--output_dir={output}",
             f"--job_name={Path(output).name}"]
    return argv + extra


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="datasets/lerobot/redcube")
    parser.add_argument("--output", default="outputs/act_redcube", help="must not exist yet (lerobot-train rule)")
    parser.add_argument("--config", default=str(ROOT / "configs/act_redcube.json"))
    parser.add_argument("--steps", type=int, default=None, help="override the number of training steps")
    args, extra = parser.parse_known_args()
    extra = [a for a in extra if a != "--"]

    from so101_redcube.transforms import install

    install()
    from lerobot.scripts.lerobot_train import main as lerobot_train

    sys.argv = ["lerobot-train", *train_argv(json.loads(Path(args.config).read_text()), args.dataset, args.output,
                                             args.steps, extra)]
    print(" ".join(sys.argv), flush=True)
    lerobot_train()


if __name__ == "__main__":
    main()
