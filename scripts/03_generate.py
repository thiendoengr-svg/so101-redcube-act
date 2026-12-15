"""Step 03 - multiply the annotated demos with Isaac Lab Mimic, recording camera images.

Each new demo starts from a new random cube pose; Mimic re-targets the grasp segment of a source demo to that
pose and replays the place segment as is. Only successful demos are written. Because the task has cameras,
the output already contains table and wrist images: no privileged state is needed to train the policy.

    export ISAACLAB_PATH=~/IsaacLab
    python scripts/03_generate.py --input datasets/annotated.hdf5 --output datasets/generated.hdf5 --num_demos 500
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so101_redcube.isaaclab_scripts import ensure_parent, generate_argv, run  # noqa: E402
from so101_redcube.paths import isaaclab_path  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--input", default="datasets/annotated.hdf5")
parser.add_argument("--output", default="datasets/generated.hdf5")
parser.add_argument("--num_demos", type=int, default=500, help="number of successful demos to generate")
parser.add_argument("--num_envs", type=int, default=8, help="parallel envs (each renders 2 cameras)")
parser.add_argument("--gui", action="store_true")
args = parser.parse_args()

isaaclab_path()
ensure_parent(args.output)
run("generate_dataset.py", generate_argv(args.input, args.output, args.num_demos, args.num_envs, headless=not args.gui))
