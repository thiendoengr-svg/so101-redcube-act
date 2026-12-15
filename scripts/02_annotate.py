"""Step 02 - mark where each teleop demo finishes its subtasks (grasp, place), automatically.

Mimic needs these boundaries to cut demos into segments it can re-target to new cube poses.
The boundaries come from the subtask signals of the env (so101_redcube/mdp.py: grasped, placed).

    export ISAACLAB_PATH=~/IsaacLab
    python scripts/02_annotate.py --input datasets/teleop.hdf5 --output datasets/annotated.hdf5
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so101_redcube.isaaclab_scripts import annotate_argv, ensure_parent, run  # noqa: E402
from so101_redcube.paths import isaaclab_path  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--input", default="datasets/teleop.hdf5")
parser.add_argument("--output", default="datasets/annotated.hdf5")
parser.add_argument("--gui", action="store_true", help="show the replay instead of running headless")
args = parser.parse_args()

isaaclab_path()  # fail early with a clear message
ensure_parent(args.output)
run("annotate_demos.py", annotate_argv(args.input, args.output, headless=not args.gui))
