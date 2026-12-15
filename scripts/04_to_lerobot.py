"""Step 04 - convert the generated HDF5 into a LeRobotDataset (robot state + 2 camera videos + actions).

The cube pose recorded by Mimic is dropped: the policy only sees what the real robot sees.

    python scripts/04_to_lerobot.py --input datasets/generated.hdf5 --output datasets/lerobot/redcube
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so101_redcube.convert import convert  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--input", default="datasets/generated.hdf5")
parser.add_argument("--output", default="datasets/lerobot/redcube")
parser.add_argument("--fps", type=int, default=20, help="control rate of the env (dt 0.01 x decimation 5)")
parser.add_argument("--max_demos", type=int, default=None)
parser.add_argument("--overwrite", action="store_true", help="delete --output first if it exists")
args = parser.parse_args()

out = Path(args.output)
if out.exists():
    if not args.overwrite:
        sys.exit(f"{out} already exists; pass --overwrite to replace it")
    shutil.rmtree(out)
out.parent.mkdir(parents=True, exist_ok=True)
n = convert(Path(args.input), out, fps=args.fps, max_demos=args.max_demos)
print(f"wrote {n} episodes to {out}")
