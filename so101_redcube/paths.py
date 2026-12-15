"""Filesystem locations used across the package and scripts."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = REPO_ROOT / "assets"
ROBOT_USD = ASSET_DIR / "robot" / "so101.usd"  # user-provided, see README
TEXTURE_DIR = ASSET_DIR / "textures"

_MIMIC_SCRIPTS = Path("scripts") / "imitation_learning" / "isaaclab_mimic"


def isaaclab_path() -> Path:
    """Root of the Isaac Lab checkout, taken from $ISAACLAB_PATH.

    The annotate/generate steps run Isaac Lab's own Mimic scripts, so we need to know where they live.
    """
    root = os.environ.get("ISAACLAB_PATH")
    if not root:
        raise SystemExit("ISAACLAB_PATH is not set. Export it, e.g. `export ISAACLAB_PATH=~/IsaacLab`.")
    root = Path(root).expanduser()
    if not (root / _MIMIC_SCRIPTS).is_dir():
        raise SystemExit(f"ISAACLAB_PATH={root} has no {_MIMIC_SCRIPTS} (isaaclab_mimic scripts). Check the path.")
    return root
