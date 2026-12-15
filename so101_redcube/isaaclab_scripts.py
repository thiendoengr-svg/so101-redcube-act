"""Run Isaac Lab's own Mimic scripts (annotate_demos.py, generate_dataset.py) on our tasks.

We do not copy those scripts: we register our tasks, rewrite sys.argv and execute them in this process.
"""

import runpy
import sys
from pathlib import Path

from .paths import REPO_ROOT, isaaclab_path

ANNOTATE_TASK = "SO101-RedCube-Teleop-v0"  # no cameras needed to find the subtask boundaries
GENERATE_TASK = "SO101-RedCube-Mimic-Camera-v0"  # cameras on, so generated demos contain images


def annotate_argv(input_file: str, output_file: str, headless: bool = True) -> list[str]:
    argv = ["--task", ANNOTATE_TASK, "--input_file", input_file, "--output_file", output_file, "--auto",
            "--enable_cameras"]
    return argv + (["--headless"] if headless else [])


def generate_argv(input_file: str, output_file: str, num_demos: int, num_envs: int, headless: bool = True) -> list[str]:
    argv = ["--task", GENERATE_TASK, "--input_file", input_file, "--output_file", output_file,
            "--generation_num_trials", str(num_demos), "--num_envs", str(num_envs), "--enable_cameras"]
    return argv + (["--headless"] if headless else [])


def run(script_name: str, argv: list[str]) -> None:
    script = isaaclab_path() / "scripts" / "imitation_learning" / "isaaclab_mimic" / script_name
    sys.path.insert(0, str(REPO_ROOT))
    import so101_redcube  # noqa: F401  registers the tasks before the script looks them up

    sys.argv = [str(script)] + argv
    runpy.run_path(str(script), run_name="__main__")


def ensure_parent(path: str) -> None:
    Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
