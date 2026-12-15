import os
import subprocess
import sys
from pathlib import Path

from so101_redcube.isaaclab_scripts import annotate_argv, generate_argv

ROOT = Path(__file__).resolve().parents[1]


def test_annotate_argv_enables_cameras_and_task():
    argv = annotate_argv("in.hdf5", "out.hdf5", headless=True)
    assert "--enable_cameras" in argv and "--auto" in argv and "--headless" in argv
    assert argv[argv.index("--task") + 1] == "SO101-RedCube-Teleop-v0"
    assert argv[argv.index("--input_file") + 1] == "in.hdf5"


def test_generate_argv_uses_camera_task():
    argv = generate_argv("a.hdf5", "g.hdf5", num_demos=500, num_envs=8, headless=True)
    assert "--enable_cameras" in argv
    assert argv[argv.index("--task") + 1] == "SO101-RedCube-Mimic-Camera-v0"
    assert argv[argv.index("--generation_num_trials") + 1] == "500"
    assert argv[argv.index("--num_envs") + 1] == "8"


def test_scripts_exit_cleanly_without_isaaclab_path():
    env = {k: v for k, v in os.environ.items() if k != "ISAACLAB_PATH"}
    for script in ("02_annotate.py", "03_generate.py"):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--input", "x", "--output", "y"],
                           env=env, capture_output=True, text=True)
        assert r.returncode != 0
        assert "ISAACLAB_PATH" in r.stderr + r.stdout
