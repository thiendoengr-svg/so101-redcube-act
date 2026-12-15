"""SO-101 red-cube pick-and-place: teleop -> Isaac Lab Mimic (images) -> ACT.

Importing this package registers the gym tasks (Isaac Sim must already be running).
"""

TASKS = {
    "SO101-RedCube-Teleop-v0": "RedCubeTeleopEnvCfg",  # record + annotate teleop demos
    "SO101-RedCube-Mimic-Camera-v0": "RedCubeMimicCameraEnvCfg",  # Mimic generation with images
    "SO101-RedCube-Camera-v0": "RedCubeCameraEnvCfg",  # policy evaluation
}


def _register() -> None:
    try:
        import gymnasium as gym
        import isaaclab  # noqa: F401  (only register inside an Isaac Lab process)
    except ImportError:
        return
    for task, cfg in TASKS.items():
        if task not in gym.registry:
            gym.register(id=task, entry_point="so101_redcube.mimic_env:RedCubeMimicEnv", disable_env_checker=True,
                         kwargs={"env_cfg_entry_point": f"so101_redcube.env_cfg:{cfg}"})


_register()
