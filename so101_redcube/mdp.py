"""Observation, subtask-signal, success and reset functions for the red-cube task."""

import math

import torch
from isaaclab.envs import ManagerBasedRLEnv, mdp
from isaaclab.managers import SceneEntityCfg

CUBE_HALF = 0.02  # m, 4 cm cube


def _jaw(env: ManagerBasedRLEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    return robot.data.joint_pos[:, robot.find_joints("Jaw")[0][0]]


def _tip(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Gripper tip position in world frame (the `ee_frame` sensor sits 10 cm below the gripper link)."""
    return env.scene["ee_frame"].data.target_pos_w[:, 0, :]


def _target_w(env: ManagerBasedRLEnv, target) -> torch.Tensor:
    return env.scene.env_origins + torch.tensor(target, device=env.device)


# ----- observations (policy group) -------------------------------------------------------------------------
def ee_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Gripper tip position relative to the robot base."""
    return _tip(env) - env.scene["robot"].data.root_pos_w


def ee_quat(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.scene["ee_frame"].data.target_quat_w[:, 0, :]


def cube_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Cube position relative to the robot base (privileged; recorded for analysis, not used by the image policy)."""
    return env.scene["cube_red"].data.root_pos_w - env.scene["robot"].data.root_pos_w


# ----- subtask signals (Mimic splits each demo where these flip to True) -----------------------------------
def grasped(env: ManagerBasedRLEnv, lift: float = 0.041, jaw_closed: float = 0.5, near: float = 0.05) -> torch.Tensor:
    """Cube lifted off the table, jaw closed and tip close to the cube."""
    cube = env.scene["cube_red"].data.root_pos_w
    lifted = (cube[:, 2] - env.scene.env_origins[:, 2]) > lift
    close = torch.linalg.vector_norm(cube - _tip(env), dim=-1) < near
    return lifted & (_jaw(env) < jaw_closed) & close


def placed(env: ManagerBasedRLEnv, target, radius: float = 0.02, jaw_open: float = 0.6) -> torch.Tensor:
    """Cube within `radius` of the target (xy) and jaw open."""
    err = torch.linalg.vector_norm((env.scene["cube_red"].data.root_pos_w - _target_w(env, target))[:, :2], dim=-1)
    return (err < radius) & (_jaw(env) > jaw_open)


# ----- success ---------------------------------------------------------------------------------------------
def placed_and_retracted(env: ManagerBasedRLEnv, target, radius: float = 0.02, away: float = 0.06) -> torch.Tensor:
    """Cube within `radius` of the target, resting on the table, jaw open and the tip pulled back >= `away`.

    Requiring the retreat makes demos (and the policy) include the release-and-retract motion instead of
    ending the instant the jaw opens.
    """
    cube = env.scene["cube_red"].data.root_pos_w
    err = torch.linalg.vector_norm((cube - _target_w(env, target))[:, :2], dim=-1)
    env.place_error = err.clone()  # read by the evaluation script
    on_table = (cube[:, 2] - env.scene.env_origins[:, 2]) < CUBE_HALF + 0.01
    top = cube + torch.tensor([0.0, 0.0, CUBE_HALF], device=env.device)
    gap = torch.linalg.vector_norm(_tip(env) - top, dim=-1)
    return (err <= radius) & on_table & (_jaw(env) >= 0.6) & (gap >= away)


# ----- reset -----------------------------------------------------------------------------------------------
def reset_cube(env: ManagerBasedRLEnv, env_ids: torch.Tensor, half_xy, yaw_deg: float, lift: float = 0.003,
               asset_cfg: SceneEntityCfg = SceneEntityCfg("cube_red")) -> None:
    """Uniform cube position (+-half_xy around its default) and yaw (+-yaw_deg).

    The cube is placed `lift` m above the table and drops onto it: teleporting a cube that is still in contact
    keeps PhysX friction anchors from the old pose and makes it twist a few degrees on the first step.
    """
    yaw = math.radians(yaw_deg)
    pose_range = {"x": (-half_xy[0], half_xy[0]), "y": (-half_xy[1], half_xy[1]), "z": (lift, lift), "yaw": (-yaw, yaw)}
    mdp.reset_root_state_uniform(env, env_ids, pose_range, {}, asset_cfg)
