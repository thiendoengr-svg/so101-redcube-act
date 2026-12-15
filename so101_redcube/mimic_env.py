"""Isaac Lab Mimic interface for the SO-101.

Mimic works with end-effector poses: it re-targets each demo segment to the new cube pose, then asks the env to
turn the wanted tip pose into an action. Our actions are joint targets, so that conversion is one step of
damped least-squares inverse kinematics on the 5 arm joints.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.envs import ManagerBasedRLMimicEnv
from isaaclab.utils.math import axis_angle_from_quat, matrix_from_quat, quat_from_matrix, skew_symmetric_matrix

EEF = "robot"  # eef name used in subtask_configs and in the annotated dataset
ROT_WEIGHT = 0.2  # m per rad: 5 joints cannot reach every 6-D pose, so position wins over orientation
DAMPING = 0.01  # damped least squares, keeps dq bounded near singular poses


def _pose(pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    pose = torch.eye(4, device=pos.device).repeat(pos.shape[0], 1, 1)
    pose[:, :3, :3] = matrix_from_quat(quat)
    pose[:, :3, 3] = pos
    return pose


class RedCubeMimicEnv(ManagerBasedRLMimicEnv):
    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        robot = self.scene["robot"]
        self.eef_idx = robot.find_bodies("gripper")[0][0]
        self.jacobi_idx = self.eef_idx - 1 if robot.is_fixed_base else self.eef_idx  # fixed base: no root row

    def _reset_idx(self, env_ids: Sequence[int]) -> None:
        super()._reset_idx(env_ids)
        # Without cameras nothing refreshes kinematics after a reset, and the first observation of the new episode
        # would still show the last pose of the previous one.
        if not self.sim.has_rtx_sensors():
            self.sim.forward()

    # Poses handed to Mimic are local to each env (minus env_origins), so demos recorded in env 0 can be
    # re-played in any of the parallel envs.
    def get_robot_eef_pose(self, eef_name: str = EEF, env_ids: Sequence[int] | None = None) -> torch.Tensor:
        ids = slice(None) if env_ids is None else env_ids
        frame = self.scene["ee_frame"].data
        return _pose(frame.target_pos_w[ids, 0] - self.scene.env_origins[ids], frame.target_quat_w[ids, 0])

    def get_object_poses(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        ids = slice(None) if env_ids is None else env_ids
        cube = self.scene["cube_red"].data
        return {"cube_red": _pose(cube.root_pos_w[ids] - self.scene.env_origins[ids], cube.root_quat_w[ids])}

    def get_subtask_term_signals(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        ids = slice(None) if env_ids is None else env_ids
        signals = self.observation_manager.compute_group("subtask_terms")
        return {name: signals[name][ids].bool() for name in ("grasp", "place")}

    def target_eef_pose_to_action(self, target_eef_pose_dict: dict, gripper_action_dict: dict,
                                  action_noise_dict: dict | None = None, env_id: int = 0) -> torch.Tensor:
        robot = self.scene["robot"]
        target = target_eef_pose_dict[EEF]
        current = self.get_robot_eef_pose(EEF, [env_id])[0]
        d_pos = target[:3, 3] - current[:3, 3]
        d_rot = axis_angle_from_quat(quat_from_matrix(target[:3, :3] @ current[:3, :3].T))

        # PhysX gives the Jacobian of the gripper link origin; the error is measured at the tip 10 cm away.
        # Shift it: v_tip = v_link + w x r = v_link - [r]x w.
        jac = robot.root_physx_view.get_jacobians()[env_id, self.jacobi_idx, :, :5].clone()
        r = self.scene["ee_frame"].data.target_pos_w[env_id, 0] - robot.data.body_pos_w[env_id, self.eef_idx]
        jac[:3] -= skew_symmetric_matrix(r.unsqueeze(0))[0] @ jac[3:]

        w = torch.tensor([1.0, 1.0, 1.0, ROT_WEIGHT, ROT_WEIGHT, ROT_WEIGHT], device=self.device)
        jw, err = w.unsqueeze(-1) * jac, (w * torch.cat([d_pos, d_rot])).unsqueeze(-1)
        dq = (jw.T @ torch.linalg.solve(jw @ jw.T + DAMPING**2 * torch.eye(6, device=self.device), err)).squeeze(-1)

        # Integrate on the previous command, not on the measured joints: the arm sags under gravity and while holding
        # the cube, and adding dq to the command acts like an integrator that removes that steady-state error.
        # At the first step of an episode the old command belongs to the previous episode, so start from the joints.
        prev = robot.data.joint_pos_target[env_id, :5]
        if int(self.episode_length_buf[env_id]) == 0:
            prev = robot.data.joint_pos[env_id, :5]
        limits = robot.data.soft_joint_pos_limits[env_id, :5]
        arm = (prev + dq).clamp(limits[:, 0], limits[:, 1])
        if action_noise_dict is not None and EEF in action_noise_dict:
            arm = arm + action_noise_dict[EEF] * torch.randn_like(arm)
        return torch.cat([arm, gripper_action_dict[EEF].view(-1)])

    def action_to_target_eef_pose(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
        # Joint targets are reached within one step at 20 Hz, so the current tip pose is a good stand-in.
        return {EEF: self.get_robot_eef_pose(EEF)}

    def actions_to_gripper_actions(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        return {EEF: actions[..., -1:]}
