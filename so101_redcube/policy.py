"""Run a trained LeRobot ACT checkpoint on a batch of Isaac Lab envs.

The policy predicts a chunk of `n_action_steps` actions, executes them one per env step, then predicts again.
Every env in the batch is reset together (one rollout = one episode per env), so a single shared queue is enough.
"""
from __future__ import annotations

import torch

from so101_redcube.convert import STATE_KEYS


def obs_to_batch(obs: dict[str, torch.Tensor], cameras: list[str]) -> dict[str, torch.Tensor]:
    """Isaac observation dict -> LeRobot batch, in the same layout step 04 wrote to the dataset.

    State = joint_pos | joint_vel | ee_pos | ee_quat (19). Images (N, H, W, 3) uint8 -> (N, 3, H, W) float in [0, 1],
    which is how LeRobot decodes the training videos. Privileged terms such as cube_pos are not passed on.
    """
    n = obs[STATE_KEYS[0]].shape[0]
    batch = {"observation.state": torch.cat([obs[k].reshape(n, -1) for k in STATE_KEYS], dim=1).float()}
    for cam in cameras:
        batch[f"observation.images.{cam}"] = obs[cam].permute(0, 3, 1, 2).float() / 255.0
    return batch


def action_steps(requested: int | None, trained: int, chunk: int) -> int:
    """Actions executed per predicted chunk: as trained unless overridden, never more than the chunk holds."""
    return min(trained if requested is None else requested, chunk)


class ActRunner:
    """Load model + normalisation pipelines from a `pretrained_model` directory and act on Isaac observations."""

    def __init__(self, checkpoint: str, device, n_action_steps: int | None = None):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.processor import PolicyProcessorPipeline
        from lerobot.processor.converters import (
            batch_to_transition,
            policy_action_to_transition,
            transition_to_batch,
            transition_to_policy_action,
        )

        config = PreTrainedConfig.from_pretrained(checkpoint)
        config.device = str(device)
        config.n_action_steps = action_steps(n_action_steps, config.n_action_steps, config.chunk_size)
        self.policy = ACTPolicy.from_pretrained(checkpoint, config=config).to(device).eval()
        self.pre = PolicyProcessorPipeline.from_pretrained(
            checkpoint, "policy_preprocessor.json", to_transition=batch_to_transition, to_output=transition_to_batch,
            overrides={"device_processor": {"device": str(device)}})
        self.post = PolicyProcessorPipeline.from_pretrained(
            checkpoint, "policy_postprocessor.json", to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action)
        self.cameras = [k.removeprefix("observation.images.") for k in config.image_features]
        self.n_steps = config.n_action_steps
        self.device = device
        self.reset()

    def reset(self) -> None:
        self.chunk, self.i = None, self.n_steps

    @torch.no_grad()
    def act(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """One call per env step; returns (num_envs, 6) absolute joint targets in rad."""
        if self.i >= self.n_steps:
            chunk = self.policy.predict_action_chunk(self.pre(obs_to_batch(obs, self.cameras)))
            self.chunk, self.i = self.post(chunk).to(self.device)[:, : self.n_steps], 0
        action = self.chunk[:, self.i]
        self.i += 1
        return action
