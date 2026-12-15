"""Isaac observations must reach the policy in exactly the layout step 04 wrote to the dataset."""
import pytest

torch = pytest.importorskip("torch")

from so101_redcube.convert import STATE_KEYS  # noqa: E402
from so101_redcube.policy import obs_to_batch  # noqa: E402


def test_obs_to_batch_matches_dataset_layout():
    n = 2
    obs = {
        "joint_pos": torch.full((n, 6), 1.0), "joint_vel": torch.full((n, 6), 2.0),
        "ee_pos": torch.full((n, 3), 3.0), "ee_quat": torch.full((n, 4), 4.0),
        "cube_pos": torch.full((n, 3), 9.0),  # privileged: must never reach the policy
        "table_cam": torch.full((n, 128, 224, 3), 255, dtype=torch.uint8),
        "wrist_cam": torch.zeros((n, 128, 128, 3), dtype=torch.uint8),
    }
    batch = obs_to_batch(obs, cameras=["table_cam", "wrist_cam"])
    assert STATE_KEYS == ("joint_pos", "joint_vel", "ee_pos", "ee_quat")
    state = batch["observation.state"]
    assert state.shape == (n, 19) and state.dtype == torch.float32
    assert state[0].tolist() == [1.0] * 6 + [2.0] * 6 + [3.0] * 3 + [4.0] * 4
    assert batch["observation.images.table_cam"].shape == (n, 3, 128, 224)
    assert float(batch["observation.images.table_cam"].max()) == 1.0
    assert batch["observation.images.wrist_cam"].shape == (n, 3, 128, 128)
    assert set(batch) == {"observation.state", "observation.images.table_cam", "observation.images.wrist_cam"}


def test_action_steps_never_exceed_chunk():
    from so101_redcube.policy import action_steps

    assert action_steps(None, trained=50, chunk=50) == 50
    assert action_steps(10, trained=50, chunk=50) == 10
    assert action_steps(80, trained=50, chunk=50) == 50
