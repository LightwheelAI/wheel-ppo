import torch

from robofinals_lite.tensor_training import (
    VisualActorCritic,
    generalized_advantages,
    timeout_rewards,
)


def test_timeout_bootstrap_uses_compact_terminal_rows_and_termination_wins():
    # World 1 timed out, world 3 truly failed (even if its timeout is also set).
    reward = torch.tensor([1.0, 2.0, 3.0, 4.0])
    term = torch.tensor([False, False, False, True])
    trunc = torch.tensor([False, True, False, True])
    corrected = timeout_rewards(
        reward, term, trunc, torch.tensor([3, 1]), torch.tensor([900.0, 10.0]), 0.9
    )
    torch.testing.assert_close(corrected, torch.tensor([1.0, 11.0, 3.0, 4.0]))
    torch.testing.assert_close(reward, torch.tensor([1.0, 2.0, 3.0, 4.0]))


def test_gae_does_not_leak_across_reset_and_bootstraps_rollout_end():
    # Last-value 100 belongs to a different episode after the timeout at t=0.
    rewards = torch.tensor([[11.0], [2.0]])
    values = torch.tensor([[3.0], [4.0]])
    done = torch.tensor([[True], [False]])
    adv, returns = generalized_advantages(
        rewards, values, done, torch.tensor([100.0]), gamma=0.9, lam=1.0
    )
    torch.testing.assert_close(adv, torch.tensor([[8.0], [88.0]]))
    torch.testing.assert_close(returns, torch.tensor([[11.0], [92.0]]))


def test_two_camera_policy_has_finite_gradients_for_each_sensor():
    obs = {
        "rgb": torch.randint(0, 256, (2, 64, 64, 3), dtype=torch.uint8),
        "right_wrist_rgb": torch.randint(0, 256, (2, 64, 64, 3), dtype=torch.uint8),
        "proprio": torch.randn(2, 217),
    }
    policy = VisualActorCritic(obs, torch.zeros(65))
    dist, value = policy(obs)
    loss = -dist.log_prob(dist.sample()).mean() + value.square().mean()
    loss.backward()
    for camera in ("rgb", "right_wrist_rgb"):
        grad = policy.vision[camera][0].weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
