import torch

from robofinals_lite.tasks.episode import EpisodeLedger


def test_reward_is_once_per_step_and_partial_reset_isolated():
    ledger = EpisodeLedger(2, "cpu", dt=0.02, hold_s=0.04, discount=0.99)
    step = torch.tensor([0, 0])
    p = torch.tensor([0.2, 0.4])
    no = torch.tensor([False, False])
    ledger.update(step, p, no, no)
    assert torch.equal(ledger.reward, torch.zeros(2))
    step += 1
    next_p = torch.tensor([0.3, 0.6])
    ledger.update(step, next_p, no, no)
    expected = 0.99 * next_p - p - 0.0002
    assert torch.allclose(ledger.reward, expected)
    ledger.update(step, next_p, no, no)
    assert torch.allclose(ledger.reward, expected)
    ledger.reset(torch.tensor([0]))
    assert ledger.last_step.tolist() == [-1, 1]
    assert ledger.potential.tolist() == [0.0, float(next_p[1])]


def test_terminal_potential_zero_and_consecutive_success_hold():
    ledger = EpisodeLedger(1, "cpu", dt=0.02, hold_s=0.04, discount=0.99)
    p = torch.tensor([0.5])
    yes = torch.tensor([True])
    no = ~yes
    ledger.update(torch.tensor([0]), p, no, no)
    ledger.update(torch.tensor([1]), p, yes, no)
    assert not ledger.success.item()
    ledger.update(torch.tensor([2]), p, yes, no)
    assert ledger.success.item()
    assert torch.allclose(ledger.reward, torch.tensor([10 - 0.5 - 0.0002]))
    ledger.reset(torch.tensor([0]))
    ledger.update(torch.tensor([0]), p, no, no)
    ledger.update(torch.tensor([1]), p, yes, yes)
    assert ledger.failure.item() and not ledger.success.item()
    assert torch.allclose(ledger.reward, torch.tensor([-10 - 0.5 - 0.0002]))
