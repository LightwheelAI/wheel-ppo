# Local wheel PPO feasibility pilot

Run with the original `wrench` reward, the pinned runtime and one NVIDIA GPU. The original training entry used head RGB, 8 environments, horizon 64 and `--steps 7680`. One rollout and weight update during warm-up brought the total to 8,192 transitions. [Training entry](../../scripts/train_tensor.py)

| Check | Observation |
| --- | --- |
| [Preflight](preflight.json) | All 79 manifest entries passed SHA-256 verification. CUDA convolution forward and backward passed. |
| [Training](training.json) | 7,680 timed transitions in 551.8 s, or 13.9 transitions/s. Seventeen parameter tensors changed and remained finite. The final checkpoint was saved. |
| Independent checkpoint rollout | The checkpoint loaded in a fresh simulator with the matching head sensor and action contract. The mean-action rollout reached 2,000 steps in one development environment before the test stopped. |
| [Batched rollout](vector-eval.json) | After warm-up, two 128-vector-step segments in 8 environments took 97.24 s. The measured rate was 21.1 environment steps/s. Both windows ended before terminal outcomes. |

These observations support setup, training, checkpoint loading and throughput estimates. Terminal success at the full budget awaits validation. The upstream fixed-action replay passed the physical task checks. [Replay report](../fixed-action-replay.json)
