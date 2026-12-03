# Wheel fastener RL environment

In `wrench` mode the wheel is already on the vehicle. The robot picks up the tool from the lift, walks to the wheel, engages the socket, turns one fastener and withdraws. The episode lasts up to 180 simulated seconds. Reset perturbs the tool position by up to ±2 mm in XY. The fixed-action replay uses its recorded initial state. [Scene configuration](../configs/wheel_source.yml) · [Environment configuration](../src/robofinals_lite/config.py)

The policy and critic receive head RGB and a 217D robot state and previous-command vector. The 65D action commands the body, arm and hand. Homie drives the legs and waist at the 50 Hz control rate. Newton runs physics at 1 kHz. [Sensor and action contract](SENSORS.md)

## Reward and completion

The original potential combines reach, lift, carry, alignment, turning and withdrawal with weights `0.10, 0.15, 0.15, 0.15, 0.20, 0.25`. Alignment begins after pickup, turning requires socket engagement, and withdrawal requires turning progress. [Progress kernel](../src/robofinals_lite/tasks/progress_kernel.py)

```text
reward = 0.99 * next_potential - previous_potential
         + 10 * success - 10 * failure - 0.01 * control_dt
```

Success requires the 12 physical checks to hold for 0.5 simulated seconds. They cover upright posture, floor clearance, pickup, carry distance, both feet lifting, alternating support, grasp translation and rotation, socket engagement, screw rotation and pitch, withdrawal and facing the wheel. Physical failure covers falling, floor penetration, tool drop and excessive grasp drift. The native environment captures terminal observations before auto-reset. The PPO runner uses them to bootstrap ordinary time limits. [Episode ledger](../src/robofinals_lite/tasks/episode.py) · [Reset and terminal observation](../src/robofinals_lite/env.py)

## PPO training

`scripts/train_tensor.py` starts the original reward with fresh visual PPO. The runner uses a 64-step horizon, 32-sample minibatches, two PPO epochs, discount 0.99 and GAE lambda 0.95. Each timed rollout counts `num_envs × horizon` transitions. The CLI rounds `--steps` up to a full rollout. One earlier warm-up rollout updates the policy and is included in the final checkpoint's training budget. [Training entry](../scripts/train_tensor.py) · [Tensor PPO](../src/robofinals_lite/tensor_training.py)

The checkpoint stores the policy, optimizer, observation schema and camera keys. Compare its schema to the evaluation environment and capture the success ledger before reset. The fixed-action replay and local GPU pilot document physical feasibility and training throughput. [Fixed-action replay report](../validation/fixed-action-replay.json) · [Local pilot](../validation/ppo-pilot/README.md)
