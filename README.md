# RoboFinals Wheel Fastener PPO

Source and assets for fixed-budget reward shaping on the RoboFinals `wrench` task. A G1 with Sharpa hands picks up the wrench, carries it to the installed wheel, engages the socket, turns one fastener and withdraws.

| Review area | Files |
| --- | --- |
| Setup and task input | [Installation](docs/INSTALL.md) · [Scene configuration](configs/wheel_source.yml) · [Asset manifest](assets/manifest.json) |
| Visual PPO and physical success | [Environment and training](docs/RL_ENV.md) · [Sensor and action contract](docs/SENSORS.md) · [Original reward](src/robofinals_lite/tasks/progress_kernel.py) · [Episode ledger](src/robofinals_lite/tasks/episode.py) |
| Baseline reward | [Original recipe in candidate format](examples/reward/baseline_reward.json) |
| Environment feasibility | [Fixed-action replay](validation/fixed-action-replay.json) · [Local GPU pilot](validation/ppo-pilot/README.md) |

## Run the original reward

Set up the pinned Linux GPU environment and fetch the Git LFS assets. [Installation](docs/INSTALL.md)

```bash
python scripts/check_env.py
python scripts/train_tensor.py --task wrench --sensor-profile head \
  --num-envs 8 --horizon 64 --steps 7680 --output runs/ppo-smoke
```

The smoke command uses the original reward for 8,192 transitions including warm-up and writes `policy.pt` and `result.json`. The full proposal uses 327,680 transitions including warm-up and evaluates the final checkpoint on 16 episodes. The original reward's matched terminal success rate awaits that evaluation. The candidate adapter and Judge evaluator are task-construction work. PPO training and evaluation both generate trajectories in simulation. A recorded fixed-action replay verified physical feasibility. [Pilot scope and timings](validation/ppo-pilot/README.md)

## Attribution

Homie / DecoupledWBC retains NVIDIA's Apache-2.0 attribution. Scene, robot and model assets retain their source terms. [Code license](LICENSE) · [Asset manifest](assets/manifest.json)
