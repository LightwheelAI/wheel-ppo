"""Train visual PPO with GPU-resident observations and rollout storage."""

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--capacity-profile", choices=["reference", "wheel"])
    p.add_argument("--sensor-profile", choices=["head", "head-right-wrist"], default="head")
    p.add_argument("--emulate-numpy-bridge", action="store_true")
    p.add_argument("--episode-length", type=float)
    p.add_argument(
        "--task", choices=["wrench"], default="wrench"
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if min(a.num_envs, a.steps, a.horizon) <= 0:
        p.error("Environment, step and horizon counts must be positive")
    a.output.mkdir(parents=True, exist_ok=True)
    from robofinals_lite.launch import launch, shutdown

    app = launch(headless=True)
    env = None
    try:
        import torch

        from robofinals_lite.config import WheelEnvCfg
        from robofinals_lite.env import WheelEnv
        from robofinals_lite.tensor_training import TensorPPO, TensorWheelEnv

        torch.manual_seed(42)
        cfg = WheelEnvCfg()
        cfg.task_mode = a.task
        if a.capacity_profile is not None:
            cfg.capacity_profile = a.capacity_profile
        cfg.scene.num_envs = a.num_envs
        cfg.sensor_profile = a.sensor_profile
        if a.episode_length is not None:
            cfg.episode_length_s = a.episode_length
        cfg.compact_terminal_observation = True
        cfg.record_episode_validation = False
        env = WheelEnv(cfg)
        vec = TensorWheelEnv(env, emulate_numpy_bridge=a.emulate_numpy_bridge)
        obs = vec.reset()
        runner = TensorPPO(vec, obs, horizon=a.horizon)
        # Warm the network, renderer, physics and optimizer kernels; exclude
        # this optimizer update from timed throughput, then start a fresh episode.
        obs, adv, ret = runner.collect(obs)
        runner.update(adv, ret)
        obs = vec.reset()
        runner.terminations.zero_()
        runner.timeouts.zero_()
        vec.bridge_roundtrips = 0
        before = {k: v.detach().clone() for k, v in runner.policy.named_parameters()}
        updates = math.ceil(a.steps / (a.num_envs * a.horizon))
        collect_s, update_s = 0.0, 0.0
        torch.cuda.synchronize()
        for _ in range(updates):
            start = time.perf_counter()
            obs, adv, ret = runner.collect(obs)
            torch.cuda.synchronize()
            collect_s += time.perf_counter() - start
            start = time.perf_counter()
            losses = runner.update(adv, ret)
            torch.cuda.synchronize()
            update_s += time.perf_counter() - start
        changed = sum(not torch.equal(v, before[k]) for k, v in runner.policy.named_parameters())
        finite = all(bool(torch.isfinite(v).all()) for v in runner.policy.parameters())
        steps = updates * a.horizon * a.num_envs
        result = dict(
            passed=finite and changed > 0,
            task_mode=a.task,
            steps=steps,
            num_envs=a.num_envs,
            collect_s=collect_s,
            optimizer_s=update_s,
            wall_s=collect_s + update_s,
            transitions_per_s=steps / (collect_s + update_s),
            rollout_transitions_per_s=steps / collect_s,
            changed_parameter_tensors=changed,
            finite_parameters=finite,
            bridge="numpy_roundtrip_emulation" if a.emulate_numpy_bridge else "gpu_tensor",
            observation_device=str(obs["proprio"].device),
            storage_device=str(runner.actions.device),
            training_boundary_cpu_roundtrips=vec.bridge_roundtrips,
            observation_storage_bytes=sum(
                v.numel() * v.element_size() for v in runner.observations.values()
            ),
            actor_inputs=list(obs),
            critic_inputs=list(obs),
            terminations=int(runner.terminations),
            timeouts=int(runner.timeouts),
            losses=losses.tolist(),
            task_success_claim=False,
            warmup="one rollout and optimizer update, excluded from timing",
            physics_dt_s=env.physics_dt,
            control_dt_s=env.step_dt,
            scope="Small visual PPO; not GR00T; Homie CPU inference unchanged",
        )
        torch.save(
            dict(
                policy=runner.policy.state_dict(),
                optimizer=runner.optimizer.state_dict(),
                schema=env.schema,
                camera_keys=runner.policy.camera_keys,
            ),
            a.output / "policy.pt",
        )
        (a.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        assert result["passed"], result
    except Exception:
        failure = traceback.format_exc()
        (a.output / "error.txt").write_text(failure)
        print(failure, flush=True)
        raise
    finally:
        shutdown(app, env, failed=sys.exc_info()[0] is not None)


if __name__ == "__main__":
    main()
