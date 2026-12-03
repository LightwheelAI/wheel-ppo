"""Real simulator reset, sensor, termination and timeout-bootstrap contract checks."""

import argparse
import copy
import json
import sys
import traceback
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/env-contract"))
    parser.add_argument("--sensor-profile", choices=["head", "head-right-wrist"], default="head")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    from robofinals_lite.launch import launch, shutdown

    app = launch(headless=True)
    env = None
    try:
        import torch
        from PIL import Image

        from robofinals_lite.compat import as_torch
        from robofinals_lite.config import WheelEnvCfg
        from robofinals_lite.env import WheelEnv

        cfg = WheelEnvCfg()
        cfg.sensor_profile = args.sensor_profile
        cfg.episode_length_s = 0.04
        env = WheelEnv(cfg)
        obs, info = env.reset(seed=42)
        initial = as_torch(env.scene["tool"].data.root_link_pose_w).clone()
        camera_keys = {spec["observation_key"] for spec in env.sensor_metadata["cameras"].values()}
        assert set(obs) == {"policy"} and set(obs["policy"]) == camera_keys | {"proprio"}
        for name, spec in env.sensor_metadata["cameras"].items():
            frame = obs["policy"][spec["observation_key"]]
            assert frame.dtype == torch.uint8 and frame.shape == (
                1,
                spec["height"],
                spec["width"],
                3,
            )
            assert frame.float().std() > 1.0
            Image.fromarray(frame[0].cpu().numpy()).save(args.output / f"initial_{name}.png")
            assert (info["sensor_clock"][name]["age_s"] >= 0).all()
            assert (info["sensor_clock"][name]["age_s"] <= spec["period_s"] + 1e-5).all()
        assert obs["policy"]["rgb"].dtype == torch.uint8
        assert int(obs["policy"]["rgb"].max()) > 0
        assert obs["policy"]["proprio"].shape == (1, 217)
        assert not obs["policy"]["proprio"][:, 152:].any()
        assert torch.isfinite(obs["policy"]["proprio"]).all()
        Image.fromarray(obs["policy"]["rgb"][0].cpu().numpy()).save(args.output / "initial_rgb.png")
        action = env.action_manager.get_term("wbc").initial_action.clone()
        wbc = env.action_manager.get_term("wbc")
        before_commands = wbc.raw_actions.clone()
        bad_nan, bad_bound = action.clone(), action.clone()
        bad_nan[0, 0] = float("nan")
        bad_bound[0, 0] = wbc.action_bounds[0, 0, 1] + 0.01
        for bad in (bad_nan, bad_bound, action[:, :-1]):
            try:
                wbc.process_actions(bad)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid WBC command was accepted")
            assert torch.equal(wbc.raw_actions, before_commands)
        first = env.step(action)
        assert not first[2].any() and not first[3].any()
        if hasattr(wbc, "native_imu"):
            import numpy as np

            wbc.native_imu.sample()
            data = env.scene["robot"].data
            np.testing.assert_array_equal(
                wbc.native_imu.gravity_b.numpy().view(np.uint32),
                data.projected_gravity_b.warp.numpy().view(np.uint32),
            )
            np.testing.assert_array_equal(
                wbc.native_imu.gyro_b.numpy().view(np.uint32),
                data.root_link_ang_vel_b.warp.numpy().view(np.uint32),
            )
            assert (wbc.heading_hold.samples == env.cfg.decimation).all()
        for clock in first[-1]["sensor_clock"].values():
            assert (clock["age_s"] >= 0).all() and (clock["age_s"] <= 0.04001).all()
        obs, reward, term, trunc, info = env.step(action)
        assert trunc.all() and not term.any()
        assert info["final_observation_mask"].all()
        assert info["final_observation"]["policy"]["rgb"].shape == (1, 240, 320, 3)
        assert not obs["policy"]["proprio"][:, 152:].any()
        assert int(env.episode_length_buf[0]) == 0
        env.reset(seed=42)
        assert torch.equal(initial, as_torch(env.scene["tool"].data.root_link_pose_w))
        state = env.scene.get_state(is_relative=False)
        falling = copy.deepcopy(state)
        falling["rigid_object"]["tool"]["root_pose"][:, 2] = 0.2
        env.reset_to(falling, seed=42)
        obs, reward, term, trunc, info = env.step(action)
        assert term.all() and not trunc.any()
        assert torch.isfinite(reward).all()
        assert "final_observation" in info
        obs, _ = env.reset_to(state, seed=42)
        assert torch.isfinite(obs["policy"]["proprio"]).all()
        result = dict(
            passed=True,
            checks=[
                "real_rgb",
                "sensor_only_keys",
                "217D_proprio",
                "65D_actions",
                "zero_previous_action_on_reset",
                "timeout_auto_reset",
                "terminal_sensor_observation",
                "seeded_tool_randomization",
                "physical_failure_termination",
                "reset_to",
                "configured_camera_frames",
                "sensor_capture_time_and_age",
                "reject_nonfinite_out_of_bounds_and_wrong_shape_actions",
            ],
            schema=env.schema,
        )
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
    except Exception:
        failure = traceback.format_exc()
        print(failure, flush=True)
        (args.output / "error.txt").write_text(failure)
        raise
    finally:
        shutdown(app, env, failed=sys.exc_info()[0] is not None)


if __name__ == "__main__":
    main()
