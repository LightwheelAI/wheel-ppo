# Head-camera policy inputs and actions

The `head` profile supplies RGB and robot state to both the PPO actor and critic. The simulator uses object poses, task progress and contact information to calculate reward and terminal outcomes.

| Input | Per-environment layout |
| --- | --- |
| Head RGB | uint8 RGB, 240 × 320 × 3, 25 Hz |
| Joint positions | 73 values in radians |
| Joint velocities | 73 values in rad/s |
| IMU gravity direction | 3 values in the pelvis frame |
| IMU angular velocity | 3 values in rad/s in the pelvis frame |
| Previous command | 65 values in native action units |

The camera pose, intrinsics and capture period come from the sensor profile. Physics runs at 1 kHz and policy actions at 50 Hz. The latest camera frame is held between captures. Reset refreshes that environment's image and restarts its capture clock. [Camera profiles](../configs/sensors/profiles.yaml) · [Sensor contract](../src/robofinals_lite/sensor_contract.py)

The 65D command includes planar body velocity, yaw rate, pelvis height, torso orientation, 14 arm targets and 44 Sharpa joint targets. Homie maps the body commands to leg and waist targets. Joint targets use absolute radians. Tensor PPO scales normalized actions to the native bounds. [Action names, units and bounds](../configs/g1_sharpa_contract.json) · [Action scaling](../src/robofinals_lite/tensor_training.py)
