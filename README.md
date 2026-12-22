# 3-DOF Robot Arm: Inverse Kinematics and Trajectory Optimization

A software stack for a 3-axis robot arm built from CAD, simulated in MuJoCo. It combines Jacobian-based inverse kinematics, a rigid-body dynamics model validated against MuJoCo, and constrained trajectory optimization that respects torque, velocity and joint limits.

**Pipeline:** Cartesian target → Jacobian IK → joint-space goal → trajectory optimization (dynamics, torque, velocity, joint limits) → MuJoCo playback / video export

[Watch the demo video](assets/demo.mp4)

<!-- Once you convert the video to a GIF, replace the line above with: ![Demo](assets/demo.gif) -->

## Features

- **Numerical IK** using MuJoCo's site Jacobian (pseudoinverse with joint clamping), plus a multi-start wrapper that ranks converged solutions by elbow bend to avoid folded poses.
- **ROS 2 node** (`arm_ik_node`, ROS 2 Jazzy) that subscribes to a target position (meters) and publishes solved joint angles as a `JointState`.
- **Rigid-body dynamics** via recursive Newton-Euler (RNEA), written symbolically in CasADi from the masses, inertias and COM positions in the MuJoCo XML.
- **Dynamics validation** against MuJoCo's own `mj_inverse()` to catch frame and sign errors before trusting the optimizer.
- **Trajectory optimization** with trapezoidal direct collocation (41 knots), solved with CasADi and IPOPT. It minimizes control effort subject to the dynamics, joint limits, velocity limits, torque limits and rest-to-rest boundary conditions.
- **Playback and export** of optimized trajectories in the MuJoCo viewer or as an MP4.

## Hardware assumptions

| Joint | Actuator | Gear ratio |
|---|---|---|
| Base (rotary) | NEMA 17 stepper | 15:1 |
| Shoulder | NEMA 17 stepper | 30:1 |
| Elbow | NEMA 17 stepper | 30:1 |

> **Note on limits:** the torque and velocity limits in `src/arm_planning/trajectory_optimizer.py` are engineering estimates, not datasheet values. They assume 0.45 N·m motor holding torque, 85% gearbox efficiency, 60% continuous-duty derating and about 2 rev/s maximum motor speed. Replace them with your exact motor specs before using the results on hardware.
>
> | Joint | Torque limit (N·m) | Velocity limit (rad/s) |
> |---|---|---|
> | Base | 3.44 | 0.838 |
> | Shoulder | 6.89 | 0.419 |
> | Elbow | 6.89 | 0.419 |

## Repository layout

```
3-axis-arm/
├── models/
│   ├── arm_final_controlled.xml   # MuJoCo model (CAD-derived)
│   ├── arm-v6-ik.urdf             # URDF of the same arm
│   └── meshes/                    # STL link geometry
├── src/arm_planning/
│   ├── ik_solver.py               # JacobianIKSolver (IK + multi-start)
│   ├── arm_dynamics.py            # RNEA dynamics in CasADi
│   ├── trajectory_optimizer.py    # Direct-collocation trajectory optimization
│   └── animate_trajectory.py      # Viewer playback and MP4 export
├── scripts/
│   └── validate_dynamics.py       # Dynamics vs MuJoCo mj_inverse
├── ros2/arm_planning/             # ROS 2 Python package
│   ├── arm_planning/arm_ik_node.py  # IK node
│   ├── arm_planning/ik_solver.py    # IK solver used by the node
│   ├── package.xml
│   └── setup.py
├── assets/
│   └── demo.mp4
└── requirements.txt
```

## Requirements

- Python 3.10+
- ROS 2 Jazzy (only for the ROS 2 node), Ubuntu 24.04
- `mujoco`, `numpy`, `casadi`, `opencv-python` (see `requirements.txt`)
- Developed on Windows 11 with WSL 2 (Ubuntu 24.04). The MuJoCo viewer runs through WSLg.

## Setup

```bash
git clone https://github.com/jayesh26k/3-axis-arm.git
cd 3-axis-arm
pip install -r requirements.txt
```

On Ubuntu 24.04, `pip` may need the `--break-system-packages` flag, or use a virtual environment (`python3 -m venv .venv && source .venv/bin/activate`).

## Usage

Run the standalone scripts from the repository root.

### 1. IK as a ROS 2 node

Build the package in a ROS 2 workspace (source `/opt/ros/jazzy/setup.bash` first):

```bash
mkdir -p ~/ros2_ws/src && cp -r ros2/arm_planning ~/ros2_ws/src/
cd ~/ros2_ws && colcon build --packages-select arm_planning
source install/setup.bash
```

Terminal 1, start the node (use the full path to the model):
```bash
ros2 run arm_planning arm_ik_node --ros-args -p model_path:=/full/path/to/models/arm_final_controlled.xml
```

Terminal 2, watch the output:
```bash
ros2 topic echo /joint_commands
```

Terminal 3, send a target (meters, world frame):
```bash
ros2 topic pub --once /target_position geometry_msgs/msg/Point "{x: 0.15, y: 0.0, z: 0.0}"
```

| Topic | Type | Direction |
|---|---|---|
| `target_position` | `geometry_msgs/Point` (m) | subscribed |
| `joint_commands` | `sensor_msgs/JointState` (rad) | published |

Targets tested so far solve to about 1 mm of position error.

### 2. Validate the dynamics model

```bash
PYTHONPATH=src/arm_planning python3 scripts/validate_dynamics.py models/arm_final_controlled.xml
```

Validation disables MuJoCo contacts, because the model contains a free-floating target block that would otherwise add contact forces the open-chain dynamics do not model. Gravity-only torques match MuJoCo to numerical precision across 20 random configurations. Full dynamics (velocity terms, damping, friction) match in most cases, with a worst-case residual of about 0.04 N·m. That is small relative to the torque limits and likely comes from how MuJoCo smooths Coulomb friction near zero velocity, but I have not isolated it further.

### 3. Optimize a trajectory

```bash
python3 src/arm_planning/trajectory_optimizer.py models/arm_final_controlled.xml
```

This solves IK for a Cartesian target, then runs the collocation solve and saves `trajectory_result.npz` in the current folder. Example result for a 5 s rest-to-rest move: peak torques of `[0.093, 0.642, 0.152]` N·m and peak joint velocities of `[0.113, 0.419, 0.419]` rad/s, all within the limits.

The start configuration, target and duration are set in the `__main__` block at the bottom of the file. If a large move is infeasible at the chosen duration, IPOPT reports infeasibility; increase `total_time`.

### 4. Animate and export

```bash
# live viewer
python3 src/arm_planning/animate_trajectory.py models/arm_final_controlled.xml

# save an MP4 (640x480, 30 fps)
python3 src/arm_planning/animate_trajectory.py models/arm_final_controlled.xml --save assets/demo.mp4
```

For higher resolution, add `<visual><global offwidth="1280" offheight="720"/></visual>` to the model XML and pass larger dimensions to `record_video`.

## How the dynamics model was built

The arm is a three-link serial chain. Each link frame is the parent frame, translated by the body `pos` from the XML, rotated by a fixed offset taken from the body `euler` attribute, and then rotated about local Z by the joint angle. Masses, COM positions and inertia tensors come from the XML `<inertial>` tags.

Hand-deriving the elbow's fixed rotation initially gave the wrong Euler multiplication order, which showed up as exact sign flips in the gravity test. Reading the true offsets from MuJoCo's forward kinematics at the zero configuration fixed it. Joint damping (0.5) and Coulomb friction (0.05 N·m) from the XML defaults are included, with `tanh` smoothing on the friction term so IPOPT sees a differentiable constraint.

## Known limitations

- No obstacle avoidance yet. The optimizer handles dynamics, joint, velocity and torque limits only.
- Only the IK is a ROS 2 node. The trajectory optimizer runs as a standalone script.
- Torque and velocity limits are estimates (see the note above).
- IK is position-only (no end-effector orientation). The multi-start ranking prefers a straight elbow rather than the solution nearest the current pose.
- Trajectories are rest-to-rest with a fixed, user-chosen duration.

## Roadmap

- Wrap the trajectory optimizer as a ROS 2 node publishing `trajectory_msgs/JointTrajectory`.
- Obstacle-avoidance constraints on link and end-effector positions.
- Datasheet-based motor limits and hardware testing.
- Time-optimal or time-weighted objectives.

## Author

Jayesh · [GitHub](https://github.com/jayesh26k)

## License

MIT. Add a `LICENSE` file with your name before publishing.
