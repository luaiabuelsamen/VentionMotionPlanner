# cuRobo Motion Planning for a UR5e on a Linear Gantry

GPU motion planning with [cuRobo](https://curobo.org) for a UR5e mounted on a linear rail
(7 DOF), simulated in MuJoCo and driven over ROS 2. Built with Vention.

Paper: *Industrial Robot Motion Planning with GPUs: Integration of cuRobo for Extended DOF
Systems*, [arXiv:2508.04146](https://arxiv.org/abs/2508.04146).

![Demo](mujoco_scripts/demo.gif)

## Results

Pick-and-place with the UR5e on the gantry, 20 completed cycles:

| | Mean | Std |
|---|---|---|
| Planning time | 3.1 ms | 2.0 ms |
| Pick planning | 3.7 ms | 1.9 ms |
| Place planning | 2.5 ms | 1.9 ms |
| Execution time | 4.95 s | – |
| Pick execution | 5.32 s | – |
| Place execution | 4.57 s | – |
| Cycle time | 9.90 s | 4.37 s |

Raw output: [`performance_statistics.txt`](src/vention_curobo/vention_curobo/data/performance_statistics.txt).
End-effector positions for every cycle are in
[`end_effector_positions.csv`](src/vention_curobo/vention_curobo/data/end_effector_positions.csv).

Planning takes about 0.03% of the cycle; nearly all of it is execution.

| Planning time | Cycle time |
|---|---|
| ![planning](src/vention_curobo/vention_curobo/data/planning_times.png) | ![cycles](src/vention_curobo/vention_curobo/data/cycle_times.png) |

| End-effector trajectory | Projections |
|---|---|
| ![ee](src/vention_curobo/vention_curobo/data/ee_trajectory_3d.png) | ![proj](src/vention_curobo/vention_curobo/data/trajectory_projections.png) |

Constrained MPC trajectory:

![mpc](mujoco_scripts/mpc_constrained_trajectory.png)

## Layout

```
assets/          MuJoCo models and meshes: UR5e, Robotiq 2F-85/2F-140, D435i, gantry, cell scenes
config/          demos.yml, cuRobo world and robot configs
src/             ROS 2 packages
  curobo_api/      cuRobo service node and curobo.launch.py (reads config/demos.yml)
  mujoco_api/      MuJoCo simulation node
  curobo_action/   MoveJ, MoveL, PublishJoints actions
  vention_curobo/  pick-and-place benchmark (cuRobo and MoveIt versions), plots and data
  motion_plan/     path planner and RViz publisher
  gantry/          gantry URDF
  gantry_moveit_config/  MoveIt config for the gantry
motion_planner/  C++ gRPC planning server (Bazel): MoveL / MoveJ / SetConfig, with cuRobo and MoveIt backends
mujoco_scripts/  standalone MuJoCo scripts: stacking, conveyor, dynamic obstacles, constrained motion, profiling
util/            mesh simplification, cuRobo weight comparison
```

## Running

`config/demos.yml` defines each demo as a cuRobo world and robot config paired with a MuJoCo
scene. Available demos: `ur5e_with_gantry`, `ur5e_with_suction`, `ur5e_with_vention`.

```yaml
ur5e_with_gantry:
  curobo:
    world_config_file: config/curobo/world_config/gantry_table.yml
    robot_config_file: ur5e_x
  mujoco:
    xml_path: assets/ur5e/scene_ur5e_obj_gantry_suction.xml
    meshes:
      bs_link: assets/ur5e/mesh/gantry/bs_link.STL
      linear_rail: assets/ur5e/mesh/gantry/linear_rail.STL
    update_world: [bs_link, linear_rail, col_1, col_2, cube_1]
```

From the repo root (it is a colcon workspace):

```bash
colcon build --symlink-install
source install/setup.bash
ros2 launch curobo_api curobo.launch.py demo:=ur5e_with_gantry
```

## Requirements

ROS 2, MuJoCo, cuRobo, and a CUDA GPU. Developed on a Jetson Orin NX.

## Citation

```bibtex
@article{abuelsamen2025curobo,
  title   = {Industrial Robot Motion Planning with GPUs: Integration of cuRobo for Extended DOF Systems},
  author  = {Abuelsamen, Luai and Rana, Harsh and Lu, Ho-Wei and Tang, Wenhan and Priyadarshini, Swati and Gomes, Gabriel},
  journal = {arXiv preprint arXiv:2508.04146},
  year    = {2025}
}
```
