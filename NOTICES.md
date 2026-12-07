# Third-party notices

Some files in this repository are taken or derived from third-party projects. Each project keeps its own license, which applies to those files.

| files here | project | license |
|---|---|---|
| `plant/gpb/data/*.urdf` (cf2x, cf2p, hb, racer, box, gate, square, architrave) | gym-pybullet-drones (Jacopo Panerati et al., 2020) | MIT |
| `plant/gpb/DRL-Drones/envs/*.py` | environments written on top of gym-pybullet-drones | MIT (upstream license) |
| `plant/fm/data/quadrotor_env.yaml`, `plant/fm/data/vec_env.yaml`, `patches/flightmare_inertia_override.patch` | Flightmare (Robotics and Perception Group, University of Zurich, 2020) | MIT |
| `patches/crazyflow_envs_032.patch`, `plant/cf/` | written against the CrazyFlow library | see the upstream repository |
| `plant/il/`, `harness/il/` | written against Isaac Sim and Isaac Lab | see the upstream licenses |
| `plant/pas/`, `harness/pas/` | written against ProjectAirSim | see the upstream repository |

The MIT license texts of gym-pybullet-drones and Flightmare, with their copyright notices, are in `licenses/gym-pybullet-drones.LICENSE` and `licenses/flightmare.LICENSE` (read from the copies of those repositories used in the experiments); the other lines state only that the upstream license applies. Training and evaluation use Stable-Baselines3 and its dependencies, which are not included.
