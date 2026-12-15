# SO-101 red-cube pick-and-place: teleop → Mimic image data → ACT

A complete, minimal pipeline for training a **camera-based ACT policy** for the
[SO-101](https://github.com/TheRobotStudio/SO-ARM100) arm in **Isaac Lab**. You record about 10 demos with a
leader arm. Isaac Lab Mimic multiplies them into hundreds of demos. The generated demos already contain the
**table and wrist camera images**. LeRobot's ACT is trained directly on those images and the robot's joint state.

There is no teacher policy and no privileged state. The cube pose is used only inside the simulator, so Mimic
can re-target the grasp. The policy never sees it.

![Table camera (left) and wrist camera (right) at the start, grasp and place of one generated demo](docs/sim_views.png)

## Pipeline

```mermaid
flowchart LR
    A["01 record_teleop<br/>leader arm → sim<br/><i>teleop.hdf5</i>"] --> B["02 annotate<br/>find grasp / place<br/><i>annotated.hdf5</i>"]
    B --> C["03 generate<br/>Mimic + 2 cameras + DR<br/><i>generated.hdf5</i>"]
    C --> D["04 to_lerobot<br/>state + videos + actions<br/><i>LeRobotDataset</i>"]
    D --> E["05 train_act<br/>ACT, photometric aug<br/><i>checkpoint</i>"]
    E --> F["06 eval_sim<br/>success k / N"]
```

| Step | What it does | Output |
|---|---|---|
| 01 | Leader-arm joint angles drive the sim arm. A demo is saved automatically once the cube is on the target and the gripper has pulled back. | `datasets/teleop.hdf5` |
| 02 | Replays each demo and marks the frame where the cube is grasped (Isaac Lab `annotate_demos.py --auto`). | `datasets/annotated.hdf5` |
| 03 | Isaac Lab Mimic re-targets the grasp segment to new random cube poses (±2 cm, ±30° yaw). Images from both cameras are recorded under domain randomisation (lights, colours, camera pose noise). Only successful demos are kept. | `datasets/generated.hdf5` |
| 04 | Keeps only what the real robot observes: 19-D state (joint pos/vel, gripper pose) and two camera videos. | `datasets/lerobot/redcube` |
| 05 | Trains LeRobot ACT (ResNet-18, chunk 50). Augmentations are photometric only: brightness, contrast, saturation, small hue, noise, blur and JPEG. No shifts. | `outputs/act_redcube/` |
| 06 | Rolls the policy out in parallel sim envs from camera images. | success rate, placement error |

## Requirements

Tested with these versions (Ubuntu 24.04, RTX 5070 Ti):

| Package | Version |
|---|---|
| Python | 3.11 |
| Isaac Sim | 5.1.0 |
| Isaac Lab | 0.54.4 (commit `b0542fe2d`), with `isaaclab_mimic` |
| LeRobot | 0.4.2 (`pip install "lerobot[feetech]==0.4.2"`) |
| PyTorch | 2.7.0 + CUDA 12.8 |

Isaac Lab and LeRobot are installed into **one** Python environment. The stock Isaac Lab Mimic scripts are
used unmodified.

**Hardware.** An SO-101 **leader** arm (USB) is needed for step 01 only. Steps 02–06 run on a single GPU.

## Install

```bash
git clone https://github.com/thiendoengr-svg/so101-redcube-act.git
cd so101-redcube-act
pip install -e ".[dev]"            # inside the Isaac Lab + LeRobot environment
export ISAACLAB_PATH=~/IsaacLab     # where Isaac Lab is cloned (steps 02 and 03 run its Mimic scripts)
pytest                              # unit tests, no GPU needed
```

### Robot model (`assets/robot/so101.usd`)

The robot USD is **not** included in this repo. **Lab members: copy the lab's `so101.usd` (ask the repo
maintainer) to `assets/robot/so101.usd`.** A symlink is fine. The scene was tuned on that file:

- joints `Rotation`, `Pitch`, `Elbow`, `Wrist_Pitch`, `Wrist_Roll`, `Jaw`, with zero = the arm's mid-range pose;
- links `base` and `gripper`. The fingertip is taken 10 cm below the `gripper` link origin, and the wrist camera
  pose (`WRIST_CAM_POS/ROT`) is measured in the `gripper` frame;
- robot material at `Robot/Looks/material_a_3d_printed/Shader` (used by the colour randomisation);
- no camera mount in the mesh, because it would block the simulated wrist camera.

A USD converted yourself from the [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) URDF
(Isaac Lab `scripts/tools/convert_urdf.py`) has other link names and frames. Rename them, then re-check the tip
offset and the wrist camera pose in `so101_redcube/env_cfg.py` before generating data. If the material path
differs, a warning is printed and the robot colour is not randomised.

Check the scene with:

```bash
python tests/smoke_envs.py --task SO101-RedCube-Camera-v0 --headless   # prints observation shapes, "SMOKE OK"
```

## Calibrate the leader arm (once)

Use LeRobot's own calibration. **When asked to "move to the middle of the range", hold the leader in the sim zero
pose: every arm joint at mid-range and the gripper closed** (sim `Jaw` = 0 is closed). The code maps raw 2047 to
0 rad, so that pose becomes the sim home.

```bash
lerobot-calibrate --teleop.type=so101_leader --teleop.port=/dev/ttyACM0 --teleop.id=my_leader
```

The calibration file goes to `~/.cache/huggingface/lerobot/calibration/teleoperators/so101_leader/my_leader.json`.
`01_record_teleop.py` refuses to start without it, and stops if the arm does not match it. It never rewrites the
calibration. On connect, LeRobot applies its standard servo settings, the same as `lerobot-teleoperate`.

## Run the pipeline

The timings below were measured on an RTX 5070 Ti.

```bash
# 01  ~10 demos by hand (a few minutes each). Keys: r = discard and reset, q = quit.
python scripts/01_record_teleop.py --port /dev/ttyACM0 --leader_id my_leader --num_demos 10
#     no hardware? check the setup only:
python scripts/01_record_teleop.py --dry_run --headless

# 02  find the grasp in every demo. Demos that never succeed are dropped.
python scripts/02_annotate.py --input datasets/teleop.hdf5 --output datasets/annotated.hdf5

# 03  generate image demos (8 demos with 4 envs took about 2 min including start-up)
python scripts/03_generate.py --input datasets/annotated.hdf5 --output datasets/generated.hdf5 \
    --num_demos 500 --num_envs 8

# 04  convert to a LeRobotDataset (state + 2 videos + actions)
python scripts/04_to_lerobot.py --input datasets/generated.hdf5 --output datasets/lerobot/redcube

# 05  train ACT (about 0.13 s per step at batch 64 → roughly 4 h for 100k steps)
python scripts/05_train_act.py --dataset datasets/lerobot/redcube --output outputs/act_redcube
#     quick check first:  python scripts/05_train_act.py --steps 200 --output outputs/act_smoke

# 06  evaluate in sim from camera images
python scripts/06_eval_sim.py --checkpoint outputs/act_redcube/checkpoints/last/pretrained_model \
    --num_rollouts 50 --num_envs 10 --headless --out outputs/eval.json
```

Step 06 counts an episode as a success if the task is completed within `--horizon` steps (default 2200 = 110 s,
longer than the 25 s demo episodes, so slow retries count). Report the horizon with the success rate.

Add `--gui` to steps 02 and 03 to watch the replay or generation. For step 06, leave out `--headless`.
Hyper-parameters for step 05 are in [`configs/act_redcube.json`](configs/act_redcube.json). Each key is one
`lerobot-train` option. Anything after `--` on the command line overrides them, for example
`-- --batch_size=32`.

## Repository layout

```
so101_redcube/
  env_cfg.py          scene, cameras, domain randomisation, Mimic subtasks; task layout constants at the top
  mimic_env.py        Mimic interface: gripper pose, damped least-squares IK from target pose to joint targets
  mdp.py              observations, grasp / place signals, success term, cube reset
  randomization.py    lights, colours, table brightness, camera pose noise
  robot.py            SO-101 articulation and joint names
  leader.py           leader arm reader (LeRobot calibration → sim angles)
  convert.py          HDF5 → LeRobotDataset
  transforms.py       training image augmentations
  policy.py           run an ACT checkpoint on batched Isaac Lab observations
  isaaclab_scripts.py runs Isaac Lab's Mimic scripts with this repo's tasks
scripts/01…06         one script per pipeline step
configs/              ACT training options
assets/textures/      photographed table mat
tests/                unit tests (pytest) + GPU smoke test
```

Registered tasks: `SO101-RedCube-Teleop-v0` (recording, no cameras), `SO101-RedCube-Mimic-Camera-v0` (generation)
and `SO101-RedCube-Camera-v0` (evaluation).

## Adapting to your own task

- **Cube spawn and target.** Edit `CUBE_CENTER`, `CUBE_HALF_XY`, `CUBE_YAW_DEG` and `TARGET` at the top of
  `so101_redcube/env_cfg.py`. Keep the spawn zone within the demos' reach. Mimic re-targets the grasp but
  cannot invent new arm postures.
- **Success.** `mdp.placed_and_retracted` sets the place radius (2 cm) and the required retreat (6 cm).
- **More subtasks** (e.g. stacking). Add a signal in `ObservationsCfg.SubtaskCfg`, return it in
  `RedCubeMimicEnv.get_subtask_term_signals`, and add a `SubTaskCfg` to `subtask_configs["robot"]`. Only the
  last subtask may have `subtask_term_signal=None`.
- **Cameras.** Poses and intrinsics are the `TABLE_CAM_*` / `WRIST_CAM_*` constants. Match them to your real
  cameras before deploying.

### Custom table texture

`assets/textures/real_table.png` is a photo of our table mat, referenced by `real_table.usda` with a relative
path. To use your own, replace the PNG with a top-down photo of your table, roughly the same aspect ratio. The
camera images in step 03 then look like your workspace.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Step 03 writes demos without `table_cam` / `wrist_cam` | Cameras were not enabled. The wrappers pass `--enable_cameras`. If you call Isaac Lab's scripts yourself, add it. |
| Step 02 says *"The final task was not completed"* | The demo never met the success term: cube within 2 cm of the target, jaw open, gripper ≥ 6 cm away. Finish each demo by releasing and pulling back. |
| Step 03 success rate is low (< 50 %) | The IK cannot reach some cube poses from the source demos. Narrow `CUBE_HALF_XY` / `CUBE_YAW_DEG` or record demos that cover the spawn zone. |
| Gripper opens when the leader closes | Leader calibrated in a different pose. Recalibrate holding the mid-range pose. Check that `Jaw` in your USD closes towards smaller angles (closed < 0.5 rad, open > 0.6 rad). |
| `06_eval_sim.py` cannot load the checkpoint | Pass the `pretrained_model` directory (with `config.json`, `model.safetensors` and the two `policy_*processor.json` files), not the run folder. |
| `ISAACLAB_PATH is not set` | `export ISAACLAB_PATH=/path/to/IsaacLab`. |

## Credits and license

- [LeRobot](https://github.com/huggingface/lerobot): datasets, ACT implementation, leader-arm driver.
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and Isaac Lab Mimic: simulation and demo generation
  (Mandlekar et al., *MimicGen*, CoRL 2023).
- ACT: Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*, RSS 2023.
- SO-101 arm: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100).

Code released under the [Apache-2.0](LICENSE) license.
