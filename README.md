# Robotics

Monorepo for simulation-oriented robotics work: **Python** (Isaac Sim ecosystem, YOLO training/export) and **Rust** (fast ONNX inference via [`vision-inference`](rust/crates/vision-inference)).

## Three-parcel workcell on a Mac

Run the CPU exercise locally with no cloud account. Use Python 3.11, stable Rust
and the pinned Menagerie checkout from the single-parcel setup below. From
the project root, in your virtual environment:

```sh
python -m pip install -e ".[demo,warp]"
cargo build --locked --release --manifest-path rust/Cargo.toml --bin depth-components
python scripts/workcell.py
python scripts/workcell_report.py runs/workcell runs/workcell/replay.html
```

Open `runs/workcell/replay.html` in a browser. The images and trial data are
embedded. Select a barrier height, jump to **Dropout**, then advance one frame
to check whether the target keeps its ID. **Lift** shows the arm before transfer.
The height graph is sampled from the physics run. The controls replay recorded
episodes and do not run the simulator.

On macOS, after the initial installation into `.venv` with the model at
`runs/models/franka_emika_panda` and Rust crates cached, double-click
`scripts/run_workcell.command` to rebuild the detector offline, train the
policy, evaluate each scene and open a fresh replay.

- **Perception.** Three 24-frame feeder sequences include RGB, 16-bit millimetre
  depth, intrinsics and centre labels. Depth includes seeded noise, missing
  pixels and a centre strip outage at frame 10. Rust finds four-connected
  components in a calibrated depth band. Python fits rectangular tops and
  checks nominal dimensions, then associates detections by gated constant
  velocity. Tracking ends at pickup. The centre lane ID selects the target.
- **Grasp.** NVIDIA Warp on CPU checks its fitted pose against the input depth.
  A top-down pinch follows the observed long axis. Inverse kinematics generates
  waypoints. Three heights are simulated on physics copies before execution.
  Barrier, neighboring parcel and robot self contacts invalidate a candidate.
  This is a discrete contact check with known scene geometry. It does not
  guarantee clearance on hardware.
- **Learning.** An epsilon-greedy contextual bandit trains in 18 one-step
  simulation episodes. Context is the configured obstacle height bin. A failed
  grasp earns -1 and success earns one minus hand height in metres. Training
  uses the known initial pose at one yaw. Evaluation uses detected poses, new
  yaws and different barrier heights. Compare fixed-low, greedy and checked
  results separately. The bandit ranks paths, while preflight can veto them.
- **Evidence.** `runs/workcell/summary.json` contains rewards and action values.
  Folders 0–2 contain predictions, candidate outcomes, trajectory samples,
  images and dataset labels. The detector never receives the labels. The
  scenarios are deterministic simulation tests with identical parcels.

Run `cargo run --release --locked --manifest-path rust/Cargo.toml --example decode_bench`
to compare the separate YOLO postprocessor with its scalar reference. It checks
all outputs before timing synthetic scores. This does not measure ONNX model
execution. The workcell uses the native depth detector, without neural weights.

## Run a depth-guided pick and place

The CPU demo drives the Franka Panda model in MuJoCo. The overhead depth camera
locates a rectangular parcel. The controller solves damped least-squares inverse
kinematics at eight waypoints, then uses position actuators to close the fingers,
lift, move, release and retract. Friction holds the object. The controller never
attaches it to the hand or writes its pose. The green patch marks the target.

From a Python 3.11 virtual environment at the repository root, run once:

```sh
python -m pip install -e ".[demo,warp]"
git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git runs/models
git -C runs/models sparse-checkout set franka_emika_panda
git -C runs/models checkout 0b8773ab17a2472e819ac366cd9f73d4df352435
```

Then run:

```sh
python scripts/panda_pick.py runs/models/franka_emika_panda --video --warp-check
```

On Linux without a display, prepend `xvfb-run -a`. The model comes from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/franka_emika_panda)
under its own license. See `runs/panda/` for RGB, optical depth in millimetres,
a video and JSON metrics. A nonzero exit signals an error or failed trial.
Use `--angle -20 --offset -0.025 --out runs/second` to vary the initial yaw
(degrees) and x offset (metres). Omit `--video` for faster trials.

After release the arm parks and a second camera measures the parcel against the
goal. The visual check requires a horizontal miss below 25 mm and a change of
less than 4 mm in each fitted dimension. With `--warp-check`, NVIDIA Warp on
CPU renders the fitted cuboid into both camera views. The top-face masks must
overlap at least 95% by intersection over union, and their mean absolute depth
residual must be below 2 mm. This checks consistency with the input images.
Simulator coordinates supply a separate score. No cloud account is needed.

Replay only the saved sensor data (no physics simulation or robot assets):

```sh
python scripts/verify_pick.py runs/panda --warp-check
```

Reproduce the [ten-case sweep](docs/results/panda.csv) with
`python scripts/benchmark_panda.py runs/models/franka_emika_panda --warp-check`.
On Apple Silicon with Python 3.11 and MuJoCo 3.17.0, all ten trials passed.
Simulated camera errors ranged from 2.19 to 2.71 mm and the physics engine
reported 2.25 to 2.61 mm. These are deterministic variations of one parcel.

Success requires a box centre above 120 mm at lift, a final horizontal miss
under 25 mm, and a settled centre height within 4 mm of 25 mm. The pose
estimate uses a single frame before motion. Assumptions include gravity
compensation, known camera calibration, a level plane and one isolated
upright box with a rectangular top. This tests a constrained simulated grasp.
Arbitrary 6-DoF YCB recognition, collision-aware planning and physical hardware
validation remain open.

## NVIDIA Warp depth benchmark

Run on Apple Silicon or Linux in a separate Python 3.11 environment:

```sh
python -m pip install -e ".[warp]"
python scripts/warp_depth.py --device cpu --count 100 --seed 42
python scripts/score_depth.py runs/warp
```

[NVIDIA Warp](https://nvidia.github.io/warp/latest/user_guide/installation.html)
compiles the ray-box kernel on the selected device. Apple Silicon uses CPU.
On a compatible CUDA host request `--device cuda:0` explicitly. The NumPy
estimator runs on CPU in either case. This benchmark needs neither Kit nor
a Windows workstation.

Each 320 × 240 PNG stores optical depth in millimetres, with zero background.
The estimator receives only the segmented depth and camera intrinsics.
It fits two perpendicular planes with RANSAC, constructs the third axis and
orders axes by side length. The scorer reads the reference poses separately,
accounting for the four equivalent rotations of a box with distinct sides.
A pass requires both <5 mm centre error and <5° orientation error. Rejections
count as misses. Below 90% the scorer exits nonzero. Inspect `scores.json`
for every rotation, centre, error or rejection reason.

| CPU run | Frames | Passed | Rejected |
| --- | ---: | ---: | ---: |
| Seed 42 | 100 | 94 | 6 |
| Seed 73 | 500 | 490 | 10 |

Reproduce the second run with `--count 500 --seed 73 --out runs/holdout`
and score that folder. Measurements used Warp 1.20.1 on Apple Silicon.
The scene contains one isolated 140 × 85 × 45 mm cuboid in a random
orientation. Near-frontal views can hide the second face. This experiment
does not measure segmentation, clutter, YCB generalization or RTX performance.

### Inspect a run in OpenUSD

After scoring, use the same laptop environment (keep usd-core separate from Kit):

```sh
python -m pip install -e ".[usd]"
python scripts/export_depth_usd.py runs/warp runs/warp/replay.usdc
```

Open the stage in a USD viewer or Isaac Sim. Select `/Replay/Camera` and
step through integer frames. Each frame is an independent trial.
Blue points represent measured depth, orange lines show the reference and
green lines show the fitted frame using known side lengths enlarged 3% for
visibility. A rejected frame hides the green lines. The file uses metres
and a Z-up world. GitHub Actions also publishes it in the Warp artifact
with the original depth, reference labels and scores.

## Headless Isaac Sim on a Linux GPU VM

Use a fresh x86-64 VM with an RTX-capable GPU, a compatible graphics driver,
Docker and NVIDIA Container Toolkit. Follow NVIDIA's [cloud guide](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_cloud.html)
and [container prerequisites](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_container.html).
A CUDA-only compute instance may lack ray tracing or Vulkan support.
The runner needs outbound access to NGC and Isaac assets. It opens no streaming ports.

Check the total price, including disk, and arrange instance deletion before starting.
The timeout below bounds the Docker workload only. It cannot stop VM billing.
After reviewing and accepting NVIDIA's license, run from the checkout on the VM:

```sh
ACCEPT_EULA=Y python3 scripts/cloud/rtx_job.py --out runs/trial-01 --timeout 1800
```

Use a fresh output directory per job. The launcher stages only the required
source files, runs the 5.1.0 container compatibility checker, captures GPU and
simulation logs, and replays the result before removing its container.
The host requires Python 3.10+ and no Python packages. The caller needs permission
to run Docker. A failed job may leave partial diagnostics in the output directory.

Copy the whole run directory to the laptop. Verify the timestamped capture with
`python -m isaacx.perception.acceptance <capture-directory>` in the dev environment.
Delete the temporary instance and storage when finished. On
[Brev](https://docs.nvidia.com/brev/concepts/gpu-instances) stopping alone can leave storage charges.

### Transfer a trial from Brev

For an existing personal **VM** in the active [Brev CLI organization](https://docs.nvidia.com/brev/cli/cli-overview),
use the laptop dev environment. Confirm the VM name, cost and deletion plan first.
After accepting the license, replace `my-rtx-vm` with its name:

```sh
ACCEPT_EULA=Y python scripts/cloud/brev_trial.py my-rtx-vm --out runs/brev-01 --timeout 1800
```

Only the runner and required Python modules are transferred. The helper attempts
to retrieve logs even if the workload fails. A successful run writes
`local-verification.json` after checking the downloaded capture on the laptop.
It leaves the remote copy under a unique directory in `/tmp` for recovery.
It never creates, stops or deletes instances. Delete the disposable VM after
retrieving the run, including after a failed attempt. Live RTX validation is pending.

## Isaac Sim 5.1 acceptance run (GPU validation pending)

Use the full RTX-enabled Isaac environment described below, separate from the
MuJoCo environment. Run from the repository root after activating that venv.

```powershell
python -m pip install -e . "pillow>=10" "numpy==1.26.0"
python scripts/sim/panda_depth_pick.py
```

The scene uses one axis-aligned parcel and a fixed downward USD camera. The
[Isaac camera](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/py/source/extensions/isaacsim.sensors.camera/docs/index.html)
provides calibration and distance to the image plane. The
[Franka controller](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/core_api_tutorials/tutorial_core_adding_manipulator.html)
gets its pickup location from the saved depth image. Wrist orientation is fixed.
A pass requires controller completion, initial pose error under 10 mm, a lift
above 120 mm, horizontal miss under 25 mm and final centre height within 5 mm
of 25 mm. The final 30 steps must stay within 2 mm of the final position. Inspect `runs/isaac/<timestamp>/metrics.json` for `success: true`.
Run `python -m isaacx.perception.acceptance runs/isaac/<timestamp>` on a downloaded
capture to recompute the result from depth and trajectory.json independently of metrics.json.
A missing file, renderer crash or timeout is not a pass. The lightweight
physics-only Kit configuration cannot validate an RTX sensor.

Replay a saved frame on a laptop with the dev dependencies:

```sh
python -m isaacx.perception.replay runs/isaac/<timestamp>
```

Replace the last path with a real capture directory. For the older
`ycb-capture` metadata format, pass `--table-z 0.4` and verify the camera is
overhead with image right along world X. Legacy FOV is nominal. The estimator
requires one upright rectangular object with its full top face visible.
Replay ignores object ground truth and never commands hardware.

## Project goal

Build a portfolio-grade sim-to-real 6-DoF object pose estimation stack around Isaac Sim, YCB objects, synthetic data, pose estimation, tracking, latency measurement, and a small Rust systems component. The realistic working assumption is **10-15 focused hours per week** alongside a day job, so honest delivery is **12-16 weeks**.

The benchmark/data source to keep anchored in this repo is the [YCB Object and Model Set](http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/). Use 3-5 physical YCB counterparts for sim-to-real evaluation; good first objects are `003_cracker_box`, `004_sugar_box`, `006_mustard_bottle`, `010_potted_meat_can`, and `035_power_drill`.

Stretch goal: use the pose output to toss soft YCB balls into bins with a ballistic estimate plus a learned residual. See [`docs/TOSS_TO_BIN.md`](docs/TOSS_TO_BIN.md) and [ADR 003](docs/decisions/003-toss-to-bin.md). It is the first thing cut if the schedule slips.

## Repository layout

| Path | Purpose |
|------|---------|
| [`LOG.md`](LOG.md) | Append-only daily/session log for setup work, experiments, blockers, and results. |
| [`configs/default.yaml`](configs/default.yaml) | Target settings for sim, camera, detection, and inference paths (consumers to be wired as the stack grows). |
| [`data/`](data/) | Local datasets and captures; large contents are gitignored. |
| [`docs/decisions/`](docs/decisions/) | ADRs for major implementation choices. |
| [`docs/results/`](docs/results/) | Evaluation tables, latency numbers, and result notes. |
| [`docs/VISION_PIPELINE.md`](docs/VISION_PIPELINE.md) | Python ↔ ONNX ↔ Rust responsibilities and commands. |
| [`notebooks/`](notebooks/) | Sanity-check notebooks for data and pose visualization. |
| [`scripts/`](scripts/) | Utilities (e.g. YOLO → ONNX export, GPU stress test). [`scripts/sim/`](scripts/sim/) holds Isaac Sim entry points such as the headless Franka scene smoke test. |
| [`src/isaacx/`](src/isaacx/) | Python package. Configuration, depth geometry, tabletop and cuboid pose, replay and ballistics. |
| [`tests/`](tests/) | Pytest suite for `isaacx`; runs without Isaac Sim, torch or a GPU. |
| [`rust/`](rust/) | Cargo workspace; [`vision-inference`](rust/crates/vision-inference) loads exported ONNX models. |

Large or generated artifacts (`*.onnx`, `*.pt`, local venvs, build outputs) are listed in [`.gitignore`](.gitignore).

## Optional RTX environment

Only the Isaac workflows require an RTX host. Use an Ubuntu x86-64 GPU
machine meeting the [Isaac Sim 5.1 requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html).
The commands below assume the repository root and a fresh environment.
Keep the optional Warp benchmark in its own environment to avoid changing
the simulator's dependencies.

```sh
nvidia-smi
python3.11 -m venv env_isaacsim
source env_isaacsim/bin/activate
python -m pip install --upgrade pip
python -m pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
python -m pip install -e . "pillow>=10" "numpy==1.26.0"
python -m pip check
python scripts/sim/panda_depth_pick.py
```

## Development

The `isaacx` package and its tests need only Python 3.11, not Isaac Sim, torch or a GPU, so
they run anywhere (and in CI on Ubuntu and Windows):

```powershell
python -m pip install -e ".[dev]"
ruff check .
pyright
pytest
```

Load the config in code with `isaacx.config.load_config("configs/default.yaml")`. Unknown keys,
thresholds outside `[0, 1]` and an `imgsz` that is not a multiple of 32 fail at load time.

With the RTX environment active, run the physics smoke test from the repository root:

```sh
python scripts/sim/franka_scene_smoke.py
```

The launcher generates a temporary Kit experience from the installed Python
package's extension directories. It does not require a fixed drive or working
directory. This smoke test steps physics without validating a camera.

## Optional Windows YOLO and Rust workflow

From the repository root:

```powershell
# Python deps (same venv as Isaac Sim if you use one)
.\activate.ps1
python -m pip install -r requirements.txt
```

Export YOLO weights to ONNX (writes under `models/`; ensure that directory exists or adjust `--out`):

```powershell
python scripts\export_yolo_onnx.py --weights yolov8n.pt --out models\yolov8n.onnx
```

Build and run the Rust inference binary. It loads ONNX Runtime at runtime (`load-dynamic`), so
point `ORT_DYLIB_PATH` at the library that the `onnxruntime` pip package installed:

```powershell
cd rust
cargo build -p vision-inference --release
$env:ORT_DYLIB_PATH = "..\env_isaacsim\Lib\site-packages\onnxruntime\capi\onnxruntime.dll"
.\target\release\vision-inference.exe --model ..\models\yolov8n.onnx --image path\to\image.png
```

It prints JSON to stdout (logs go to stderr): detections in original-image pixels plus
per-stage timings. `--conf` and `--iou` default to `configs/default.yaml`'s
`confidence_threshold` and `nms_threshold`. Without `--image` it runs one zero tensor as a smoke
test. Trimmed output for Ultralytics' sample `bus.jpg` with `yolov8n` (CPU):

```json
{
  "image": "bus.jpg",
  "width": 810,
  "height": 1080,
  "detections": [
    { "class_id": 0, "score": 0.8894, "bbox": [670.4, 380.1, 809.9, 879.6] }
  ],
  "timings_ms": { "preprocess": 2.6, "inference": 19.8, "postprocess": 0.3 }
}
```

Preprocessing and decoding match Ultralytics: on that image the Rust binary returns the same
four detections as `YOLO(...).predict()`, with every box within 0.7 px and every score within
0.002.

More detail: [`docs/VISION_PIPELINE.md`](docs/VISION_PIPELINE.md).

## Delivery plan

### Phase 1: Foundation, weeks 1-2

Install and validate Isaac Sim on an RTX host, work through the official tutorials, and build a scripted scene with a Franka arm, table, primitives, and rendered output. Then replace primitives with selected YCB USD assets, mount a wrist camera, and capture one RGB-D frame plus ground-truth 6-DoF pose JSON per object.

Do not move past this phase until scripted spawning and pose ground truth are reliable.

### Phase 2: Synthetic data pipeline, weeks 3-4

Use Isaac Sim Replicator for domain randomization: object pose/count, camera jitter, lighting, table/wall textures, and distractors. First target is 1,000 verified samples with RGB, depth, masks, and poses; then scale to 30,000-50,000 samples. Always visualize random samples with pose overlays before training.

### Phase 3: Pose estimation model, weeks 5-8

Train an end-to-end baseline first so the pipeline is measurable. The preferred portfolio path is keypoint heatmaps plus PnP with known 3D geometry; RGB-D fusion is the alternative if depth becomes central. Track ADD-S on a held-out sim test set, then spend a full week on failure analysis for symmetry, occlusion, and lighting extremes.

### Phase 4: Tracking and state estimation, weeks 9-10

Add multi-object tracking with Hungarian assignment over pose distance and an EKF per object using position, orientation, velocity, and angular velocity. Include track birth/death, occlusion gaps, identity-switch handling, and a confidence gate.

### Phase 5: Real-time loop and Rust, weeks 11-12

Export the trained model to ONNX, measure fixed-Hz Python inference loop latency by stage, and target 30 Hz while reporting actual numbers. Scope the Rust work conservatively: move the tracker into a standalone Rust crate first, then consider full ONNX inference in Rust only if time allows.

### Phase 6: Sim-to-real evaluation and docs, weeks 13-14

Photograph the physical YCB objects on a real table, label a small set, run the sim-trained model, quantify the gap, and ablate domain randomization, photometric augmentation, and small real fine-tuning. Final docs should include the problem, architecture, sim-to-real numbers, latency budget, failure modes, and deployment notes.

If the schedule slips, cut in this order: full Rust inference, multi-object tracking, real-world ablations. Do not cut sim-to-real photo evaluation, latency measurement, or failure analysis.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at
your option (SPDX: `MIT OR Apache-2.0`, as declared in [`rust/Cargo.toml`](rust/Cargo.toml)).
