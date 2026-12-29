# Robotics

Monorepo for simulation-oriented robotics work: **Python** (Isaac Sim ecosystem, YOLO training/export) and **Rust** (fast ONNX inference via [`vision-inference`](rust/crates/vision-inference)).

## Run a depth-guided pick and place

The CPU demo drives the Franka Panda model in MuJoCo. The overhead depth camera
locates a rectangular parcel. The controller solves damped least-squares inverse
kinematics at eight waypoints, then uses position actuators to close the fingers,
lift, move, release and retract. Friction holds the object. The controller never
attaches it to the hand or writes its pose. The green patch marks the target.

From a Python 3.11 virtual environment at the repository root, run once:

```sh
python -m pip install -e ".[demo]"
git clone --filter=blob:none --no-checkout https://github.com/google-deepmind/mujoco_menagerie.git runs/models
git -C runs/models sparse-checkout set franka_emika_panda
git -C runs/models checkout 0b8773ab17a2472e819ac366cd9f73d4df352435
```

Then run:

```sh
python scripts/panda_pick.py runs/models/franka_emika_panda --video
```

On Linux without a display, prepend `xvfb-run -a`. The model comes from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/franka_emika_panda)
under its own license. See `runs/panda/` for RGB, optical depth in millimetres,
a video and JSON metrics. A nonzero exit signals an error or failed trial.
Use `--angle -20 --offset -0.025 --out runs/second` to vary the initial yaw
(degrees) and x offset (metres). Omit `--video` for faster trials.

Reproduce the [ten-case sweep](docs/results/panda.csv) with
`python scripts/benchmark_panda.py runs/models/franka_emika_panda`.
On Apple Silicon with Python 3.11 and MuJoCo 3.17.0, all ten trials passed
with final XY error between 2.25 and 2.62 mm. These are deterministic scene
variations with one parcel, not independent real-world trials.

Success requires a box centre above 120 mm at lift, a final horizontal miss
under 25 mm, and a settled centre height within 4 mm of 25 mm. The pose
estimate uses a single frame before motion. Assumptions include gravity
compensation, known camera calibration, a level plane and one isolated
upright box with a rectangular top. This tests a constrained simulated grasp.
Arbitrary 6-DoF YCB recognition, collision-aware planning and physical hardware
validation remain open.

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
of 25 mm. Inspect `runs/isaac/<timestamp>/metrics.json` for `success: true`.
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
| [`src/isaacx/`](src/isaacx/) | Python package. Today: the typed config loader (`isaacx.config`). Simulation, data, training and tracking code lands here as each phase starts. |
| [`tests/`](tests/) | Pytest suite for `isaacx`; runs without Isaac Sim, torch or a GPU. |
| [`rust/`](rust/) | Cargo workspace; [`vision-inference`](rust/crates/vision-inference) loads exported ONNX models. |

Large or generated artifacts (`*.onnx`, `*.pt`, local venvs, build outputs) are listed in [`.gitignore`](.gitignore).

## Prerequisites

- **Windows** (paths in docs assume PowerShell).
- **Python 3.11** and a virtual environment (this repo convention: `env_isaacsim`).
- **Isaac Sim** (optional for inference export): install per [NVIDIA Isaac Sim 5.1](https://docs.isaacsim.omniverse.nvidia.com/) docs, e.g. `pip install isaacsim[all,extscache]==5.1.0 --extra-index-url https://pypi.nvidia.com` into that venv.
- **Rust** ([rustup](https://rustup.rs/)) for the `vision-inference` crate. ONNX Runtime native deps typically need **Visual Studio Build Tools** with **Desktop development with C++**.
- **NVIDIA GPU/driver** visible through `nvidia-smi`; RTX 30-series is the minimum target for Isaac Sim, RTX 40-series is more comfortable.
- **Remote workstation access** to `AKHIL-ASUS` through VS Code/Cursor Remote SSH before starting long Isaac Sim or dataset-generation runs.

## Remote readiness checklist

Run these checks from a fresh PowerShell SSH session on `AKHIL-ASUS` before beginning Phase 1:

```powershell
cd G:\Robotics
nvidia-smi
.\activate.ps1
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"
.\scripts\gpu_test.ps1 -MonitorOnly
```

If PyTorch reports `False` for CUDA, reinstall the CUDA wheel inside `env_isaacsim`:

```powershell
.\activate.ps1
python -m pip install --upgrade --force-reinstall torch==2.7.0+cu126 torchvision==0.22.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.cuda.is_available(), torch.__version__, torch.version.cuda)"
```

For Rust:

```powershell
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
rustc --version
cargo --version
cd G:\Robotics\rust
cargo build -p vision-inference --release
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

The headless Franka scene smoke test (the Phase 1 check from `LOG.md`) needs the Isaac Sim venv:

```powershell
.\activate.ps1
python scripts\sim\franka_scene_smoke.py
```

## Quick start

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

Install and validate Isaac Sim on `AKHIL-ASUS`, work through the official tutorials, and build a scripted scene with a Franka arm, table, primitives, and rendered output. Then replace primitives with selected YCB USD assets, mount a wrist camera, and capture one RGB-D frame plus ground-truth 6-DoF pose JSON per object.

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
