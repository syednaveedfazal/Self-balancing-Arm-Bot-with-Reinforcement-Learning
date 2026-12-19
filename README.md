# SABRE

**S**elf-balancing **A**rm **B**ot with **R**einforcement l**E**arning.

My own two-wheeled self-balancing robot with an arm and a camera: designed in FreeCAD,
trained with reinforcement learning in MuJoCo, connected with ROS 2, steered by a VLA,
and deployed on an ESP32.

Status: **M0 Setup**. See [roadmap](docs/ROADMAP.md) and [learning log](docs/LEARNING_LOG.md).

## Layout
```
cad/            FreeCAD model (.FCStd) and generator macro
description/    URDF, MJCF, meshes (exported from CAD)
src/sabre/      Python package: sim/, rl/, vision/, vla/, utils/
configs/        YAML configs for envs and training
scripts/        entry points (train, evaluate, export)
tests/          pytest
ros2_ws/src/    ROS 2 packages (built with colcon, system Python)
firmware/       ESP32 + micro-ROS
experiments/    run outputs (git-ignored)
docs/           roadmap, learning log, weekly plans, decisions (ADRs)
```

## Setup (ML environment)
```bash
uv sync --extra dev --extra sim   # .venv exactly as pinned in uv.lock
git lfs install
uv run pre-commit install
uv run pytest
```
Full walkthrough, tool explanations and next steps: [docs/GUIDE.md](docs/GUIDE.md).
