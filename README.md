# PointCloud Robot RL Lab

A practical starter repo for moving from 3D perception into robot reinforcement learning.

This project is designed around one clear idea: build a public, reproducible portfolio piece that shows you can bridge point clouds, policy learning, simulation, and engineering discipline.

## Why this repo exists

You already have a point cloud and deep learning background. The shortest path to a strong robotics RL profile is not to "learn everything first", but to build one focused open-source project that proves:

- you can represent 3D observations cleanly
- you can train a policy end to end
- you can adapt the code to a real robot learning benchmark later
- you can write documentation, tests, and experiments like an engineer instead of a note taker

This first version gives you:

- a Windows-friendly mock point-cloud reach environment for smoke tests
- a reusable PointNet-style encoder
- a Stable-Baselines3 feature extractor for dict observations
- a ManiSkill adapter for fixed-size point cloud observations
- training scripts, tests, and a roadmap for the next year

## Repo structure

```text
src/pc_rl_lab/
  encoders/pointnet.py
  envs/mock_pointcloud_reach.py
  envs/maniskill.py
  features.py
scripts/
  train_mock_reach.py
  train_maniskill_ppo.py
  evaluate_policy.py
docs/
  roadmap.md
tests/
  test_mock_env.py
  test_pointnet.py
  test_maniskill_utils.py
```

## Quickstart

### 1. Create an isolated environment

On this machine, a lightweight venv that reuses system packages is enough:

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .[dev]
```

### 2. Run tests

```powershell
pytest
```

### 3. Train the mock point-cloud policy

```powershell
python scripts/train_mock_reach.py --total-timesteps 10000
```

The script saves checkpoints under `checkpoints/` and TensorBoard logs under `runs/`.

### 4. Optional: connect to ManiSkill later

```powershell
python -m pip install -e .[maniskill]
python scripts/train_maniskill_ppo.py --env-id PickCube-v1 --total-timesteps 20000
```

The ManiSkill integration is intentionally wrapped behind an adapter so we can keep the core learning stack simple and testable. If you use a Linux or WSL + GPU setup later, this repo can grow naturally into a stronger benchmark project.

## Current technical direction

The main open-source direction for this repo is:

**Point-cloud policy benchmark for robot manipulation**

The next milestones are:

1. Start with the mock reach task and a stable training loop.
2. Run the same policy stack on ManiSkill tasks like `PickCube-v1`.
3. Compare `state` vs `pointcloud` observations under the same PPO pipeline.
4. Add a harder clutter or occlusion manipulation task.
5. Add experiment tracking, videos, and result tables suitable for a public portfolio.

## First public milestone

The first meaningful GitHub milestone for this repo should be:

**"Train a PointNet-based PPO policy on a fixed-size point-cloud observation pipeline and reproduce a baseline on both a mock env and one ManiSkill task."**

That is resume-friendly, demo-friendly, and credible.

## Suggested next commits

- add evaluation plots and TensorBoard screenshots
- add a `results/` folder with baseline numbers
- add a `docs/reading-list.md` focused on PPO, SAC, point cloud policies, and sim2real
- add one custom ManiSkill task with occlusion or clutter
- add ROS 2 logging and replay hooks for future robot deployment

## License

MIT

