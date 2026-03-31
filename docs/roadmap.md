# 12-Month Roadmap

## Month 1-2

- Learn the minimum RL stack needed to ship code: MDPs, PPO, SAC, rollout collection, replay buffers.
- Run this repo locally end to end on the mock point-cloud task.
- Read ManiSkill observation and task docs and understand `state`, `rgbd`, and `pointcloud` modes.

## Month 3-4

- Reproduce one point-cloud baseline on `PickCube-v1`.
- Add experiment tracking, seed control, and consistent evaluation.
- Write the first technical blog post about fixed-size point-cloud policy inputs.

## Month 5-6

- Compare `state` vs `pointcloud` under the same policy architecture.
- Add reward shaping notes, failure case logging, and action statistics.
- Clean up the project into a benchmark-style structure.

## Month 7-9

- Build one custom manipulation task with clutter, occlusion, or insertion.
- Add domain randomization hooks.
- Record demo videos and publish benchmark tables.

## Month 10-12

- Connect the policy stack to a stronger simulator setup or a low-cost real platform.
- Add ROS 2 integration points for logging or deployment.
- Turn the repo into a polished portfolio project with reproducible instructions.

## What success looks like

At the end of the year, this repo should let a reviewer see that you can:

- work with 3D observations instead of only 2D images
- train and debug RL pipelines instead of only reading papers
- structure robotics experiments cleanly
- communicate results publicly

