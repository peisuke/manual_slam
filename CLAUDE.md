# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Manual SLAM (Simultaneous Localization and Mapping) toolset for LiDAR scan data. The workflow involves manually aligning scan frames, setting loop closure constraints, and running pose graph optimization.

## Commands

All scripts are run using `uv`:

```bash
# Manual frame alignment (interactive GUI)
uv run python main.py --data /path/to/all_frames.json

# Loop closure constraint setting (interactive GUI)
uv run python loop_closure.py

# Compute constraints with covariance
uv run python compute_constraints.py --sigma 0.05 --skip 2

# Run g2o pose graph optimization
uv run python optimize_g2o.py --iterations 100

# Visualize results (outputs poses_comparison.png)
uv run python visualize_poses.py --compare
```

## Architecture

### Data Flow

```
all_frames.json (input sensor data)
        ↓
    main.py → slam_poses_manual.json (keyframe poses)
        ↓
 loop_closure.py → loop_constraints.json (manual loop constraints)
        ↓
compute_constraints.py → constraints_with_cov.json (constraints + covariance)
        ↓
 optimize_g2o.py → slam_poses_g2o.json (optimized poses)
```

### Key Concepts

- **Keyframes**: Frames marked as `confirmed: true` in pose JSON files
- **Constraints**: Relative pose measurements between keyframe pairs with covariance
- **Skip-N constraints**: Constraints between keyframe k and k+N (e.g., skip-1 for consecutive, skip-2 for k→k+2)

### Covariance Estimation

Uses ICP-style point-to-point matching with analytical Jacobians:
- Information matrix: `H = (1/σ²) * Σ J_i^T J_i`
- `J_i` is the Jacobian of transformed point w.r.t. pose [x, y, θ]

### Graph Optimization

Uses g2opy (Python bindings for g2o):
- Vertices: SE2 poses (keyframes)
- Edges: Relative pose constraints with information matrices
- Solver: Levenberg-Marquardt

## Data Formats

Pose files (`slam_poses_*.json`):
```json
[{"x": 0.0, "y": 0.0, "theta": 0.0, "confirmed": true}, ...]
```

Loop constraints (`loop_constraints.json`):
```json
[{"kf1_frame_idx": 0, "kf2_frame_idx": 184, "relative_pose": {"x": ..., "y": ..., "theta": ...}}]
```
