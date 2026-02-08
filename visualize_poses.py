#!/usr/bin/env python3
"""
Visualize poses - Compare original and corrected poses.

Usage:
  uv run python visualize_poses.py
  uv run python visualize_poses.py --poses slam_poses_correct.json
"""

import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Paths
DATA_PATH = '/home/ubuntu/ros2_ws/src/minicar_simulation/debug_data/session_20260204_094748/all_frames.json'
POSES_ORIGINAL = '/home/ubuntu/workspace/src/manual_slam/slam_poses_correct.json'
POSES_CORRECTED = '/home/ubuntu/workspace/src/manual_slam/slam_poses_g2o.json'


def get_scan_points(frame, max_range=5.0):
    """Get scan points in robot frame."""
    ranges = np.array(frame['scan']['ranges'])
    angle_min = frame['scan']['angle_min']
    angle_increment = frame['scan']['angle_increment']
    valid = (ranges > 0.05) & (ranges < max_range) & np.isfinite(ranges)
    angles = angle_min + np.arange(len(ranges)) * angle_increment
    x = ranges[valid] * np.cos(angles[valid])
    y = ranges[valid] * np.sin(angles[valid])
    return np.column_stack([x, y])


def transform_points(points, pose):
    """Transform points from robot frame to world frame."""
    x, y, theta = pose
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return points @ R.T + np.array([x, y])


def main():
    parser = argparse.ArgumentParser(description='Visualize Poses')
    parser.add_argument('--data', '-d', type=str, default=DATA_PATH, help='Path to all_frames.json')
    parser.add_argument('--original', type=str, default=POSES_ORIGINAL, help='Original poses')
    parser.add_argument('--corrected', type=str, default=POSES_CORRECTED, help='Corrected poses')
    parser.add_argument('--compare', '-c', action='store_true', help='Show side-by-side comparison')
    args = parser.parse_args()

    print("Loading sensor data...")
    with open(args.data) as f:
        data = json.load(f)
    frames = data['frames']
    print(f"Loaded {len(frames)} frames")

    print("Loading poses...")
    with open(args.original) as f:
        orig_list = json.load(f)
    poses_orig = np.array([[p['x'], p['y'], p['theta']] for p in orig_list])
    confirmed_orig = [p.get('confirmed', False) for p in orig_list]

    with open(args.corrected) as f:
        corr_list = json.load(f)
    poses_corr = np.array([[p['x'], p['y'], p['theta']] for p in corr_list])
    confirmed_corr = [p.get('confirmed', False) for p in corr_list]

    print("Computing scans...")
    scans = [get_scan_points(f) for f in frames]

    # Get keyframe indices
    keyframe_indices = [i for i, c in enumerate(confirmed_corr) if c]
    print(f"Found {len(keyframe_indices)} keyframes")

    if args.compare:
        # Side-by-side comparison
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))

        # Original
        ax = axes[0]
        for i in keyframe_indices:
            if len(scans[i]) > 0:
                pts = transform_points(scans[i], poses_orig[i])
                ax.scatter(pts[:, 0], pts[:, 1], s=1, c='blue', alpha=0.5)
        kf_poses_orig = poses_orig[keyframe_indices]
        ax.plot(kf_poses_orig[:, 0], kf_poses_orig[:, 1], 'r-', linewidth=1, alpha=0.7)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'Linear interpolation - {len(keyframe_indices)} keyframes')

        # g2o
        ax = axes[1]
        for i in keyframe_indices:
            if len(scans[i]) > 0:
                pts = transform_points(scans[i], poses_corr[i])
                ax.scatter(pts[:, 0], pts[:, 1], s=1, c='blue', alpha=0.5)
        kf_poses_corr = poses_corr[keyframe_indices]
        ax.plot(kf_poses_corr[:, 0], kf_poses_corr[:, 1], 'r-', linewidth=1, alpha=0.7)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'g2o optimized - {len(keyframe_indices)} keyframes')

        plt.tight_layout()
    else:
        # Single view with corrected poses (keyframes only)
        fig, ax = plt.subplots(figsize=(12, 10))

        for i in keyframe_indices:
            if len(scans[i]) > 0:
                pts = transform_points(scans[i], poses_corr[i])
                ax.scatter(pts[:, 0], pts[:, 1], s=1, c='blue', alpha=0.5)

        # Draw trajectory through keyframes
        kf_poses = poses_corr[keyframe_indices]
        ax.plot(kf_poses[:, 0], kf_poses[:, 1], 'r-', linewidth=1, alpha=0.7, label='Trajectory')

        # Mark start and end
        ax.plot(kf_poses[0, 0], kf_poses[0, 1], 'go', markersize=10, label='Start')
        ax.plot(kf_poses[-1, 0], kf_poses[-1, 1], 'ro', markersize=10, label='End')

        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title(f'Corrected Poses - {len(keyframe_indices)} keyframes')

    output_file = '/home/ubuntu/workspace/src/manual_slam/poses_comparison.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"Saved to {output_file}")


if __name__ == '__main__':
    main()
