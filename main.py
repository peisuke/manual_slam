#!/usr/bin/env python3
"""
Manual SLAM UI - Interactively align scan frames like a puzzle.

Usage:
  uv run python main.py                      # Start fresh
  uv run python main.py --load poses.json    # Load existing poses

Controls:
  n/p         : Next/Previous frame
  Arrow keys  : Move current frame
  r / R       : Rotate frame (CW / CCW)
  Enter       : Confirm frame position
  Shift+Arrow : Pan view
  +/-         : Zoom in/out
  s           : Save poses
  l           : Load poses
  q           : Quit
"""

import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

# Paths
DATA_PATH = '/home/ubuntu/ros2_ws/src/minicar_simulation/debug_data/session_20260204_094748/all_frames.json'
OUTPUT_PATH = '/tmp/slam_poses_manual.json'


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


def compute_initial_poses(frames):
    """Compute initial poses from integrated odometry."""
    poses = []
    x, y, theta = 0.0, 0.0, 0.0
    prev_time = None

    for frame in frames:
        ts = frame['timestamp']
        cmd_vel = frame.get('cmd_vel')
        if prev_time is not None and cmd_vel is not None:
            dt = ts - prev_time
            if 0 < dt < 1.0:
                linear_x = cmd_vel.get('linear_x', 0.0)
                angular_z = cmd_vel.get('angular_z', 0.0)
                theta += angular_z * dt
                x += linear_x * dt * np.cos(theta)
                y += linear_x * dt * np.sin(theta)
        poses.append([x, y, theta])
        prev_time = ts

    return np.array(poses)


class ManualSlamUI:
    def __init__(self, frames, scans, poses, confirmed=None):
        self.frames = frames
        self.scans = scans
        self.poses = poses

        self.current_idx = 0
        if confirmed is not None:
            self.confirmed = confirmed
        else:
            self.confirmed = np.zeros(len(frames), dtype=bool)
            self.confirmed[0] = True  # First frame at origin

        # View settings
        self.view_center = np.array([0.0, 0.0])
        self.view_size = 4.0  # meters

        # Movement increments
        self.move_step = 0.02  # 2cm
        self.rotate_step = np.radians(2)  # 2 degrees

        # Create figure
        self.fig, self.ax = plt.subplots(figsize=(12, 10))
        plt.subplots_adjust(bottom=0.12)

        # Connect event handler
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)

    def update_plot(self):
        self.ax.clear()

        # Draw confirmed frames (gray)
        for i in range(len(self.frames)):
            if self.confirmed[i] and i != self.current_idx:
                if len(self.scans[i]) > 0:
                    pts = transform_points(self.scans[i], self.poses[i])
                    self.ax.scatter(pts[:, 0], pts[:, 1], s=1, c='gray', alpha=0.5)

        # Draw current frame
        i = self.current_idx
        if len(self.scans[i]) > 0:
            pts = transform_points(self.scans[i], self.poses[i])
            color = 'green' if self.confirmed[i] else 'red'
            self.ax.scatter(pts[:, 0], pts[:, 1], s=3, c=color, alpha=0.8)

        # Draw robot position and heading
        px, py, ptheta = self.poses[i]
        self.ax.plot(px, py, 'ko', markersize=8)
        dx, dy = 0.2 * np.cos(ptheta), 0.2 * np.sin(ptheta)
        self.ax.arrow(px, py, dx, dy, head_width=0.05, head_length=0.03, fc='black', ec='black')

        # Set view limits
        half = self.view_size / 2
        self.ax.set_xlim(self.view_center[0] - half, self.view_center[0] + half)
        self.ax.set_ylim(self.view_center[1] - half, self.view_center[1] + half)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)

        # Title
        confirmed_count = np.sum(self.confirmed)
        status = "CONFIRMED" if self.confirmed[i] else "EDITING"
        self.ax.set_title(
            f"Frame {i}/{len(self.frames)-1} [{status}] | Confirmed: {confirmed_count}/{len(self.frames)}\n"
            f"Pose: x={px:.3f}, y={py:.3f}, θ={np.degrees(ptheta):.1f}°\n"
            f"n/p:frame  ←→↑↓:move  r/R:rotate  Enter:confirm  Shift+Arrow:pan  +/-:zoom  s:save  l:load  q:quit"
        )

        self.fig.canvas.draw_idle()

    def on_key(self, event):
        if event.key is None:
            return

        key = event.key

        # Frame navigation
        if key == 'n':
            self.current_idx = min(self.current_idx + 1, len(self.frames) - 1)
            self.view_center = self.poses[self.current_idx, :2].copy()
        elif key == 'p':
            self.current_idx = max(self.current_idx - 1, 0)
            self.view_center = self.poses[self.current_idx, :2].copy()

        # Movement
        elif key == 'left':
            self.poses[self.current_idx, 0] -= self.move_step
        elif key == 'right':
            self.poses[self.current_idx, 0] += self.move_step
        elif key == 'up':
            self.poses[self.current_idx, 1] += self.move_step
        elif key == 'down':
            self.poses[self.current_idx, 1] -= self.move_step

        # Rotation
        elif key == 'r':
            self.poses[self.current_idx, 2] += self.rotate_step
        elif key == 'R':
            self.poses[self.current_idx, 2] -= self.rotate_step

        # Confirm
        elif key in ('enter', 'return'):
            self.confirmed[self.current_idx] = True
            # Auto-advance to next unconfirmed
            for i in range(self.current_idx + 1, len(self.frames)):
                if not self.confirmed[i]:
                    self.current_idx = i
                    self.view_center = self.poses[i, :2].copy()
                    break

        # Pan view
        elif key == 'shift+left':
            self.view_center[0] -= self.view_size * 0.2
        elif key == 'shift+right':
            self.view_center[0] += self.view_size * 0.2
        elif key == 'shift+up':
            self.view_center[1] += self.view_size * 0.2
        elif key == 'shift+down':
            self.view_center[1] -= self.view_size * 0.2

        # Zoom
        elif key in ('+', '='):
            self.view_size = max(1.0, self.view_size * 0.8)
        elif key == '-':
            self.view_size = min(20.0, self.view_size * 1.25)

        # Save
        elif key == 's':
            self.save_poses()

        # Load
        elif key == 'l':
            if self.load_poses():
                self.view_center = self.poses[self.current_idx, :2].copy()

        # Quit
        elif key == 'q':
            plt.close()
            return

        self.update_plot()

    def save_poses(self):
        pose_list = [
            {
                'x': float(p[0]),
                'y': float(p[1]),
                'theta': float(p[2]),
                'confirmed': bool(self.confirmed[i])
            }
            for i, p in enumerate(self.poses)
        ]
        with open(OUTPUT_PATH, 'w') as f:
            json.dump(pose_list, f, indent=2)
        print(f"Saved {len(pose_list)} poses to {OUTPUT_PATH}")
        print(f"Confirmed: {np.sum(self.confirmed)}/{len(self.frames)}")

    def load_poses(self, path=None):
        load_path = path or OUTPUT_PATH
        if not os.path.exists(load_path):
            print(f"File not found: {load_path}")
            return False

        with open(load_path) as f:
            pose_list = json.load(f)

        if len(pose_list) != len(self.frames):
            print(f"Pose count mismatch: {len(pose_list)} vs {len(self.frames)} frames")
            return False

        for i, p in enumerate(pose_list):
            self.poses[i] = [p['x'], p['y'], p['theta']]
            if 'confirmed' in p:
                self.confirmed[i] = p['confirmed']

        print(f"Loaded {len(pose_list)} poses from {load_path}")
        print(f"Confirmed: {np.sum(self.confirmed)}/{len(self.frames)}")
        return True

    def run(self):
        self.update_plot()
        plt.show()
        self.save_poses()


def main():
    parser = argparse.ArgumentParser(description='Manual SLAM UI')
    parser.add_argument('--load', '-l', type=str, help='Load poses from file')
    parser.add_argument('--data', '-d', type=str, default=DATA_PATH, help='Path to all_frames.json')
    args = parser.parse_args()

    print("Loading data...")
    with open(args.data) as f:
        data = json.load(f)
    frames = data['frames']
    print(f"Loaded {len(frames)} frames")

    print("Computing scans...")
    scans = [get_scan_points(f) for f in frames]

    # Load poses or compute from odometry
    confirmed = None
    if args.load and os.path.exists(args.load):
        print(f"Loading poses from {args.load}...")
        with open(args.load) as f:
            pose_list = json.load(f)
        if len(pose_list) == len(frames):
            poses = np.array([[p['x'], p['y'], p['theta']] for p in pose_list])
            confirmed = np.array([p.get('confirmed', False) for p in pose_list])
            print(f"Loaded {len(poses)} poses, {np.sum(confirmed)} confirmed")
        else:
            print(f"Pose count mismatch, computing from odometry...")
            poses = compute_initial_poses(frames)
    else:
        print("Computing initial poses from odometry...")
        poses = compute_initial_poses(frames)

    print("Starting UI...")
    ui = ManualSlamUI(frames, scans, poses, confirmed)
    ui.run()
    print("Done!")


if __name__ == '__main__':
    main()
