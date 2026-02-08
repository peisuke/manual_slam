#!/usr/bin/env python3
"""
Loop Closure Tool - Select keyframe pairs and adjust relative poses.

Usage:
  uv run python loop_closure.py                           # Use default paths
  uv run python loop_closure.py --poses slam_poses.json   # Custom poses file

Controls:
  [Keyframe Selection Mode]
    n/p         : Next/Previous keyframe
    Enter       : Select keyframe (first KF1, then KF2)

  [Adjustment Mode]
    Arrow keys  : Move KF2
    r / R       : Rotate KF2 (CW / CCW)
    Enter       : Confirm relative pose, return to selection mode
    Escape      : Cancel adjustment, return to selection mode

  [Global]
    Shift+Arrow : Pan view
    +/-         : Zoom in/out
    q           : Save relative poses and quit
"""

import argparse
import json
import os
from enum import Enum, auto
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

# Paths
DATA_PATH = '/home/ubuntu/ros2_ws/src/minicar_simulation/debug_data/session_20260204_094748/all_frames.json'
POSES_PATH = '/home/ubuntu/workspace/src/manual_slam/slam_poses_manual.json'
OUTPUT_PATH = '/home/ubuntu/workspace/src/manual_slam/loop_constraints.json'


class Mode(Enum):
    SELECT_KF1 = auto()
    SELECT_KF2 = auto()
    ADJUST = auto()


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


def compute_relative_pose(pose1, pose2):
    """Compute relative pose of pose2 with respect to pose1."""
    x1, y1, theta1 = pose1
    x2, y2, theta2 = pose2

    c, s = np.cos(-theta1), np.sin(-theta1)
    dx = x2 - x1
    dy = y2 - y1

    rel_x = c * dx - s * dy
    rel_y = s * dx + c * dy
    rel_theta = theta2 - theta1

    # Normalize angle
    rel_theta = np.arctan2(np.sin(rel_theta), np.cos(rel_theta))

    return [rel_x, rel_y, rel_theta]


class LoopClosureUI:
    def __init__(self, frames, scans, poses, keyframe_indices):
        self.frames = frames
        self.scans = scans
        self.poses = poses.copy()
        self.original_poses = poses.copy()
        self.keyframe_indices = keyframe_indices

        self.mode = Mode.SELECT_KF1
        self.current_kf_idx = 0  # Index into keyframe_indices
        self.kf1_idx = None  # Frame index of KF1
        self.kf2_idx = None  # Frame index of KF2

        # Stored loop constraints
        self.loop_constraints = []

        # View settings
        self.view_center = np.array([0.0, 0.0])
        self.view_size = 6.0

        # Movement increments
        self.move_step = 0.02  # 2cm
        self.rotate_step = np.radians(2)  # 2 degrees

        # Create figure
        self.fig, self.ax = plt.subplots(figsize=(14, 10))
        plt.subplots_adjust(bottom=0.12)

        # Connect event handler
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)

    def get_current_keyframe_frame_idx(self):
        """Get the frame index of the current keyframe."""
        return self.keyframe_indices[self.current_kf_idx]

    def update_plot(self):
        self.ax.clear()

        # Draw all keyframes (gray)
        for kf_idx in self.keyframe_indices:
            if len(self.scans[kf_idx]) > 0:
                pts = transform_points(self.scans[kf_idx], self.poses[kf_idx])
                self.ax.scatter(pts[:, 0], pts[:, 1], s=1, c='gray', alpha=0.3)

        # Highlight selected KF1 (blue)
        if self.kf1_idx is not None and len(self.scans[self.kf1_idx]) > 0:
            pts = transform_points(self.scans[self.kf1_idx], self.poses[self.kf1_idx])
            self.ax.scatter(pts[:, 0], pts[:, 1], s=3, c='blue', alpha=0.8)
            px, py, ptheta = self.poses[self.kf1_idx]
            self.ax.plot(px, py, 'bo', markersize=10)
            dx, dy = 0.3 * np.cos(ptheta), 0.3 * np.sin(ptheta)
            self.ax.arrow(px, py, dx, dy, head_width=0.08, head_length=0.04, fc='blue', ec='blue')

        # Highlight current keyframe or KF2 being adjusted
        current_frame_idx = self.get_current_keyframe_frame_idx()
        if self.mode == Mode.ADJUST and self.kf2_idx is not None:
            # In adjust mode, show KF2 in red
            if len(self.scans[self.kf2_idx]) > 0:
                pts = transform_points(self.scans[self.kf2_idx], self.poses[self.kf2_idx])
                self.ax.scatter(pts[:, 0], pts[:, 1], s=3, c='red', alpha=0.8)
                px, py, ptheta = self.poses[self.kf2_idx]
                self.ax.plot(px, py, 'ro', markersize=10)
                dx, dy = 0.3 * np.cos(ptheta), 0.3 * np.sin(ptheta)
                self.ax.arrow(px, py, dx, dy, head_width=0.08, head_length=0.04, fc='red', ec='red')
        else:
            # In selection mode, show current keyframe in green
            if len(self.scans[current_frame_idx]) > 0:
                pts = transform_points(self.scans[current_frame_idx], self.poses[current_frame_idx])
                self.ax.scatter(pts[:, 0], pts[:, 1], s=3, c='green', alpha=0.8)
                px, py, ptheta = self.poses[current_frame_idx]
                self.ax.plot(px, py, 'go', markersize=10)
                dx, dy = 0.3 * np.cos(ptheta), 0.3 * np.sin(ptheta)
                self.ax.arrow(px, py, dx, dy, head_width=0.08, head_length=0.04, fc='green', ec='green')

        # Draw existing loop constraints as lines
        for constraint in self.loop_constraints:
            idx1, idx2 = constraint['kf1_frame_idx'], constraint['kf2_frame_idx']
            p1 = self.poses[idx1][:2]
            p2 = self.poses[idx2][:2]
            self.ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 'purple', linewidth=2, alpha=0.7)

        # Set view limits
        half = self.view_size / 2
        self.ax.set_xlim(self.view_center[0] - half, self.view_center[0] + half)
        self.ax.set_ylim(self.view_center[1] - half, self.view_center[1] + half)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)

        # Title based on mode
        if self.mode == Mode.SELECT_KF1:
            mode_str = "SELECT KF1"
            controls = "n/p:navigate  Enter:select KF1"
            kf_info = f"Keyframe {self.current_kf_idx + 1}/{len(self.keyframe_indices)} (Frame {current_frame_idx})"
        elif self.mode == Mode.SELECT_KF2:
            mode_str = "SELECT KF2"
            controls = "n/p:navigate  Enter:select KF2  Esc:cancel"
            kf_info = f"Keyframe {self.current_kf_idx + 1}/{len(self.keyframe_indices)} (Frame {current_frame_idx})"
        else:
            mode_str = "ADJUSTING KF2"
            controls = "←→↑↓:move  r/R:rotate  Enter:confirm  Esc:cancel"
            rel_pose = compute_relative_pose(self.poses[self.kf1_idx], self.poses[self.kf2_idx])
            kf_info = f"Relative: dx={rel_pose[0]:.3f}, dy={rel_pose[1]:.3f}, dθ={np.degrees(rel_pose[2]):.1f}°"

        self.ax.set_title(
            f"[{mode_str}] {kf_info}\n"
            f"Loop constraints: {len(self.loop_constraints)} | "
            f"KF1: {self.kf1_idx if self.kf1_idx is not None else '-'} | "
            f"KF2: {self.kf2_idx if self.kf2_idx is not None else '-'}\n"
            f"{controls}  Shift+Arrow:pan  +/-:zoom  q:save&quit"
        )

        self.fig.canvas.draw_idle()

    def on_key(self, event):
        if event.key is None:
            return

        key = event.key

        if self.mode in (Mode.SELECT_KF1, Mode.SELECT_KF2):
            # Keyframe navigation
            if key == 'n':
                self.current_kf_idx = (self.current_kf_idx + 1) % len(self.keyframe_indices)
                self.view_center = self.poses[self.get_current_keyframe_frame_idx(), :2].copy()
            elif key == 'p':
                self.current_kf_idx = (self.current_kf_idx - 1) % len(self.keyframe_indices)
                self.view_center = self.poses[self.get_current_keyframe_frame_idx(), :2].copy()
            elif key in ('enter', 'return'):
                if self.mode == Mode.SELECT_KF1:
                    self.kf1_idx = self.get_current_keyframe_frame_idx()
                    self.mode = Mode.SELECT_KF2
                    print(f"Selected KF1: Frame {self.kf1_idx}")
                else:
                    self.kf2_idx = self.get_current_keyframe_frame_idx()
                    if self.kf2_idx == self.kf1_idx:
                        print("KF2 must be different from KF1!")
                    else:
                        self.mode = Mode.ADJUST
                        print(f"Selected KF2: Frame {self.kf2_idx}")
            elif key == 'escape':
                if self.mode == Mode.SELECT_KF2:
                    self.kf1_idx = None
                    self.mode = Mode.SELECT_KF1
                    print("Cancelled KF1 selection")

        elif self.mode == Mode.ADJUST:
            # Movement
            if key == 'left':
                self.poses[self.kf2_idx, 0] -= self.move_step
            elif key == 'right':
                self.poses[self.kf2_idx, 0] += self.move_step
            elif key == 'up':
                self.poses[self.kf2_idx, 1] += self.move_step
            elif key == 'down':
                self.poses[self.kf2_idx, 1] -= self.move_step
            elif key == 'r':
                self.poses[self.kf2_idx, 2] += self.rotate_step
            elif key == 'R':
                self.poses[self.kf2_idx, 2] -= self.rotate_step
            elif key in ('enter', 'return'):
                # Confirm and save relative pose
                rel_pose = compute_relative_pose(self.poses[self.kf1_idx], self.poses[self.kf2_idx])
                constraint = {
                    'kf1_frame_idx': int(self.kf1_idx),
                    'kf2_frame_idx': int(self.kf2_idx),
                    'relative_pose': {
                        'x': float(rel_pose[0]),
                        'y': float(rel_pose[1]),
                        'theta': float(rel_pose[2])
                    }
                }
                self.loop_constraints.append(constraint)
                print(f"Added loop constraint: Frame {self.kf1_idx} -> {self.kf2_idx}")
                print(f"  Relative pose: dx={rel_pose[0]:.3f}, dy={rel_pose[1]:.3f}, dθ={np.degrees(rel_pose[2]):.1f}°")

                # Reset for next selection
                self.kf1_idx = None
                self.kf2_idx = None
                self.mode = Mode.SELECT_KF1
            elif key == 'escape':
                # Cancel adjustment
                self.poses[self.kf2_idx] = self.original_poses[self.kf2_idx].copy()
                self.kf2_idx = None
                self.mode = Mode.SELECT_KF2
                print("Cancelled adjustment")

        # Global controls
        if key == 'shift+left':
            self.view_center[0] -= self.view_size * 0.2
        elif key == 'shift+right':
            self.view_center[0] += self.view_size * 0.2
        elif key == 'shift+up':
            self.view_center[1] += self.view_size * 0.2
        elif key == 'shift+down':
            self.view_center[1] -= self.view_size * 0.2
        elif key in ('+', '='):
            self.view_size = max(1.0, self.view_size * 0.8)
        elif key == '-':
            self.view_size = min(20.0, self.view_size * 1.25)
        elif key == 'q':
            self.save_constraints()
            plt.close()
            return

        self.update_plot()

    def save_constraints(self):
        with open(OUTPUT_PATH, 'w') as f:
            json.dump(self.loop_constraints, f, indent=2)
        print(f"\nSaved {len(self.loop_constraints)} loop constraints to {OUTPUT_PATH}")

    def run(self):
        self.update_plot()
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Loop Closure Tool')
    parser.add_argument('--poses', '-p', type=str, default=POSES_PATH, help='Path to poses JSON')
    parser.add_argument('--data', '-d', type=str, default=DATA_PATH, help='Path to all_frames.json')
    args = parser.parse_args()

    print("Loading sensor data...")
    with open(args.data) as f:
        data = json.load(f)
    frames = data['frames']
    print(f"Loaded {len(frames)} frames")

    print("Loading poses...")
    with open(args.poses) as f:
        pose_list = json.load(f)

    if len(pose_list) != len(frames):
        print(f"Error: Pose count ({len(pose_list)}) != frame count ({len(frames)})")
        return

    poses = np.array([[p['x'], p['y'], p['theta']] for p in pose_list])
    confirmed = np.array([p.get('confirmed', False) for p in pose_list])

    # Get keyframe indices (confirmed frames)
    keyframe_indices = np.where(confirmed)[0].tolist()
    print(f"Found {len(keyframe_indices)} keyframes (confirmed frames)")

    if len(keyframe_indices) < 2:
        print("Error: Need at least 2 keyframes for loop closure")
        return

    print("Computing scans...")
    scans = [get_scan_points(f) for f in frames]

    print("Starting Loop Closure UI...")
    print("Controls:")
    print("  n/p         : Next/Previous keyframe")
    print("  Enter       : Select keyframe")
    print("  Arrow keys  : Move KF2 (in adjust mode)")
    print("  r / R       : Rotate KF2")
    print("  Escape      : Cancel selection/adjustment")
    print("  q           : Save and quit")

    ui = LoopClosureUI(frames, scans, poses, keyframe_indices)
    ui.run()
    print("Done!")


if __name__ == '__main__':
    main()
