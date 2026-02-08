#!/usr/bin/env python3
"""
Render occupancy grid map from optimized poses.

Similar to SLAM Toolbox:
- Ray tracing marks free space where laser passes through
- Multiple hits mark walls (occupied cells)
- Uses log-odds for occupancy probability
"""

import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Paths
DATA_PATH = '/home/ubuntu/ros2_ws/src/minicar_simulation/debug_data/session_20260204_094748/all_frames.json'
POSES_PATH = '/home/ubuntu/workspace/src/manual_slam/slam_poses_g2o.json'
OUTPUT_PATH = '/home/ubuntu/workspace/src/manual_slam/map.png'

# Map parameters
RESOLUTION = 0.02  # meters per pixel
PADDING = 1.0  # meters of padding around map


def get_scan_data(frame, max_range=5.0):
    """Get scan ranges and angles."""
    ranges = np.array(frame['scan']['ranges'])
    angle_min = frame['scan']['angle_min']
    angle_increment = frame['scan']['angle_increment']
    angles = angle_min + np.arange(len(ranges)) * angle_increment

    # Filter valid ranges (hit something)
    valid = (ranges > 0.05) & (ranges < max_range) & np.isfinite(ranges)

    return ranges, angles, valid


def bresenham_line(x0, y0, x1, y1):
    """Bresenham's line algorithm for ray tracing."""
    points = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x, y = x0, y0
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1

    if dx > dy:
        err = dx / 2
        while x != x1:
            points.append((x, y))
            err -= dy
            if err < 0:
                y += sy
                err += dx
            x += sx
    else:
        err = dy / 2
        while y != y1:
            points.append((x, y))
            err -= dx
            if err < 0:
                x += sx
                err += dy
            y += sy

    return points


class OccupancyGrid:
    def __init__(self, min_x, max_x, min_y, max_y, resolution):
        self.resolution = resolution
        self.min_x = min_x
        self.min_y = min_y

        self.width = int(np.ceil((max_x - min_x) / resolution))
        self.height = int(np.ceil((max_y - min_y) / resolution))

        # Log-odds representation
        # 0 = unknown, positive = occupied, negative = free
        self.log_odds = np.zeros((self.height, self.width), dtype=np.float32)

        # Hit and miss counts for visualization
        self.hit_count = np.zeros((self.height, self.width), dtype=np.int32)
        self.miss_count = np.zeros((self.height, self.width), dtype=np.int32)

        # Log-odds update values
        self.l_occ = 0.85  # Log-odds for occupied
        self.l_free = -0.4  # Log-odds for free
        self.l_max = 5.0
        self.l_min = -5.0

    def world_to_grid(self, x, y):
        """Convert world coordinates to grid indices."""
        gx = int((x - self.min_x) / self.resolution)
        gy = int((y - self.min_y) / self.resolution)
        return gx, gy

    def is_valid(self, gx, gy):
        """Check if grid indices are valid."""
        return 0 <= gx < self.width and 0 <= gy < self.height

    def add_scan(self, robot_x, robot_y, robot_theta, ranges, angles, valid):
        """Add a scan to the occupancy grid using ray tracing."""
        # Robot position in grid
        rx, ry = self.world_to_grid(robot_x, robot_y)

        for i in range(len(ranges)):
            if not valid[i]:
                continue

            # Endpoint in world coordinates
            angle = robot_theta + angles[i]
            end_x = robot_x + ranges[i] * np.cos(angle)
            end_y = robot_y + ranges[i] * np.sin(angle)

            # Endpoint in grid
            ex, ey = self.world_to_grid(end_x, end_y)

            # Ray trace from robot to endpoint
            ray_cells = bresenham_line(rx, ry, ex, ey)

            # Mark free cells along ray (stop before endpoint)
            stop_before = max(0, len(ray_cells) - 3)
            for idx, (gx, gy) in enumerate(ray_cells):
                if idx >= stop_before:
                    break
                if self.is_valid(gx, gy):
                    self.log_odds[gy, gx] = np.clip(
                        self.log_odds[gy, gx] + self.l_free,
                        self.l_min, self.l_max
                    )
                    self.miss_count[gy, gx] += 1

            # Mark occupied cells at endpoint (inflate to fill gaps)
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    nx, ny = ex + dx, ey + dy
                    if self.is_valid(nx, ny):
                        self.log_odds[ny, nx] = np.clip(
                            self.log_odds[ny, nx] + self.l_occ,
                            self.l_min, self.l_max
                        )
                        if dx == 0 and dy == 0:
                            self.hit_count[ny, nx] += 1

    def get_probability_map(self):
        """Convert log-odds to probability."""
        return 1.0 - 1.0 / (1.0 + np.exp(self.log_odds))

    def get_occupancy_map(self, threshold_occ=0.65, threshold_free=0.35):
        """
        Get occupancy map with three states:
        - 0: Free (white)
        - 0.5: Unknown (gray)
        - 1: Occupied (black)
        """
        prob = self.get_probability_map()
        occ_map = np.full_like(prob, 0.5)  # Unknown
        occ_map[prob > threshold_occ] = 1.0  # Occupied
        occ_map[prob < threshold_free] = 0.0  # Free
        return occ_map


def main():
    parser = argparse.ArgumentParser(description='Render occupancy grid map')
    parser.add_argument('--data', '-d', type=str, default=DATA_PATH)
    parser.add_argument('--poses', '-p', type=str, default=POSES_PATH)
    parser.add_argument('--output', '-o', type=str, default=OUTPUT_PATH)
    parser.add_argument('--resolution', '-r', type=float, default=RESOLUTION)
    parser.add_argument('--max-range', type=float, default=5.0)
    parser.add_argument('--no-trajectory', action='store_true', help='Hide trajectory')
    args = parser.parse_args()

    print("Loading sensor data...")
    with open(args.data) as f:
        data = json.load(f)
    frames = data['frames']
    print(f"Loaded {len(frames)} frames")

    print("Loading poses...")
    with open(args.poses) as f:
        pose_list = json.load(f)
    poses = np.array([[p['x'], p['y'], p['theta']] for p in pose_list])
    confirmed = [p.get('confirmed', False) for p in pose_list]
    keyframe_indices = [i for i, c in enumerate(confirmed) if c]
    print(f"Loaded {len(poses)} poses, using {len(keyframe_indices)} keyframes")

    # Compute map bounds (keyframes only)
    print("\nComputing map bounds...")
    all_points = []
    for i in keyframe_indices:
        frame = frames[i]
        ranges, angles, valid = get_scan_data(frame, args.max_range)
        pose = poses[i]

        for j in range(len(ranges)):
            if valid[j]:
                angle = pose[2] + angles[j]
                x = pose[0] + ranges[j] * np.cos(angle)
                y = pose[1] + ranges[j] * np.sin(angle)
                all_points.append([x, y])

    all_points = np.array(all_points)
    min_x, min_y = all_points.min(axis=0) - PADDING
    max_x, max_y = all_points.max(axis=0) + PADDING
    print(f"Map bounds: x=[{min_x:.2f}, {max_x:.2f}], y=[{min_y:.2f}, {max_y:.2f}]")

    # Create occupancy grid
    print(f"\nCreating occupancy grid (resolution={args.resolution}m)...")
    grid = OccupancyGrid(min_x, max_x, min_y, max_y, args.resolution)
    print(f"Grid size: {grid.width} x {grid.height}")

    # Add keyframe scans only
    print("Adding keyframe scans to grid...")
    for idx, i in enumerate(keyframe_indices):
        frame = frames[i]
        ranges, angles, valid = get_scan_data(frame, args.max_range)
        pose = poses[i]
        grid.add_scan(pose[0], pose[1], pose[2], ranges, angles, valid)

        if (idx + 1) % 10 == 0 or idx == len(keyframe_indices) - 1:
            print(f"  Processed {idx + 1}/{len(keyframe_indices)} keyframes")

    # Render map
    print("\nRendering map...")
    occ_map = grid.get_occupancy_map()

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 12))

    # Custom colormap: white (free) -> gray (unknown) -> black (occupied)
    cmap = LinearSegmentedColormap.from_list('occupancy', ['white', 'gray', 'black'])

    # Show map (flip y-axis for correct orientation)
    extent = [min_x, max_x, min_y, max_y]
    ax.imshow(occ_map, cmap=cmap, origin='lower', extent=extent, vmin=0, vmax=1)

    # Draw trajectory (keyframes only)
    if not args.no_trajectory:
        kf_poses = poses[keyframe_indices]
        ax.plot(kf_poses[:, 0], kf_poses[:, 1], 'b-', linewidth=0.5, alpha=0.5)
        ax.plot(kf_poses[0, 0], kf_poses[0, 1], 'go', markersize=8, label='Start')
        ax.plot(kf_poses[-1, 0], kf_poses[-1, 1], 'ro', markersize=8, label='End')
        ax.legend()

    ax.set_aspect('equal')
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_title(f'Occupancy Grid Map (resolution={args.resolution}m)')

    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches='tight')
    print(f"\nSaved to {args.output}")

    # Statistics
    prob = grid.get_probability_map()
    n_occupied = np.sum(prob > 0.65)
    n_free = np.sum(prob < 0.35)
    n_unknown = grid.width * grid.height - n_occupied - n_free

    print(f"\nMap statistics:")
    print(f"  Occupied cells: {n_occupied}")
    print(f"  Free cells: {n_free}")
    print(f"  Unknown cells: {n_unknown}")


if __name__ == '__main__':
    main()
