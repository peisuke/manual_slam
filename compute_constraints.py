#!/usr/bin/env python3
"""
Compute constraints with covariance estimation using point-to-point ICP-style approach.

Improved covariance estimation using analytical Jacobians.
Adds constraints for k->k+1 and k->k+2 keyframe pairs.
"""

import argparse
import json
import numpy as np
from scipy.spatial import cKDTree

# Paths
DATA_PATH = '/home/ubuntu/ros2_ws/src/minicar_simulation/debug_data/session_20260204_094748/all_frames.json'
POSES_PATH = '/home/ubuntu/workspace/src/manual_slam/slam_poses_manual.json'
LOOP_CONSTRAINTS_PATH = '/home/ubuntu/workspace/src/manual_slam/loop_constraints.json'
OUTPUT_PATH = '/home/ubuntu/workspace/src/manual_slam/constraints_with_cov.json'

# Parameters
SIGMA = 0.05  # 5cm - expected point noise
MAX_CORRESPONDENCE_DIST = 0.3  # 30cm - max distance for valid correspondence


def normalize_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def get_scan_points(frame, max_range=5.0):
    ranges = np.array(frame['scan']['ranges'])
    angle_min = frame['scan']['angle_min']
    angle_increment = frame['scan']['angle_increment']
    valid = (ranges > 0.05) & (ranges < max_range) & np.isfinite(ranges)
    angles = angle_min + np.arange(len(ranges)) * angle_increment
    x = ranges[valid] * np.cos(angles[valid])
    y = ranges[valid] * np.sin(angles[valid])
    return np.column_stack([x, y])


def transform_points(points, pose):
    x, y, theta = pose
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return points @ R.T + np.array([x, y])


def compute_relative_pose(pose1, pose2):
    x1, y1, theta1 = pose1
    x2, y2, theta2 = pose2
    c, s = np.cos(-theta1), np.sin(-theta1)
    dx = x2 - x1
    dy = y2 - y1
    rel_x = c * dx - s * dy
    rel_y = s * dx + c * dy
    rel_theta = normalize_angle(theta2 - theta1)
    return np.array([rel_x, rel_y, rel_theta])


def compute_point_jacobian(point, pose):
    """
    Compute Jacobian of transformed point w.r.t. pose [x, y, theta].

    p' = R(θ) * p + t
    dp'/d[tx, ty, θ] = [1, 0, -sin(θ)*px - cos(θ)*py]
                       [0, 1,  cos(θ)*px - sin(θ)*py]
    """
    px, py = point
    theta = pose[2]
    c, s = np.cos(theta), np.sin(theta)

    # Jacobian: 2x3 matrix
    J = np.array([
        [1, 0, -s * px - c * py],
        [0, 1,  c * px - s * py]
    ])
    return J


def estimate_covariance_icp(scan_ref, scan_query, relative_pose, sigma=SIGMA, max_dist=MAX_CORRESPONDENCE_DIST):
    """
    Estimate covariance using ICP-style point-to-point matching with analytical Jacobians.

    Information matrix ≈ (1/σ²) * Σ J_i^T J_i
    where J_i is the Jacobian of the i-th residual w.r.t. pose.
    """
    if len(scan_ref) == 0 or len(scan_query) == 0:
        return np.eye(3) * 1e6, np.eye(3) * 1e-6, 0, 0.0

    # Transform query points by relative pose
    query_transformed = transform_points(scan_query, relative_pose)

    # Build KD-tree for reference points
    tree = cKDTree(scan_ref)

    # Find nearest neighbors
    distances, indices = tree.query(query_transformed, k=1)

    # Filter by max correspondence distance
    valid = distances < max_dist
    n_valid = np.sum(valid)

    if n_valid < 10:
        # Not enough correspondences
        return np.eye(3) * 1e6, np.eye(3) * 1e-6, n_valid, np.mean(distances) if len(distances) > 0 else 1e6

    # Compute information matrix using valid correspondences
    H = np.zeros((3, 3))

    for i in np.where(valid)[0]:
        # Point in query frame (before transformation)
        p_query = scan_query[i]

        # Jacobian of transformed point w.r.t. pose
        J = compute_point_jacobian(p_query, relative_pose)

        # Accumulate: H += J^T * J
        H += J.T @ J

    # Scale by 1/σ²
    H = H / (sigma ** 2)

    # Regularize for numerical stability
    eigvals, eigvecs = np.linalg.eigh(H)
    min_eigval = 1.0  # Minimum information (corresponds to σ = 1m)
    eigvals = np.maximum(eigvals, min_eigval)
    info_matrix = eigvecs @ np.diag(eigvals) @ eigvecs.T

    # Covariance = inverse of information
    try:
        covariance = np.linalg.inv(info_matrix)
    except np.linalg.LinAlgError:
        covariance = np.eye(3) * 1e6

    mean_error = np.mean(distances[valid])

    return covariance, info_matrix, n_valid, mean_error


def compute_constraint(scan_i, scan_j, rel_pose, sigma=SIGMA):
    """Compute a single constraint with covariance."""
    covariance, info_matrix, n_correspondences, mean_error = estimate_covariance_icp(
        scan_i, scan_j, rel_pose, sigma
    )

    return {
        'covariance': covariance,
        'information': info_matrix,
        'n_correspondences': n_correspondences,
        'mean_error': mean_error
    }


def main():
    parser = argparse.ArgumentParser(description='Compute constraints with covariance')
    parser.add_argument('--data', '-d', type=str, default=DATA_PATH)
    parser.add_argument('--poses', '-p', type=str, default=POSES_PATH)
    parser.add_argument('--loop', '-l', type=str, default=LOOP_CONSTRAINTS_PATH)
    parser.add_argument('--output', '-o', type=str, default=OUTPUT_PATH)
    parser.add_argument('--sigma', '-s', type=float, default=SIGMA)
    parser.add_argument('--skip', type=int, default=2, help='Max keyframe skip (1=consecutive only, 2=also k+2)')
    args = parser.parse_args()

    sigma = args.sigma
    max_skip = args.skip
    print(f"Using σ = {sigma*100:.1f} cm, max_skip = {max_skip}")

    print("\nLoading sensor data...")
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
    print(f"Found {len(keyframe_indices)} keyframes")

    print("Loading loop constraints...")
    with open(args.loop) as f:
        loop_constraints_input = json.load(f)
    print(f"Loaded {len(loop_constraints_input)} loop constraints")

    print("\nComputing scans for keyframes...")
    scans = {}
    for idx in keyframe_indices:
        scans[idx] = get_scan_points(frames[idx])
    for lc in loop_constraints_input:
        for key in ['kf1_frame_idx', 'kf2_frame_idx']:
            idx = lc[key]
            if idx not in scans:
                scans[idx] = get_scan_points(frames[idx])

    constraints = []

    # Sequential constraints (k -> k+1, k -> k+2, ...)
    print(f"\nComputing sequential constraints (skip 1 to {max_skip})...")
    for skip in range(1, max_skip + 1):
        print(f"  Skip {skip}:")
        for k in range(len(keyframe_indices) - skip):
            i = keyframe_indices[k]
            j = keyframe_indices[k + skip]

            scan_i = scans[i]
            scan_j = scans[j]

            rel_pose = compute_relative_pose(poses[i], poses[j])
            result = compute_constraint(scan_i, scan_j, rel_pose, sigma)

            cov = result['covariance']
            n_corr = result['n_correspondences']
            mean_err = result['mean_error']

            print(f"    KF {k} -> {k+skip} (frames {i} -> {j}): "
                  f"n={n_corr}, err={mean_err*100:.1f}cm, "
                  f"σ_x={np.sqrt(cov[0,0])*100:.1f}cm, "
                  f"σ_y={np.sqrt(cov[1,1])*100:.1f}cm, "
                  f"σ_θ={np.degrees(np.sqrt(cov[2,2])):.1f}°")

            constraints.append({
                'type': f'sequential_skip{skip}',
                'frame_i': int(i),
                'frame_j': int(j),
                'relative_pose': {
                    'x': float(rel_pose[0]),
                    'y': float(rel_pose[1]),
                    'theta': float(rel_pose[2])
                },
                'covariance': cov.tolist(),
                'information': result['information'].tolist(),
                'n_correspondences': int(n_corr),
                'mean_error': float(mean_err)
            })

    # Loop closure constraints
    print("\nComputing loop closure constraints...")
    for lc in loop_constraints_input:
        i = lc['kf1_frame_idx']
        j = lc['kf2_frame_idx']

        scan_i = scans[i]
        scan_j = scans[j]

        rel_pose = np.array([
            lc['relative_pose']['x'],
            lc['relative_pose']['y'],
            lc['relative_pose']['theta']
        ])

        result = compute_constraint(scan_i, scan_j, rel_pose, sigma)
        cov = result['covariance']
        n_corr = result['n_correspondences']
        mean_err = result['mean_error']

        print(f"  Loop: frames {i} -> {j}: "
              f"n={n_corr}, err={mean_err*100:.1f}cm, "
              f"σ_x={np.sqrt(cov[0,0])*100:.1f}cm, "
              f"σ_y={np.sqrt(cov[1,1])*100:.1f}cm, "
              f"σ_θ={np.degrees(np.sqrt(cov[2,2])):.1f}°")

        constraints.append({
            'type': 'loop_closure',
            'frame_i': int(i),
            'frame_j': int(j),
            'relative_pose': {
                'x': float(rel_pose[0]),
                'y': float(rel_pose[1]),
                'theta': float(rel_pose[2])
            },
            'covariance': cov.tolist(),
            'information': result['information'].tolist(),
            'n_correspondences': int(n_corr),
            'mean_error': float(mean_err)
        })

    # Save
    output_data = {
        'sigma': sigma,
        'max_skip': max_skip,
        'keyframe_indices': keyframe_indices,
        'constraints': constraints
    }

    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\nSaved {len(constraints)} constraints to {args.output}")
    print(f"  Sequential skip1: {len([c for c in constraints if c['type'] == 'sequential_skip1'])}")
    print(f"  Sequential skip2: {len([c for c in constraints if c['type'] == 'sequential_skip2'])}")
    print(f"  Loop closure: {len([c for c in constraints if c['type'] == 'loop_closure'])}")


if __name__ == '__main__':
    main()
