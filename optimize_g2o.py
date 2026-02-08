#!/usr/bin/env python3
"""
Pose Graph Optimization using g2o library.
"""

import argparse
import json
import numpy as np
import g2opy as g2o

# Paths
CONSTRAINTS_PATH = '/home/ubuntu/workspace/src/manual_slam/constraints_with_cov.json'
INITIAL_POSES_PATH = '/home/ubuntu/workspace/src/manual_slam/slam_poses_correct.json'
OUTPUT_PATH = '/home/ubuntu/workspace/src/manual_slam/slam_poses_g2o.json'


def normalize_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def pose_to_matrix(pose):
    x, y, theta = pose
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1]])


def matrix_to_pose(T):
    return np.array([T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])])


def main():
    parser = argparse.ArgumentParser(description='g2o Pose Graph Optimization')
    parser.add_argument('--constraints', '-c', type=str, default=CONSTRAINTS_PATH)
    parser.add_argument('--poses', '-p', type=str, default=INITIAL_POSES_PATH)
    parser.add_argument('--output', '-o', type=str, default=OUTPUT_PATH)
    parser.add_argument('--iterations', '-i', type=int, default=100)
    args = parser.parse_args()

    print("Loading constraints...")
    with open(args.constraints) as f:
        constraint_data = json.load(f)
    constraints = constraint_data['constraints']
    keyframe_indices = constraint_data['keyframe_indices']
    print(f"Loaded {len(constraints)} constraints for {len(keyframe_indices)} keyframes")

    print("\nLoading initial poses...")
    with open(args.poses) as f:
        pose_list = json.load(f)
    poses = np.array([[p['x'], p['y'], p['theta']] for p in pose_list])
    confirmed = [p.get('confirmed', False) for p in pose_list]
    original_poses = poses.copy()
    print(f"Loaded {len(poses)} poses")

    # Create optimizer
    optimizer = g2o.SparseOptimizer()
    solver = g2o.BlockSolverSE2(g2o.LinearSolverEigenSE2())
    algorithm = g2o.OptimizationAlgorithmLevenberg(solver)
    optimizer.set_algorithm(algorithm)

    # Map frame index to vertex id
    idx_map = {frame_idx: k for k, frame_idx in enumerate(keyframe_indices)}

    # Add vertices (keyframe poses)
    print("\nAdding vertices...")
    for k, frame_idx in enumerate(keyframe_indices):
        v = g2o.VertexSE2()
        v.set_id(k)
        pose = poses[frame_idx]
        v.set_estimate(g2o.SE2(pose[0], pose[1], pose[2]))
        if k == 0:
            v.set_fixed(True)  # Fix first pose
        optimizer.add_vertex(v)

    # Add edges
    print("Adding edges...")
    n_edges = 0

    for constraint in constraints:
        i = constraint['frame_i']
        j = constraint['frame_j']

        if i not in idx_map or j not in idx_map:
            continue

        ki = idx_map[i]
        kj = idx_map[j]

        rel = constraint['relative_pose']
        measurement = g2o.SE2(rel['x'], rel['y'], rel['theta'])

        # Information matrix (inverse covariance)
        info = np.array(constraint['information'])
        # Regularize
        eigvals, eigvecs = np.linalg.eigh(info)
        eigvals = np.clip(eigvals, 1e-2, 1e6)
        info = eigvecs @ np.diag(eigvals) @ eigvecs.T

        edge = g2o.EdgeSE2()
        edge.set_vertex(0, optimizer.vertex(ki))
        edge.set_vertex(1, optimizer.vertex(kj))
        edge.set_measurement(measurement)
        edge.set_information(info)
        optimizer.add_edge(edge)
        n_edges += 1

    print(f"Added {n_edges} edges")

    # Optimize
    print(f"\nOptimizing with {args.iterations} iterations...")
    optimizer.initialize_optimization()
    optimizer.optimize(args.iterations)

    # Extract optimized poses
    print("\nExtracting optimized poses...")
    optimized_poses = poses.copy()

    for k, frame_idx in enumerate(keyframe_indices):
        v = optimizer.vertex(k)
        est = v.estimate()
        optimized_poses[frame_idx] = [est.translation()[0], est.translation()[1], est.rotation().angle()]

    # Interpolate non-keyframe poses
    print("Interpolating non-keyframe poses...")
    for k in range(len(keyframe_indices) - 1):
        kf1_idx = keyframe_indices[k]
        kf2_idx = keyframe_indices[k + 1]

        T1_orig = pose_to_matrix(original_poses[kf1_idx])
        T1_opt = pose_to_matrix(optimized_poses[kf1_idx])

        for frame_idx in range(kf1_idx + 1, kf2_idx):
            T_rel = np.linalg.inv(T1_orig) @ pose_to_matrix(original_poses[frame_idx])
            T_new = T1_opt @ T_rel
            optimized_poses[frame_idx] = matrix_to_pose(T_new)

    # Handle frames after last keyframe
    last_kf = keyframe_indices[-1]
    T_last_orig = pose_to_matrix(original_poses[last_kf])
    T_last_opt = pose_to_matrix(optimized_poses[last_kf])
    for frame_idx in range(last_kf + 1, len(poses)):
        T_rel = np.linalg.inv(T_last_orig) @ pose_to_matrix(original_poses[frame_idx])
        T_new = T_last_opt @ T_rel
        optimized_poses[frame_idx] = matrix_to_pose(T_new)

    # Save
    output_list = [
        {
            'x': float(optimized_poses[i, 0]),
            'y': float(optimized_poses[i, 1]),
            'theta': float(optimized_poses[i, 2]),
            'confirmed': confirmed[i]
        }
        for i in range(len(optimized_poses))
    ]

    with open(args.output, 'w') as f:
        json.dump(output_list, f, indent=2)

    print(f"\nSaved to {args.output}")

    # Statistics
    diff = optimized_poses - original_poses
    diff[:, 2] = np.array([normalize_angle(d) for d in diff[:, 2]])
    pos_diff = np.sqrt(diff[:, 0]**2 + diff[:, 1]**2)

    print(f"\nStatistics:")
    print(f"  Max position change: {np.max(pos_diff)*100:.2f} cm")
    print(f"  Mean position change: {np.mean(pos_diff)*100:.2f} cm")
    print(f"  Max angle change: {np.degrees(np.max(np.abs(diff[:, 2]))):.2f}°")


if __name__ == '__main__':
    main()
