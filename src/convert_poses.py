"""Small converter utilities to produce a poses.json from common SLAM outputs.

Supported simple input formats:
- txyzq lines: tx ty tz qx qy qz qw (one pose per line)
"""
import json
import numpy as np
import argparse

def txyzq_to_matrix(tx, ty, tz, qx, qy, qz, qw):
    # convert quaternion to rotation matrix
    q = np.array([qw, qx, qy, qz], dtype=float)
    qw, qx, qy, qz = q
    R = np.array([
        [1-2*(qy*qy+qz*qz), 2*(qx*qy- qz*qw), 2*(qx*qz+qy*qw)],
        [2*(qx*qy+ qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz- qx*qw)],
        [2*(qx*qz- qy*qw), 2*(qy*qz+ qx*qw), 1-2*(qx*qx+qy*qy)]
    ])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [tx, ty, tz]
    return T

def convert_txyzq_file(in_path, out_path):
    poses = []
    with open(in_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            tx, ty, tz, qx, qy, qz, qw = map(float, parts[:7])
            M = txyzq_to_matrix(tx, ty, tz, qx, qy, qz, qw)
            poses.append(M.reshape(-1).tolist())
    with open(out_path, 'w') as f:
        json.dump(poses, f, indent=2)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('infile')
    p.add_argument('outfile')
    args = p.parse_args()
    convert_txyzq_file(args.infile, args.outfile)

if __name__ == '__main__':
    main()

