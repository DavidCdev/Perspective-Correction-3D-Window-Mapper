import numpy as np
from src import geometry

def run_smoke():
    # Intrinsics
    fx = fy = 1000.0
    cx = 640.0
    cy = 360.0
    K = (fx, fy, cx, cy)

    # Two camera poses: camera-to-world
    cam0 = np.eye(4)
    cam1 = np.eye(4)
    cam1[0, 3] = 0.1  # translate right 10 cm

    cams = [cam0, cam1]

    # Window corners in world coordinates (meters)
    w = 1.0
    h = 0.5
    z = 2.0
    cx_w = 0.0
    cy_w = 0.0
    corners_world = np.array([
        [cx_w - w/2, cy_w + h/2, z],
        [cx_w + w/2, cy_w + h/2, z],
        [cx_w + w/2, cy_w - h/2, z],
        [cx_w - w/2, cy_w - h/2, z],
    ])

    # Project to image pixels
    image_pts = []
    for cam in cams:
        pts = np.array([geometry.project_point(p, cam, K) for p in corners_world])
        image_pts.append(pts)

    # Triangulate each corner using rays
    rec = []
    for ci in range(4):
        origins = []
        dirs = []
        for i, cam in enumerate(cams):
            u, v = image_pts[i][ci]
            O, d = geometry.rays_from_pixel(u, v, K, cam)
            origins.append(O)
            dirs.append(d)
        X = geometry.triangulate_rays(origins, dirs)
        rec.append(X)
    rec = np.array(rec)

    # compute reconstructed width/height
    # use simple distances between corresponding corners
    width_rec = np.linalg.norm(rec[1] - rec[0])
    height_rec = np.linalg.norm(rec[0] - rec[3])
    print(f"Ground truth width={w:.4f}m height={h:.4f}m")
    print(f"Reconstructed width={width_rec:.4f}m height={height_rec:.4f}m")

if __name__ == '__main__':
    run_smoke()
