import numpy as np

def rays_from_pixel(u, v, K, cam_to_world):
    fx, fy, cx, cy = K
    x = (u - cx) / fx
    y = (v - cy) / fy
    d_cam = np.array([x, y, 1.0])
    R = cam_to_world[:3, :3]
    t = cam_to_world[:3, 3]
    dir_world = R.dot(d_cam)
    origin = t
    dir_world = dir_world / np.linalg.norm(dir_world)
    return origin, dir_world

def triangulate_rays(origins, dirs):
    A = []
    b = []
    I = np.eye(3)
    for O, d in zip(origins, dirs):
        d = d.reshape(3, 1)
        Ai = I - d.dot(d.T)
        bi = Ai.dot(O)
        A.append(Ai)
        b.append(bi)
    A_stack = np.vstack(A)
    b_stack = np.hstack(b)
    X, *_ = np.linalg.lstsq(A_stack, b_stack, rcond=None)
    return X

def fit_plane(points):
    centroid = points.mean(axis=0)
    pts = points - centroid
    U, S, Vt = np.linalg.svd(pts, full_matrices=False)
    normal = Vt.T[:, -1]
    return centroid, normal

def project_point(X, cam_to_world, K):
    fx, fy, cx, cy = K
    R = cam_to_world[:3, :3]
    t = cam_to_world[:3, 3]
    world_to_cam_R = R.T
    world_to_cam_t = -R.T.dot(t)
    X_cam = world_to_cam_R.dot(X) + world_to_cam_t
    x = X_cam[0] / X_cam[2]
    y = X_cam[1] / X_cam[2]
    u = fx * x + cx
    v = fy * y + cy
    return np.array([u, v])

def reprojection_error(points3d, image_points_list, cam_list, K):
    errs = []
    for i, cam in enumerate(cam_list):
        proj = np.array([project_point(p, cam, K) for p in points3d])
        errs.append(np.linalg.norm(proj - image_points_list[i], axis=1))
    return np.array(errs)
