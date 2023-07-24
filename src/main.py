import argparse
import numpy as np
from pathlib import Path
from src import geometry, utils

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--images', nargs='+', required=True)
    p.add_argument('--poses', required=True)
    p.add_argument('--fx', type=float, required=True)
    p.add_argument('--fy', type=float, required=True)
    p.add_argument('--cx', type=float, required=True)
    p.add_argument('--cy', type=float, required=True)
    p.add_argument('--pixel-size', type=float, default=1.0)
    p.add_argument('--out', default='report.pdf')
    p.add_argument('--boots', type=int, default=200)
    p.add_argument('--noise-px', type=float, default=1.0)
    return p.parse_args()

def main():
    args = parse_args()
    imgs = utils.load_images(args.images)
    cams = utils.load_poses(args.poses)
    K = (args.fx, args.fy, args.cx, args.cy)

    print('Mark corners on each image (click 4 points in consistent order).')
    image_points_list = utils.mark_corners(imgs)

    corners_3d = []
    for corner_idx in range(4):
        origins = []
        dirs = []
        for i, cam in enumerate(cams):
            u, v = image_points_list[i][corner_idx]
            O, d = geometry.rays_from_pixel(u, v, K, cam)
            origins.append(O)
            dirs.append(d)
        X = geometry.triangulate_rays(origins, dirs)
        corners_3d.append(X)
    corners_3d = np.array(corners_3d)

    centroid, normal = geometry.fit_plane(corners_3d)

    pts_centered = corners_3d - centroid
    U, S, Vt = np.linalg.svd(pts_centered[:, :2], full_matrices=False)
    axis_x = (corners_3d[1] - corners_3d[0])
    axis_x = axis_x - axis_x.dot(normal) * normal
    axis_x = axis_x / np.linalg.norm(axis_x)
    axis_y = np.cross(normal, axis_x)

    coords = np.vstack([ (p - centroid).dot(axis_x) for p in corners_3d])
    xs = coords
    coords_y = np.vstack([ (p - centroid).dot(axis_y) for p in corners_3d])
    ys = coords_y
    width = (xs.max() - xs.min()) * args.pixel_size
    height = (ys.max() - ys.min()) * args.pixel_size

    boot_widths = []
    boot_heights = []
    for _ in range(args.boots):
        perturbed = []
        for pts in image_points_list:
            noise = np.random.normal(scale=args.noise_px, size=pts.shape)
            perturbed.append(pts + noise)
        corners_b = []
        for corner_idx in range(4):
            origins = []
            dirs = []
            for i, cam in enumerate(cams):
                u, v = perturbed[i][corner_idx]
                O, d = geometry.rays_from_pixel(u, v, K, cam)
                origins.append(O)
                dirs.append(d)
            X = geometry.triangulate_rays(origins, dirs)
            corners_b.append(X)
        corners_b = np.array(corners_b)
        centroid_b, normal_b = geometry.fit_plane(corners_b)
        axis_x_b = (corners_b[1] - corners_b[0])
        axis_x_b = axis_x_b - axis_x_b.dot(normal_b) * normal_b
        axis_x_b = axis_x_b / np.linalg.norm(axis_x_b)
        axis_y_b = np.cross(normal_b, axis_x_b)
        xs_b = np.vstack([ (p - centroid_b).dot(axis_x_b) for p in corners_b])
        ys_b = np.vstack([ (p - centroid_b).dot(axis_y_b) for p in corners_b])
        boot_widths.append((xs_b.max() - xs_b.min()) * args.pixel_size)
        boot_heights.append((ys_b.max() - ys_b.min()) * args.pixel_size)

    import statistics
    errors = {
        'width_std': statistics.pstdev(boot_widths),
        'height_std': statistics.pstdev(boot_heights)
    }

    print(f'Width: {width:.4f} (m) ± {errors["width_std"]:.4f}')
    print(f'Height: {height:.4f} (m) ± {errors["height_std"]:.4f}')

    utils.save_report(args.out, imgs, image_points_list, cams, corners_3d, (width, height), errors)

if __name__ == '__main__':
    main()

