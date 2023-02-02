import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import cv2

def load_poses(path):
    with open(path, 'r') as f:
        arr = json.load(f)
    cams = []
    for item in arr:
        mat = np.array(item, dtype=float).reshape((4, 4))
        cams.append(mat)
    return cams

def load_images(paths):
    imgs = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in paths]
    return imgs

def mark_corners(images):
    all_pts = []
    for i, img in enumerate(images):
        plt.figure(figsize=(10, 6))
        plt.imshow(img)
        plt.title(f"Click 4 window corners in consistent order for image {i+1}")
        pts = plt.ginput(4, timeout=0)
        plt.close()
        all_pts.append(np.array(pts))
    return all_pts

def detect_window_corners_auto(image, debug=False):
    """Attempt to detect a dominant quadrilateral (window) in the image.
    Returns 4 corner points (Nx2) in image coordinates in consistent order, or None."""
    img_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            area = cv2.contourArea(approx)
            if area > best_area:
                best_area = area
                best = approx.reshape(4, 2)
    if best is None:
        return None
    # order points clockwise starting from top-left
    pts = best
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    ordered = np.vstack([tl, tr, br, bl])
    if debug:
        vis = image.copy()
        for p in ordered:
            cv2.circle(vis, tuple(p.astype(int)), 6, (255, 0, 0), -1)
        plt.figure(); plt.imshow(vis); plt.title('Auto-detected corners'); plt.show()
    return ordered

def save_report(out_path, images, image_points_list, cams, points3d, sizes_m, errors):
    with PdfPages(out_path) as pdf:
        for img, pts in zip(images, image_points_list):
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.imshow(img)
            ax.plot(np.append(pts[:, 0], pts[0, 0]), np.append(pts[:, 1], pts[0, 1]), '-o', color='yellow')
            ax.set_axis_off()
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111)
        ax.text(0.01, 0.95, f"Width (m): {sizes_m[0]:.4f}", fontsize=12)
        ax.text(0.01, 0.9, f"Height (m): {sizes_m[1]:.4f}", fontsize=12)
        ax.text(0.01, 0.85, f"Width std (m): {errors['width_std']:.6f}", fontsize=10)
        ax.text(0.01, 0.8, f"Height std (m): {errors['height_std']:.6f}", fontsize=10)
        ax.set_axis_off()
        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)
