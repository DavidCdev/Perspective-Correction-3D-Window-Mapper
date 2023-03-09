# Multi-View Window Measurement

This project measures the physical size of a planar window from multiple perspective images using multi-view geometry (no reference objects required).

Key ideas
- Use known camera poses (relative camera movement) and focal length to backproject image corners into 3D.
- Triangulate rays from multiple views to recover 3D corner positions on the window plane.
- Fit a plane to the reconstructed points and estimate width/height in physical units.
- Provide uncertainty estimates via bootstrap perturbation of user clicks and reprojection errors.

Quick start
1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Prepare inputs:
- A list of images (JPEG/PNG). Order matters and must correspond to camera poses list.
- A JSON `poses.json` file containing a list of camera-to-world 4x4 transforms (row-major lists of 16 numbers). Each transform maps camera coordinates into world coordinates for that image.

Example `poses.json` (2-camera minimal):
```
[
  [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
  [0.999,0.01,0,0.1,  -0.01,0.999,0,0.0,  0,0,1,0.02,  0,0,0,1]
]
```

3. Run the tool and follow the corner marking prompts:

```bash
python -m src.main --images img1.jpg img2.jpg img3.jpg --poses poses.json --fx 1200 --fy 1200 --cx 640 --cy 360 --pixel-size 0.000004 --out report.pdf
```

Notes on camera intrinsics and units
- `fx`/`fy` are focal lengths in pixels. If you prefer to specify focal length in meters, provide `pixel-size` (meters per pixel) so reconstructed distances are converted to meters.
- The pipeline uses camera-to-world transforms: camera coordinates -> world coordinates.

Why multi-view geometry?
- Instead of relying on objects of known size in the scene, this approach uses multiple perspectives and known camera movement (poses) to compute 3D geometry directly. This yields metric measurements driven by camera calibration and pose accuracy.

Files
- `src/main.py`: CLI and workflow orchestration.
- `src/geometry.py`: core triangulation, plane fitting, reprojection.
- `src/utils.py`: IO, interactive marking, reporting helpers.
- `requirements.txt`: Python dependencies.

If you want help preparing `poses.json` from a SLAM/visual-odometry output, tell me the tool you used and I can add a small converter.

