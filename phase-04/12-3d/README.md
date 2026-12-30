# Module 12: Camera Calibration & Monocular Depth

## Overview

Module 08 used a homography to map a planar target into an image. To reason about a 3D scene, we first need to know which camera ray corresponds to each pixel. In this lesson, you estimate that mapping with a checkerboard, compare raw and undistorted frames, then see what a monocular depth model can infer along those rays.

## Key Engineering Concepts

### Pinhole Camera Model

For a point $(X,Y,Z)$ in camera coordinates, the ideal pixel position is

$$u=f_x X/Z+c_x,qquad v=f_y Y/Z+c_y.$$

The intrinsic matrix stores the focal lengths $(f_x,f_y)$ and principal point $(c_x,c_y)$, all measured in pixels. Once a pixel is undistorted, its ray points along `[(u - cx) / fx, (v - cy) / fy, 1]`. With a known axial depth `Z` you can multiply by `Z` to get a point in camera coordinates.

### Lens Distortion & Checkerboard Calibration

Radial distortion bends lines, especially near the edges of the image. Tangential distortion accounts for lens misalignment. OpenCV fits these coefficients, the intrinsics, and a separate pose for each board view by minimizing reprojection error. Reprojection error measures the pixel distance between a detected corner and its predicted location.

Capture the board at different distances, tilt it about both axes, and move it toward the corners of the frame. Ten views is the lesson's minimum. The saved per-view RMS errors help you spot a poor observation. Compare the raw and corrected views using a straight edge near the edge of the frame. Keep camera resolution, focus and zoom fixed between calibration and use.

### Relative Inverse Depth

MiDaS v2.1 Small estimates relative inverse depth from one RGB image. Larger values generally indicate nearer surfaces within the same frame. Intrinsics give you a ray direction, while the model output has an unknown scale and offset. Treating the output as a distance in metres, or taking its reciprocal and using it directly as metric depth, would give misleading geometry.

```mermaid
flowchart LR
    Board[Checkerboard views] --> Calibration[Intrinsics and distortion]
    Camera[Webcam frame] --> Rectify[Undistort at capture resolution]
    Calibration --> Rectify
    Rectify --> MiDaS[MiDaS Small at 256 × 256]
    MiDaS --> Map[Resize score map to original frame grid]
    Map --> Preview[Color preview and raw score export]
```

The model receives the whole frame resized to 256 × 256. Scores are resized back to the input frame grid. The rectified frame retains the original intrinsic matrix and resolution. The display colors are stretched per frame, so use them to compare regions within a frame.

## Running the Module

Run from the repository root with the project environment installed.

### Calibrate the camera

1. Open the [lesson checkerboard](checkerboard.pdf). Print it in landscape at 100% (Actual Size) and attach it to a flat backing. You can also display it on a tablet or second screen. The pattern has 10 × 7 squares and 9 × 6 inner corners. Measure one square. Use `--square-mm` if it differs from 25 mm.
2. Start the lesson from the repository root.

   ```bash
   make run phase-04/12-3d/main.py
   ```

3. Click the preview window so it receives keyboard input. Press **C** if you need to switch cameras.
4. Point the camera at the whole checkerboard. Keep all four edges visible. When colored corner markers appear, hold still and press **Space** once. The view counter should change to **1/10**.
5. Move or tilt the checkerboard, wait for the corner markers, then press **Space** again. Try the center, each side of the frame, and a few closer and farther views. If the counter stays the same, change the angle or position more before trying again.
6. At **10/10**, press **S** to calibrate. The preview should show the original feed on the left and the undistorted feed on the right. The terminal prints the saved file path and reprojection error.

For a different board, device or resolution, pass arguments after `--`.

```bash
make run phase-04/12-3d/main.py -- --board 9 6 --square-mm 24 --device 2
```

The lesson saves `output/calibration.json` with image dimensions in width-height order, the intrinsic matrix, distortion coefficients, board dimensions, measured square size, camera index, and overall and per-view reprojection errors in pixels. The file describes the camera and capture settings used to create it.

### Run the live depth demo

Download the release's [MiDaS v2.1 Small ONNX weights](https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx) and place `model-small.onnx` in this lesson directory, or pass its location with `--model`. The demo uses ONNX Runtime on CPU with the input convention documented by the [upstream ONNX example](https://github.com/isl-org/MiDaS/blob/master/tf/run_onnx.py).

```bash
make run phase-04/12-3d/main.py -- --mode depth
```

Use the same resolution as in calibration. Press `c` to cycle cameras. The preview uses rectification on the camera recorded in the calibration file and raw RGB on other cameras. Pass `--raw` to explore relative depth without a calibration file. With `--raw`, a missing webcam gives you the project's animated synthetic preview, which is useful for checking the display and export.

Try placing an object in front of a wall. Compare their colors in the depth panel, then move the object closer and watch its depth relative to the wall. Press `s` to export an NPZ with the RGB frame, float score map (`relative_inverse_depth`), and intrinsic matrix (`camera_matrix`, empty in raw mode). The RGB frame and score map share the same pixel grid.

### Interactive Controls

- **`c`** — Cycle available cameras. In calibration mode, changing cameras clears the collected views.
- **`Space`** — Add the detected checkerboard view.
- **`u`** — Toggle the raw and undistorted comparison after solving.
- **`r`** — Clear collected calibration views.
- **`s`** — Solve and save calibration, or export the current depth frame and scores.
- **`q` or `Esc`** — Quit.
