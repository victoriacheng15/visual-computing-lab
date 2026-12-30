"""Module 12 interactive camera calibration and monocular depth."""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

from calibration import MIN_VIEWS, Calibration, calibrate, find_corners  # noqa: E402

from utils.camera import FPSMeter, ThreadedCamera  # noqa: E402

MODULE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = MODULE_DIR / "output"
WINDOW = "Module 12 - Camera Calibration and Depth"


def detect_camera_indices() -> list[int]:
    """Scan and return device indices that stream video."""
    valid = []
    backend = cv2.CAP_V4L2 if os.name == "posix" else cv2.CAP_ANY
    for idx in range(8):
        dev_path = Path(f"/dev/video{idx}")
        if not dev_path.exists():
            continue
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            if ret:
                valid.append(idx)
    return valid


def show(frame: np.ndarray, label: str) -> int:
    display = frame.copy()
    cv2.rectangle(display, (0, 0), (display.shape[1], 30), (25, 25, 25), -1)
    cv2.putText(display, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    cv2.imshow(WINDOW, display)
    return cv2.waitKey(1) & 0xFF


def run_calibration(camera: ThreadedCamera, args: argparse.Namespace, can_cycle: bool) -> bool:
    if camera.use_synthetic and not can_cycle:
        raise ValueError("Calibration requires a physical camera and a checkerboard.")
    observations: list[np.ndarray] = []
    board_size = tuple(args.board)
    image_size = None
    maps = None
    preview = False
    last_timestamp = 0.0

    while True:
        ok, frame, timestamp = camera.read()
        if not ok or frame is None or timestamp == last_timestamp:
            key = cv2.waitKey(10) & 0xFF
            if key in (27, ord("q")):
                return False
            if can_cycle and key == ord("c"):
                return True
            continue
        last_timestamp = timestamp
        current_size = frame.shape[1], frame.shape[0]
        if image_size is not None and current_size != image_size:
            raise ValueError("Camera resolution changed. Restart to collect a consistent set.")
        image_size = current_size
        corners = None
        if preview and maps is not None:
            frame = np.hstack((frame, cv2.remap(frame, *maps, cv2.INTER_LINEAR)))
            label = "Raw (left) | Undistorted (right) | u: back"
        else:
            corners = find_corners(frame, board_size)
            if corners is not None:
                cv2.drawChessboardCorners(frame, board_size, corners, True)
            if len(observations) >= MIN_VIEWS:
                instruction = "S: calibrate | Space: add another view"
            elif corners is not None:
                instruction = "Board found | Space: capture this view"
            else:
                instruction = "Show the entire checkerboard to the camera"
            label = f"{len(observations)}/{MIN_VIEWS} views | {instruction}"
        key = show(frame, f"Cam {camera.device_index} | {label} | c: camera")
        if key in (27, ord("q")):
            return False
        if can_cycle and key == ord("c"):
            return True
        if key == ord("u") and maps is not None:
            preview = not preview
        if key == ord("r"):
            observations.clear()
            maps = None
            preview = False
        if key == ord(" ") and corners is not None:
            # Compare both corner orders because the detected board origin can flip.
            if any(
                min(
                    np.linalg.norm(corners - old, axis=2).mean(),
                    np.linalg.norm(corners - old[::-1], axis=2).mean(),
                )
                < 8
                for old in observations
            ):
                print("Similar view already captured. Move or tilt the board.")
            else:
                observations.append(corners)
        if key == ord("s"):
            try:
                result = calibrate(observations, image_size, board_size, args.square_mm)
                maps = result.rectification_maps(image_size)
                result.device_index = camera.device_index
                result.save(args.calibration)
            except (ValueError, cv2.error) as exc:
                print(f"Calibration: {exc}")
            else:
                print(f"Saved {args.calibration} (RMS: {result.rms_error_px:.3f} px)")
                preview = True


def run_depth(
    camera: ThreadedCamera, model, calibration: Calibration | None, can_cycle: bool
) -> bool:
    from depth import colorize

    fps = FPSMeter()
    maps = None
    mapped_size = None
    last_timestamp = 0.0
    while True:
        ok, frame, timestamp = camera.read()
        if not ok or frame is None or timestamp == last_timestamp:
            key = cv2.waitKey(10) & 0xFF
            if key in (27, ord("q")):
                return False
            if can_cycle and key == ord("c"):
                return True
            continue
        last_timestamp = timestamp
        if calibration is not None:
            size = frame.shape[1], frame.shape[0]
            if size != mapped_size:
                maps = calibration.rectification_maps(size)
                mapped_size = size
            frame = cv2.remap(frame, *maps, cv2.INTER_LINEAR)
        scores = model.predict(frame)
        display = np.hstack((frame, colorize(scores)))
        geometry = "rectified" if calibration is not None else "raw"
        source = "Synthetic" if camera.use_synthetic else f"Cam {camera.device_index}"
        key = show(
            display,
            f"{source} | {geometry} RGB | Relative inverse depth"
            f" | {fps.tick():.1f} FPS | c: camera",
        )
        if key in (27, ord("q")):
            return False
        if can_cycle and key == ord("c"):
            return True
        if key == ord("s"):
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            path = OUTPUT_DIR / f"depth_{datetime.now():%Y%m%d_%H%M%S_%f}.npz"
            matrix = calibration.camera_matrix if calibration is not None else []
            np.savez_compressed(
                path,
                rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                relative_inverse_depth=scores,
                camera_matrix=np.asarray(matrix),
            )
            print(f"Saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("calibrate", "depth"), default="calibrate")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--board", type=int, nargs=2, default=(9, 6), metavar=("COLS", "ROWS"))
    parser.add_argument("--square-mm", type=float, default=25.0)
    parser.add_argument("--calibration", type=Path, default=OUTPUT_DIR / "calibration.json")
    parser.add_argument("--model", type=Path, default=MODULE_DIR / "model-small.onnx")
    parser.add_argument("--raw", action="store_true", help="Skip rectification in depth mode")
    args = parser.parse_args()
    if min(args.width, args.height) < 1 or args.device < 0:
        parser.error("Use positive frame dimensions and a nonnegative camera index.")
    if min(args.board) < 3 or not np.isfinite(args.square_mm) or args.square_mm <= 0:
        parser.error("Use at least 3 inner corners per axis and a positive square size.")
    if args.mode == "depth" and not args.model.is_file():
        parser.error(f"Model missing: {args.model}. See the lesson README for the MiDaS weights.")
    if args.mode == "depth" and not args.raw and not args.calibration.is_file():
        parser.error("Calibration missing. Run calibration first or pass --raw.")

    try:
        if args.mode == "depth":
            from depth import RelativeDepth

            model = RelativeDepth(args.model)
            calibration = None if args.raw else Calibration.load(args.calibration)

            calibrated_device = args.device
            if calibration is not None and calibration.device_index is not None:
                calibrated_device = calibration.device_index

        devices = detect_camera_indices() or [args.device]
        device = args.device if args.device in devices else devices[0]
        can_cycle = len(devices) > 1

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        try:
            while True:
                with ThreadedCamera(device, args.width, args.height) as camera:
                    if args.mode == "calibrate":
                        switch = run_calibration(camera, args, can_cycle)
                    else:
                        active_calibration = calibration
                        if camera.use_synthetic or device != calibrated_device:
                            active_calibration = None
                        switch = run_depth(camera, model, active_calibration, can_cycle)
                if not switch:
                    break
                device = devices[(devices.index(device) + 1) % len(devices)]
        finally:
            cv2.destroyAllWindows()
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
