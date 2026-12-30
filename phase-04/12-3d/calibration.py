"""Checkerboard observations and pinhole camera calibration."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

MIN_VIEWS = 10


@dataclass
class Calibration:
    image_size: tuple[int, int]
    camera_matrix: list[list[float]]
    distortion: list[float]
    rms_error_px: float
    per_view_error_px: list[float]
    board_size: tuple[int, int]
    square_size_mm: float
    device_index: int | None = None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        values = json.loads(path.read_text())
        values["image_size"] = tuple(values["image_size"])
        values["board_size"] = tuple(values["board_size"])
        return cls(**values)

    def rectification_maps(self, image_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        if image_size != self.image_size:
            raise ValueError(
                f"Calibration uses {self.image_size}, but the frame is {image_size}. "
                "Use the original capture resolution or recalibrate."
            )
        matrix = np.asarray(self.camera_matrix)
        return cv2.initUndistortRectifyMap(
            matrix, np.asarray(self.distortion), None, matrix, image_size, cv2.CV_16SC2
        )


def checkerboard_points(board_size: tuple[int, int], square_size_mm: float) -> np.ndarray:
    cols, rows = board_size
    points = np.zeros((cols * rows, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * square_size_mm
    return points


def find_corners(frame: np.ndarray, board_size: tuple[int, int]) -> np.ndarray | None:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray, board_size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK
    )
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria).reshape(-1, 1, 2)


def calibrate(
    observations: list[np.ndarray],
    image_size: tuple[int, int],
    board_size: tuple[int, int],
    square_size_mm: float,
) -> Calibration:
    if len(observations) < MIN_VIEWS:
        raise ValueError(f"Capture at least {MIN_VIEWS} distinct checkerboard views.")

    board = checkerboard_points(board_size, square_size_mm)
    rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
        [board] * len(observations), observations, image_size, None, None
    )

    if not (
        np.isfinite(rms)
        and np.isfinite(matrix).all()
        and np.isfinite(distortion).all()
        and matrix[0, 0] > 0
        and matrix[1, 1] > 0
    ):
        raise ValueError("Calibration failed. Capture a wider range of board angles and positions.")

    errors = []
    for corners, rotation, translation in zip(observations, rotations, translations, strict=True):
        projected, _ = cv2.projectPoints(board, rotation, translation, matrix, distortion)
        residuals = corners.reshape(-1, 2) - projected.reshape(-1, 2)
        errors.append(float(np.sqrt(np.mean(np.sum(residuals**2, axis=1)))))

    return Calibration(
        image_size,
        matrix.tolist(),
        distortion.ravel().tolist(),
        float(rms),
        errors,
        board_size,
        square_size_mm,
    )
