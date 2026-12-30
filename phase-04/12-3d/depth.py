"""CPU inference for a MiDaS v2.1 Small ONNX export."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

INPUT_SIZE = (256, 256)


class RelativeDepth:
    """Estimate relative inverse depth, with larger scores indicating nearer surfaces."""

    def __init__(self, path: Path) -> None:
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        (model_input,) = self.session.get_inputs()
        self.input_name = model_input.name

    def predict(self, frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, INPUT_SIZE, interpolation=cv2.INTER_CUBIC)
        normalized = rgb.astype(np.float32) / 255
        tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
        scores = np.asarray(self.session.run(None, {self.input_name: tensor})[0]).squeeze()
        if scores.ndim != 2 or not np.isfinite(scores).all():
            raise ValueError("Expected a finite 2D relative inverse-depth map from the model.")
        return cv2.resize(scores, (width, height), interpolation=cv2.INTER_CUBIC)


def colorize(scores: np.ndarray) -> np.ndarray:
    """Stretch the palette per frame for display while preserving the original scores."""
    display = cv2.normalize(scores, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return cv2.applyColorMap(display, cv2.COLORMAP_TURBO)
