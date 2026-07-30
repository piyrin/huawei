"""Infrared / thermal frame preprocessing.

The pose backbone (YOLOv8n-pose) is trained on RGB data.  When the input is a
near-infrared or thermal frame, the model's learned colour-sensitive filters
fire weakly, hurting person detection and keypoint quality.  This module
provides a lightweight, **training-free** adapter that enhances IR frames so
they can be consumed by the existing RGB pipeline without retraining.

Strategy
--------
1. **Auto-detection** – estimate whether a frame is effectively IR/thermal by
   measuring colour saturation in HSV space.  Frames whose mean saturation is
   below a threshold are treated as IR.
2. **CLAHE** – Contrast-Limited Adaptive Histogram Equalisation on the
   luminance channel restores local contrast that is often compressed in
   thermal imagery.
3. **Pseudo-colour mapping** – apply an OpenCV colormap (default INFERNO) to
   the enhanced grayscale image.  This creates a deterministic 3-channel
   representation whose gradient structure overlaps with the chromatic
   patterns the RGB-trained backbone has already learned to exploit.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = ["InfraredPreprocessor"]

# Saturation (S in HSV, 0-255) below which a frame is considered IR.
_IR_SATURATION_THRESHOLD = 18.0

# Colormaps that tend to work well for pose detection on thermal input.
_COLORMAP_OPTIONS = {
    "inferno": cv2.COLORMAP_INFERNO,
    "jet": cv2.COLORMAP_JET,
    "magma": cv2.COLORMAP_MAGMA,
    "turbo": cv2.COLORMAP_TURBO,
    "viridis": cv2.COLORMAP_VIRIDIS,
}


class InfraredPreprocessor:
    """Enhance infrared / thermal frames for an RGB-trained pose model.

    Parameters
    ----------
    modality:
        ``"auto"``  – detect per frame (default).
        ``"rgb"``   – bypass, return the frame unchanged.
        ``"ir"``    – always apply IR enhancement.
    clahe_clip:
        Contrast limiting threshold for CLAHE.
    clahe_grid:
        Tile grid size for CLAHE.
    colormap:
        Pseudo-colour map name (``inferno``, ``jet``, ``magma``, ``turbo``,
        ``viridis``) or ``"none"`` to keep the enhanced grayscale replicated
        to three channels.
    saturation_threshold:
        Mean S-channel value below which a frame is classified as IR.
    """

    def __init__(
        self,
        modality: str = "auto",
        clahe_clip: float = 3.0,
        clahe_grid: tuple[int, int] = (8, 8),
        colormap: str = "inferno",
        saturation_threshold: float = _IR_SATURATION_THRESHOLD,
    ) -> None:
        modality = modality.lower().strip()
        if modality not in {"auto", "rgb", "ir"}:
            raise ValueError(f"modality must be auto/rgb/ir, got: {modality}")
        self.modality = modality

        self.clahe = cv2.createCLAHE(
            clipLimit=float(clahe_clip),
            tileGridSize=tuple(int(v) for v in clahe_grid),
        )

        colormap = colormap.lower().strip()
        if colormap == "none":
            self._colormap: int | None = None
        elif colormap in _COLORMAP_OPTIONS:
            self._colormap = _COLORMAP_OPTIONS[colormap]
        else:
            raise ValueError(
                f"Unknown colormap '{colormap}'. "
                f"Options: {', '.join(list(_COLORMAP_OPTIONS) + ['none'])}"
            )

        self.saturation_threshold = float(saturation_threshold)
        self._last_modality: str = "rgb"

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    @property
    def last_modality(self) -> str:
        """Return the modality detected/used for the most recent frame."""
        return self._last_modality

    @staticmethod
    def detect_modality(
        frame: np.ndarray,
        threshold: float = _IR_SATURATION_THRESHOLD,
    ) -> str:
        """Classify a BGR frame as ``"ir"`` or ``"rgb"``.

        Thermal / near-IR frames are effectively monochromatic.  We convert to
        HSV and check the mean of the S channel; values near 0 indicate the
        absence of chromatic information typical of IR sensors.
        """
        if frame.ndim == 2:
            return "ir"
        if frame.shape[2] == 1:
            return "ir"
        # Downsample for speed before colour-space conversion.
        h, w = frame.shape[:2]
        step = max(1, (h * w) // 4096)
        sample = frame[::step, ::step]
        hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
        mean_saturation = float(hsv[:, :, 1].mean())
        return "ir" if mean_saturation < threshold else "rgb"

    def process(self, frame: np.ndarray) -> np.ndarray:
        """Return a 3-channel BGR frame ready for the pose backbone.

        * RGB frames pass through unchanged.
        * IR frames are enhanced with CLAHE and optionally pseudo-coloured.
        """
        if frame is None or frame.size == 0:
            return frame

        # Determine effective modality.
        if self.modality == "rgb":
            self._last_modality = "rgb"
            return self._ensure_three_channels(frame)
        if self.modality == "ir":
            self._last_modality = "ir"
            return self._enhance_ir(frame)

        # auto
        detected = self.detect_modality(frame, self.saturation_threshold)
        self._last_modality = detected
        if detected == "ir":
            return self._enhance_ir(frame)
        return self._ensure_three_channels(frame)

    # ------------------------------------------------------------------ #
    #  Internal helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _ensure_three_channels(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.shape[2] == 1:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return frame

    def _enhance_ir(self, frame: np.ndarray) -> np.ndarray:
        # Step 1 – normalise to 8-bit grayscale.
        gray = self._to_gray(frame)

        # Step 2 – CLAHE for local contrast.
        enhanced = self.clahe.apply(gray)

        # Step 3 – pseudo-colour mapping (or replicate to 3 channels).
        if self._colormap is not None:
            coloured = cv2.applyColorMap(enhanced, self._colormap)
            return coloured
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            src = frame
        elif frame.shape[2] == 1:
            src = frame[:, :, 0]
        elif frame.dtype == np.uint16:
            # Thermal sensors often output 16-bit; normalise to 8-bit.
            src = cv2.cvtColor(frame.astype(np.float32), cv2.COLOR_BGR2GRAY)
            src = np.clip(src / 256.0, 0, 255).astype(np.uint8)
        else:
            src = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return src
