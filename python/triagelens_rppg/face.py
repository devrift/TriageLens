"""Face detection, skin validation and ROI RGB extraction.

OpenCV is imported lazily so the DSP module works without it.
The appearance check mirrors the JavaScript guard: a saturated red finger,
a flat wall or a featureless surface is rejected instead of producing a fake pulse.
"""

from __future__ import annotations

import numpy as np


def evaluate_face_appearance(patch_rgb: np.ndarray) -> dict:
    """Check that an H x W x 3 RGB face patch looks like real skin with facial texture."""
    patch = np.asarray(patch_rgb, dtype=float)
    if patch.ndim != 3 or patch.shape[2] < 3 or patch.size == 0:
        return {"ok": False, "reason": "BAD_INPUT", "skin_fraction": 0.0, "saturation": 1.0, "cr": 0.0, "texture_std": 0.0, "edge": 0.0}
    r = patch[:, :, 0]
    g = patch[:, :, 1]
    b = patch[:, :, 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = np.where(max_c > 0, (max_c - min_c) / np.maximum(max_c, 1e-6), 0.0)
    cr = 128.0 + 0.5 * r - 0.4187 * g - 0.0813 * b
    cb = 128.0 - 0.1687 * r - 0.3313 * g + 0.5 * b
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    skin = (
        (luma >= 28) & (luma <= 248)
        & (cr >= 130) & (cr <= 184)
        & (cb >= 70) & (cb <= 138)
        & (sat <= 0.68)
        & (r >= g * 0.82) & (r >= b * 0.95)
    )
    skin_fraction = float(np.mean(skin))
    mean_sat = float(np.mean(sat))
    mean_cr = float(np.mean(cr))
    gray = luma
    texture_std = float(np.std(gray))
    dx = np.abs(np.diff(gray, axis=1)) if gray.shape[1] > 1 else np.zeros((1, 1))
    dy = np.abs(np.diff(gray, axis=0)) if gray.shape[0] > 1 else np.zeros((1, 1))
    edge = float((dx.mean() + dy.mean()) / 2.0) if dx.size and dy.size else 0.0

    reason = None
    if mean_sat > 0.58 or mean_cr > 186:
        reason = "TOO_RED"
    elif skin_fraction < 0.22:
        reason = "NOT_SKIN"
    elif texture_std < 4.0 or edge < 1.4:
        reason = "FLAT_IMAGE"
    return {
        "ok": reason is None,
        "reason": reason,
        "skin_fraction": round(skin_fraction, 3),
        "saturation": round(mean_sat, 3),
        "cr": round(mean_cr, 1),
        "texture_std": round(texture_std, 1),
        "edge": round(edge, 2),
    }


def _load_cv2():
    try:
        import cv2  # type: ignore

        return cv2
    except Exception:
        return None


def detect_face_box(frame_bgr: np.ndarray, previous_box=None):
    """Return an (x, y, w, h) face box or None. Uses OpenCV Haar cascade if available."""
    cv2 = _load_cv2()
    if cv2 is None:
        return previous_box
    try:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
        if len(faces) == 0:
            return previous_box
        x, y, w, h = max(faces, key=lambda f: int(f[2]) * int(f[3]))
        return (int(x), int(y), int(w), int(h))
    except Exception:
        return previous_box


def extract_face_rgb(frame_bgr: np.ndarray, box) -> np.ndarray | None:
    """Mean RGB of the inner face (forehead, eyes, cheeks, mouth), or None if it is not a face."""
    cv2 = _load_cv2()
    if cv2 is None or box is None:
        return None
    height, width = frame_bgr.shape[:2]
    x, y, w, h = box
    sx = int(max(0, min(width - 2, x + w * 0.12)))
    sy = int(max(0, min(height - 2, y + h * 0.08)))
    sw = int(max(2, min(width - sx, w * 0.76)))
    sh = int(max(2, min(height - sy, h * 0.84)))
    crop = frame_bgr[sy : sy + sh, sx : sx + sw]
    if crop.size == 0:
        return None
    small = cv2.resize(crop, (44, 44), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    appearance = evaluate_face_appearance(rgb)
    if not appearance["ok"]:
        return None
    flat = rgb.reshape(-1, 3).astype(float)
    r, g, b = flat[:, 0], flat[:, 1], flat[:, 2]
    cr = 128.0 + 0.5 * r - 0.4187 * g - 0.0813 * b
    cb = 128.0 - 0.1687 * r - 0.3313 * g + 0.5 * b
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    skin = (luma >= 28) & (luma <= 248) & (cr >= 130) & (cr <= 184) & (cb >= 70) & (cb <= 138)
    if np.count_nonzero(skin) < max(8, int(0.15 * len(flat))):
        return None
    return flat[skin].mean(axis=0)
