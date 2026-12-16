"""Video pipeline: face ROI tracking -> uniform RGB series -> rPPG analysis."""

from __future__ import annotations

import numpy as np

from .dsp import analyze_rgb_series
from .face import detect_face_box, extract_face_rgb


def analyze_frames(frames, fps: float, detect_every: int = 5) -> dict:
    """Analyze an iterable of BGR frames sampled at a constant fps."""
    times: list[float] = []
    samples: list[np.ndarray] = []
    box = None
    index = 0
    for frame in frames:
        if frame is None:
            index += 1
            continue
        if index % max(1, detect_every) == 0 or box is None:
            box = detect_face_box(frame, box)
        if box is not None:
            rgb = extract_face_rgb(frame, box)
            if rgb is not None:
                times.append(index / fps)
                samples.append(rgb)
        index += 1

    total_frames = index
    result = {
        "heart_rate_bpm": 0.0,
        "respiration_rate_rpm": 0.0,
        "sqi": 0.0,
        "snr_db": -99.0,
        "method": "none",
        "hrv_rmssd_ms": 0.0,
        "quality_ok": False,
        "methods": {},
        "frames_total": total_frames,
        "frames_with_face": len(samples),
        "duration_s": round(total_frames / fps, 2) if fps > 0 else 0.0,
    }
    if len(samples) < int(fps * 4):
        result["reason"] = "NOT_ENOUGH_FACE_FRAMES"
        return result

    t = np.asarray(times, dtype=float)
    rgb = np.asarray(samples, dtype=float)
    # Resample onto a uniform grid so dropped frames do not distort the spectrum.
    uniform_t = np.arange(t[0], t[-1] + 1e-9, 1.0 / fps)
    if len(uniform_t) < int(fps * 4):
        result["reason"] = "NOT_ENOUGH_FACE_FRAMES"
        return result
    uniform_rgb = np.column_stack(
        [np.interp(uniform_t, t, rgb[:, c]) for c in range(3)]
    )
    analysis = analyze_rgb_series(uniform_rgb, fps)
    result.update(analysis)
    return result


def analyze_video(path: str, fps: float | None = None, max_seconds: float | None = None) -> dict:
    """Analyze a recorded face video file. Requires opencv-python-headless."""
    try:
        import cv2  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "OpenCV is required for video files. Install with: pip install opencv-python-headless"
        ) from exc

    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    native_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    use_fps = float(fps) if fps and fps > 0 else float(native_fps)
    max_frames = int(max_seconds * use_fps) if max_seconds else None

    def frame_iter():
        count = 0
        while True:
            if max_frames is not None and count >= max_frames:
                break
            ok, frame = capture.read()
            if not ok:
                break
            count += 1
            yield frame

    try:
        result = analyze_frames(frame_iter(), use_fps)
    finally:
        capture.release()
    result["source"] = str(path)
    result["fps"] = round(use_fps, 2)
    return result
