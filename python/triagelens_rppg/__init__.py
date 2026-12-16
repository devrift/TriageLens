"""TriageLens Python rPPG engine.

Offline / server-side companion to the JavaScript engine in the web app.
Uses the same POS, CHROM and green-channel methods, band-pass filtering,
spectral quality scoring and heart-rate fusion.

For wellness and research use only. Not a medical device.
"""

from .dsp import analyze_rgb_series, estimate_hr, pos, chrom, green, fuse_hr
from .face import evaluate_face_appearance, extract_face_rgb, detect_face_box

__version__ = "1.0.0"

__all__ = [
    "analyze_rgb_series",
    "estimate_hr",
    "pos",
    "chrom",
    "green",
    "fuse_hr",
    "evaluate_face_appearance",
    "extract_face_rgb",
    "detect_face_box",
]
