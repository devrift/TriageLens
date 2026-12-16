import unittest

import numpy as np

from triagelens_rppg.dsp import analyze_rgb_series, estimate_hr, pos
from triagelens_rppg.face import evaluate_face_appearance


def synthetic_rgb(bpm: float, fs: float = 30.0, seconds: float = 15.0, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    pulse = np.sin(2 * np.pi * (bpm / 60.0) * t)
    base = np.array([180.0, 130.0, 110.0])
    rgb = np.tile(base, (n, 1))
    rgb[:, 0] += 0.25 * pulse
    rgb[:, 1] -= 0.90 * pulse
    rgb[:, 2] += 0.10 * pulse
    rgb += rng.normal(0, 0.25, rgb.shape)
    return rgb


class DspTests(unittest.TestCase):
    def test_pos_estimates_72_bpm(self):
        rgb = synthetic_rgb(72)
        signal = pos(rgb, 30.0)
        ev = estimate_hr(signal, 30.0)
        self.assertLess(abs(ev["bpm"] - 72.0), 2.0)
        self.assertGreater(ev["sqi"], 0.5)

    def test_analyze_series_fuses_methods(self):
        for bpm in (58, 72, 96, 118):
            result = analyze_rgb_series(synthetic_rgb(bpm), 30.0)
            self.assertTrue(result["quality_ok"], msg=f"bpm={bpm} result={result}")
            self.assertLess(abs(result["heart_rate_bpm"] - bpm), 2.0, msg=f"bpm={bpm} result={result}")
            self.assertGreater(result["sqi"], 0.3)

    def test_noise_is_not_reported_as_pulse(self):
        rng = np.random.default_rng(3)
        rgb = np.tile(np.array([180.0, 130.0, 110.0]), (450, 1)) + rng.normal(0, 2.0, (450, 3))
        result = analyze_rgb_series(rgb, 30.0)
        self.assertFalse(result["quality_ok"])
        self.assertEqual(result["heart_rate_bpm"], 0.0)

    def test_short_series_is_rejected(self):
        result = analyze_rgb_series(synthetic_rgb(72, seconds=2.0), 30.0)
        self.assertFalse(result["quality_ok"])
        self.assertEqual(result["heart_rate_bpm"], 0.0)


class AppearanceTests(unittest.TestCase):
    def _face(self):
        patch = np.full((44, 44, 3), [180, 130, 110], dtype=np.uint8)
        patch[12:18, 6:38] = [92, 66, 54]
        patch[29:34, 12:32] = [92, 66, 54]
        return patch

    def test_textured_skin_passes(self):
        res = evaluate_face_appearance(self._face())
        self.assertTrue(res["ok"], msg=str(res))

    def test_red_finger_fails(self):
        patch = np.full((44, 44, 3), [205, 38, 28], dtype=np.uint8)
        patch[:, :, 0] = np.linspace(170, 215, 44, dtype=np.uint8)[None, :]
        res = evaluate_face_appearance(patch)
        self.assertFalse(res["ok"])
        self.assertEqual(res["reason"], "TOO_RED")

    def test_flat_wall_fails(self):
        patch = np.full((44, 44, 3), [120, 120, 120], dtype=np.uint8)
        res = evaluate_face_appearance(patch)
        self.assertFalse(res["ok"])


if __name__ == "__main__":
    unittest.main()
