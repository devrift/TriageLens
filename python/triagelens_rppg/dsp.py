"""rPPG signal processing (numpy only).

Methods:
  * POS   - Plane-Orthogonal-to-Skin (Wang et al., 2017)
  * CHROM - Chrominance-based rPPG (de Haan & Jeanne, 2013)
  * green - normalised green channel (baseline)

All methods work on an N x 3 array of mean RGB values sampled at a uniform fps.
"""

from __future__ import annotations

import numpy as np

HR_LOW_HZ = 0.70
HR_HIGH_HZ = 3.20
RR_LOW_HZ = 0.12
RR_HIGH_HZ = 0.55


def detrend(x: np.ndarray) -> np.ndarray:
    """Remove the best-fit straight line."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return x - np.mean(x) if n else x
    t = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(t, x, 1)
    return x - (slope * t + intercept)


def bandpass_fft(x: np.ndarray, fs: float, low: float, high: float, transition: float = 0.15) -> np.ndarray:
    """Zero-phase band-pass filter with raised-cosine edges."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 8 or fs <= 0:
        return x - (np.mean(x) if n else 0.0)
    x = x - np.mean(x)
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mask = np.zeros_like(freqs)
    mask[(freqs >= low) & (freqs <= high)] = 1.0
    lo = (freqs >= low - transition) & (freqs < low)
    if np.any(lo):
        mask[lo] = 0.5 * (1.0 - np.cos(np.pi * (freqs[lo] - (low - transition)) / transition))
    hi = (freqs > high) & (freqs <= high + transition)
    if np.any(hi):
        mask[hi] = 0.5 * (1.0 + np.cos(np.pi * (freqs[hi] - high) / transition))
    return np.fft.irfft(spectrum * mask, n=n)


def _overlap_add(segments, n: int, window: np.ndarray) -> np.ndarray:
    out = np.zeros(n, dtype=float)
    weight = np.zeros(n, dtype=float)
    for start, seg in segments:
        end = start + len(seg)
        out[start:end] += seg * window[: len(seg)]
        weight[start:end] += window[: len(seg)]
    return out / np.maximum(weight, 1e-8)


def pos(rgb: np.ndarray, fs: float, window_sec: float = 1.6) -> np.ndarray:
    """Plane-Orthogonal-to-Skin pulse signal."""
    rgb = np.asarray(rgb, dtype=float)
    n = len(rgb)
    if n < 8:
        return np.zeros(n)
    length = max(8, int(round(window_sec * fs)))
    if length > n:
        length = n
    step = max(1, length // 4)
    proj = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])
    window = np.hanning(length)
    segments = []
    for start in range(0, n - length + 1, step):
        seg = rgb[start : start + length]
        mean = np.maximum(seg.mean(axis=0, keepdims=True), 1e-6)
        cn = seg / mean - 1.0
        s = proj @ cn.T
        alpha = np.std(s[0]) / max(np.std(s[1]), 1e-8)
        h = s[0] + alpha * s[1]
        h = h - h.mean()
        segments.append((start, h))
    if not segments:
        return np.zeros(n)
    return _overlap_add(segments, n, window)


def chrom(rgb: np.ndarray, fs: float, window_sec: float = 1.6) -> np.ndarray:
    """CHROM pulse signal."""
    rgb = np.asarray(rgb, dtype=float)
    n = len(rgb)
    if n < 8:
        return np.zeros(n)
    length = max(8, int(round(window_sec * fs)))
    if length > n:
        length = n
    step = max(1, length // 4)
    window = np.hanning(length)
    segments = []
    for start in range(0, n - length + 1, step):
        seg = rgb[start : start + length]
        mean = np.maximum(seg.mean(axis=0, keepdims=True), 1e-6)
        cn = seg / mean - 1.0
        x = 3.0 * cn[:, 0] - 2.0 * cn[:, 1]
        y = 1.5 * cn[:, 0] + cn[:, 1] - 1.5 * cn[:, 2]
        xf = bandpass_fft(x, fs, HR_LOW_HZ, HR_HIGH_HZ)
        yf = bandpass_fft(y, fs, HR_LOW_HZ, HR_HIGH_HZ)
        alpha = np.std(xf) / max(np.std(yf), 1e-8)
        s = xf - alpha * yf
        s = s - s.mean()
        segments.append((start, s))
    if not segments:
        return np.zeros(n)
    return _overlap_add(segments, n, window)


def green(rgb: np.ndarray, fs: float) -> np.ndarray:
    """Normalised green channel pulse signal."""
    rgb = np.asarray(rgb, dtype=float)
    if len(rgb) == 0:
        return np.zeros(0)
    g = rgb[:, 1]
    mean = max(float(np.mean(g)), 1e-6)
    return bandpass_fft(g / mean - 1.0, fs, HR_LOW_HZ, HR_HIGH_HZ)


def estimate_hr(signal: np.ndarray, fs: float, fmin: float = HR_LOW_HZ, fmax: float = HR_HIGH_HZ) -> dict:
    """Welch spectrum peak with parabolic interpolation, SQI and SNR."""
    x = bandpass_fft(signal, fs, fmin, fmax)
    n = len(x)
    empty = {"bpm": 0.0, "freq": 0.0, "sqi": 0.0, "snr_db": -99.0}
    if n < max(16, int(fs * 4)):
        return empty
    win = min(n, max(64, int(round(fs * 8))))
    step = max(1, win // 2)
    psd = None
    freqs = None
    for start in range(0, n - win + 1, step):
        seg = x[start : start + win] * np.hanning(win)
        spec = np.abs(np.fft.rfft(seg)) ** 2
        if psd is None:
            psd = spec
            freqs = np.fft.rfftfreq(win, d=1.0 / fs)
        else:
            psd = psd + spec
    if psd is None or freqs is None:
        return empty
    band = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(band):
        return empty
    idxs = np.where(band)[0]
    k = int(idxs[np.argmax(psd[idxs])])
    freq = float(freqs[k])
    if 0 < k < len(psd) - 1:
        a = np.log(psd[k - 1] + 1e-20)
        b = np.log(psd[k] + 1e-20)
        c = np.log(psd[k + 1] + 1e-20)
        denom = a - 2.0 * b + c
        if abs(denom) > 1e-12:
            delta = float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))
            freq += delta * float(freqs[1] - freqs[0])
    total = float(psd[freqs >= 0.5].sum()) + 1e-20
    near = (freqs >= freq - 0.15) & (freqs <= freq + 0.15)
    signal_power = float(psd[near].sum())
    noise_power = max(total - signal_power, 1e-20)
    sqi = float(np.clip(signal_power / total, 0.0, 1.0))
    snr_db = float(10.0 * np.log10(max(signal_power, 1e-20) / noise_power))
    return {"bpm": freq * 60.0, "freq": freq, "sqi": sqi, "snr_db": snr_db}


def detect_peaks(signal: np.ndarray, fs: float) -> np.ndarray:
    """Find systolic peaks with a 0.3 s refractory period."""
    x = bandpass_fft(signal, fs, HR_LOW_HZ, HR_HIGH_HZ)
    if len(x) < 3:
        return np.array([], dtype=int)
    threshold = 0.25 * float(np.std(x))
    min_dist = max(1, int(round(0.30 * fs)))
    peaks: list[int] = []
    for i in range(1, len(x) - 1):
        if x[i] > x[i - 1] and x[i] >= x[i + 1] and x[i] > threshold:
            if not peaks or i - peaks[-1] >= min_dist:
                peaks.append(i)
            elif x[i] > x[peaks[-1]]:
                peaks[-1] = i
    return np.array(peaks, dtype=int)


def ibi_stats(peaks: np.ndarray, fs: float) -> dict:
    """Beat-to-beat statistics from peak indices."""
    if len(peaks) < 2:
        return {"count": 0, "bpm": 0.0, "cv": 1.0, "rmssd_ms": 0.0}
    ibi = np.diff(peaks) / fs
    ibi = ibi[(ibi >= 0.30) & (ibi <= 1.8)]
    if len(ibi) == 0:
        return {"count": 0, "bpm": 0.0, "cv": 1.0, "rmssd_ms": 0.0}
    mean = float(np.mean(ibi))
    cv = float(np.std(ibi) / mean) if mean > 0 else 1.0
    rmssd = float(np.sqrt(np.mean(np.diff(ibi) ** 2)) * 1000.0) if len(ibi) >= 2 else 0.0
    return {
        "count": int(len(ibi)),
        "bpm": 60.0 / float(np.median(ibi)),
        "cv": cv,
        "rmssd_ms": rmssd,
    }


def fuse_hr(peak_bpm: float, fft_bpm: float, sqi: float, ibi_cv: float, ibi_count: int) -> float:
    """Fuse spectral and peak-timing estimates; return 0 when the signal is not trustworthy."""
    peak_ok = 40.0 <= peak_bpm <= 190.0
    fft_ok = 40.0 <= fft_bpm <= 190.0
    if ibi_count >= 4 and ibi_cv <= 0.12 and peak_ok:
        if sqi >= 0.55 and fft_ok:
            if abs(peak_bpm - fft_bpm) <= 5.0:
                return 0.5 * (peak_bpm + fft_bpm)
            return fft_bpm
        if sqi >= 0.25:
            return peak_bpm
    if sqi >= 0.30 and fft_ok:
        return fft_bpm
    return 0.0


def estimate_rr(raw_green: np.ndarray, fs: float) -> float:
    """Respiration rate from low-frequency modulation of the raw green trace."""
    x = np.asarray(raw_green, dtype=float)
    n = len(x)
    if n < int(fs * 6):
        return 0.0
    x = detrend(x)
    spectrum = np.fft.rfft(x * np.hanning(n))
    power = np.abs(spectrum) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    band = (freqs >= RR_LOW_HZ) & (freqs <= RR_HIGH_HZ)
    if not np.any(band):
        return 0.0
    idxs = np.where(band)[0]
    k = int(idxs[np.argmax(power[idxs])])
    freq = float(freqs[k])
    if 0 < k < len(power) - 1:
        a, b, c = power[k - 1], power[k], power[k + 1]
        denom = a - 2.0 * b + c
        if abs(denom) > 1e-12:
            freq += float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5)) * float(freqs[1] - freqs[0])
    rpm = freq * 60.0
    return float(np.clip(rpm, 6.0, 45.0)) if rpm > 0 else 0.0


def analyze_rgb_series(rgb: np.ndarray, fs: float) -> dict:
    """Run POS, CHROM and green on a uniform RGB series and return fused vitals."""
    rgb = np.asarray(rgb, dtype=float)
    empty = {
        "heart_rate_bpm": 0.0,
        "respiration_rate_rpm": 0.0,
        "sqi": 0.0,
        "snr_db": -99.0,
        "method": "none",
        "hrv_rmssd_ms": 0.0,
        "quality_ok": False,
        "methods": {},
    }
    if rgb.ndim != 2 or rgb.shape[1] != 3 or len(rgb) < int(fs * 4):
        return empty

    methods: dict[str, dict] = {}
    for name, signal in (
        ("pos", pos(rgb, fs)),
        ("chrom", chrom(rgb, fs)),
        ("green", green(rgb, fs)),
    ):
        ev = estimate_hr(signal, fs)
        peaks = detect_peaks(signal, fs)
        stats = ibi_stats(peaks, fs)
        bpm = fuse_hr(stats["bpm"], ev["bpm"], ev["sqi"], stats["cv"], stats["count"])
        methods[name] = {
            "bpm": round(bpm, 1),
            "fft_bpm": round(ev["bpm"], 1),
            "peak_bpm": round(stats["bpm"], 1),
            "sqi": round(ev["sqi"], 3),
            "snr_db": round(ev["snr_db"], 1),
            "ibi_cv": round(stats["cv"], 3),
            "ibi_count": stats["count"],
            "rmssd_ms": round(stats["rmssd_ms"], 1),
        }

    # Pick the channel with the best spectral quality that produced a valid rate.
    valid = [(name, m) for name, m in methods.items() if m["bpm"] > 0]
    if valid:
        best_name, best = max(valid, key=lambda item: item[1]["sqi"])
    else:
        best_name, best = max(methods.items(), key=lambda item: item[1]["sqi"])

    bpm = float(best["bpm"])
    sqi = float(best["sqi"])
    snr_db = float(best["snr_db"])
    quality_ok = bool(bpm > 0 and sqi >= 0.30 and snr_db >= -6.0)

    raw_green = rgb[:, 1]
    rr = estimate_rr(raw_green, fs) if quality_ok else 0.0

    return {
        "heart_rate_bpm": round(bpm, 1) if quality_ok else 0.0,
        "respiration_rate_rpm": round(rr, 1) if quality_ok else 0.0,
        "sqi": round(sqi, 3),
        "snr_db": round(snr_db, 1),
        "method": best_name if quality_ok else "none",
        "hrv_rmssd_ms": round(float(best["rmssd_ms"]), 1) if quality_ok else 0.0,
        "quality_ok": quality_ok,
        "methods": methods,
    }
