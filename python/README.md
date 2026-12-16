# TriageLens Python rPPG engine

Offline / server-side rPPG companion to the JavaScript engine in the web app.
It uses the same methods: **POS**, **CHROM** and **green channel**, with
band-pass filtering, spectral quality scoring (SQI/SNR), peak timing and
heart-rate fusion.

For wellness and research use only. It is not a medical device.

## Install

```bash
cd python
pip install -r requirements.txt
```

`numpy` is enough for the signal processing and tests. `opencv-python-headless`
is needed to read video files and detect faces.

## Analyze a recorded face video

```bash
python -m triagelens_rppg path/to/face.mp4 --pretty
```

Output is JSON with:

- `heart_rate_bpm`, `respiration_rate_rpm`, `hrv_rmssd_ms`
- `sqi`, `snr_db`, `method` (`pos`, `chrom` or `green`)
- `quality_ok` (false when the signal is too noisy or no face was found)
- per-method details in `methods`

Exit code is `0` when the reading is valid, `2` when the signal is rejected.

## Local HTTP bridge

```bash
python -m triagelens_rppg.server --port 8765
curl --data-binary @face.mp4 -H "Content-Type: video/mp4" http://127.0.0.1:8765/analyze
```

The server binds to `127.0.0.1` only and deletes the temporary video after the
request. It accepts recorded videos; the live webcam path in the app stays in
JavaScript so the PWA and Android app work offline.

## Face guard

`evaluate_face_appearance()` rejects a saturated red finger, a flat wall or a
featureless patch. This mirrors the JavaScript guard so a finger on the lens
cannot produce a fake pulse.

## Tests

```bash
cd python && python -m unittest discover -s tests
```
