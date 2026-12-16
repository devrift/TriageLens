# TriageLens

> **Zero-Hardware, Offline-First Mobile Vital Sign Telemetry Engine**  
> Runs 100% locally on device in mobile web runtimes (Android Chrome / iOS Safari PWA) via WebAssembly, WebGL, and digital signal processing (DSP).

> **Not a medical device.** TriageLens is a screening and wellness tool only. It does not diagnose disease. Do not use it to decide about treatment. If you think you may have a medical emergency, call your local emergency number now.

> **Accuracy is not clinically validated.** All tests and benchmarks use generated synthetic signals and frames. They do not prove accuracy on real people or real phones.

[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![TypeScript: Strict](https://img.shields.io/badge/TypeScript-Strict-blue.svg)](tsconfig.json)
[![Tests: Synthetic Only](https://img.shields.io/badge/Tests-Synthetic%20Data%20Only-orange.svg)](src/core/__tests__)
[![PWA: Offline Ready](https://img.shields.io/badge/PWA-Offline%20Ready-black.svg)](public/manifest.webmanifest)

---

## 🌟 Key Capabilities

1. **Contactless Facial rPPG (Remote Photoplethysmography):**
   - Forehead region-of-interest (ROI) extraction clamped safely across varied face shapes.
   - Plane-Orthogonal-to-Skin (**POS**), **CHROM** (Chrominance) and green-red differential (**GR**) methods run in parallel, plus forehead-only POS/GR backups. The channel with the best live signal quality is selected automatically.
   - Real-time pulse signal decomposition without pixel or numerical data leaving the device, unless the optional **VitalLens Cloud** mode is turned on.
   - Optional VitalLens Cloud mode (off by default, Settings): with your own API key, 40x40 pixelated face and chest frames are sent to Rouast Labs and the trained VitalLens model estimates heart rate, breathing rate and HRV. Falls back to local rPPG if the cloud fails.

2. **FAST Bilateral Facial Stroke Asymmetry Screening:**
   - 468-point 3D facial landmark mesh tracking.
   - Dynamic vertical displacement of left and right oral commissures relative to the vertical midline axis anchored at Nasion (168) and Chin Tip (152), normalized by inter-ocular distance ($d_{\text{IOD}}$).
   - Physiological baseline: $\Delta_{\text{asymmetry}} < 0.05$; alert threshold: $\ge 0.12$.

3. **Contact Finger PPG (Rear Camera + Torch):**
   - Transillumination capillary gate testing deep-red saturation and green-channel absorption ($R > 130, G < 100, R/G > 1.8$).
   - High-sensitivity green channel inversion for pulse wave polarity.

4. **Deterministic Classical Signal Processing (Zero AI Hallucinations for Vitals):**
   - Cascade of two 2nd-order Direct Form II Transposed biquad sections (4th-order Butterworth bandpass configured for $0.75 - 3.0\text{ Hz}$ / $45 - 180\text{ BPM}$ at $30\text{ Hz}$).
   - Adaptive amplitude thresholding ($\mu + 0.4\sigma$) with $\ge 300\text{ ms}$ refractory period lockout ($200\text{ BPM}$ upper ceiling).
   - 256-point Radix-2 FFT Power Spectral Density evaluation for Signal Quality Index (**SQI**).
   - Respiration rate extraction via low-frequency envelope spectral analysis ($0.15 - 0.50\text{ Hz}$ / $9 - 30\text{ RPM}$).

5. **AI Clinical Triage Companion:**
   - Offline rule engine mapping vitals to severity levels (`NORMAL`, `ELEVATED`, `CRITICAL`, `INVALID`). These cutoffs are screening heuristics, not clinical standards.
   - Optional online guidance through the server-side `/api/companion` function. API keys stay on the server and never enter the browser bundle. It transmits numerical telemetry only, never camera frames.
   - Uses low-cost `gemini-2.5-flash-lite` with a 220-token output cap, short prompts, a 10-minute result cache on server and client, and an 8-requests-per-minute limit to keep API credit use low.
   - Hallucination guard: AI text is rejected (falls back to offline rules) if it mentions any number that is not in the scan data, or is too long.

6. **Local Session Persistence:**
   - Stores scan history and baseline delta comparisons locally for up to 180 days, with automatic in-memory fallback.

7. **Safety Limits:**
   - A clear "not a medical device" notice on the landing page, scanner, report, and shared text.
   - `CRITICAL` results show an emergency banner and put a call-emergency-services instruction first.
   - In-app Android updates verify the APK SHA-256 when the manifest publishes it, and still work when it is empty.
   - Symmetry shows "Not checked" when no face landmarks were found, instead of 0 (normal).

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/devrift/TriageLens.git
cd TriageLens

# Install dependencies
npm install
```

### Development & Testing

```bash
# Start local development server
npm run dev

# Run strict type checking
npm run typecheck

# Run test suite (all tests use synthetic data)
npm test

# Build for production
npm run build
```

---


## ☁️ VitalLens Cloud Mode (Optional)

The accurate VitalLens deep model runs only on Rouast Labs servers. The open
`vitallens.js` client is MIT licensed, but its local POS/CHROM/green methods were
removed; it is a client for the cloud API. TriageLens keeps local rPPG as the
default and offers VitalLens Cloud as an optional face-scan mode in Settings:

- Get a free API key at `https://rouast.com/api` (free tier: 20,000 frames/month, HR and breathing rate).
- Paste the key in Settings and turn on "Use VitalLens cloud".
- During a face scan, the app collects 40x40 RGB face+chest frames (at most ~30 fps) and sends them at scan end to `https://api.rouast.com/vitallens-v3/file`.
- The report and quality badge show when VitalLens was used. If the cloud fails, the local result is used and the report shows a note.

## 🐍 Python rPPG Engine (Offline / Recorded Video)

The `python/` folder contains a numpy-based rPPG engine that mirrors the JavaScript
pipeline: POS, CHROM and green channel, band-pass filtering, SQI/SNR scoring, peak
timing and heart-rate fusion. It also rejects a finger or wall with the same face
appearance guard.

```bash
cd python
pip install -r requirements.txt
python -m triagelens_rppg path/to/face.mp4 --pretty
python -m triagelens_rppg.server --port 8765
```

The live webcam path in the PWA and Android app stays in JavaScript so it works
offline. See `python/README.md` for details.

## 🔑 Vercel Environment Variables (AI Companion)

Set these in Vercel: Project → Settings → Environment Variables (Production and Preview).

- `OPENROUTER_API_KEY` — optional. Used first if set.
- `GEMINI_API_KEY` — optional. Used if OpenRouter is not set or fails.

Do not add `VITE_` keys. Vite puts `VITE_` values into public browser code. If no key is set, the app uses offline rule-based guidance.

The `/api/companion` function checks the `Origin` header (only the official site, Capacitor WebView origins, and localhost are allowed) and applies a basic per-IP rate limit of 20 requests per minute per instance.

---

## 📦 Release Checklist (Android APK)

1. Build and sign the APK, then update `versionCode` / `version` in `android/app/build.gradle` and `package.json`.
2. Optional but recommended: compute the APK hash with `sha256sum triage-lens.apk` (or `Get-FileHash -Algorithm SHA256` in PowerShell).
3. Put the 64-character lowercase hex hash in `sha256` in `public/version.json` and in the manifest served at `https://tagemeds.vercel.app/version.json`.
4. When `sha256` is present, the Android app verifies the downloaded APK and refuses a mismatch. When `sha256` is empty, the in-app update still runs without hash verification so users are never blocked.

---

## 📱 Standalone APK & PWA

- **Android APK:** Download the standalone release package from the UI or `/triagelens-release.apk`.
- **Progressive Web App (PWA):** Open the site on mobile Safari or Chrome and select **"Add to Home Screen"** for offline biometric telemetry.

---

## 🔒 Privacy & Invariants

- **Zero External Backend for Signal Processing:** 100% of landmark tracking, ROI extraction, filtering, and stroke geometry executes locally on device CPU/GPU.
- **Zero Video Transmission:** Pixels and camera streams never leave the client device.
- **Secret Safety:** API keys are server-side only (Vercel environment variables). `.env*` files are strictly git-ignored.
- **Local Health Data:** Scan history is stored on the device in plain browser storage for up to 180 days. It is not encrypted. History export asks for a second tap before it writes a file.

---

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.
