import { describe, expect, it, vi } from 'vitest';
import {
  BiquadFilter,
  fuseHeartRateEstimates,
  PeakDetector,
  PlaneOrthogonalToSkin,
  SignalQualityIndex,
  UniformRgbResampler,
} from '../../core/DSPFilters';
import { FaceMeshEngine } from '../../core/FaceMeshEngine';
import { FingerEngine } from '../../core/FingerEngine';
import { TriageCoordinator } from '../../core/TriageCoordinator';
import type { VitalsTelemetry } from '../../types/triage';

/**
 * Create a realistic anatomically proportioned 468-point face landmark array
 * in normalized [0..1] portrait/landscape coordinates with valid forehead + cheek + FAST landmarks.
 */
function buildAnatomicalLandmarks(jitterX = 0, jitterY = 0) {
  const lms = new Array(468).fill(null).map(() => ({
    x: 0.50 + jitterX,
    y: 0.50 + jitterY,
    z: 0,
  }));

  // Face oval bounds (>= 0.25 area, > 0.12 margin from borders)
  lms[10] = { x: 0.50 + jitterX, y: 0.20 + jitterY, z: 0 };
  lms[152] = { x: 0.50 + jitterX, y: 0.80 + jitterY, z: 0 };
  lms[234] = { x: 0.25 + jitterX, y: 0.50 + jitterY, z: 0 };
  lms[454] = { x: 0.75 + jitterX, y: 0.50 + jitterY, z: 0 };

  // Forehead ROI [10, 67, 109, 297, 338, 9]
  lms[109] = { x: 0.42 + jitterX, y: 0.21 + jitterY, z: 0 };
  lms[67] = { x: 0.37 + jitterX, y: 0.24 + jitterY, z: 0 };
  lms[338] = { x: 0.58 + jitterX, y: 0.21 + jitterY, z: 0 };
  lms[297] = { x: 0.63 + jitterX, y: 0.24 + jitterY, z: 0 };
  lms[9] = { x: 0.50 + jitterX, y: 0.34 + jitterY, z: 0 };

  // Left malar cheek [50, 101, 118, 205, 187]
  lms[50] = { x: 0.31 + jitterX, y: 0.52 + jitterY, z: 0 };
  lms[101] = { x: 0.38 + jitterX, y: 0.50 + jitterY, z: 0 };
  lms[118] = { x: 0.34 + jitterX, y: 0.47 + jitterY, z: 0 };
  lms[205] = { x: 0.41 + jitterX, y: 0.58 + jitterY, z: 0 };
  lms[187] = { x: 0.32 + jitterX, y: 0.60 + jitterY, z: 0 };

  // Right malar cheek [280, 330, 347, 425, 411]
  lms[280] = { x: 0.69 + jitterX, y: 0.52 + jitterY, z: 0 };
  lms[330] = { x: 0.62 + jitterX, y: 0.50 + jitterY, z: 0 };
  lms[347] = { x: 0.66 + jitterX, y: 0.47 + jitterY, z: 0 };
  lms[425] = { x: 0.59 + jitterX, y: 0.58 + jitterY, z: 0 };
  lms[411] = { x: 0.68 + jitterX, y: 0.60 + jitterY, z: 0 };

  // FAST eye & mouth corners
  lms[168] = { x: 0.50 + jitterX, y: 0.39 + jitterY, z: 0 };
  lms[33] = { x: 0.38 + jitterX, y: 0.40 + jitterY, z: 0 };
  lms[263] = { x: 0.62 + jitterX, y: 0.40 + jitterY, z: 0 };
  lms[61] = { x: 0.44 + jitterX, y: 0.67 + jitterY, z: 0 };
  lms[291] = { x: 0.56 + jitterX, y: 0.67 + jitterY, z: 0 };

  return lms;
}

describe('Real-World FaceMesh & Camera Artifact Stress Verification', () => {
  it('breaks period-doubling slow lock (~50 BPM -> 93 BPM) cleanly without false halving', () => {
    const detector = new PeakDetector();
    const fs = 30.0;

    // Step 1: Poison PeakDetector first 3 beats at 50 BPM (1200ms) from calibration filter transient
    let ts = 0;
    for (let i = 0; i < 150; i++) {
      ts = (i / fs) * 1000.0;
      const slowTransient = Math.sin(2.0 * Math.PI * (50.0 / 60.0) * (ts / 1000.0));
      detector.process(ts, slowTransient);
    }
    expect(Math.abs(detector.getCurrentBpm() - 50.0)).toBeLessThan(2.5);

    // Step 2: Transition smoothly into real 93.0 BPM pulse train (645.16ms period)
    for (let i = 150; i < 450; i++) {
      ts = (i / fs) * 1000.0;
      const realPulse = Math.sin(2.0 * Math.PI * (93.0 / 60.0) * (ts / 1000.0));
      detector.process(ts, realPulse);
    }

    // Must recover from 50 BPM to ~93 BPM, never permanently rejecting 645ms beats!
    expect(Math.abs(detector.getCurrentBpm() - 93.0)).toBeLessThan(1.5);
  });

  it('prevents SignalQualityIndex from halving 93 BPM into ~46.5-50 BPM under 0.78 Hz head sway & red noise', () => {
    const pos = new PlaneOrthogonalToSkin();
    const bandpass = BiquadFilter.createButterworthBandpass30Hz();
    const peakDetector = new PeakDetector();
    const sqi = new SignalQualityIndex();

    const fs = 30.0;
    const targetHrHz = 93.0 / 60.0; // 1.55 Hz
    let seed = 135792468;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0xffffffff - 0.5;
    };

    for (let i = 0; i < 450; i++) {
      const t = i / fs;
      // 93 BPM arterial pulse + 0.78 Hz head sway/venous harmonic + broadband broadband sensor noise
      const pulse = Math.sin(2.0 * Math.PI * targetHrHz * t) + 0.25 * Math.sin(4.0 * Math.PI * targetHrHz * t);
      const sway =
        0.52 * Math.sin(2.0 * Math.PI * 0.78 * t + 0.6) +
        0.38 * Math.sin(2.0 * Math.PI * 0.84 * t + 1.4);
      // Chrominance ratios: POS cancels uniform intensity motion but residual non-orthogonal sway remains
      const r = 175 + 0.4 * pulse + 1.8 * sway + 0.15 * rand();
      const g = 130 - 1.3 * pulse + 1.4 * sway + 0.15 * rand();
      const b = 110 + 0.25 * pulse + 1.2 * sway + 0.15 * rand();

      const h = pos.process(r, g, b);
      const filtered = bandpass.process(h);
      sqi.push(filtered);
      peakDetector.process(t * 1000.0, filtered);
    }

    const sqiEval = sqi.evaluate(fs);
    const fusedBpm = fuseHeartRateEstimates(
      peakDetector.getCurrentBpm(),
      sqiEval.peakFreqHz * 60.0,
      sqiEval.sqi,
      peakDetector.getIbiStats()
    );

    expect(Math.abs(fusedBpm - 93.0)).toBeLessThan(1.5);
  });

  it('rejects non-skin forehead borders/hair/glare, extracts bilateral cheeks, and achieves >=99% accuracy across realistic 8-bit webcam scenarios', async () => {
    const engine = new FaceMeshEngine();
    const width = 160;
    const height = 120;
    const frameRgba = new Uint8ClampedArray(width * height * 4);

    // Wire zero-allocation offscreen canvas mock backing real frameRgba slicing
    (engine as any).offscreenCanvas = { width: 64, height: 64 };
    (engine as any).offscreenCtx = {
      drawImage: (_v: any, sx: number, sy: number, sw: number, sh: number, _dx: number, _dy: number, dw: number, dh: number) => {
        // Stash last requested ROI so getImageData can return exact 8-bit RGBA pixels from scene
        (engine as any)._testRoi = { sx, sy, sw, sh, dw, dh };
      },
      getImageData: (_x: number, _y: number, w: number, h: number) => {
        const roi = (engine as any)._testRoi;
        const out = new Uint8ClampedArray(w * h * 4);
        for (let py = 0; py < h; py++) {
          const srcY = Math.min(height - 1, Math.max(0, Math.floor(roi.sy + (py / h) * roi.sh)));
          for (let px = 0; px < w; px++) {
            const srcX = Math.min(width - 1, Math.max(0, Math.floor(roi.sx + (px / w) * roi.sw)));
            const sOff = (srcY * width + srcX) * 4;
            const dOff = (py * w + px) * 4;
            out[dOff] = frameRgba[sOff];
            out[dOff + 1] = frameRgba[sOff + 1];
            out[dOff + 2] = frameRgba[sOff + 2];
            out[dOff + 3] = 255;
          }
        }
        return { data: out };
      },
    };
    (engine as any).probeCanvas = null;
    (engine as any).probeCtx = null;

    let onResultsCb: ((res: any) => void) | null = null;
    let currentLandmarks = buildAnatomicalLandmarks();
    (engine as any).isInitialized = true;
    (engine as any).isMediaPipeDisabled = false;
    (engine as any).faceMesh = {
      onResults: (cb: any) => {
        onResultsCb = cb;
      },
      send: vi.fn(async () => {
        onResultsCb?.({ multiFaceLandmarks: [currentLandmarks] });
      }),
      close: () => {},
    };
    (engine as any).faceMesh.onResults((results: any) => {
      (engine as any).latestResults = results;
      (engine as any).hasSucceededOnce = true;
      if ((engine as any).resolveFramePromise) {
        const resolve = (engine as any).resolveFramePromise;
        (engine as any).resolveFramePromise = null;
        resolve(results);
      }
    });

    const video = { readyState: 4, videoWidth: width, videoHeight: height } as HTMLVideoElement;

    // 20 realistic webcam sessions covering bradycardia -> normal -> 93 BPM -> tachycardia across skin tones & dim lighting
    const scenarios = [
      { bpm: 54, base: [195, 152, 130] },
      { bpm: 62, base: [168, 128, 108] },
      { bpm: 68, base: [118, 86, 68] },
      { bpm: 72, base: [204, 160, 140] },
      { bpm: 78, base: [148, 109, 88] },
      { bpm: 84, base: [92, 66, 52] },
      { bpm: 93, base: [182, 140, 118] },
      { bpm: 93, base: [88, 63, 50] },   // Dim scene (triggers smoothedGain boost on preview)
      { bpm: 93, base: [142, 104, 84] }, // With heavy hair/glare contamination
      { bpm: 98, base: [190, 148, 126] },
      { bpm: 105, base: [160, 122, 101] },
      { bpm: 112, base: [108, 78, 62] },
      { bpm: 118, base: [200, 158, 136] },
      { bpm: 126, base: [174, 132, 110] },
      { bpm: 134, base: [128, 92, 72] },
      { bpm: 142, base: [192, 150, 129] },
      { bpm: 150, base: [152, 112, 91] },
      { bpm: 158, base: [114, 82, 65] },
      { bpm: 165, base: [185, 144, 122] },
      { bpm: 88, base: [136, 98, 79] },
    ];

    const rgbResampler = new UniformRgbResampler(30.0);
    const pos = new PlaneOrthogonalToSkin();
    const bandpass = BiquadFilter.createButterworthBandpass30Hz();
    const peakDetector = new PeakDetector();
    const sqi = new SignalQualityIndex();

    let passedWithinTolerance = 0;
    let totalAbsErr = 0;
    let seed = 99887766;
    const nextRand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 0xffffffff - 0.5;
    };

    for (let s = 0; s < scenarios.length; s++) {
      const { bpm, base } = scenarios[s];
      (engine as any).smoothedGain = 1.0;
      (engine as any).lastValidLandmarks = null;
      (engine as any).previousLandmarkBox = null;
      rgbResampler.reset();
      pos.reset();
      bandpass.reset();
      peakDetector.reset();
      sqi.reset();

      let tMs = 0;
      // 17s mobile capture @ variable ~24-30 FPS
      for (let f = 0; f < 460; f++) {
        const frameDt = 33.33 + ((f % 7) - 3) * 2.2;
        if (f > 0) tMs += frameDt;
        const tSec = tMs / 1000.0;

        const hrHz = bpm / 60.0;
        const pulse = Math.sin(2.0 * Math.PI * hrHz * tSec) + 0.25 * Math.sin(4.0 * Math.PI * hrHz * tSec);
        const autoExpDrift = 1.0 + 0.04 * Math.sin(2.0 * Math.PI * 0.18 * tSec);
        const swayIllum = 1.0 + 0.025 * Math.sin(2.0 * Math.PI * 0.78 * tSec);

        currentLandmarks = buildAnatomicalLandmarks(
          0.002 * Math.sin(2.0 * Math.PI * 0.4 * tSec),
          0.002 * Math.cos(2.0 * Math.PI * 0.5 * tSec)
        );

        // Render synthetic 8-bit frame with background, dark hair/eyebrows, glare hotspot, forehead & strong malar cheeks
        for (let py = 0; py < height; py++) {
          const ny = py / height;
          for (let px = 0; px < width; px++) {
            const nx = px / width;
            const off = (py * width + px) * 4;

            // Outside face oval: cool grey/blue room wall
            const inFace = nx >= 0.28 && nx <= 0.72 && ny >= 0.20 && ny <= 0.78;
            if (!inFace) {
              frameRgba[off] = 65;
              frameRgba[off + 1] = 85;
              frameRgba[off + 2] = 112;
              frameRgba[off + 3] = 255;
              continue;
            }

            // Dark hair bangs along upper forehead edge (y in 0.20..0.24) + eyebrow line near y ~ 0.33
            if (ny < 0.235 || (ny > 0.325 && ny < 0.355)) {
              frameRgba[off] = 24;
              frameRgba[off + 1] = 20;
              frameRgba[off + 2] = 18;
              frameRgba[off + 3] = 255;
              continue;
            }

            // Specular glare spot at upper-right forehead
            if (nx > 0.57 && ny >= 0.24 && ny <= 0.27) {
              frameRgba[off] = 254;
              frameRgba[off + 1] = 253;
              frameRgba[off + 2] = 251;
              frameRgba[off + 3] = 255;
              continue;
            }

            // Bilateral cheeks have higher capillary pulse than forehead
            const isCheek = ny >= 0.47 && ny <= 0.60 && (nx <= 0.42 || nx >= 0.58);
            const pulsatilityScale = isCheek ? 1.85 : 1.0;

            const illum = autoExpDrift * swayIllum;
            const n = nextRand() * 0.4;
            const cr = Math.round(
              Math.min(249, Math.max(20, base[0] * illum + pulsatilityScale * 0.38 * pulse + n))
            );
            const cg = Math.round(
              Math.min(248, Math.max(15, base[1] * illum - pulsatilityScale * 1.18 * pulse + n))
            );
            const cb = Math.round(
              Math.min(246, Math.max(12, base[2] * illum + pulsatilityScale * 0.20 * pulse + n))
            );

            frameRgba[off] = cr;
            frameRgba[off + 1] = cg;
            frameRgba[off + 2] = cb;
            frameRgba[off + 3] = 255;
          }
        }

        const res = await engine.processFrame(video);
        expect(res?.isTrackingValid).toBe(true);
        const rgb = res!.rawForeheadRgb ?? res!.foreheadRgb;

        rgbResampler.push(tMs, rgb[0], rgb[1], rgb[2], (uTs, uR, uG, uB) => {
          const h = pos.process(uR, uG, uB);
          const filtered = bandpass.process(h);
          sqi.push(filtered);
          peakDetector.process(uTs, filtered);
        });
      }

      const sqiEval = sqi.evaluate(30.0);
      const estBpm = fuseHeartRateEstimates(
        peakDetector.getCurrentBpm(),
        sqiEval.peakFreqHz * 60.0,
        sqiEval.sqi,
        peakDetector.getIbiStats()
      );
      const err = Math.abs(estBpm - bpm);
      totalAbsErr += err;
      if (err <= 2.5) passedWithinTolerance++;
      if (bpm === 93) {
        expect(err).toBeLessThan(1.5);
      }
    }

    const accuracyPct = (passedWithinTolerance / scenarios.length) * 100;
    const mae = totalAbsErr / scenarios.length;
    console.log(
      `[RealFaceOptical] ${passedWithinTolerance}/${scenarios.length} (${accuracyPct.toFixed(1)}%) within +-2.5 BPM | MAE=${mae.toFixed(3)} BPM`
    );

    expect(accuracyPct).toBeGreaterThanOrEqual(99.0);
    expect(mae).toBeLessThan(1.0);
    engine.destroy();
  }, 60000);

  it('completes TriageCoordinator 17s dim-light scan at ~93 BPM despite preview gain slewing & calibration transient', async () => {
    const originalPerf = globalThis.performance;
    let mockTime = 1000;
    let simTimeSec = 0;
    (globalThis as any).performance = { now: () => mockTime };

    try {
      let completedTelemetry: VitalsTelemetry | null = null;
      const states: string[] = [];

      const landmarks = buildAnatomicalLandmarks();
      const coordinator = new TriageCoordinator(
        {
          calibrationDurationMs: 2000,
          scanDurationMs: 15000,
          sqiThreshold: 0.50,
          minLumaThreshold: 80,
        },
        {
          onStateChange: (st) => states.push(st),
          onScanComplete: (telemetry) => {
            completedTelemetry = telemetry;
          },
        }
      );

      // Stub faceEngine emitting slewed preview foreheadRgb (from dim scene gain) alongside unscaled rawForeheadRgb
      (coordinator as any).attachedVideoEl = { readyState: 4, videoWidth: 640, videoHeight: 480 } as HTMLVideoElement;
      (coordinator as any).isRunning = true;
      (coordinator as any).mode = 'face';
      (coordinator as any).transitionTo('CALIBRATING');
      (coordinator as any).faceEngine = {
        processFrame: async () => {
          const isCalibration = simTimeSec < 2.0;
          const gain = 1.45 + 0.22 * Math.sin(2.0 * Math.PI * 0.42 * simTimeSec); // Dynamic auto-gain slew near low cardiac band
          const pulse = isCalibration
            ? Math.sin(2.0 * Math.PI * (50.0 / 60.0) * simTimeSec) // Early calibration slow movement artifact
            : Math.sin(2.0 * Math.PI * (93.0 / 60.0) * simTimeSec) +
              0.25 * Math.sin(4.0 * Math.PI * (93.0 / 60.0) * simTimeSec);

          const rawR = 104 + 0.55 * pulse + 0.8 * Math.sin(2.0 * Math.PI * 0.78 * simTimeSec);
          const rawG = 76 - 1.45 * pulse + 0.65 * Math.sin(2.0 * Math.PI * 0.78 * simTimeSec);
          const rawB = 60 + 0.25 * pulse + 0.55 * Math.sin(2.0 * Math.PI * 0.78 * simTimeSec);

          return {
            foreheadRgb: [rawR * gain, rawG * gain, rawB * gain] as [number, number, number],
            rawForeheadRgb: [rawR, rawG, rawB] as [number, number, number],
            luma: (0.299 * rawR + 0.587 * rawG + 0.114 * rawB) * gain,
            rawLuma: 0.299 * rawR + 0.587 * rawG + 0.114 * rawB,
            lowLightBoostActive: true,
            lightGain: gain,
            asymmetryDelta: 0.02,
            isTrackingValid: true,
            motionDetected: false,
            hasLandmarks: true,
            landmarks,
          };
        },
        reset: () => {},
        destroy: () => {},
      };

      const totalFrames = Math.ceil(17.5 * 30);
      for (let i = 0; i <= totalFrames; i++) {
        simTimeSec = i / 30.0;
        mockTime = 1000 + Math.round(simTimeSec * 1000);
        await (coordinator as any).processLoop();
        if (completedTelemetry) break;
      }

      expect(states).toContain('ACQUIRING');
      expect(states).toContain('COMPLETE');
      expect(completedTelemetry).not.toBeNull();
      expect(Math.abs(completedTelemetry!.heartRateBpm - 93.0)).toBeLessThan(1.5);
      expect(completedTelemetry!.sqiScore).toBeGreaterThanOrEqual(0.55);

      coordinator.destroy();
    } finally {
      (globalThis as any).performance = originalPerf;
    }
  });

  it('classifies subtle optical lighting hazards (BACKLIT, UNEVEN_SHADOW, FLICKER_OR_NOISE) and stabilizes +-2px landmark jitter', () => {
    const engine = new FaceMeshEngine();

    // 1. Lighting condition classifier verification
    (engine as any).lastSceneMaxLuma = 220;
    (engine as any).lastCheekShadowImbalance = 0.05;
    expect(engine.classifyLightingCondition(80).condition).toBe('BACKLIT');

    (engine as any).lastSceneMaxLuma = 140;
    (engine as any).lastCheekShadowImbalance = 0.36;
    expect(engine.classifyLightingCondition(125).condition).toBe('UNEVEN_SHADOW');

    (engine as any).lastCheekShadowImbalance = 0.04;
    expect(engine.classifyLightingCondition(235).condition).toBe('OVEREXPOSED');
    expect(engine.classifyLightingCondition(40).condition).toBe('DIM');
    expect(engine.classifyLightingCondition(135).condition).toBe('OPTIMAL');

    // 2. High-frequency flicker detection in SQI (e.g. 4.2 Hz LED PWM beat noise masking cardiac)
    const sqi = new SignalQualityIndex();
    for (let i = 0; i < 256; i++) {
      const t = i / 30.0;
      const sig = 0.35 * Math.sin(2 * Math.PI * 1.35 * t) + 0.9 * Math.sin(2 * Math.PI * 4.2 * t);
      sqi.push(sig);
    }
    const evalRes = sqi.evaluate(30.0);
    expect(evalRes.flickerDetected).toBe(true);

    // 3. ROI smoothing rejects +-2.5px MediaPipe jitter on shaded skin gradients
    const pos = new PlaneOrthogonalToSkin();
    const bandpass = BiquadFilter.createButterworthBandpass30Hz();
    const peak = new PeakDetector();
    const s2 = new SignalQualityIndex();
    const w = 160;
    const h = 120;
    const shadedFrame = new Uint8ClampedArray(w * h * 4);
    (engine as any).offscreenCanvas = { width: 64, height: 64 };
    (engine as any).offscreenCtx = {
      drawImage: (_v: any, sx: number, sy: number, sw: number, sh: number) => {
        (engine as any)._roi = { sx, sy, sw, sh };
      },
      getImageData: (_x: number, _y: number, rw: number, rh: number) => {
        const roi = (engine as any)._roi;
        const out = new Uint8ClampedArray(rw * rh * 4);
        for (let py = 0; py < rh; py++) {
          const sy = Math.min(h - 1, Math.max(0, Math.floor(roi.sy + (py / rh) * roi.sh)));
          for (let px = 0; px < rw; px++) {
            const sx = Math.min(w - 1, Math.max(0, Math.floor(roi.sx + (px / rw) * roi.sw)));
            const sOff = (sy * w + sx) * 4;
            const dOff = (py * rw + px) * 4;
            out[dOff] = shadedFrame[sOff];
            out[dOff + 1] = shadedFrame[sOff + 1];
            out[dOff + 2] = shadedFrame[sOff + 2];
            out[dOff + 3] = 255;
          }
        }
        return { data: out };
      },
    };

    const video = { readyState: 4, videoWidth: w, videoHeight: h } as HTMLVideoElement;
    for (let f = 0; f < 450; f++) {
      const t = f / 30.0;
      const pulse = Math.sin(2 * Math.PI * (93.0 / 60.0) * t);
      // Strong vertical facial shading gradient across forehead + cheeks + +-2.2px MediaPipe landmark jitter @ 0.85 Hz
      const jitterX = 0.012 * Math.sin(2 * Math.PI * 0.85 * t + f * 0.7);
      const jitterY = 0.012 * Math.cos(2 * Math.PI * 0.85 * t + f * 1.1);
      const lms = buildAnatomicalLandmarks(jitterX, jitterY);

      for (let py = 0; py < h; py++) {
        const shade = (py / h) * 35; // 35-level vertical lighting gradient across face!
        for (let px = 0; px < w; px++) {
          const off = (py * w + px) * 4;
          shadedFrame[off] = Math.round(Math.min(248, 172 - shade + 0.4 * pulse));
          shadedFrame[off + 1] = Math.round(Math.min(248, 130 - shade - 1.2 * pulse));
          shadedFrame[off + 2] = Math.round(Math.min(248, 108 - shade + 0.2 * pulse));
          shadedFrame[off + 3] = 255;
        }
      }

      const rgb = engine.extractForeheadRgb(video, lms, w, h);
      const pv = pos.process(rgb[0], rgb[1], rgb[2]);
      const fv = bandpass.process(pv);
      s2.push(fv);
      peak.process(t * 1000, fv);
    }

    const rSq = s2.evaluate(30.0);
    const est = fuseHeartRateEstimates(peak.getCurrentBpm(), rSq.peakFreqHz * 60.0, rSq.sqi, peak.getIbiStats());
    expect(Math.abs(est - 93.0)).toBeLessThan(1.5);
    engine.destroy();
  });

  it('extracts accurate BPM from FingerEngine when flash clips R=255 or green drops < 10 and accepts normal arm-length portrait framing', () => {
    // 1. Everyday phone framing (5% area, near edges) must stay valid
    const lms = buildAnatomicalLandmarks().map((p) => ({
      x: 0.5 + (p.x - 0.5) * 0.45,
      y: 0.5 + (p.y - 0.5) * 0.45,
      z: 0,
    }));
    expect(FaceMeshEngine.validateMobilePortraitFraming(lms).isTrackingValid).toBe(true);

    // 2. Real-phone Finger PPG where R clips at 255 or G dark-floors (< 10)
    for (const scenario of ['clipped_red', 'dark_green'] as const) {
      const finger = new FingerEngine();
      const px = new Uint8ClampedArray(32 * 32 * 4);
      let activeData = px;
      (finger as any).offscreenCanvas = { width: 32, height: 32 };
      (finger as any).offscreenCtx = {
        drawImage: () => {},
        getImageData: () => ({ data: activeData }),
      };

      const bandpass = BiquadFilter.createButterworthBandpass30Hz();
      const peak = new PeakDetector();
      const sqi = new SignalQualityIndex();

      const targetBpm = 84.0;
      const fs = 30.0;
      for (let f = 0; f < 450; f++) {
        const t = f / fs;
        const pulse = Math.sin(2 * Math.PI * (targetBpm / 60.0) * t);
        const rVal = scenario === 'clipped_red' ? 255 : Math.round(185 - 4.0 * pulse);
        const gVal = scenario === 'clipped_red' ? Math.round(62 - 3.5 * pulse) : 4;
        const bVal = scenario === 'clipped_red' ? 24 : 2;
        for (let i = 0; i < px.length; i += 4) {
          px[i] = rVal;
          px[i + 1] = gVal;
          px[i + 2] = bVal;
          px[i + 3] = 255;
        }
        const res = finger.sampleFingerFrame({ readyState: 4, videoWidth: 320, videoHeight: 240 } as HTMLVideoElement);
        expect(res.isFingerPlaced).toBe(true);
        const fv = bandpass.process(res.signalValue);
        sqi.push(fv);
        peak.process(t * 1000.0, fv);
      }
      const ev = sqi.evaluate(fs);
      const bpm = fuseHeartRateEstimates(peak.getCurrentBpm(), ev.peakFreqHz * 60.0, ev.sqi, peak.getIbiStats());
      expect(Math.abs(bpm - targetBpm)).toBeLessThan(1.5);
      finger.destroy();
    }
  });

  it('preserves accurate mid-scan Face rPPG BPM when trailing tail seconds get corrupted by blink/motion', async () => {
    const originalPerf = globalThis.performance;
    let mockTime = 1000;
    let simSec = 0;
    (globalThis as any).performance = { now: () => mockTime };

    try {
      let completed: VitalsTelemetry | null = null;
      const landmarks = buildAnatomicalLandmarks();
      const coordinator = new TriageCoordinator({
        calibrationDurationMs: 2000,
        scanDurationMs: 15000,
        sqiThreshold: 0.50,
        minLumaThreshold: 40,
      }, {
        onScanComplete: (t) => {
          completed = t;
        },
      });

      (coordinator as any).attachedVideoEl = { readyState: 4, videoWidth: 640, videoHeight: 480 } as HTMLVideoElement;
      (coordinator as any).isRunning = true;
      (coordinator as any).mode = 'face';
      (coordinator as any).transitionTo('CALIBRATING');
      (coordinator as any).faceEngine = {
        processFrame: async () => {
          const isTailArtifact = simSec >= 13.5; // Last 3.5s corrupted by blink/head-tilt spike at 2.6 Hz (~156 BPM)
          const pulse = isTailArtifact
            ? 2.2 * Math.sin(2.0 * Math.PI * 2.60 * simSec) + 0.4 * Math.sin(2.0 * Math.PI * (82.0 / 60.0) * simSec)
            : Math.sin(2.0 * Math.PI * (82.0 / 60.0) * simSec) + 0.2 * Math.sin(4.0 * Math.PI * (82.0 / 60.0) * simSec);
          const rawR = 165 + 0.5 * pulse;
          const rawG = 122 - 1.4 * pulse;
          const rawB = 98 + 0.2 * pulse;
          return {
            foreheadRgb: [rawR, rawG, rawB] as [number, number, number],
            rawForeheadRgb: [rawR, rawG, rawB] as [number, number, number],
            luma: 120,
            rawLuma: 120,
            asymmetryDelta: 0.02,
            isTrackingValid: true,
            motionDetected: false,
            hasLandmarks: true,
            landmarks,
          };
        },
        reset: () => {},
        destroy: () => {},
      };

      for (let i = 0; i <= 525; i++) {
        simSec = i / 30.0;
        mockTime = 1000 + Math.round(simSec * 1000);
        await (coordinator as any).processLoop();
        if (completed) break;
      }

      expect(completed).not.toBeNull();
      expect(Math.abs(completed!.heartRateBpm - 82.0)).toBeLessThan(2.5);
      coordinator.destroy();
    } finally {
      (globalThis as any).performance = originalPerf;
    }
  });
});
