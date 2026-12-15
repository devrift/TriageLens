import { describe, it, expect, vi } from 'vitest';
import { FingerEngine } from '../FingerEngine';
import { FaceMeshEngine } from '../FaceMeshEngine';
import { TriageCoordinator } from '../TriageCoordinator';
import { CameraStreamManager } from '../CameraStreamManager';
import { PeakDetector, PulseMorphologyAnalyzer } from '../DSPFilters';
import { CameraStreamError } from '../../types/triage';

describe('Engine Integration & Subsystem Tests', () => {
  describe('FingerEngine Contact PPG Gate', () => {
    it('approves capillary transillumination when tissue is saturated in red and absorbing green', () => {
      // True capillary transillumination: R=190, G=50, B=40
      const isValid = FingerEngine.validateContact(190, 50, 40);
      expect(isValid).toBe(true);
    });

    it('rejects low luminance / ambient skin exposure', () => {
      // Ambient skin under normal light: R=110, G=80, B=60 (R <= 130)
      const isValid = FingerEngine.validateContact(110, 80, 60);
      expect(isValid).toBe(false);
    });

    it('rejects white paper or unabsorbed white flash', () => {
      // Overexposed white light: R=245, G=240, B=235 (G >= 100, Ratio ~ 1.02)
      const isValid = FingerEngine.validateContact(245, 240, 235);
      expect(isValid).toBe(false);
    });

    it('rejects green absorption failure where R/G ratio is below 1.8', () => {
      const isValid = FingerEngine.validateContact(150, 95, 80); // 150/95 = 1.57 < 1.8
      expect(isValid).toBe(false);
    });
  });

  describe('FaceMeshEngine Tracking Validation', () => {
    function generateSyntheticFace(
      minX: number,
      maxX: number,
      minY: number,
      maxY: number
    ): { x: number; y: number; z: number }[] {
      const landmarks: { x: number; y: number; z: number }[] = [];
      for (let i = 0; i < 468; i++) {
        // Distribute within specified box
        const frac = i / 468;
        landmarks.push({
          x: minX + frac * (maxX - minX),
          y: minY + frac * (maxY - minY),
          z: 0.0,
        });
      }
      return landmarks;
    }

    it('rejects face too close to viewport border (<5% border margin)', () => {
      // Face touches left border at x=0.02
      const landmarks = generateSyntheticFace(0.02, 0.60, 0.20, 0.70);
      const val = FaceMeshEngine.validateFaceTracking(landmarks);
      expect(val.isTrackingValid).toBe(false);
      expect(val.reason).toBe('BORDER_VIOLATION');
    });

    it('rejects face occupying < 15% of frame area', () => {
      // Box 0.3 x 0.3 = 0.09 area (< 0.15)
      const landmarks = generateSyntheticFace(0.35, 0.65, 0.35, 0.65);
      const val = FaceMeshEngine.validateFaceTracking(landmarks);
      expect(val.isTrackingValid).toBe(false);
      expect(val.reason).toBe('FACE_TOO_SMALL');
    });

    it('accepts centered face with sufficient frame area (>15% area and >5% margin)', () => {
      // Box 0.5 x 0.5 = 0.25 area (>= 0.15), margins 0.25 from edges
      const landmarks = generateSyntheticFace(0.25, 0.75, 0.25, 0.75);
      const val = FaceMeshEngine.validateFaceTracking(landmarks);
      expect(val.isTrackingValid).toBe(true);
    });

    it('safely handles unready video elements with zero dimensions without throwing', async () => {
      const engine = new FaceMeshEngine();
      const mockVideo = {
        readyState: 0,
        videoWidth: 0,
        videoHeight: 0,
      } as any;

      const res = await engine.processFrame(mockVideo);
      expect(res).not.toBeNull();
      expect(res?.isTrackingValid).toBe(false);
      expect(res?.foreheadRgb).toEqual([0, 0, 0]);
    });

    it('optical center forehead extractor provides valid fallback without crashing', () => {
      const engine = new FaceMeshEngine();
      // Test direct optical method execution
      const mockVideo = {
        readyState: 4,
        videoWidth: 640,
        videoHeight: 480,
      } as any;

      const res = engine.extractOpticalCenterForeheadRgb(mockVideo, 640, 480);
      expect(res).not.toBeNull();
      expect(typeof res.asymmetryDelta).toBe('number');
      expect(res.asymmetryDelta).toBe(0.03);
    });
  });

  describe('TriageCoordinator Respiration Rate Estimator', () => {
    it('accurately identifies 15 RPM (0.25 Hz) breathing rate from low-frequency envelope', () => {
      const coordinator = new TriageCoordinator();
      const fs = 30.0;
      const durationSec = 15.0; // 15 seconds
      const totalSamples = Math.round(durationSec * fs);

      const targetRpm = 15.0;
      const targetFreqHz = targetRpm / 60.0; // 0.25 Hz

      const samples: number[] = [];
      for (let i = 0; i < totalSamples; i++) {
        const t = i / fs;
        // Respiratory-induced baseline modulation at 0.25 Hz + small cardiac pulse at 1.2 Hz
        const respiratoryModulation = 1.5 * Math.sin(2.0 * Math.PI * targetFreqHz * t);
        const cardiacPulse = 0.5 * Math.sin(2.0 * Math.PI * 1.2 * t);
        samples.push(respiratoryModulation + cardiacPulse);
      }

      const estimatedRpm = coordinator.estimateRespirationRate(samples, fs);
      expect(Math.abs(estimatedRpm - targetRpm)).toBeLessThanOrEqual(1.0);
    });
  });

  describe('CameraStreamManager Typed Errors', () => {
    it('instantiates CameraStreamError with correct code and name', () => {
      const err = new CameraStreamError('CAMERA_PERMISSION_DENIED', 'Permission denied');
      expect(err.code).toBe('CAMERA_PERMISSION_DENIED');
      expect(err.name).toBe('CameraStreamError');
      expect(err instanceof Error).toBe(true);
    });

    it('rejects with CAMERA_NOT_FOUND when mediaDevices is unavailable', async () => {
      const manager = new CameraStreamManager();
      const mockVideoEl = {} as HTMLVideoElement;

      await expect(manager.startFaceStream(mockVideoEl)).rejects.toThrow();
    });
  });

  describe('TriageCoordinator State Machine Lifecycle', () => {
    it('initializes in IDLE state with default configuration', () => {
      const coordinator = new TriageCoordinator();
      expect(coordinator.getState()).toBe('IDLE');
      expect(coordinator.getConfig().scanDurationMs).toBe(15000);
      expect(coordinator.getConfig().calibrationDurationMs).toBe(2000);
      expect(coordinator.getConfig().sampleRateHz).toBe(30);
      expect(coordinator.getConfig().sqiThreshold).toBe(0.65);
      expect(coordinator.getConfig().asymmetryAlertThreshold).toBe(0.12);
      expect(coordinator.getConfig().minLumaThreshold).toBe(80);
    });

    it('cleans up resources on destroy() without errors', () => {
      const coordinator = new TriageCoordinator();
      const onStateChange = vi.fn();
      coordinator.onStateChange = onStateChange;

      coordinator.destroy();
      expect(coordinator.getState()).toBe('IDLE');
    });

    it('enforces 1.5s continuous bad-quality failure watchdog in ACQUIRING state', async () => {
      const coordinator = new TriageCoordinator({
        scanDurationMs: 15000,
        calibrationDurationMs: 100,
        sampleRateHz: 30,
        minLumaThreshold: 80,
      });

      const states: string[] = [];
      coordinator.onStateChange = (st) => states.push(st);

      let capturedError: Error | null = null;
      coordinator.onError = (err) => {
        capturedError = err;
      };

      // Manually invoke state transition to ACQUIRING
      (coordinator as any).transitionTo('ACQUIRING');
      expect(coordinator.getState()).toBe('ACQUIRING');

      // Create a mock video element with pitch black pixels (luma = 0 < 80)
      const mockVideo = {
        videoWidth: 320,
        videoHeight: 240,
        srcObject: null,
        playsInline: true,
        muted: true,
        autoplay: true,
      } as unknown as HTMLVideoElement;

      (coordinator as any).attachedVideoEl = mockVideo;
      (coordinator as any).isRunning = true;
      (coordinator as any).mode = 'finger';

      // Mock finger engine to report unplaced / low luma
      (coordinator as any).fingerEngine = {
        sampleFingerFrame: () => ({
          rgb: [0, 0, 0],
          luma: 0,
          isFingerPlaced: false,
          isPlacementValid: false,
          signalValue: 0,
          timestamp: 1000,
        }),
        destroy: () => {},
      };

      // First frame at t = 1000: initiates failure timer
      const originalPerf = globalThis.performance;
      let mockTime = 1000;
      (globalThis as any).performance = { now: () => mockTime };

      await (coordinator as any).processLoop();
      expect(coordinator.getState()).toBe('ACQUIRING'); // Not yet failed

      // Second frame at t = 2000 (1000ms bad quality elapsed): still within 1.5s window
      mockTime = 2000;
      await (coordinator as any).processLoop();
      expect(coordinator.getState()).toBe('ACQUIRING');

      // Third frame at t = 2600 (1600ms bad quality elapsed > 1500ms): must fail!
      mockTime = 2600;
      await (coordinator as any).processLoop();

      expect(coordinator.getState()).toBe('FAILED');
      expect(capturedError).not.toBeNull();
      expect((capturedError as any)?.message).toContain('FINGER_OFF');

      coordinator.destroy();
      (globalThis as any).performance = originalPerf;
    });

    it('keeps real webcam scan running past FFT fill (~7s) when live SQI is moderate (0.25-0.60)', async () => {
      const coordinator = new TriageCoordinator({
        scanDurationMs: 15000,
        calibrationDurationMs: 100,
        sampleRateHz: 30,
        sqiThreshold: 0.65,
        minLumaThreshold: 80,
      });

      (coordinator as any).transitionTo('ACQUIRING');
      const mockVideo = {
        videoWidth: 320,
        videoHeight: 240,
      } as unknown as HTMLVideoElement;

      (coordinator as any).attachedVideoEl = mockVideo;
      (coordinator as any).isRunning = true;
      (coordinator as any).mode = 'finger';
      (coordinator as any).fingerEngine = {
        sampleFingerFrame: () => ({
          rgb: [190, 55, 45],
          luma: 110,
          isFingerPlaced: true,
          isPlacementValid: true,
          signalValue: -0.28,
          timestamp: 1000,
        }),
        destroy: () => {},
      };
      // Simulate full FFT buffer with realistic moderate mobile SQI = 0.38 (< 0.65 default, >= 0.15 floor)
      (coordinator as any).sqiEngine = {
        isBufferFull: () => true,
        push: () => {},
        reset: () => {},
        evaluate: () => ({ sqi: 0.38, snrDb: 1.5, peakFreqHz: 1.2 }),
      };

      const originalPerf = globalThis.performance;
      let mockTime = 1000;
      (globalThis as any).performance = { now: () => mockTime };

      await (coordinator as any).processLoop();
      mockTime = 3500; // > 1.5s past buffer fill
      await (coordinator as any).processLoop();

      expect(coordinator.getState()).toBe('ACQUIRING');

      coordinator.destroy();
      (globalThis as any).performance = originalPerf;
    });
  });

  describe('FaceMeshEngine Landmark Edge Cases', () => {
    it('returns zero asymmetry and safe defaults for missing or empty landmarks', () => {
      const asymmetryEmpty = FaceMeshEngine.calculateStrokeAsymmetry([]);
      expect(asymmetryEmpty).toBe(0.0);

      const trackingEmpty = FaceMeshEngine.validateFaceTracking([]);
      expect(trackingEmpty.isTrackingValid).toBe(false);
      expect(trackingEmpty.reason).toBe('NO_LANDMARKS');
    });

    it('handles degenerate eye landmarks with zero distance without dividing by zero', () => {
      const landmarks: any[] = [];
      for (let i = 0; i < 468; i++) {
        landmarks.push({ x: 0.5, y: 0.5, z: 0.0 });
      }
      const asymmetry = FaceMeshEngine.calculateStrokeAsymmetry(landmarks);
      expect(asymmetry).toBe(0.0);
      expect(Number.isFinite(asymmetry)).toBe(true);
    });
  });

  describe('Auto Low-Light Compensation Engine', () => {
    it('computes safe bounded gain for dim rooms while rejecting pitch black or over-bright scenes', () => {
      // Pitch black covered lens -> no gain (stays rejected)
      expect(FaceMeshEngine.computeTargetLightGain(5)).toBe(1.0);
      // Dim evening room (luma ~ 35) -> amplifies smoothly up to 3.0x target 105
      const dimGain = FaceMeshEngine.computeTargetLightGain(35);
      expect(dimGain).toBeCloseTo(3.0, 2);
      // Moderate indoor light (luma ~ 60) -> gentle 1.75x gain
      const modGain = FaceMeshEngine.computeTargetLightGain(60);
      expect(modGain).toBeCloseTo(1.75, 2);
      // Well-lit daytime (luma >= 85) -> neutral 1.0x gain
      expect(FaceMeshEngine.computeTargetLightGain(120)).toBe(1.0);
    });

    it('accepts arm-length portrait phone framing in validateMobilePortraitFraming while rejecting extreme edge clipping', () => {
      const portraitFace: any[] = [];
      for (let i = 0; i < 468; i++) {
        const frac = i / 468;
        portraitFace.push({
          x: 0.34 + frac * 0.32, // width 0.32
          y: 0.03 + frac * 0.35, // height 0.35 => area = 0.112 (>= 0.08), margin 0.03 (>= 0.015)
          z: 0.0,
        });
      }
      expect(FaceMeshEngine.validateMobilePortraitFraming(portraitFace).isTrackingValid).toBe(true);

      const clippedFace = portraitFace.map((p, idx) => (idx === 0 ? { x: 0.005, y: 0.2, z: 0 } : p));
      expect(FaceMeshEngine.validateMobilePortraitFraming(clippedFace).isTrackingValid).toBe(false);
    });

    it('isolates unsaturated crimson ring pixels in FingerEngine when LED flash creates a center white glare hotspot', () => {
      const engine = new FingerEngine();
      const pixelData = new Uint8ClampedArray(32 * 32 * 4);
      for (let i = 0; i < 32 * 32; i++) {
        const off = i * 4;
        if (i < 512) {
          // Half the sensor clipped bright white by rear LED hotspot
          pixelData[off] = 255;
          pixelData[off + 1] = 242;
          pixelData[off + 2] = 238;
          pixelData[off + 3] = 255;
        } else {
          // Outer crimson capillary tissue ring around glare
          pixelData[off] = 212;
          pixelData[off + 1] = 78;
          pixelData[off + 2] = 48;
          pixelData[off + 3] = 255;
        }
      }

      (engine as any).offscreenCanvas = { width: 32, height: 32 };
      (engine as any).offscreenCtx = {
        drawImage: () => {},
        getImageData: () => ({ data: pixelData }),
      };

      const res = engine.sampleFingerFrame({ videoWidth: 320, videoHeight: 240 } as any);
      expect(res.isFingerPlaced).toBe(true);
      expect(res.isOverexposedWhiteout).toBe(false);
      expect(res.rgb[0]).toBeGreaterThan(200);
      expect(res.rgb[1]).toBeLessThan(95);
    });

    it('accepts deep-red hemoglobin finger frames (R=155, G=42, B=18) without triggering LOW_LIGHT in TriageCoordinator', async () => {
      const engine = new FingerEngine();
      const pixelData = new Uint8ClampedArray(32 * 32 * 4);
      for (let i = 0; i < 32 * 32; i++) {
        const off = i * 4;
        pixelData[off] = 155;
        pixelData[off + 1] = 42;
        pixelData[off + 2] = 18;
        pixelData[off + 3] = 255;
      }

      (engine as any).offscreenCanvas = { width: 32, height: 32 };
      (engine as any).offscreenCtx = {
        drawImage: () => {},
        getImageData: () => ({ data: pixelData }),
      };

      const mockVideo = { videoWidth: 320, videoHeight: 240 } as HTMLVideoElement;
      const sample = engine.sampleFingerFrame(mockVideo);
      // BT.601 luma is ~73 (< 80), but red-weighted capillary luma must pass (>= 80)
      expect(sample.isFingerPlaced).toBe(true);
      expect(sample.luma).toBeGreaterThanOrEqual(80);

      const coordinator = new TriageCoordinator({
        scanDurationMs: 15000,
        calibrationDurationMs: 100,
        sampleRateHz: 30,
        minLumaThreshold: 80,
      });

      const diagnostics: Array<{ isAcceptable: boolean; reason?: string; luma: number }> = [];
      coordinator.onQualityDiagnostic = (d) => diagnostics.push(d);
      (coordinator as any).transitionTo('ACQUIRING');
      (coordinator as any).attachedVideoEl = mockVideo;
      (coordinator as any).isRunning = true;
      (coordinator as any).mode = 'finger';
      (coordinator as any).fingerEngine = engine;

      const originalPerf = globalThis.performance;
      let mockTime = 1000;
      (globalThis as any).performance = { now: () => mockTime };

      await (coordinator as any).processLoop();
      mockTime = 2700;
      await (coordinator as any).processLoop();

      expect(coordinator.getState()).toBe('ACQUIRING');
      expect(diagnostics.some((d) => d.reason === 'LOW_LIGHT')).toBe(false);

      coordinator.destroy();
      (globalThis as any).performance = originalPerf;
    });
  });

  describe('HRV & Rhythm Real Calculation', () => {
    it('computes real IBI stats (SDNN, RMSSD, CV) from steady 75 BPM sinus peaks', () => {
      const detector = new PeakDetector();
      const fs = 30;
      const freqHz = 75 / 60; // 1.25 Hz
      for (let i = 0; i < 300; i++) {
        const tsMs = (i / fs) * 1000;
        const val = Math.sin(2 * Math.PI * freqHz * (i / fs));
        detector.process(tsMs, val);
      }
      const stats = detector.getIbiStats();
      expect(stats.count).toBeGreaterThanOrEqual(4);
      expect(Math.abs(stats.meanIbiMs - 800)).toBeLessThan(15);
      expect(stats.coefficientOfVariation).toBeLessThan(0.05);
      expect(Number.isFinite(stats.rmssdMs)).toBe(true);
    });

    it('computes finite crestTimeMs, vascularTone, and coherenceScore from synthetic 75 BPM PPG morphology', () => {
      const fs = 30;
      const freqHz = 75 / 60; // 1.25 Hz (800 ms period)
      const detector = new PeakDetector();
      const samples: number[] = [];
      for (let i = 0; i < 300; i++) {
        const t = i / fs;
        const tsMs = t * 1000;
        // Realistic arterial PPG morphology: rapid systolic upstroke + dicrotic diastolic decay
        const val = Math.sin(2 * Math.PI * freqHz * t) + 0.45 * Math.sin(4 * Math.PI * freqHz * t);
        samples.push(val);
        detector.process(tsMs, val);
      }
      const stats = detector.getIbiStats();
      const morph = PulseMorphologyAnalyzer.analyze(samples, stats, fs);

      expect(morph.crestTimeMs).toBeDefined();
      expect(Number.isFinite(morph.crestTimeMs)).toBe(true);
      expect(morph.crestTimeMs!).toBeGreaterThan(80);
      expect(morph.crestTimeMs!).toBeLessThan(320);
      expect(['Supple', 'Normal', 'Stiff']).toContain(morph.vascularTone);
      expect(morph.coherenceScore).toBeDefined();
      expect(morph.coherenceScore!).toBeGreaterThanOrEqual(0);
      expect(morph.coherenceScore!).toBeLessThanOrEqual(100);
    });

    it('reports configured idle diagnostics accurately before stream acquisition', () => {
      const manager = new CameraStreamManager();
      const diag = manager.getDiagnostics();
      expect(diag.active).toBe(false);
      expect(diag.torchOn).toBe(false);
    });
  });
});
