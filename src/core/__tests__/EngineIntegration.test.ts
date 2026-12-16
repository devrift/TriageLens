import { describe, it, expect, vi } from 'vitest';
import { FingerEngine } from '../FingerEngine';
import { FaceMeshEngine } from '../FaceMeshEngine';
import { TriageCoordinator } from '../TriageCoordinator';
import { CameraStreamManager } from '../CameraStreamManager';
import { BiquadFilter, GreenRedDiff, PeakDetector, PulseMorphologyAnalyzer, SignalQualityIndex } from '../DSPFilters';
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
      expect(diag.facingMode).toBeNull();
    });
  });

  describe('CameraStreamManager Race Safety, Fallbacks, & EV Limits', () => {
    function createMockTrack(opts: {
      torch?: boolean;
      evMin?: number;
      evMax?: number;
      evStep?: number;
      deviceId?: string;
      width?: number;
      height?: number;
      frameRate?: number;
    } = {}) {
      const applied: any[] = [];
      let readyState: MediaStreamTrackState = 'live';
      const track: any = {
        kind: 'video',
        get readyState() {
          return readyState;
        },
        stop: vi.fn(() => {
          readyState = 'ended';
        }),
        getCapabilities: () => ({
          torch: opts.torch ?? false,
          exposureCompensation:
            opts.evMin !== undefined
              ? { min: opts.evMin, max: opts.evMax ?? 0, step: opts.evStep ?? 0.5 }
              : undefined,
        }),
        getSettings: () => ({
          deviceId: opts.deviceId ?? 'dev-default',
          width: opts.width ?? 640,
          height: opts.height ?? 480,
          frameRate: opts.frameRate ?? 30,
        }),
        applyConstraints: vi.fn(async (c: any) => {
          applied.push(c);
        }),
        _applied: applied,
      };
      return track;
    }

    function createMockStream(track: any): MediaStream {
      return {
        get active() {
          return track.readyState !== 'ended';
        },
        getTracks: () => [track],
        getVideoTracks: () => [track],
      } as unknown as MediaStream;
    }

    it('handles rapid face <-> finger switch without "stream request superseded" crash and disposes stale track', async () => {
      let resolveFace!: (s: MediaStream) => void;
      let resolveFinger!: (s: MediaStream) => void;
      const faceTrack = createMockTrack({ deviceId: 'front-1' });
      const fingerTrack = createMockTrack({ torch: true, evMin: -2, evMax: 2, evStep: 0.5, deviceId: 'back-main' });
      const faceStream = createMockStream(faceTrack);
      const fingerStream = createMockStream(fingerTrack);

      let callCount = 0;
      vi.stubGlobal('navigator', {
        mediaDevices: {
          getUserMedia: vi.fn(() => {
            callCount++;
            if (callCount === 1) {
              return new Promise<MediaStream>((res) => {
                resolveFace = res;
              });
            }
            return new Promise<MediaStream>((res) => {
              resolveFinger = res;
            });
          }),
        },
      });

      try {
        const manager = new CameraStreamManager();
        const videoEl = { srcObject: null, play: vi.fn(async () => {}) } as unknown as HTMLVideoElement;

        const facePromise = manager.startFaceStream(videoEl);
        const fingerPromise = manager.startFingerStream(videoEl);

        // Resolve face AFTER finger was already requested, then resolve finger
        resolveFace(faceStream);
        resolveFinger(fingerStream);

        const [res1, res2] = await Promise.all([facePromise, fingerPromise]);
        expect(faceTrack.stop).toHaveBeenCalled();
        expect(res1).toBe(fingerStream);
        expect(res2).toBe(fingerStream);
        expect(manager.getStream()).toBe(fingerStream);
        expect(manager.getDiagnostics().facingMode).toBe('environment');
        expect(manager.getDiagnostics().active).toBe(true);
        expect(manager.isTorchOn()).toBe(true);

        manager.stopStream(videoEl);
        expect(fingerTrack.stop).toHaveBeenCalled();
        expect(manager.getDiagnostics().active).toBe(false);
        expect(manager.getDiagnostics().facingMode).toBeNull();
      } finally {
        vi.unstubAllGlobals();
      }
    });

    it('falls back to ranked camera enumeration avoiding ultra-wide/macro rear lenses when facingMode fails', async () => {
      const rearMainTrack = createMockTrack({ torch: true, deviceId: 'cam-back-main', width: 320, height: 240 });
      const rearMainStream = createMockStream(rearMainTrack);
      const requestedDeviceIds: string[] = [];

      vi.stubGlobal('navigator', {
        mediaDevices: {
          enumerateDevices: vi.fn(async () => [
            { kind: 'videoinput', deviceId: 'cam-front', label: 'Front Selfie Camera' },
            { kind: 'videoinput', deviceId: 'cam-macro', label: 'Back Macro Camera' },
            { kind: 'videoinput', deviceId: 'cam-ultrawide', label: 'Rear Ultra-Wide 0.5x' },
            { kind: 'videoinput', deviceId: 'cam-back-main', label: 'Back Main Camera2 0' },
          ]),
          getUserMedia: vi.fn(async (constraints: any) => {
            const devId = constraints?.video?.deviceId?.exact;
            if (!devId) {
              const err = new Error('Overconstrained');
              err.name = 'OverconstrainedError';
              throw err;
            }
            requestedDeviceIds.push(devId);
            return rearMainStream;
          }),
        },
      });

      try {
        const manager = new CameraStreamManager();
        const videoEl = { srcObject: null, play: vi.fn(async () => {}) } as unknown as HTMLVideoElement;
        const stream = await manager.startFingerStream(videoEl);
        expect(stream).toBe(rearMainStream);
        expect(requestedDeviceIds[0]).toBe('cam-back-main');
      } finally {
        vi.unstubAllGlobals();
      }
    });

    it('snaps EV compensation to hardware step bounds and rejects ended tracks safely', async () => {
      const manager = new CameraStreamManager();
      const track = createMockTrack({ torch: true, evMin: -2.0, evMax: 2.0, evStep: 0.5 });
      const okFingerEv = await manager.applyFingerExposureControl(track, 0.38);
      expect(okFingerEv).toBe(true);
      const appliedEv = track._applied[0].advanced[0].exposureCompensation;
      expect(appliedEv).toBeLessThanOrEqual(0);
      expect(appliedEv).toBeGreaterThanOrEqual(-2.0);
      expect(Math.abs(appliedEv * 2 - Math.round(appliedEv * 2))).toBeLessThan(1e-6);

      track.stop();
      expect(await manager.applyTorchSafely(track, true)).toBe(false);
      expect(await manager.applyFingerExposureControl(track, 0.2)).toBe(false);
    });

    it('disposes late-resolving stream tracks when getUserMedia times out', async () => {
      vi.useFakeTimers();
      let resolveLate!: (s: MediaStream) => void;
      const lateTrack = createMockTrack();
      const lateStream = createMockStream(lateTrack);

      vi.stubGlobal('navigator', {
        mediaDevices: {
          getUserMedia: vi.fn(
            () =>
              new Promise<MediaStream>((res) => {
                resolveLate = res;
              })
          ),
        },
      });

      try {
        const manager = new CameraStreamManager();
        const p = (manager as any).getUserMediaWithTimeout({ video: true }, 1000);
        const caught = p.catch((e: any) => e);
        await vi.advanceTimersByTimeAsync(1005);
        const err = await caught;
        expect(err).toBeInstanceOf(CameraStreamError);

        // Late resolution must automatically stop tracks so hardware does not leak
        resolveLate(lateStream);
        await Promise.resolve();
        expect(lateTrack.stop).toHaveBeenCalled();
      } finally {
        vi.unstubAllGlobals();
        vi.useRealTimers();
      }
    });

    it('never attaches an ended track if rear-camera torch upgrade probe and restore both fail', async () => {
      const initialTrack = createMockTrack({ torch: false, deviceId: 'cam-back-ultrawide' });
      const initialStream = createMockStream(initialTrack);

      vi.stubGlobal('navigator', {
        mediaDevices: {
          enumerateDevices: vi.fn(async () => [
            { kind: 'videoinput', deviceId: 'cam-back-ultrawide', label: 'Back Ultra-Wide' },
            { kind: 'videoinput', deviceId: 'cam-back-main', label: 'Back Main Camera' },
          ]),
          getUserMedia: vi.fn(async (constraints: any) => {
            if (!constraints?.video?.deviceId && constraints?.video?.facingMode === 'environment' && initialTrack.readyState === 'live') {
              return initialStream;
            }
            throw new Error('ISP busy');
          }),
        },
      });

      try {
        const manager = new CameraStreamManager();
        const videoEl = { srcObject: null, play: vi.fn(async () => {}) } as unknown as HTMLVideoElement;
        await expect(manager.startFingerStream(videoEl)).rejects.toBeInstanceOf(CameraStreamError);
        expect(videoEl.srcObject).toBeNull();
        expect(manager.getDiagnostics().active).toBe(false);
      } finally {
        vi.unstubAllGlobals();
      }
    });
  });

  describe('FaceMeshEngine Lighting, Aspect Ratio, & Forehead ROI Hardening', () => {
    it('maintains FAST stroke asymmetry stability under 16:9 aspect ratio head roll', () => {
      // Build symmetric face in isotropic metric space, then map into 16:9 normalized coords
      const ar = 16 / 9;
      const rollRad = (22 * Math.PI) / 180; // 22 deg roll
      const rot = (x: number, y: number): { x: number; y: number; z: number } => {
        const rx = x * Math.cos(rollRad) - y * Math.sin(rollRad);
        const ry = x * Math.sin(rollRad) + y * Math.cos(rollRad);
        return { x: 0.5 + rx / ar, y: 0.5 + ry, z: 0 };
      };

      const landmarks: any[] = new Array(468).fill(null).map(() => ({ x: 0.5, y: 0.5, z: 0 }));
      landmarks[33] = rot(-0.12, -0.08);
      landmarks[263] = rot(0.12, -0.08);
      landmarks[168] = rot(0.0, -0.07);
      landmarks[152] = rot(0.0, 0.22);
      landmarks[61] = rot(-0.08, 0.11);
      landmarks[291] = rot(0.08, 0.11);

      const asym = FaceMeshEngine.calculateStrokeAsymmetry(landmarks, ar);
      expect(asym).toBeLessThan(0.01);

      // Introduce real unilateral mouth droop -> clearly detected
      landmarks[291] = rot(0.08, 0.16);
      const droopAsym = FaceMeshEngine.calculateStrokeAsymmetry(landmarks, ar);
      expect(droopAsym).toBeGreaterThan(0.15);
    });

    it('boosts dim forehead skin without clipping channels past 245 or destroying R/G/B ratios', () => {
      const engine = new FaceMeshEngine();
      // Dim warm skin where R is much brighter than G/B (R=115, G=50, B=35 => rawLuma ~ 67.7)
      const pixelData = new Uint8ClampedArray(64 * 64 * 4);
      for (let i = 0; i < 64 * 64; i++) {
        const off = i * 4;
        pixelData[off] = 115;
        pixelData[off + 1] = 50;
        pixelData[off + 2] = 35;
        pixelData[off + 3] = 255;
      }

      (engine as any).offscreenCanvas = { width: 64, height: 64 };
      (engine as any).offscreenCtx = {
        drawImage: () => {},
        getImageData: () => ({ data: pixelData }),
      };

      const res = engine.extractOpticalCenterForeheadRgb({ videoWidth: 640, videoHeight: 480 } as any, 640, 480);
      expect(res.isTrackingValid).toBe(true);
      expect(res.lowLightBoostActive).toBe(true);
      expect(res.foreheadRgb[0]).toBeLessThanOrEqual(245);
      // Preserves original R/G ratio (115/50 = 2.3) cleanly without clipping R flat at 255
      expect(res.foreheadRgb[0] / res.foreheadRgb[1]).toBeCloseTo(115 / 50, 2);
      // Fixed 64x64 canvas must NOT have resized to 640x480
      expect((engine as any).offscreenCanvas.width).toBe(64);
    });

    it('returns [0, 0, 0] safely when forehead landmarks lie off-screen', () => {
      const engine = new FaceMeshEngine();
      (engine as any).offscreenCanvas = { width: 64, height: 64 };
      (engine as any).offscreenCtx = {
        drawImage: vi.fn(),
        getImageData: vi.fn(),
      };
      const offscreenLandmarks: any[] = new Array(468).fill({ x: 0.5, y: -0.2, z: 0 });
      const rgb = engine.extractForeheadRgb({} as any, offscreenLandmarks, 640, 480);
      expect(rgb).toEqual([0, 0, 0]);
    });

    it('falls back to optical forehead tracking and disables hung MediaPipe send() after hang limit', async () => {
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date', 'performance'] });
      const engine = new FaceMeshEngine();
      const pixelData = new Uint8ClampedArray(64 * 64 * 4);
      for (let i = 0; i < 64 * 64; i++) {
        const off = i * 4;
        pixelData[off] = 175;
        pixelData[off + 1] = 120;
        pixelData[off + 2] = 95;
        pixelData[off + 3] = 255;
      }

      (engine as any).offscreenCanvas = { width: 64, height: 64 };
      (engine as any).offscreenCtx = {
        drawImage: () => {},
        getImageData: () => ({ data: pixelData }),
      };

      // Simulate MediaPipe that succeeded once and then hangs forever on send()
      (engine as any).isInitialized = true;
      (engine as any).isMediaPipeDisabled = false;
      (engine as any).hasSucceededOnce = true;
      (engine as any).faceMesh = {
        send: vi.fn(() => new Promise(() => {})),
        close: () => {},
      };

      const video = { readyState: 4, videoWidth: 640, videoHeight: 480 } as HTMLVideoElement;

      try {
        // Frame 1 times out at 350ms: no guessed skin patch while MediaPipe is still considered healthy
        const p1 = engine.processFrame(video);
        await vi.advanceTimersByTimeAsync(360);
        const r1 = await p1;
        expect(r1?.isTrackingValid).toBe(false);
        expect(r1?.hasLandmarks).toBe(false);

        // After > 1000ms elapsed with hung send(), MediaPipe is disabled and optical fallback takes over
        await vi.advanceTimersByTimeAsync(750);
        const r2 = await engine.processFrame(video);
        expect(r2?.isTrackingValid).toBe(true);
        expect(engine.getDiagnosticStatus().fallbackActive).toBe(true);
      } finally {
        vi.useRealTimers();
      }
    });
  });

  describe('FingerEngine Diverse Skin Tones, Glare Masking, & Continuity', () => {
    it('supports dark melanin / dim-torch finger frames without flattening green pulsatile signal', () => {
      const engine = new FingerEngine();
      const mkFrame = (r: number, g: number, b: number) => {
        const px = new Uint8ClampedArray(32 * 32 * 4);
        for (let i = 0; i < 32 * 32; i++) {
          const o = i * 4;
          px[o] = r;
          px[o + 1] = g;
          px[o + 2] = b;
          px[o + 3] = 255;
        }
        return px;
      };

      let activeData = mkFrame(48, 22, 12);
      (engine as any).offscreenCanvas = { width: 32, height: 32 };
      (engine as any).offscreenCtx = {
        drawImage: () => {},
        getImageData: () => ({ data: activeData }),
      };

      const s1 = engine.sampleFingerFrame({ videoWidth: 320, videoHeight: 240 } as any);
      expect(s1.isFingerPlaced).toBe(true);
      const val1 = s1.signalValue;

      // Green drops by 2 counts during systolic blood volume peak -> signalValue must increase smoothly
      activeData = mkFrame(48, 20, 12);
      const s2 = engine.sampleFingerFrame({ videoWidth: 320, videoHeight: 240 } as any);
      expect(s2.isFingerPlaced).toBe(true);
      expect(s2.signalValue).toBeGreaterThan(val1);
    });

    it('has zero DC step jump when green crosses 100 under bright LED flash', () => {
      const engine = new FingerEngine();
      const mkFrame = (r: number, g: number, b: number) => {
        const px = new Uint8ClampedArray(32 * 32 * 4);
        for (let i = 0; i < 32 * 32; i++) {
          const o = i * 4;
          px[o] = r;
          px[o + 1] = g;
          px[o + 2] = b;
          px[o + 3] = 255;
        }
        return px;
      };

      let activeData = mkFrame(210, 99, 60);
      (engine as any).offscreenCanvas = { width: 32, height: 32 };
      (engine as any).offscreenCtx = {
        drawImage: () => {},
        getImageData: () => ({ data: activeData }),
      };

      const below100 = engine.sampleFingerFrame({ videoWidth: 320, videoHeight: 240 } as any).signalValue;
      activeData = mkFrame(210, 101, 60);
      const above100 = engine.sampleFingerFrame({ videoWidth: 320, videoHeight: 240 } as any).signalValue;

      expect(Math.abs(below100 - above100)).toBeLessThan(0.02);
    });
  });

  describe('TriageCoordinator Epoch Timestamps, Async Races, Variable FPS, & Zero-Mock', () => {
    it('returns 0 (never hardcoded 16.0) for estimateRespirationRate on insufficient or flat signals', () => {
      const coordinator = new TriageCoordinator();
      expect(coordinator.estimateRespirationRate([1, 2, 3], 30)).toBe(0);
      expect(coordinator.estimateRespirationRate(new Array(300).fill(5.0), 30)).toBe(0);
    });

    it('cancels pending startScan cleanly when stopProcessing() is called before camera resolves', async () => {
      const coordinator = new TriageCoordinator();
      let resolveCam!: (s: MediaStream) => void;
      const track = { kind: 'video', readyState: 'live', stop: vi.fn(), getCapabilities: () => ({}) };
      const stream = { active: true, getTracks: () => [track], getVideoTracks: () => [track] } as unknown as MediaStream;

      vi.spyOn(coordinator.getCameraManager(), 'startFaceStream').mockImplementation(
        () =>
          new Promise<MediaStream>((res) => {
            resolveCam = res;
          })
      );

      const startP = coordinator.startScan('face', {} as HTMLVideoElement);
      expect(coordinator.getState()).toBe('STARTING');

      coordinator.stopProcessing();
      expect(coordinator.getState()).toBe('IDLE');

      resolveCam(stream);
      await startP;

      expect(coordinator.getState()).toBe('IDLE');
      expect(coordinator.isScanRunning()).toBe(false);
    });

    it('completes 15 FPS throttled finger scan with epoch-ms Date.now() timestamp and accurate 72 BPM HR', async () => {
      const coordinator = new TriageCoordinator({
        scanDurationMs: 12000,
        calibrationDurationMs: 1000,
        sampleRateHz: 30,
        minLumaThreshold: 80,
      });

      let completed: any = null;
      coordinator.onScanComplete = (t) => {
        completed = t;
      };

      const hrHz = 72 / 60; // 1.2 Hz
      const rrHz = 15 / 60; // 0.25 Hz
      const originalPerf = globalThis.performance;
      let mockTime = 1000;
      (globalThis as any).performance = { now: () => mockTime };

      try {
        (coordinator as any).attachedVideoEl = { videoWidth: 320, videoHeight: 240, readyState: 4 };
        (coordinator as any).isRunning = true;
        (coordinator as any).mode = 'finger';
        (coordinator as any).fingerEngine = {
          sampleFingerFrame: () => {
            const tSec = (mockTime - 1000) / 1000;
            const pulse = Math.sin(2 * Math.PI * hrHz * tSec) + 0.5 * Math.sin(2 * Math.PI * rrHz * tSec);
            const g = 55 - 2.5 * pulse;
            return {
              rgb: [195, g, 35],
              luma: 140,
              isFingerPlaced: true,
              isPlacementValid: true,
              signalValue: -(g / 195),
              timestamp: mockTime,
            };
          },
          reset: () => {},
          destroy: () => {},
        };

        (coordinator as any).transitionTo('CALIBRATING');

        // Simulate throttled 15 FPS (66.67ms steps) across calibration + 12s scan
        const dtMs = 1000 / 15;
        for (let i = 0; i < 210 && coordinator.getState() !== 'COMPLETE'; i++) {
          mockTime = 1000 + i * dtMs;
          await (coordinator as any).processLoop();
        }

        expect(coordinator.getState()).toBe('COMPLETE');
        expect(completed).not.toBeNull();
        expect(completed.timestamp).toBeGreaterThan(1_700_000_000_000);
        expect(Math.abs(completed.heartRateBpm - 72)).toBeLessThanOrEqual(2.5);
        expect(Math.abs(completed.respirationRateRpm - 15)).toBeLessThanOrEqual(2.0);
        expect(completed.hasFacialLandmarks).toBe(false);
      } finally {
        coordinator.destroy();
        (globalThis as any).performance = originalPerf;
      }
    });

    it('recovers from transient <1.5s finger slip and suppresses false POOR_SNR during 6-7s FFT fill settle', async () => {
      const coordinator = new TriageCoordinator({
        scanDurationMs: 15000,
        calibrationDurationMs: 100,
        sampleRateHz: 30,
        minLumaThreshold: 80,
      });

      const originalPerf = globalThis.performance;
      let mockTime = 1000;
      (globalThis as any).performance = { now: () => mockTime };

      try {
        (coordinator as any).transitionTo('ACQUIRING');
        (coordinator as any).attachedVideoEl = { videoWidth: 320, videoHeight: 240 };
        (coordinator as any).isRunning = true;
        (coordinator as any).mode = 'finger';

        let fingerOn = true;
        (coordinator as any).fingerEngine = {
          sampleFingerFrame: () =>
            fingerOn
              ? { rgb: [195, 55, 35], luma: 140, isFingerPlaced: true, isPlacementValid: true, signalValue: -0.28, timestamp: mockTime }
              : { rgb: [10, 10, 10], luma: 10, isFingerPlaced: false, isPlacementValid: false, signalValue: 0, timestamp: mockTime },
          reset: () => {},
          destroy: () => {},
        };

        // Simulate full FFT buffer transiently dipping to 0.08 SQI during first 1.2s of buffer fill
        (coordinator as any).sqiEngine = {
          isBufferFull: () => true,
          push: () => {},
          reset: () => {},
          evaluate: () => ({ sqi: 0.08, snrDb: -8, peakFreqHz: 1.2 }),
        };

        // Frame 1 at t=1000 sets sqiBufferFullSince=1000; transient low SQI < 1500ms must not abort
        await (coordinator as any).processLoop();
        mockTime = 2000;
        await (coordinator as any).processLoop();
        expect(coordinator.getState()).toBe('ACQUIRING');

        // Simulate 900ms partial finger slip (<1500ms watchdog), then recovery
        fingerOn = false;
        mockTime = 2100;
        await (coordinator as any).processLoop();
        mockTime = 3000;
        await (coordinator as any).processLoop();
        expect(coordinator.getState()).toBe('ACQUIRING');

        fingerOn = true;
        mockTime = 3100;
        await (coordinator as any).processLoop();
        expect(coordinator.getState()).toBe('ACQUIRING');
      } finally {
        coordinator.destroy();
        (globalThis as any).performance = originalPerf;
      }
    });

    it('emits reused zero-allocation face overlay landmarks in face mode and null on finger/stop', async () => {
      const engine = new FaceMeshEngine();
      const pixelData = new Uint8ClampedArray(64 * 64 * 4);
      for (let i = 0; i < 64 * 64; i++) {
        const off = i * 4;
        const px = i % 64;
        const py = Math.floor(i / 64);
        const dark =
          (py >= 18 && py <= 26 && px >= 12 && px <= 52) ||
          (py >= 42 && py <= 47 && px >= 20 && px <= 44);
        pixelData[off] = dark ? 92 : 175;
        pixelData[off + 1] = dark ? 66 : 120;
        pixelData[off + 2] = dark ? 54 : 95;
        pixelData[off + 3] = 255;
      }

      (engine as any).offscreenCanvas = { width: 64, height: 64 };
      (engine as any).offscreenCtx = {
        drawImage: () => {},
        getImageData: () => ({ data: pixelData }),
      };

      const makeLandmarks = (shiftX: number) =>
        new Array(468).fill(null).map((_, idx) => ({
          x: 0.2 + (idx / 468) * 0.5 + shiftX,
          y: 0.2 + (idx / 468) * 0.6,
          z: 0,
        }));

      let onResultsCb: ((res: any) => void) | null = null;
      let frameIdx = 0;
      (engine as any).isInitialized = true;
      (engine as any).isMediaPipeDisabled = false;
      (engine as any).faceMesh = {
        onResults: (cb: any) => {
          onResultsCb = cb;
        },
        send: vi.fn(async () => {
          const lm = makeLandmarks(frameIdx === 0 ? 0 : 0.01);
          frameIdx++;
          onResultsCb?.({ multiFaceLandmarks: [lm] });
        }),
        close: () => {},
      };
      // Wire callback since we mocked faceMesh after construction
      (engine as any).faceMesh.onResults((results: any) => {
        (engine as any).latestResults = results;
        (engine as any).hasSucceededOnce = true;
        if ((engine as any).resolveFramePromise) {
          const resolve = (engine as any).resolveFramePromise;
          (engine as any).resolveFramePromise = null;
          resolve(results);
        }
      });

      const video = { readyState: 4, videoWidth: 640, videoHeight: 480 } as HTMLVideoElement;
      const res1 = await engine.processFrame(video);
      const res2 = await engine.processFrame(video);

      expect(res1?.hasLandmarks).toBe(true);
      expect(res1?.landmarks).toBeDefined();
      expect(res1?.landmarks?.length).toBe(FaceMeshEngine.OVERLAY_LANDMARK_INDICES.length);
      // Same array reference reused across frames (zero per-frame heap allocation)
      expect(res2?.landmarks).toBe(res1?.landmarks);
      // Index 38 corresponds to right eye outer (landmark 33)
      const expectedX33 = 0.2 + (33 / 468) * 0.5 + 0.01;
      expect(res2?.landmarks?.[38].x).toBeCloseTo(expectedX33, 5);

      // Verify TriageCoordinator.onFaceLandmarks emits in face mode and clears with null in finger/stop
      const emitted: Array<Array<{ x: number; y: number }> | null> = [];
      const coordinator = new TriageCoordinator({}, {
        onFaceLandmarks: (lm) => emitted.push(lm),
      });

      (coordinator as any).attachedVideoEl = video;
      (coordinator as any).isRunning = true;
      (coordinator as any).mode = 'face';
      (coordinator as any).faceEngine = engine;
      (coordinator as any).transitionTo('ACQUIRING');

      await (coordinator as any).processLoop();
      expect(emitted.length).toBe(1);
      expect(emitted[0]?.length).toBe(FaceMeshEngine.OVERLAY_LANDMARK_INDICES.length);

      // Switching to finger mode emits null
      (coordinator as any).mode = 'finger';
      (coordinator as any).fingerEngine = {
        sampleFingerFrame: () => ({
          rgb: [195, 55, 35],
          luma: 140,
          isFingerPlaced: true,
          isPlacementValid: true,
          signalValue: -0.28,
          timestamp: 1000,
        }),
        reset: () => {},
        destroy: () => {},
      };
      await (coordinator as any).processLoop();
      expect(emitted[emitted.length - 1]).toBeNull();

      // Stopping processing emits null
      emitted.length = 0;
      coordinator.stopProcessing();
      expect(emitted).toEqual([null]);

      coordinator.destroy();
    });

    it('recovers cardiac rate via blue-free GreenRedDiff when dim/warm Blue channel is flooded with flicker', () => {
      const coordinator = new TriageCoordinator({ sampleRateHz: 30, scanDurationMs: 15000 });
      const fs = 30.0;
      const targetBpm = 78.0;
      const pulseFreq = targetBpm / 60.0;
      const grEngine = new GreenRedDiff();
      const biquad = BiquadFilter.createButterworthBandpass30Hz();
      const sqi = new SignalQualityIndex();
      const peak = new PeakDetector();

      // Simulate darker indoor skin (R=92, G=66, B=50) with heavy 0.80 Hz Blue-channel noise + clean G pulse
      for (let i = 0; i < 450; i++) {
        const t = i / fs;
        const pulse = Math.sin(2 * Math.PI * pulseFreq * t);
        const r = 92 + 0.1 * pulse;
        const g = 66 - 0.35 * pulse;
        const b = 50 + 4.5 * Math.sin(2 * Math.PI * 0.80 * t); // Severe Blue flicker
        const grVal = grEngine.process(r, g);
        const filtered = biquad.process(grVal);
        if (i >= 60) {
          sqi.push(filtered);
          peak.process(t * 1000, filtered);
        }
        (coordinator as any).processUniformSample(t * 1000, r, g, b);
      }

      const grEval = sqi.evaluate(fs);
      expect(grEval.sqi).toBeGreaterThan(0.75);
      expect(Math.abs(grEval.peakFreqHz * 60 - targetBpm)).toBeLessThan(2.0);
      expect(Math.abs(peak.getCurrentBpm() - targetBpm)).toBeLessThan(2.0);
      expect((coordinator as any).grSqiEngine.evaluate(fs).sqi).toBeGreaterThan(0.75);
      coordinator.destroy();
    });

    it('deduplicates redundant RAF polls sharing identical video.currentTime within 90ms window', async () => {
      const coordinator = new TriageCoordinator();
      const processSpy = vi.fn(async () => ({
        foreheadRgb: [160, 120, 100] as [number, number, number],
        rawForeheadRgb: [160, 120, 100] as [number, number, number],
        luma: 132,
        rawLuma: 132,
        asymmetryDelta: 0.02,
        isTrackingValid: true,
        motionDetected: false,
        hasLandmarks: false,
      }));
      const fakeVideo = { readyState: 4, videoWidth: 640, videoHeight: 480, currentTime: 1.25 } as HTMLVideoElement;

      (coordinator as any).attachedVideoEl = fakeVideo;
      (coordinator as any).isRunning = true;
      (coordinator as any).mode = 'face';
      (coordinator as any).faceEngine = {
        processFrame: processSpy,
        destroy: () => {},
      };
      (coordinator as any).transitionTo('ACQUIRING');

      await (coordinator as any).processLoop(); // processed (first frame at currentTime=1.25)
      await (coordinator as any).processLoop(); // skipped (duplicate currentTime=1.25 within 90ms)
      expect(processSpy).toHaveBeenCalledTimes(1);

      (fakeVideo as any).currentTime = 1.283;
      await (coordinator as any).processLoop(); // processed (new frame)
      expect(processSpy).toHaveBeenCalledTimes(2);

      coordinator.destroy();
    });

    it('isolates clean Forehead-Only channel when cheeks are corrupted by glasses/beard reflections', () => {
      const coordinator = new TriageCoordinator({ sampleRateHz: 30, scanDurationMs: 15000 });
      (coordinator as any).mode = 'face';
      (coordinator as any).transitionTo('ACQUIRING');
      const fs = 30.0;
      const targetBpm = 76.0;
      const fHr = targetBpm / 60.0;

      for (let i = 0; i < 450; i++) {
        const ts = (i / fs) * 1000;
        const t = i / fs;
        const pulse = Math.sin(2 * Math.PI * fHr * t);
        // Clean forehead skin at 76 BPM
        const fhR = 165 + 0.12 * pulse;
        const fhG = 122 - 0.42 * pulse;
        const fhB = 98 - 0.18 * pulse;
        // Corrupted cheeks (glasses/beard reflection oscillating strongly at 1.95 Hz)
        const noise = 3.2 * Math.sin(2 * Math.PI * 1.95 * t);
        const mergedR = fhR + noise;
        const mergedG = fhG + noise * 0.6;
        const mergedB = fhB + noise * 1.3;

        (coordinator as any).processUniformSample(ts, mergedR, mergedG, mergedB);
        (coordinator as any).processForeheadUniformSample(ts, fhR, fhG, fhB);
      }

      const best = (coordinator as any).evaluateChannelCapture(
        (coordinator as any).acquiredFhPosSamples,
        (coordinator as any).fhSqiEngine,
        (coordinator as any).fhPeakDetector,
        (coordinator as any).acquiredFhPosLiveBpms
      );
      expect(best.finalSqi).toBeGreaterThan(0.75);
      expect(Math.abs(best.finalBpm - targetBpm)).toBeLessThan(2.0);

      let completedTelemetry: any = null;
      coordinator.onScanComplete = (tel) => { completedTelemetry = tel; };
      (coordinator as any).finalizeAnalysis();
      expect(completedTelemetry).not.toBeNull();
      expect(Math.abs(completedTelemetry.heartRateBpm - targetBpm)).toBeLessThan(2.0);
      expect(completedTelemetry.sqiScore).toBeGreaterThan(0.75);

      coordinator.destroy();
    });
  });
});
