/**
 * TriageLens TriageCoordinator
 * 
 * Central state machine and event emitter orchestrating:
 *   - Camera hardware stream lifecycle
 *   - Frame resampling onto uniform 30 Hz grid
 *   - FaceMesh rPPG & FAST stroke geometry OR Finger contact PPG
 *   - Real-time biquad filtering, peak detection, and SQI diagnostics
 *   - 15-second scan state machine: IDLE -> STARTING -> CALIBRATING -> ACQUIRING -> ANALYZING -> COMPLETE / FAILED
 *   - Respiration rate extraction via low-frequency envelope spectral analysis
 *   - Full zero-leakage resource disposal
 */

import {
  CoordinatorConfig,
  LightingCondition,
  LiveTelemetrySnapshot,
  PulseRhythmStatus,
  QualityDiagnostic,
  ScanMode,
  StressLevel,
  TriageState,
  VitalsTelemetry,
} from '../types/triage';
import { CameraStreamManager } from './CameraStreamManager';
import { analyzeWithVitalLens, VitalLensCloudResult } from '../services/vitalLensCloud';
import { FaceMeshEngine } from './FaceMeshEngine';
import { FingerEngine } from './FingerEngine';
import {
  BiquadCascade,
  BiquadFilter,
  fuseHeartRateEstimates,
  GreenRedDiff,
  ChrominanceRppg,
  PeakDetector,
  PlaneOrthogonalToSkin,
  PulseMorphologyAnalyzer,
  SignalQualityIndex,
  UniformRgbResampler,
} from './DSPFilters';

export interface TriageCoordinatorCallbacks {
  onStateChange?: (state: TriageState) => void;
  onWaveformSample?: (sample: number, timestamp: number) => void;
  onQualityDiagnostic?: (diagnostic: QualityDiagnostic) => void;
  onLiveTelemetry?: (snapshot: LiveTelemetrySnapshot) => void;
  onFaceLandmarks?: (
    landmarks: Array<{ x: number; y: number }> | null,
    nerveOverlay?: import('../types/triage').NerveZoneOverlay[] | null
  ) => void;
  onScanComplete?: (telemetry: VitalsTelemetry) => void;
  onError?: (error: Error) => void;
}

export class TriageCoordinator {
  public static readonly DEFAULT_CONFIG: CoordinatorConfig = {
    scanDurationMs: 15000,
    calibrationDurationMs: 2000,
    sampleRateHz: 30,
    sqiThreshold: 0.65,
    asymmetryAlertThreshold: 0.12,
    minLumaThreshold: 80,
    autoLowLightBoost: true,
  };

  private readonly config: CoordinatorConfig;
  private state: TriageState = 'IDLE';
  private mode: ScanMode = 'face';

  // Hardware and processing engines
  private cameraManager: CameraStreamManager;
  private faceEngine: FaceMeshEngine | null = null;
  private fingerEngine: FingerEngine | null = null;

  // DSP pipeline components (Multi-ROI POS + Blue-free GR + Forehead-isolated POS/GR backups)
  private rgbResampler: UniformRgbResampler;
  private fhRgbResampler: UniformRgbResampler;
  private posEngine: PlaneOrthogonalToSkin;
  private biquadCascade: BiquadCascade;
  private peakDetector: PeakDetector;
  private sqiEngine: SignalQualityIndex;
  private grEngine: GreenRedDiff;
  private grBiquadCascade: BiquadCascade;
  private grPeakDetector: PeakDetector;
  private grSqiEngine: SignalQualityIndex;
  private chromEngine: ChrominanceRppg;
  private chromBiquadCascade: BiquadCascade;
  private chromPeakDetector: PeakDetector;
  private chromSqiEngine: SignalQualityIndex;
  private fhPosEngine: PlaneOrthogonalToSkin;
  private fhBiquadCascade: BiquadCascade;
  private fhPeakDetector: PeakDetector;
  private fhSqiEngine: SignalQualityIndex;
  private fhGrEngine: GreenRedDiff;
  private fhGrBiquadCascade: BiquadCascade;
  private fhGrPeakDetector: PeakDetector;
  private fhGrSqiEngine: SignalQualityIndex;

  // Animation frame loop & timings
  private animFrameId: number | null = null;
  private animFrameIsTimeout: boolean = false;
  private isRunning: boolean = false;
  private isDestroyed: boolean = false;
  private scanSessionId: number = 0;
  private stateStartTime: number = 0;
  private lastQualityFailureTimestamp: number = 0;
  private calibrationInvalidSince: number = 0;
  private lastLiveTelemetryEmitTime: number = 0;
  private attachedVideoEl: HTMLVideoElement | null = null;
  private cameraResolution: { width: number; height: number } = { width: 640, height: 480 };

  // Buffers for final analysis
  private readonly acquiredSamples: number[] = [];
  private readonly acquiredRawSamples: number[] = [];
  private readonly acquiredLiveBpms: number[] = [];
  private readonly acquiredGrSamples: number[] = [];
  private readonly acquiredGrLiveBpms: number[] = [];
  private readonly acquiredChromSamples: number[] = [];
  private readonly acquiredChromLiveBpms: number[] = [];
  private readonly acquiredFhPosSamples: number[] = [];
  private readonly acquiredFhPosLiveBpms: number[] = [];
  private readonly acquiredFhGrSamples: number[] = [];
  private readonly acquiredFhGrLiveBpms: number[] = [];
  private readonly asymmetryScores: number[] = [];
  private hasDetectedFaceLandmarks: boolean = false;
  private latestRawSample: number = 0;
  private latestFilteredSample: number = 0;
  private latestGrFilteredSample: number = 0;
  private latestChromFilteredSample: number = 0;
  private latestFhPosFilteredSample: number = 0;
  private latestFhGrFilteredSample: number = 0;
  private activeFaceChannelId: 'pos' | 'gr' | 'chrom' | 'fh-pos' | 'fh-gr' = 'pos';
  private hasAttemptedWhiteoutReduce: boolean = false;
  private hasDisabledTorchForWhiteout: boolean = false;
  private hasLockedCameraAe: boolean = false;
  private lastExposureAdjustTime: number = 0;
  private whiteoutStartTimestamp: number = 0;
  private lastTorchActionTime: number = 0;
  private lastHardwareAdjustTime: number = 0;
  private sqiBufferFullSince: number = 0;
  private uniformSampleCount: number = 0;
  private lastEvaluatedSampleCount: number = -1;
  private lastSqiEvalTime: number = 0;
  private lastProcessedVideoTime: number = -1;
  private lastNewVideoFrameWallTime: number = 0;
  private cachedSqiEval: { sqi: number; snrDb: number; peakFreqHz: number; flickerDetected?: boolean } = {
    sqi: 0.0,
    snrDb: -99.0,
    peakFreqHz: 0.0,
    flickerDetected: false,
  };
  private cachedGrSqiEval: { sqi: number; snrDb: number; peakFreqHz: number; flickerDetected?: boolean } = {
    sqi: 0.0,
    snrDb: -99.0,
    peakFreqHz: 0.0,
    flickerDetected: false,
  };
  private cachedChromSqiEval: { sqi: number; snrDb: number; peakFreqHz: number; flickerDetected?: boolean } = {
    sqi: 0.0,
    snrDb: -99.0,
    peakFreqHz: 0.0,
    flickerDetected: false,
  };
  private cachedFhPosSqiEval: { sqi: number; snrDb: number; peakFreqHz: number; flickerDetected?: boolean } = {
    sqi: 0.0,
    snrDb: -99.0,
    peakFreqHz: 0.0,
    flickerDetected: false,
  };
  private cachedFhGrSqiEval: { sqi: number; snrDb: number; peakFreqHz: number; flickerDetected?: boolean } = {
    sqi: 0.0,
    snrDb: -99.0,
    peakFreqHz: 0.0,
    flickerDetected: false,
  };
  private lastLightingCondition: LightingCondition = 'OPTIMAL';
  private lastLightingHint: string = 'Lighting even & well-exposed';
  private autoLowLightBoost: boolean = true;

  // Optional VitalLens cloud mode (off by default, user supplies own API key)
  private vitalLensEnabled: boolean = false;
  private vitalLensApiKey: string = '';
  private cloudFrames: Uint8Array[] = [];
  private cloudFrameTimes: number[] = [];
  private cloudCanvas: HTMLCanvasElement | null = null;
  private cloudCtx: CanvasRenderingContext2D | null = null;

  // Callbacks
  public onStateChange: ((state: TriageState) => void) | null = null;
  public onWaveformSample: ((sample: number, timestamp: number) => void) | null = null;
  public onQualityDiagnostic: ((diagnostic: QualityDiagnostic) => void) | null = null;
  public onLiveTelemetry: ((snapshot: LiveTelemetrySnapshot) => void) | null = null;
  public onFaceLandmarks:
    | ((
        landmarks: Array<{ x: number; y: number }> | null,
        nerveOverlay?: import('../types/triage').NerveZoneOverlay[] | null
      ) => void)
    | null = null;
  public onScanComplete: ((telemetry: VitalsTelemetry) => void) | null = null;
  public onError: ((error: Error) => void) | null = null;

  constructor(config?: Partial<CoordinatorConfig>, callbacks?: TriageCoordinatorCallbacks) {
    this.config = { ...TriageCoordinator.DEFAULT_CONFIG, ...config };
    this.autoLowLightBoost = this.config.autoLowLightBoost ?? true;

    this.cameraManager = new CameraStreamManager();
    this.rgbResampler = new UniformRgbResampler(this.config.sampleRateHz);
    this.fhRgbResampler = new UniformRgbResampler(this.config.sampleRateHz);
    this.posEngine = new PlaneOrthogonalToSkin();
    this.biquadCascade = BiquadFilter.createButterworthBandpass30Hz();
    this.peakDetector = new PeakDetector();
    this.sqiEngine = new SignalQualityIndex();
    this.grEngine = new GreenRedDiff();
    this.grBiquadCascade = BiquadFilter.createButterworthBandpass30Hz();
    this.grPeakDetector = new PeakDetector();
    this.grSqiEngine = new SignalQualityIndex();
    this.chromEngine = new ChrominanceRppg();
    this.chromBiquadCascade = BiquadFilter.createButterworthBandpass30Hz();
    this.chromPeakDetector = new PeakDetector();
    this.chromSqiEngine = new SignalQualityIndex();
    this.fhPosEngine = new PlaneOrthogonalToSkin();
    this.fhBiquadCascade = BiquadFilter.createButterworthBandpass30Hz();
    this.fhPeakDetector = new PeakDetector();
    this.fhSqiEngine = new SignalQualityIndex();
    this.fhGrEngine = new GreenRedDiff();
    this.fhGrBiquadCascade = BiquadFilter.createButterworthBandpass30Hz();
    this.fhGrPeakDetector = new PeakDetector();
    this.fhGrSqiEngine = new SignalQualityIndex();

    if (callbacks) {
      this.onStateChange = callbacks.onStateChange ?? null;
      this.onWaveformSample = callbacks.onWaveformSample ?? null;
      this.onQualityDiagnostic = callbacks.onQualityDiagnostic ?? null;
      this.onLiveTelemetry = callbacks.onLiveTelemetry ?? null;
      this.onFaceLandmarks = callbacks.onFaceLandmarks ?? null;
      this.onScanComplete = callbacks.onScanComplete ?? null;
      this.onError = callbacks.onError ?? null;
    }
  }

  public getState(): TriageState {
    return this.state;
  }

  public getMode(): ScanMode {
    return this.mode;
  }

  public isScanRunning(): boolean {
    return this.isRunning;
  }

  public getConfig(): CoordinatorConfig {
    return this.config;
  }

  public getCameraManager(): CameraStreamManager {
    return this.cameraManager;
  }

  public getFaceEngineStatus(): { initialized: boolean; mediaPipeActive: boolean; fallbackActive: boolean } {
    return this.faceEngine
      ? this.faceEngine.getDiagnosticStatus()
      : { initialized: false, mediaPipeActive: false, fallbackActive: false };
  }

  public setCameraResolution(width: number, height: number): void {
    this.cameraResolution = { width, height };
  }

  public getCameraResolution(): { width: number; height: number } {
    return this.cameraResolution;
  }

  public setAutoLowLightBoost(enabled: boolean): void {
    this.autoLowLightBoost = enabled;
    if (this.faceEngine) {
      this.faceEngine.setAutoLowLightCompensation(enabled);
    }
  }

  public isAutoLowLightBoostEnabled(): boolean {
    return this.autoLowLightBoost;
  }

  /**
   * Enable or disable the optional VitalLens cloud model for face scans.
   * When enabled with a key, 40x40 pixelated face+chest frames are uploaded at scan end.
   */
  public setVitalLensCloud(enabled: boolean, apiKey: string): void {
    this.vitalLensEnabled = Boolean(enabled);
    this.vitalLensApiKey = (apiKey || '').trim();
    if (!this.vitalLensEnabled) {
      this.cloudFrames.length = 0;
      this.cloudFrameTimes.length = 0;
    }
  }

  public setCallbacks(callbacks: TriageCoordinatorCallbacks): void {
    if (callbacks.onStateChange !== undefined) this.onStateChange = callbacks.onStateChange;
    if (callbacks.onWaveformSample !== undefined) this.onWaveformSample = callbacks.onWaveformSample;
    if (callbacks.onQualityDiagnostic !== undefined) this.onQualityDiagnostic = callbacks.onQualityDiagnostic;
    if (callbacks.onLiveTelemetry !== undefined) this.onLiveTelemetry = callbacks.onLiveTelemetry;
    if (callbacks.onFaceLandmarks !== undefined) this.onFaceLandmarks = callbacks.onFaceLandmarks;
    if (callbacks.onScanComplete !== undefined) this.onScanComplete = callbacks.onScanComplete;
    if (callbacks.onError !== undefined) this.onError = callbacks.onError;
  }

  private transitionTo(newState: TriageState): void {
    if (this.state === newState) return;
    this.state = newState;
    this.stateStartTime = typeof performance !== 'undefined' ? performance.now() : Date.now();
    this.onStateChange?.(newState);
  }

  /**
   * Start a clinical vital signs acquisition session.
   */
  public async startScan(mode: ScanMode, videoEl: HTMLVideoElement): Promise<void> {
    if (this.isDestroyed) {
      return;
    }

    const sessionId = ++this.scanSessionId;
    if (this.isRunning || this.state === 'STARTING') {
      this.stopProcessingInternal(false);
    }

    this.mode = mode;
    this.attachedVideoEl = videoEl;
    this.resetDsp();
    this.transitionTo('STARTING');

    try {
      if (mode === 'face') {
        if (!this.faceEngine) {
          this.faceEngine = new FaceMeshEngine();
        }
        this.faceEngine.setAutoLowLightCompensation(this.autoLowLightBoost);
        await this.cameraManager.startFaceStream(videoEl, this.cameraResolution);
      } else {
        if (!this.fingerEngine) {
          this.fingerEngine = new FingerEngine();
        }
        this.fingerEngine.reset();
        const fingerRes = this.cameraResolution.width <= 320
          ? this.cameraResolution
          : { width: 320, height: 240 };
        await this.cameraManager.startFingerStream(videoEl, fingerRes);
      }

      // Abort silently if stopProcessing(), destroy(), or a newer startScan() superseded us
      if (this.isDestroyed || sessionId !== this.scanSessionId) {
        return;
      }

      this.isRunning = true;
      // Camera stream is now live; advance out of STARTING immediately so UI never stalls on "Starting Camera..."
      this.transitionTo('CALIBRATING');
      this.scheduleNextFrame();
    } catch (err: any) {
      if (this.isDestroyed || sessionId !== this.scanSessionId) {
        return;
      }
      this.transitionTo('FAILED');
      this.stopProcessingInternal(false);
      this.onError?.(err instanceof Error ? err : new Error(String(err)));
    }
  }

  private resetDsp(): void {
    this.rgbResampler.reset();
    this.fhRgbResampler.reset();
    this.posEngine.reset();
    this.biquadCascade.reset();
    this.peakDetector.reset();
    this.sqiEngine.reset();
    this.grEngine.reset();
    this.grBiquadCascade.reset();
    this.grPeakDetector.reset();
    this.grSqiEngine.reset();
    this.chromEngine.reset();
    this.chromBiquadCascade.reset();
    this.chromPeakDetector.reset();
    this.chromSqiEngine.reset();
    this.fhPosEngine.reset();
    this.fhBiquadCascade.reset();
    this.fhPeakDetector.reset();
    this.fhSqiEngine.reset();
    this.fhGrEngine.reset();
    this.fhGrBiquadCascade.reset();
    this.fhGrPeakDetector.reset();
    this.fhGrSqiEngine.reset();
    this.fingerEngine?.reset?.();
    this.acquiredSamples.length = 0;
    this.acquiredRawSamples.length = 0;
    this.acquiredLiveBpms.length = 0;
    this.acquiredGrSamples.length = 0;
    this.acquiredGrLiveBpms.length = 0;
    this.acquiredChromSamples.length = 0;
    this.acquiredChromLiveBpms.length = 0;
    this.acquiredFhPosSamples.length = 0;
    this.acquiredFhPosLiveBpms.length = 0;
    this.acquiredFhGrSamples.length = 0;
    this.acquiredFhGrLiveBpms.length = 0;
    this.asymmetryScores.length = 0;
    this.hasDetectedFaceLandmarks = false;
    this.latestRawSample = 0;
    this.latestFilteredSample = 0;
    this.latestGrFilteredSample = 0;
    this.latestChromFilteredSample = 0;
    this.latestFhPosFilteredSample = 0;
    this.latestFhGrFilteredSample = 0;
    this.activeFaceChannelId = 'pos';
    this.cloudFrames.length = 0;
    this.cloudFrameTimes.length = 0;
    this.cachedChromSqiEval = { sqi: 0.0, snrDb: -99.0, peakFreqHz: 0.0, flickerDetected: false };
    this.lastQualityFailureTimestamp = 0;
    this.calibrationInvalidSince = 0;
    this.lastLiveTelemetryEmitTime = 0;
    this.hasAttemptedWhiteoutReduce = false;
    this.hasDisabledTorchForWhiteout = false;
    this.hasLockedCameraAe = false;
    this.lastExposureAdjustTime = 0;
    this.whiteoutStartTimestamp = 0;
    this.lastTorchActionTime = 0;
    this.lastHardwareAdjustTime = 0;
    this.sqiBufferFullSince = 0;
    this.uniformSampleCount = 0;
    this.lastEvaluatedSampleCount = -1;
    this.lastSqiEvalTime = 0;
    this.lastProcessedVideoTime = -1;
    this.lastNewVideoFrameWallTime = 0;
    this.cachedSqiEval = { sqi: 0.0, snrDb: -99.0, peakFreqHz: 0.0, flickerDetected: false };
    this.cachedGrSqiEval = { sqi: 0.0, snrDb: -99.0, peakFreqHz: 0.0, flickerDetected: false };
    this.cachedFhPosSqiEval = { sqi: 0.0, snrDb: -99.0, peakFreqHz: 0.0, flickerDetected: false };
    this.cachedFhGrSqiEval = { sqi: 0.0, snrDb: -99.0, peakFreqHz: 0.0, flickerDetected: false };
    this.lastLightingCondition = 'OPTIMAL';
    this.lastLightingHint = 'Lighting even & well-exposed';
  }

  private scheduleNextFrame(): void {
    if (!this.isRunning || this.isDestroyed) return;

    if (typeof requestAnimationFrame !== 'undefined') {
      this.animFrameIsTimeout = false;
      this.animFrameId = requestAnimationFrame(() => this.processLoop());
    } else {
      // Node / test environment fallback
      this.animFrameIsTimeout = true;
      this.animFrameId = setTimeout(() => this.processLoop(), 1000 / this.config.sampleRateHz) as any;
    }
  }

  private async processLoop(): Promise<void> {
    if (!this.isRunning || this.isDestroyed || !this.attachedVideoEl) {
      return;
    }

    const sessionId = this.scanSessionId;
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const videoEl = this.attachedVideoEl;

    // Deduplicate redundant 60-120 Hz RAF polling over 15-30 FPS camera hardware
    // (with 90 ms failsafe so frozen static test mocks never stall)
    if (
      typeof videoEl.currentTime === 'number' &&
      videoEl.currentTime > 0 &&
      (videoEl.readyState ?? 2) >= 2 &&
      videoEl.currentTime === this.lastProcessedVideoTime &&
      this.lastNewVideoFrameWallTime > 0 &&
      now - this.lastNewVideoFrameWallTime < 90
    ) {
      this.scheduleNextFrame();
      return;
    }
    if (typeof videoEl.currentTime === 'number' && videoEl.currentTime > 0) {
      this.lastProcessedVideoTime = videoEl.currentTime;
      this.lastNewVideoFrameWallTime = now;
    }

    let r = 0;
    let g = 0;
    let b = 0;
    let signalR = 0;
    let signalG = 0;
    let signalB = 0;
    let foreheadR = 0;
    let foreheadG = 0;
    let foreheadB = 0;
    let hasForeheadSubRoi = false;
    let sampleTimestamp = now;
    let isTrackingOrPlacementValid = false;
    let strokeAsymmetry = 0.0;
    let frameHasLandmarks = false;
    let lowLightBoostActive = false;
    let lightGain = 1.0;
    let unboostedLuma = 0;
    let trackingHint: string | undefined = undefined;

    try {
      if (this.mode === 'face') {
        if (this.faceEngine) {
          const faceResult = await this.faceEngine.processFrame(this.attachedVideoEl);
          if (!this.isRunning || this.isDestroyed || sessionId !== this.scanSessionId || !this.attachedVideoEl) {
            return;
          }
          if (faceResult?.trackingHint) {
            trackingHint = faceResult.trackingHint;
          }
          if (faceResult && faceResult.hasLandmarks && faceResult.landmarks) {
            this.onFaceLandmarks?.(faceResult.landmarks, faceResult.nerveOverlay ?? null);
          } else {
            this.onFaceLandmarks?.(null);
          }
          const faceEngineStatus = this.faceEngine.getDiagnosticStatus?.();
          const needsMesh = Boolean(faceEngineStatus?.mediaPipeActive);
          const meshLocked = !needsMesh || Boolean(faceResult?.hasLandmarks);
          if (faceResult && faceResult.isTrackingValid && !meshLocked) {
            trackingHint = trackingHint ?? 'No face found — point the camera at your face in even light';
          }
          if (faceResult && faceResult.isTrackingValid && meshLocked) {
            r = faceResult.foreheadRgb[0];
            g = faceResult.foreheadRgb[1];
            b = faceResult.foreheadRgb[2];
            lightGain = faceResult.lightGain ?? 1.0;
            const rawRgb =
              faceResult.rawForeheadRgb ??
              (lightGain > 1.01 ? [r / lightGain, g / lightGain, b / lightGain] : [r, g, b]);
            signalR = rawRgb[0];
            signalG = rawRgb[1];
            signalB = rawRgb[2];
            if (faceResult.foreheadOnlyRgb) {
              foreheadR = faceResult.foreheadOnlyRgb[0];
              foreheadG = faceResult.foreheadOnlyRgb[1];
              foreheadB = faceResult.foreheadOnlyRgb[2];
              hasForeheadSubRoi = foreheadR > 0 || foreheadG > 0 || foreheadB > 0;
            }
            if (typeof faceResult.capturedAtMs === 'number' && Number.isFinite(faceResult.capturedAtMs)) {
              sampleTimestamp = faceResult.capturedAtMs;
            } else {
              sampleTimestamp = typeof performance !== 'undefined' ? performance.now() : now;
            }
            strokeAsymmetry = faceResult.asymmetryDelta;
            isTrackingOrPlacementValid = true;
            frameHasLandmarks = Boolean(faceResult.hasLandmarks);
            lowLightBoostActive = Boolean(faceResult.lowLightBoostActive);
            unboostedLuma = faceResult.rawLuma ?? (0.299 * signalR + 0.587 * signalG + 0.114 * signalB);
            if (faceResult.lightingCondition) {
              this.lastLightingCondition = faceResult.lightingCondition;
            }
            if (faceResult.lightingHint) {
              this.lastLightingHint = faceResult.lightingHint;
            }
            if (frameHasLandmarks) {
              this.hasDetectedFaceLandmarks = true;
              if (this.state === 'ACQUIRING' && this.vitalLensEnabled && this.vitalLensApiKey) {
                const lastCloudTs =
                  this.cloudFrameTimes.length > 0
                    ? this.cloudFrameTimes[this.cloudFrameTimes.length - 1]
                    : -Infinity;
                if (sampleTimestamp - lastCloudTs >= 30) {
                  const cloudFrame = this.captureCloudFrame(videoEl, faceResult.landmarks);
                  if (cloudFrame) {
                    this.cloudFrames.push(cloudFrame);
                    this.cloudFrameTimes.push(sampleTimestamp);
                  }
                }
              }
            }
          }
        }
      } else {
        this.onFaceLandmarks?.(null);
        if (this.fingerEngine) {
          const fingerResult = this.fingerEngine.sampleFingerFrame(this.attachedVideoEl);
          r = fingerResult.rgb[0];
          g = fingerResult.rgb[1];
          b = fingerResult.rgb[2];
          signalR = r;
          signalG = g;
          signalB = b;
          unboostedLuma = fingerResult.luma;
          isTrackingOrPlacementValid = fingerResult.isFingerPlaced;

          // Recover gently if phone flash blows out sensor white; auto-restore torch only when safe
          if (fingerResult.isOverexposedWhiteout && r > 240 && g > 215) {
            if (!this.hasAttemptedWhiteoutReduce) {
              this.hasAttemptedWhiteoutReduce = true;
              this.lastHardwareAdjustTime = now;
              this.cameraManager.reduceExposureForWhiteout().catch(() => {});
            }
            if (this.whiteoutStartTimestamp === 0) {
              this.whiteoutStartTimestamp = now;
            } else if (
              now - this.whiteoutStartTimestamp > 1400 &&
              this.cameraManager.isTorchOn() &&
              now - this.lastTorchActionTime > 1500
            ) {
              this.lastTorchActionTime = now;
              this.lastHardwareAdjustTime = now;
              this.hasDisabledTorchForWhiteout = true;
              this.cameraManager.setTorch(false).catch(() => {});
              this.whiteoutStartTimestamp = 0;
            }
          } else {
            this.whiteoutStartTimestamp = 0;
            if (
              !this.hasDisabledTorchForWhiteout &&
              unboostedLuma < 45 &&
              !this.cameraManager.isTorchOn() &&
              this.cameraManager.isTorchSupported() &&
              now - this.lastTorchActionTime > 1500
            ) {
              this.lastTorchActionTime = now;
              this.lastHardwareAdjustTime = now;
              this.cameraManager.setTorch(true).catch(() => {});
              this.cameraManager.restoreNeutralExposure().catch(() => {});
            }
          }
        }
      }

      // Compute effective luma: for red-transilluminated Finger PPG (hemoglobin absorbs green),
      // use red-weighted capillary luminance so valid red fingers are never rejected by BT.601 green weighting.
      const bt601Luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const effectiveLuma =
        this.mode === 'finger' && isTrackingOrPlacementValid
          ? Math.max(bt601Luma, unboostedLuma, r * 0.72)
          : bt601Luma;
      const rawLuma = unboostedLuma > 0 ? unboostedLuma : effectiveLuma;

      // Closed-loop hardware exposure adjustment ONLY when truly too dark (<48) or clipped (>240)
      if (
        this.mode === 'face' &&
        this.autoLowLightBoost &&
        isTrackingOrPlacementValid &&
        (rawLuma < 48 || rawLuma > 240) &&
        now - this.lastExposureAdjustTime >= 1100
      ) {
        this.lastExposureAdjustTime = now;
        this.lastHardwareAdjustTime = now;
        this.cameraManager.adjustAdaptiveExposure(rawLuma).catch(() => {});
      }

      const insufficientLuminance = effectiveLuma < this.config.minLumaThreshold;
      const motionArtifactDetected = this.mode === 'face' && !isTrackingOrPlacementValid;
      const fingerContactLost = this.mode === 'finger' && !isTrackingOrPlacementValid;

      // Resample and process valid frames BEFORE updating SQI cache so diagnostics reflect newest samples
      if (isTrackingOrPlacementValid) {
        if (this.mode === 'face' && frameHasLandmarks) {
          this.asymmetryScores.push(strokeAsymmetry);
        }

        // Phase-synchronized resampling of unscaled optical R/G/B stream onto uniform 30 Hz grid
        // using exact pixel capture timestamp (eliminates WASM dispatch latency jitter).
        this.rgbResampler.push(sampleTimestamp, signalR, signalG, signalB, (uTs, uR, uG, uB) => {
          this.processUniformSample(uTs, uR, uG, uB);
        });
        if (this.mode === 'face' && hasForeheadSubRoi) {
          this.fhRgbResampler.push(sampleTimestamp, foreheadR, foreheadG, foreheadB, (uTs, uR, uG, uB) => {
            this.processForeheadUniformSample(uTs, uR, uG, uB);
          });
        }
      }

      // Evaluate SQI across parallel channels when buffer is populated
      const isBufferFull = this.sqiEngine.isBufferFull();
      if (isBufferFull && this.sqiBufferFullSince === 0) {
        this.sqiBufferFullSince = now;
      }
      if (
        this.uniformSampleCount !== this.lastEvaluatedSampleCount ||
        (isBufferFull && now - this.lastSqiEvalTime >= 150)
      ) {
        this.cachedSqiEval = this.sqiEngine.evaluate(this.config.sampleRateHz);
        if (this.mode === 'face') {
          this.cachedGrSqiEval = this.grSqiEngine.evaluate(this.config.sampleRateHz);
          this.cachedChromSqiEval = this.chromSqiEngine.evaluate(this.config.sampleRateHz);
          if (this.fhSqiEngine.isBufferFull()) {
            this.cachedFhPosSqiEval = this.fhSqiEngine.evaluate(this.config.sampleRateHz);
            this.cachedFhGrSqiEval = this.fhGrSqiEngine.evaluate(this.config.sampleRateHz);
          }
        }
        this.lastEvaluatedSampleCount = this.uniformSampleCount;
        this.lastSqiEvalTime = now;
      }
      const { channelId: bestChanId, sqiResult } = this.selectActiveLiveChannel();
      this.activeFaceChannelId = bestChanId;

      // Guard ~6-7s FFT transition and hardware EV/torch settling against false POOR_SNR aborts
      const liveAbortSqiFloor = Math.max(0.14, Math.min(this.config.sqiThreshold * 0.32, 0.21));
      const sqiSettled =
        this.sqiBufferFullSince > 0 &&
        now - this.sqiBufferFullSince >= 1500 &&
        now - this.lastHardwareAdjustTime >= 2000;
      const spectralNoiseHigh = isBufferFull && sqiSettled && sqiResult.sqi < liveAbortSqiFloor;

      let failureReason: import('../types/triage').FailureReason | undefined = undefined;
      if (fingerContactLost) {
        failureReason = 'FINGER_OFF';
      } else if (motionArtifactDetected) {
        failureReason = 'MOTION_ARTIFACT';
      } else if (insufficientLuminance) {
        failureReason = 'LOW_LIGHT';
      } else if (spectralNoiseHigh) {
        failureReason = 'POOR_SNR';
      }

      const isAcceptable = failureReason === undefined;

      const effectiveLightingCondition: LightingCondition =
        this.mode === 'face' && sqiResult.flickerDetected && this.lastLightingCondition === 'OPTIMAL'
          ? 'FLICKER_OR_NOISE'
          : this.lastLightingCondition;
      const effectiveLightingHint: string =
        effectiveLightingCondition === 'FLICKER_OR_NOISE'
          ? 'Light flicker detected — step away from flickering LED/TV light'
          : this.lastLightingHint;
      this.lastLightingCondition = effectiveLightingCondition;
      this.lastLightingHint = effectiveLightingHint;

      const diagnostic: QualityDiagnostic = {
        isAcceptable,
        reason: failureReason,
        luma: effectiveLuma,
        rawLuma,
        lowLightBoostActive,
        lightGain,
        motionArtifactDetected,
        insufficientLuminance,
        fingerContactLost,
        spectralNoiseHigh,
        lightingCondition: this.mode === 'face' ? effectiveLightingCondition : undefined,
        lightingHint: this.mode === 'face' ? effectiveLightingHint : undefined,
        trackingHint: this.mode === 'face' ? trackingHint : undefined,
      };

      this.onQualityDiagnostic?.(diagnostic);

      // Quality watchdog: continuous failure exceeding configured timeout (default 1500ms, 4000ms in mobile UI)
      const abortTimeoutMs = this.config.qualityFailureTimeoutMs ?? 1500;
      if (!isAcceptable) {
        if (this.lastQualityFailureTimestamp === 0) {
          this.lastQualityFailureTimestamp = now;
        } else if (now - this.lastQualityFailureTimestamp > abortTimeoutMs) {
          if (this.state === 'ACQUIRING') {
            // Persistent quality degradation during acquisition triggers failure
            this.transitionTo('FAILED');
            this.stopProcessing();
            this.onError?.(new Error(`${failureReason ?? 'POOR_SNR'}: Signal quality deteriorated continuously for over ${Math.round(abortTimeoutMs / 100) / 10}s`));
            return;
          }
        }
      } else {
        this.lastQualityFailureTimestamp = 0;
      }

      // State Machine Transitions
      if (this.state === 'STARTING') {
        if (isAcceptable) {
          this.transitionTo('CALIBRATING');
        }
      } else if (this.state === 'CALIBRATING') {
        if (!isAcceptable) {
          // Hold calibration countdown until valid face/finger lock is achieved.
          // A brief single-frame miss (under 350 ms) does not restart the countdown.
          if (this.calibrationInvalidSince === 0) this.calibrationInvalidSince = now;
          if (now - this.calibrationInvalidSince >= 350) {
            this.stateStartTime = now;
          }
        } else {
          this.calibrationInvalidSince = 0;
          // Lock white balance early during calibration so any camera HAL transient settles BEFORE ACQUIRING starts
          if (this.mode === 'face' && !this.hasLockedCameraAe && now - this.stateStartTime >= 500) {
            this.hasLockedCameraAe = true;
            this.lastHardwareAdjustTime = now;
            this.cameraManager.stabilizeCameraExposureAndWb().catch(() => {});
          }
          if (now - this.stateStartTime >= this.config.calibrationDurationMs) {
            // Burn-in period (default 2s) completed with valid optical lock:
            // clear calibration filter-settle IBIs while preserving warm filter/POS state
            this.peakDetector.resetIbiHistory();
            this.grPeakDetector.resetIbiHistory();
            this.chromPeakDetector.resetIbiHistory();
            this.fhPeakDetector.resetIbiHistory();
            this.fhGrPeakDetector.resetIbiHistory();
            this.transitionTo('ACQUIRING');
          }
        }
      } else if (this.state === 'ACQUIRING') {
        if (now - this.stateStartTime >= this.config.scanDurationMs) {
          this.transitionTo('ANALYZING');
          this.finalizeAnalysis();
          return;
        }
      }

      // Emit real intermediate live telemetry ONLY during ACQUIRING when signal is acceptable
      if (
        this.state === 'ACQUIRING' &&
        isAcceptable &&
        this.onLiveTelemetry &&
        now - this.lastLiveTelemetryEmitTime >= 300
      ) {
        this.lastLiveTelemetryEmitTime = now;
        this.emitLiveTelemetrySnapshot(rawLuma, sqiResult);
      }
    } catch (err: any) {
      this.transitionTo('FAILED');
      this.stopProcessing();
      this.onError?.(err instanceof Error ? err : new Error(String(err)));
      return;
    }

    this.scheduleNextFrame();
  }

  private computeRhythmAndStress(detector: PeakDetector = this.peakDetector): {
    pulseRhythm: PulseRhythmStatus | null;
    stressLevel: StressLevel | null;
    hrvRmssdMs: number | null;
  } {
    const ibiStats = detector.getIbiStats();
    if (ibiStats.count < 3) {
      return { pulseRhythm: null, stressLevel: null, hrvRmssdMs: null };
    }
    const pulseRhythm: PulseRhythmStatus = ibiStats.coefficientOfVariation <= 0.14 ? 'Regular' : 'Irregular';
    const stressLevel: StressLevel =
      ibiStats.rmssdMs >= 42 ? 'Low' : ibiStats.rmssdMs >= 22 ? 'Moderate' : 'Elevated';

    return {
      pulseRhythm,
      stressLevel,
      hrvRmssdMs: Math.round(ibiStats.rmssdMs * 10) / 10,
    };
  }

  private selectActiveLiveChannel(): {
    channelId: 'pos' | 'gr' | 'chrom' | 'fh-pos' | 'fh-gr';
    sqiResult: { sqi: number; snrDb: number; peakFreqHz: number; flickerDetected?: boolean };
  } {
    if (this.mode !== 'face') {
      return { channelId: 'pos', sqiResult: this.cachedSqiEval };
    }
    let bestId: 'pos' | 'gr' | 'chrom' | 'fh-pos' | 'fh-gr' = 'pos';
    let bestEval = this.cachedSqiEval;

    if (this.grSqiEngine.isBufferFull() && this.cachedGrSqiEval.sqi > bestEval.sqi + 0.03) {
      bestId = 'gr';
      bestEval = this.cachedGrSqiEval;
    }
    if (this.chromSqiEngine.isBufferFull() && this.cachedChromSqiEval.sqi > bestEval.sqi + 0.03) {
      bestId = 'chrom';
      bestEval = this.cachedChromSqiEval;
    }
    if (this.fhSqiEngine.isBufferFull() && this.cachedFhPosSqiEval.sqi > bestEval.sqi + 0.04) {
      bestId = 'fh-pos';
      bestEval = this.cachedFhPosSqiEval;
    }
    if (this.fhGrSqiEngine.isBufferFull() && this.cachedFhGrSqiEval.sqi > bestEval.sqi + 0.04) {
      bestId = 'fh-gr';
      bestEval = this.cachedFhGrSqiEval;
    }
    return { channelId: bestId, sqiResult: bestEval };
  }

  private getChannelEngines(channelId: 'pos' | 'gr' | 'chrom' | 'fh-pos' | 'fh-gr'): {
    peak: PeakDetector;
    sqi: SignalQualityIndex;
    latestFiltered: number;
  } {
    switch (channelId) {
      case 'gr':
        return { peak: this.grPeakDetector, sqi: this.grSqiEngine, latestFiltered: this.latestGrFilteredSample };
      case 'chrom':
        return { peak: this.chromPeakDetector, sqi: this.chromSqiEngine, latestFiltered: this.latestChromFilteredSample };
      case 'fh-pos':
        return { peak: this.fhPeakDetector, sqi: this.fhSqiEngine, latestFiltered: this.latestFhPosFilteredSample };
      case 'fh-gr':
        return { peak: this.fhGrPeakDetector, sqi: this.fhGrSqiEngine, latestFiltered: this.latestFhGrFilteredSample };
      default:
        return { peak: this.peakDetector, sqi: this.sqiEngine, latestFiltered: this.latestFilteredSample };
    }
  }

  private emitLiveTelemetrySnapshot(
    rawLuma: number,
    sqiEval: { sqi: number; snrDb: number; peakFreqHz: number }
  ): void {
    const { peak: activeDetector, sqi: activeSqiEngine } = this.getChannelEngines(this.activeFaceChannelId);
    const peakBpm = activeDetector.getCurrentBpm();
    const fftBpm = sqiEval.peakFreqHz * 60.0;
    const ibiStats = activeDetector.getIbiStats();
    let liveBpm: number | null = null;

    if (activeSqiEngine.isBufferFull()) {
      const fused = fuseHeartRateEstimates(peakBpm, fftBpm, sqiEval.sqi, ibiStats);
      if (fused > 0) {
        liveBpm = Math.round(fused * 10) / 10;
      }
    } else if (
      peakBpm >= 42.0 &&
      peakBpm <= 190.0 &&
      ibiStats.count >= 2 &&
      ibiStats.coefficientOfVariation <= 0.18
    ) {
      liveBpm = Math.round(peakBpm * 10) / 10;
    }

    // Gate live values on signal quality so noisy frames never show as real vitals.
    const bufferFull = activeSqiEngine.isBufferFull();
    const liveSqiMin = this.mode === 'face' ? 0.34 : 0.18;
    const liveSnrMin = this.mode === 'face' ? -2.0 : -6.0;
    const isSignalTooNoisy =
      bufferFull && (sqiEval.sqi < liveSqiMin || sqiEval.snrDb < liveSnrMin);
    if (isSignalTooNoisy) {
      liveBpm = null;
    }
    if (liveBpm !== null && (liveBpm < 40 || liveBpm > 190)) {
      liveBpm = null;
    }

    const estRr =
      liveBpm !== null && this.acquiredRawSamples.length >= 90
        ? this.estimateRespirationRate(this.acquiredRawSamples, this.config.sampleRateHz)
        : 0;
    const liveRr = estRr > 0 ? Math.round(estRr * 10) / 10 : null;

    let liveAsym: number | null = null;
    if (this.mode === 'face' && this.hasDetectedFaceLandmarks && this.asymmetryScores.length > 0) {
      const sorted = [...this.asymmetryScores].sort((a, b) => a - b);
      const mid = Math.floor(sorted.length / 2);
      const med = sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
      liveAsym = Math.round(med * 1000) / 1000;
    }

    const rhythm = liveBpm !== null
      ? this.computeRhythmAndStress(activeDetector)
      : { pulseRhythm: null, stressLevel: null, hrvRmssdMs: null };

    this.onLiveTelemetry?.({
      heartRateBpm: liveBpm,
      respirationRateRpm: liveRr,
      strokeAsymmetryDelta: liveAsym,
      sqiScore: bufferFull ? Math.round(sqiEval.sqi * 1000) / 1000 : null,
      pulseRhythm: rhythm.pulseRhythm,
      stressLevel: rhythm.stressLevel,
      hrvRmssdMs: rhythm.hrvRmssdMs,
      luma: rawLuma,
      isQualityAcceptable: true,
      lightingCondition: this.mode === 'face' ? this.lastLightingCondition : undefined,
      lightingHint: this.mode === 'face' ? this.lastLightingHint : undefined,
    });
  }

  private pushSubChannelSample(
    timestamp: number,
    rawPulse: number,
    biquad: BiquadCascade,
    sqi: SignalQualityIndex,
    peakDetector: PeakDetector,
    acquired: number[],
    liveBpms: number[]
  ): number {
    const filtered = biquad.process(rawPulse);
    sqi.push(filtered);
    const detected = peakDetector.process(timestamp, filtered);
    if (this.state === 'ACQUIRING') {
      acquired.push(filtered);
      if (detected && detected.bpm >= 38.0 && detected.bpm <= 210.0) {
        const stats = peakDetector.getIbiStats();
        if (stats.count >= 4 && stats.coefficientOfVariation <= 0.16) {
          liveBpms.push(detected.bpm);
        }
      }
    }
    return filtered;
  }

  private processForeheadUniformSample(timestamp: number, r: number, g: number, b: number): void {
    const fhPosPulse = this.fhPosEngine.process(r, g, b);
    this.latestFhPosFilteredSample = this.pushSubChannelSample(
      timestamp,
      fhPosPulse,
      this.fhBiquadCascade,
      this.fhSqiEngine,
      this.fhPeakDetector,
      this.acquiredFhPosSamples,
      this.acquiredFhPosLiveBpms
    );

    const fhGrPulse = this.fhGrEngine.process(r, g);
    this.latestFhGrFilteredSample = this.pushSubChannelSample(
      timestamp,
      fhGrPulse,
      this.fhGrBiquadCascade,
      this.fhGrSqiEngine,
      this.fhGrPeakDetector,
      this.acquiredFhGrSamples,
      this.acquiredFhGrLiveBpms
    );
  }

  /**
   * Process a single uniform 30.0 Hz RGB sample through the DSP chain.
   */
  private processUniformSample(timestamp: number, r: number, g: number, b: number): void {
    let pulse = 0.0;
    let grPulse = 0.0;
    let chromPulse = 0.0;
    if (this.mode === 'face') {
      pulse = this.posEngine.process(r, g, b);
      grPulse = this.grEngine.process(r, g);
      chromPulse = this.chromEngine.process(r, g, b);
    } else {
      // Adaptive unclipped channel selection for real phone flash PPG:
      // avoid dark-floored green (<10) or clipped red (>=248) destroying pulse SNR.
      if (g >= 10.0 && r < 248.0) {
        pulse = -(g / (r + 1e-4));
      } else if (g >= 10.0) {
        pulse = -(g / 255.0);
      } else {
        pulse = -(r / 255.0);
      }
    }

    this.uniformSampleCount++;
    this.latestRawSample = pulse;
    const filtered = this.pushSubChannelSample(
      timestamp,
      pulse,
      this.biquadCascade,
      this.sqiEngine,
      this.peakDetector,
      this.acquiredSamples,
      this.acquiredLiveBpms
    );
    this.latestFilteredSample = filtered;

    if (this.mode === 'face') {
      this.latestGrFilteredSample = this.pushSubChannelSample(
        timestamp,
        grPulse,
        this.grBiquadCascade,
        this.grSqiEngine,
        this.grPeakDetector,
        this.acquiredGrSamples,
        this.acquiredGrLiveBpms
      );
      this.latestChromFilteredSample = this.pushSubChannelSample(
        timestamp,
        chromPulse,
        this.chromBiquadCascade,
        this.chromSqiEngine,
        this.chromPeakDetector,
        this.acquiredChromSamples,
        this.acquiredChromLiveBpms
      );
    }

    if (this.state === 'ACQUIRING') {
      if (this.mode === 'face') {
        const sumRgb = r + g + b;
        // Gain-invariant chromatic green baseline preserves 0.12-0.55 Hz breathing without 1.5s mean subtraction
        const normGreenResp = sumRgb > 15.0 ? -(g / sumRgb) : 0.0;
        this.acquiredRawSamples.push(normGreenResp);
      } else {
        this.acquiredRawSamples.push(pulse);
      }
    }

    const displaySample = this.mode === 'face'
      ? this.getChannelEngines(this.activeFaceChannelId).latestFiltered
      : filtered;
    this.onWaveformSample?.(displaySample, timestamp);
  }

  private evaluateChannelCapture(
    samples: number[],
    sqiEngine: SignalQualityIndex,
    peakDetector: PeakDetector,
    liveBpms: number[]
  ): {
    finalBpm: number;
    finalSqi: number;
    snrDb: number;
    ibiStats: ReturnType<PeakDetector['getIbiStats']>;
    peakDetector: PeakDetector;
    samples: number[];
  } {
    let sqiEval = sqiEngine.evaluate(this.config.sampleRateHz);
    let bestWindowStart = 0;
    let usedBestWindow = false;
    if (samples.length >= 256) {
      // Scan overlapping 8.5s windows across the capture so localized blinks/AE shifts
      // never corrupt either the spectral estimate OR the IBI peak detector.
      const windowSqi = new SignalQualityIndex();
      const maxOffset = samples.length - 256;
      const step = Math.max(24, Math.floor(maxOffset / 6));
      for (let start = 0; start <= maxOffset; start += step) {
        windowSqi.reset();
        for (let i = start; i < start + 256; i++) {
          windowSqi.push(samples[i]);
        }
        const winEval = windowSqi.evaluate(this.config.sampleRateHz);
        if (winEval.sqi > sqiEval.sqi) {
          sqiEval = winEval;
          bestWindowStart = start;
          usedBestWindow = true;
        }
      }
    }

    let activePeakDetector = peakDetector;
    if (usedBestWindow) {
      const winPeak = new PeakDetector();
      const dtMs = 1000.0 / this.config.sampleRateHz;
      for (let i = bestWindowStart; i < bestWindowStart + 256; i++) {
        winPeak.process(i * dtMs, samples[i]);
      }
      if (winPeak.getIbiStats().count >= 3 && winPeak.getCurrentBpm() > 0) {
        activePeakDetector = winPeak;
      }
    }

    const peakBpm = activePeakDetector.getCurrentBpm();
    const fftBpm = sqiEval.peakFreqHz * 60.0;
    const ibiStats = activePeakDetector.getIbiStats();

    let finalSqi = sqiEval.sqi;
    if (
      finalSqi >= 0.24 &&
      peakBpm >= 38.0 &&
      fftBpm >= 38.0 &&
      Math.abs(peakBpm - fftBpm) <= 6.0 &&
      ibiStats.count >= 4 &&
      ibiStats.coefficientOfVariation <= 0.20
    ) {
      const rhythmConfidence = 0.50 + Math.max(0, 1 - ibiStats.coefficientOfVariation * 4.0) * 0.24;
      finalSqi = Math.max(finalSqi, rhythmConfidence);
    }

    let finalBpm = sqiEngine.isBufferFull()
      ? fuseHeartRateEstimates(peakBpm, fftBpm, sqiEval.sqi, ibiStats)
      : (peakBpm >= 30.0 && peakBpm <= 240.0 ? peakBpm : 0.0);

    if (liveBpms.length >= 4 && finalSqi < 0.62) {
      const sortedLive = [...liveBpms].sort((a, b) => a - b);
      const midIdx = Math.floor(sortedLive.length / 2);
      const liveConsensusBpm =
        sortedLive.length % 2 === 0
          ? 0.5 * (sortedLive[midIdx - 1] + sortedLive[midIdx])
          : sortedLive[midIdx];
      if (liveConsensusBpm >= 38.0 && Math.abs(finalBpm - liveConsensusBpm) > 12.0) {
        finalBpm = liveConsensusBpm;
      }
    }

    return {
      finalBpm,
      finalSqi,
      snrDb: sqiEval.snrDb,
      ibiStats,
      peakDetector: activePeakDetector,
      samples,
    };
  }

  /**
   * Finalize clinical telemetry analysis upon completion of acquisition window.
   */
  private finalizeAnalysis(): void {
    let best = this.evaluateChannelCapture(
      this.acquiredSamples,
      this.sqiEngine,
      this.peakDetector,
      this.acquiredLiveBpms
    );

    if (this.mode === 'face') {
      const backups: Array<{
        margin: number;
        samples: number[];
        sqi: SignalQualityIndex;
        peak: PeakDetector;
        live: number[];
      }> = [
        { margin: 0.03, samples: this.acquiredGrSamples, sqi: this.grSqiEngine, peak: this.grPeakDetector, live: this.acquiredGrLiveBpms },
        { margin: 0.03, samples: this.acquiredChromSamples, sqi: this.chromSqiEngine, peak: this.chromPeakDetector, live: this.acquiredChromLiveBpms },
        { margin: 0.04, samples: this.acquiredFhPosSamples, sqi: this.fhSqiEngine, peak: this.fhPeakDetector, live: this.acquiredFhPosLiveBpms },
        { margin: 0.04, samples: this.acquiredFhGrSamples, sqi: this.fhGrSqiEngine, peak: this.fhGrPeakDetector, live: this.acquiredFhGrLiveBpms },
      ];
      const candidates = [best];
      for (const b of backups) {
        if (b.samples.length < 90) continue;
        const cand = this.evaluateChannelCapture(b.samples, b.sqi, b.peak, b.live);
        candidates.push(cand);
        if (cand.finalBpm > 0 && (best.finalBpm <= 0 || cand.finalSqi > best.finalSqi + b.margin)) {
          best = cand;
        }
      }

      // Multi-channel consensus voting: if >=2 channels agree within +-4 BPM, prefer their SQI^2-weighted mean
      const validCands = candidates.filter((c) => c.finalBpm >= 42 && c.finalBpm <= 190 && c.finalSqi >= 0.24);
      if (validCands.length >= 2) {
        let bestClusterScore = -1;
        let bestClusterBpm = best.finalBpm;
        for (const anchor of validCands) {
          let wSum = 0;
          let bSum = 0;
          let count = 0;
          for (const other of validCands) {
            if (Math.abs(other.finalBpm - anchor.finalBpm) <= 4.0) {
              const w = other.finalSqi * other.finalSqi;
              wSum += w;
              bSum += w * other.finalBpm;
              count++;
            }
          }
          if (count >= 2 && wSum > bestClusterScore) {
            bestClusterScore = wSum;
            bestClusterBpm = bSum / wSum;
          }
        }
        if (bestClusterScore > 0) {
          best = { ...best, finalBpm: bestClusterBpm };
        }
      }
    }

    let finalBpm = best.finalBpm;
    const finalSqi = best.finalSqi;

    // Never emit synthetic/noisy cardiac or respiratory vitals when acquisition is invalid or too short
    const minFinalSqi = Math.max(0.18, Math.min(0.28, this.config.sqiThreshold * 0.40));
    const isSignalInvalid =
      best.samples.length < 90 ||
      (this.sqiEngine.isBufferFull() && (finalSqi < minFinalSqi || best.snrDb < -6.0));
    if (isSignalInvalid) {
      finalBpm = 0.0;
    }

    // Estimate respiration rate using quadratic-detrended RIIV + cardiac RIAV envelope fallback
    let respirationRateRpm = 0.0;
    if (finalBpm > 0) {
      respirationRateRpm = this.estimateRespirationRate(this.acquiredRawSamples, this.config.sampleRateHz);
      // If camera AE drift pulled raw RIIV below 10.5 RPM, verify against cardiac pulse amplitude envelope (RIAV)
      if (respirationRateRpm < 10.5 && best.samples.length >= 150) {
        const win = Math.max(5, Math.round(this.config.sampleRateHz * 0.9));
        const env: number[] = new Array(best.samples.length);
        let runSum = 0;
        for (let i = 0; i < best.samples.length; i++) {
          runSum += Math.abs(best.samples[i]);
          if (i >= win) runSum -= Math.abs(best.samples[i - win]);
          env[i] = runSum / Math.min(i + 1, win);
        }
        const envRr = this.estimateRespirationRate(env, this.config.sampleRateHz);
        if (envRr >= 11.0 && envRr <= 28.0) {
          respirationRateRpm = envRr;
        }
      }
    }

    // Compute stroke asymmetry (strictly zero when no facial landmarks were detected)
    let finalAsymmetry = 0.0;
    if (this.mode === 'face' && this.hasDetectedFaceLandmarks && this.asymmetryScores.length > 0) {
      const sorted = [...this.asymmetryScores].sort((a, b) => a - b);
      const mid = Math.floor(sorted.length / 2);
      finalAsymmetry = sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
    }

    const { pulseRhythm, stressLevel, hrvRmssdMs } = finalBpm > 0
      ? this.computeRhythmAndStress(best.peakDetector)
      : { pulseRhythm: null, stressLevel: null, hrvRmssdMs: null };
    const morphology = finalBpm > 0
      ? PulseMorphologyAnalyzer.analyze(
          best.samples,
          best.ibiStats,
          this.config.sampleRateHz
        )
      : { crestTimeMs: undefined, vascularTone: 'N/A' as const, coherenceScore: undefined };

    const activeFiltered = best.samples.length > 0
      ? best.samples[best.samples.length - 1]
      : this.latestFilteredSample;

    const telemetry: VitalsTelemetry = {
      timestamp: Date.now(),
      heartRateBpm: Math.round(finalBpm * 10) / 10,
      respirationRateRpm: Math.round(respirationRateRpm * 10) / 10,
      strokeAsymmetryDelta: Math.round(finalAsymmetry * 1000) / 1000,
      sqiScore: Math.round(finalSqi * 1000) / 1000,
      rawWaveformSample: this.latestRawSample,
      filteredWaveformSample: activeFiltered,
      snrDb: Math.round(best.snrDb * 10) / 10,
      pulseRhythm: pulseRhythm ?? 'N/A',
      stressLevel: stressLevel ?? 'N/A',
      hrvRmssdMs: hrvRmssdMs ?? undefined,
      crestTimeMs: morphology.crestTimeMs,
      vascularTone: morphology.vascularTone,
      coherenceScore: morphology.coherenceScore,
      hasFacialLandmarks: this.hasDetectedFaceLandmarks,
      lightingCondition: this.mode === 'face' ? this.lastLightingCondition : undefined,
      lightingHint: this.mode === 'face' ? this.lastLightingHint : undefined,
    };

    if (
      this.mode === 'face' &&
      this.vitalLensEnabled &&
      this.vitalLensApiKey &&
      this.cloudFrames.length >= 16
    ) {
      void this.finalizeWithVitalLens(telemetry, this.scanSessionId);
      return;
    }

    this.emitComplete(telemetry);
  }

  private emitComplete(telemetry: VitalsTelemetry): void {
    this.transitionTo('COMPLETE');
    this.stopProcessing();
    this.onScanComplete?.(telemetry);
  }

  /**
   * Crop a 40x40 face+upper-chest RGB24 frame from the raw camera frame.
   * Landmarks are normalized to the unmirrored video frame.
   */
  private captureCloudFrame(
    videoEl: HTMLVideoElement,
    landmarks: Array<{ x: number; y: number }> | null | undefined
  ): Uint8Array | null {
    if (typeof document === 'undefined' || !landmarks || landmarks.length < 36) return null;
    const vw = videoEl.videoWidth || this.cameraResolution.width;
    const vh = videoEl.videoHeight || this.cameraResolution.height;
    if (!vw || !vh) return null;

    let minX = 1.0;
    let maxX = 0.0;
    let minY = 1.0;
    let maxY = 0.0;
    for (let i = 0; i < 36; i++) {
      const p = landmarks[i];
      if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) continue;
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
    const faceW = maxX - minX;
    const faceH = maxY - minY;
    if (!(faceW > 0.04) || !(faceH > 0.04)) return null;

    if (!this.cloudCanvas) {
      this.cloudCanvas = document.createElement('canvas');
      this.cloudCanvas.width = 40;
      this.cloudCanvas.height = 40;
      this.cloudCtx = this.cloudCanvas.getContext('2d', { willReadFrequently: true });
    }
    if (!this.cloudCtx) return null;

    // VitalLens expects face plus upper chest, roughly square.
    const centerX = (minX + maxX) / 2;
    const cropW = Math.min(1.0, Math.max(faceW * 1.9, faceH * 1.5));
    const cropH = Math.min(1.0, Math.max(faceH * 2.6, cropW));
    let sx = Math.round((centerX - cropW / 2) * vw);
    let sy = Math.round((minY - faceH * 0.08) * vh);
    let sw = Math.round(cropW * vw);
    let sh = Math.round(cropH * vh);
    sx = Math.max(0, Math.min(vw - 2, sx));
    sy = Math.max(0, Math.min(vh - 2, sy));
    sw = Math.max(2, Math.min(vw - sx, sw));
    sh = Math.max(2, Math.min(vh - sy, sh));

    try {
      this.cloudCtx.drawImage(videoEl, sx, sy, sw, sh, 0, 0, 40, 40);
      const img = this.cloudCtx.getImageData(0, 0, 40, 40);
      const out = new Uint8Array(40 * 40 * 3);
      for (let i = 0, j = 0; i < img.data.length; i += 4) {
        out[j++] = img.data[i];
        out[j++] = img.data[i + 1];
        out[j++] = img.data[i + 2];
      }
      return out;
    } catch {
      return null;
    }
  }

  private async finalizeWithVitalLens(localTelemetry: VitalsTelemetry, sessionId: number): Promise<void> {
    const frames = this.cloudFrames.slice();
    const times = this.cloudFrameTimes.slice();
    const apiKey = this.vitalLensApiKey;
    let fps = this.config.sampleRateHz;
    if (times.length >= 2) {
      const durationSec = (times[times.length - 1] - times[0]) / 1000;
      if (durationSec > 0.5) {
        fps = Math.max(5, Math.min(60, (frames.length - 1) / durationSec));
      }
    }

    // Release the camera while waiting for the cloud response.
    this.cameraManager.stopStream(this.attachedVideoEl ?? undefined);
    this.attachedVideoEl = null;
    this.onFaceLandmarks?.(null);

    let telemetry = localTelemetry;
    try {
      const cloud = await analyzeWithVitalLens(frames, fps, apiKey);
      telemetry = this.mergeCloudTelemetry(localTelemetry, cloud);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      telemetry = {
        ...localTelemetry,
        analysisSource: 'local',
        cloudNote: `VitalLens cloud skipped: ${message}`,
      };
    }

    if (this.isDestroyed || sessionId !== this.scanSessionId || this.state !== 'ANALYZING') {
      return;
    }
    this.emitComplete(telemetry);
  }

  private mergeCloudTelemetry(local: VitalsTelemetry, cloud: VitalLensCloudResult): VitalsTelemetry {
    const hr = cloud.heartRateBpm;
    const rr = cloud.respirationRateRpm > 0 ? cloud.respirationRateRpm : local.respirationRateRpm;
    const rmssd = cloud.hrvRmssdMs ?? local.hrvRmssdMs;
    const stressLevel =
      rmssd !== undefined
        ? rmssd >= 42
          ? 'Low'
          : rmssd >= 22
            ? 'Moderate'
            : 'Elevated'
        : local.stressLevel;
    const cloudSqi = Math.max(0, Math.min(1, cloud.confidence > 0 ? cloud.confidence : 0.8));
    return {
      ...local,
      heartRateBpm: Math.round(hr * 10) / 10,
      respirationRateRpm: Math.round(rr * 10) / 10,
      hrvRmssdMs: rmssd !== undefined ? Math.round(rmssd * 10) / 10 : undefined,
      stressLevel: stressLevel ?? 'N/A',
      sqiScore: Math.max(local.sqiScore, Math.round(cloudSqi * 1000) / 1000),
      analysisSource: 'vitallens',
      cloudModel: cloud.modelUsed,
    };
  }

  /**
   * Respiration rate estimation via low-frequency envelope power spectral analysis.
   * Searches the canonical respiratory band [0.12 Hz, 0.55 Hz] (7.2 to 33 RPM)
   * with linear detrending and sub-bin parabolic interpolation.
   * Returns 0 when samples are insufficient or flat/invalid (never emits mock defaults).
   */
  public estimateRespirationRate(samples: number[], fs: number): number {
    if (!samples || !Number.isFinite(fs) || fs <= 0) {
      return 0.0;
    }
    const N = samples.length;
    if (N < 90) {
      return 0.0;
    }

    // Quadratic least-squares detrending (a + b*x + c*x^2) suppresses curved camera AE/AWB drift
    // that otherwise piles 1/f energy into 0.12-0.17 Hz (7-10 RPM) and biases breathing low.
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
    let sy0 = 0, sy1 = 0, sy2 = 0;
    const invN = 1.0 / N;
    for (let i = 0; i < N; i++) {
      const x = (i - (N - 1) * 0.5) * invN * 2.0; // normalized [-1, 1] for numerical stability
      const x2 = x * x;
      const y = Number.isFinite(samples[i]) ? samples[i] : 0.0;
      s0 += 1.0;
      s1 += x;
      s2 += x2;
      s3 += x2 * x;
      s4 += x2 * x2;
      sy0 += y;
      sy1 += x * y;
      sy2 += x2 * y;
    }
    // Solve 3x3 normal equations via Cramer's rule
    const det3 = (
      m00: number, m01: number, m02: number,
      m10: number, m11: number, m12: number,
      m20: number, m21: number, m22: number
    ) =>
      m00 * (m11 * m22 - m12 * m21) -
      m01 * (m10 * m22 - m12 * m20) +
      m02 * (m10 * m21 - m11 * m20);
    const D = det3(s0, s1, s2, s1, s2, s3, s2, s3, s4);
    let qA = sy0 * invN, qB = 0.0, qC = 0.0;
    if (Math.abs(D) > 1e-12) {
      qA = det3(sy0, s1, s2, sy1, s2, s3, sy2, s3, s4) / D;
      qB = det3(s0, sy0, s2, s1, sy1, s3, s2, sy2, s4) / D;
      qC = det3(s0, s1, sy0, s1, s2, sy1, s2, s3, sy2) / D;
    }

    // Evaluate discrete Fourier power across [0.12 Hz, 0.55 Hz] with fine 0.005 Hz resolution
    const fMin = 0.12;
    const fMax = 0.55;
    const fStep = 0.005;
    const numSteps = Math.floor((fMax - fMin) / fStep) + 1;
    const powerSpectrum = new Float64Array(numSteps);
    const freqs = new Float64Array(numSteps);

    let maxPower = -1.0;
    let peakIdx = -1;

    for (let k = 0; k < numSteps; k++) {
      const f = fMin + k * fStep;
      freqs[k] = f;
      let real = 0.0;
      let imag = 0.0;
      const omega = (2.0 * Math.PI * f) / fs;

      for (let n = 0; n < N; n++) {
        const y = Number.isFinite(samples[n]) ? samples[n] : 0.0;
        const x = (n - (N - 1) * 0.5) * invN * 2.0;
        const trend = qA + qB * x + qC * x * x;
        // Hanning window over quadratically detrended signal
        const w = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / (N - 1)));
        const val = (y - trend) * w;
        real += val * Math.cos(omega * n);
        imag -= val * Math.sin(omega * n);
      }

      const p = real * real + imag * imag;
      powerSpectrum[k] = p;

      if (p > maxPower) {
        maxPower = p;
        peakIdx = k;
      }
    }

    if (peakIdx < 0 || maxPower <= 1e-12) {
      return 0.0;
    }

    // Guard against residual 1/f drift bias (< 0.175 Hz / < 10.5 RPM) when a genuine breathing peak exists in 11.4-28.8 RPM
    if (freqs[peakIdx] < 0.175) {
      let midIdx = -1;
      let midPower = -1.0;
      for (let k = 1; k < numSteps - 1; k++) {
        if (freqs[k] >= 0.19 && freqs[k] <= 0.48 && powerSpectrum[k] > midPower &&
            powerSpectrum[k] >= powerSpectrum[k - 1] && powerSpectrum[k] >= powerSpectrum[k + 1]) {
          midPower = powerSpectrum[k];
          midIdx = k;
        }
      }
      if (midIdx > 0 && midPower >= 0.30 * maxPower) {
        let lowSkirt = 0;
        let lowCount = 0;
        for (let k = Math.max(0, peakIdx - 8); k <= Math.min(numSteps - 1, peakIdx + 8); k++) {
          if (Math.abs(k - peakIdx) >= 3) {
            lowSkirt += powerSpectrum[k];
            lowCount++;
          }
        }
        const lowProm = lowCount > 0 ? maxPower / (lowSkirt / lowCount + 1e-12) : 10;
        // Broad 1/f slope has lower prominence than a crisp physiological 7 RPM sinusoid
        if (lowProm < 4.5) {
          peakIdx = midIdx;
          maxPower = midPower;
        }
      }
    }

    // Parabolic sub-bin interpolation for continuous frequency resolution
    let refinedFreqHz = freqs[peakIdx];
    if (peakIdx > 0 && peakIdx < numSteps - 1) {
      const pPrev = powerSpectrum[peakIdx - 1];
      const pMid = powerSpectrum[peakIdx];
      const pNext = powerSpectrum[peakIdx + 1];
      const denom = pPrev - 2.0 * pMid + pNext;
      if (Math.abs(denom) > 1e-12) {
        const delta = (pPrev - pNext) / (2.0 * denom);
        refinedFreqHz = freqs[peakIdx] + Math.max(-0.5, Math.min(0.5, delta)) * fStep;
      }
    }

    const rpm = refinedFreqHz * 60.0;
    return Number.isFinite(rpm) ? Math.min(45.0, Math.max(6.0, rpm)) : 0.0;
  }

  private stopProcessingInternal(transitionToIdle: boolean): void {
    this.isRunning = false;

    if (this.animFrameId !== null) {
      if (this.animFrameIsTimeout) {
        clearTimeout(this.animFrameId);
      } else if (typeof cancelAnimationFrame !== 'undefined') {
        cancelAnimationFrame(this.animFrameId);
      } else {
        clearTimeout(this.animFrameId);
      }
      this.animFrameId = null;
    }

    this.cameraManager.stopStream(this.attachedVideoEl ?? undefined);
    this.attachedVideoEl = null;
    this.fingerEngine?.reset?.();
    this.onFaceLandmarks?.(null);

    if (transitionToIdle && this.state !== 'COMPLETE' && this.state !== 'FAILED') {
      this.transitionTo('IDLE');
    }
  }

  /**
   * Stop video stream, cancel animation loop, and cease processing.
   */
  public stopProcessing(): void {
    this.scanSessionId++;
    this.stopProcessingInternal(true);
  }

  /**
   * Complete teardown and memory release.
   */
  public destroy(): void {
    this.isDestroyed = true;
    this.stopProcessing();
    this.cameraManager.stopStream();

    if (this.faceEngine) {
      this.faceEngine.destroy();
      this.faceEngine = null;
    }

    if (this.fingerEngine) {
      this.fingerEngine.destroy();
      this.fingerEngine = null;
    }

    this.resetDsp();
    this.transitionTo('IDLE');

    this.onStateChange = null;
    this.onWaveformSample = null;
    this.onQualityDiagnostic = null;
    this.onLiveTelemetry = null;
    this.onFaceLandmarks = null;
    this.onScanComplete = null;
    this.onError = null;
  }
}
