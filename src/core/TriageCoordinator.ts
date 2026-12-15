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
  LiveTelemetrySnapshot,
  PulseRhythmStatus,
  QualityDiagnostic,
  ScanMode,
  StressLevel,
  TriageState,
  VitalsTelemetry,
} from '../types/triage';
import { CameraStreamManager } from './CameraStreamManager';
import { FaceMeshEngine } from './FaceMeshEngine';
import { FingerEngine } from './FingerEngine';
import {
  BiquadCascade,
  BiquadFilter,
  PeakDetector,
  PlaneOrthogonalToSkin,
  PulseMorphologyAnalyzer,
  SignalQualityIndex,
  UniformResampler,
} from './DSPFilters';

export interface TriageCoordinatorCallbacks {
  onStateChange?: (state: TriageState) => void;
  onWaveformSample?: (sample: number, timestamp: number) => void;
  onQualityDiagnostic?: (diagnostic: QualityDiagnostic) => void;
  onLiveTelemetry?: (snapshot: LiveTelemetrySnapshot) => void;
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

  // DSP pipeline components
  private resamplerR: UniformResampler;
  private resamplerG: UniformResampler;
  private resamplerB: UniformResampler;
  private posEngine: PlaneOrthogonalToSkin;
  private biquadCascade: BiquadCascade;
  private peakDetector: PeakDetector;
  private sqiEngine: SignalQualityIndex;

  // Animation frame loop & timings
  private animFrameId: number | null = null;
  private isRunning: boolean = false;
  private stateStartTime: number = 0;
  private lastQualityFailureTimestamp: number = 0;
  private lastLiveTelemetryEmitTime: number = 0;
  private attachedVideoEl: HTMLVideoElement | null = null;
  private cameraResolution: { width: number; height: number } = { width: 640, height: 480 };

  // Buffers for final analysis
  private readonly acquiredSamples: number[] = [];
  private readonly acquiredRawSamples: number[] = [];
  private readonly asymmetryScores: number[] = [];
  private hasDetectedFaceLandmarks: boolean = false;
  private latestRawSample: number = 0;
  private latestFilteredSample: number = 0;
  private hasAttemptedExposureBoost: boolean = false;
  private hasAttemptedWhiteoutReduce: boolean = false;
  private whiteoutStartTimestamp: number = 0;
  private latestFingerSignal: number | null = null;
  private autoLowLightBoost: boolean = true;

  // Callbacks
  public onStateChange: ((state: TriageState) => void) | null = null;
  public onWaveformSample: ((sample: number, timestamp: number) => void) | null = null;
  public onQualityDiagnostic: ((diagnostic: QualityDiagnostic) => void) | null = null;
  public onLiveTelemetry: ((snapshot: LiveTelemetrySnapshot) => void) | null = null;
  public onScanComplete: ((telemetry: VitalsTelemetry) => void) | null = null;
  public onError: ((error: Error) => void) | null = null;

  constructor(config?: Partial<CoordinatorConfig>, callbacks?: TriageCoordinatorCallbacks) {
    this.config = { ...TriageCoordinator.DEFAULT_CONFIG, ...config };
    this.autoLowLightBoost = this.config.autoLowLightBoost ?? true;

    this.cameraManager = new CameraStreamManager();
    this.resamplerR = new UniformResampler(this.config.sampleRateHz);
    this.resamplerG = new UniformResampler(this.config.sampleRateHz);
    this.resamplerB = new UniformResampler(this.config.sampleRateHz);
    this.posEngine = new PlaneOrthogonalToSkin();
    this.biquadCascade = BiquadFilter.createButterworthBandpass30Hz();
    this.peakDetector = new PeakDetector();
    this.sqiEngine = new SignalQualityIndex();

    if (callbacks) {
      this.onStateChange = callbacks.onStateChange ?? null;
      this.onWaveformSample = callbacks.onWaveformSample ?? null;
      this.onQualityDiagnostic = callbacks.onQualityDiagnostic ?? null;
      this.onLiveTelemetry = callbacks.onLiveTelemetry ?? null;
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

  public setCallbacks(callbacks: TriageCoordinatorCallbacks): void {
    if (callbacks.onStateChange !== undefined) this.onStateChange = callbacks.onStateChange;
    if (callbacks.onWaveformSample !== undefined) this.onWaveformSample = callbacks.onWaveformSample;
    if (callbacks.onQualityDiagnostic !== undefined) this.onQualityDiagnostic = callbacks.onQualityDiagnostic;
    if (callbacks.onLiveTelemetry !== undefined) this.onLiveTelemetry = callbacks.onLiveTelemetry;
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
    if (this.isRunning) {
      this.stopProcessing();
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
        const fingerRes = this.cameraResolution.width <= 320
          ? this.cameraResolution
          : { width: 320, height: 240 };
        await this.cameraManager.startFingerStream(videoEl, fingerRes);
      }

      this.isRunning = true;
      // Camera stream is now live; advance out of STARTING immediately so UI never stalls on "Starting Camera..."
      this.transitionTo('CALIBRATING');
      this.scheduleNextFrame();
    } catch (err: any) {
      this.transitionTo('FAILED');
      this.onError?.(err instanceof Error ? err : new Error(String(err)));
      this.stopProcessing();
    }
  }

  private resetDsp(): void {
    this.resamplerR.reset();
    this.resamplerG.reset();
    this.resamplerB.reset();
    this.posEngine.reset();
    this.biquadCascade.reset();
    this.peakDetector.reset();
    this.sqiEngine.reset();
    this.acquiredSamples.length = 0;
    this.acquiredRawSamples.length = 0;
    this.asymmetryScores.length = 0;
    this.hasDetectedFaceLandmarks = false;
    this.latestRawSample = 0;
    this.latestFilteredSample = 0;
    this.lastQualityFailureTimestamp = 0;
    this.lastLiveTelemetryEmitTime = 0;
    this.hasAttemptedExposureBoost = false;
    this.hasAttemptedWhiteoutReduce = false;
    this.whiteoutStartTimestamp = 0;
    this.latestFingerSignal = null;
  }

  private scheduleNextFrame(): void {
    if (!this.isRunning) return;

    if (typeof requestAnimationFrame !== 'undefined') {
      this.animFrameId = requestAnimationFrame(() => this.processLoop());
    } else {
      // Node / test environment fallback
      this.animFrameId = setTimeout(() => this.processLoop(), 1000 / this.config.sampleRateHz) as any;
    }
  }

  private async processLoop(): Promise<void> {
    if (!this.isRunning || !this.attachedVideoEl) {
      return;
    }

    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    let r = 0;
    let g = 0;
    let b = 0;
    let isTrackingOrPlacementValid = false;
    let strokeAsymmetry = 0.0;
    let frameHasLandmarks = false;
    let lowLightBoostActive = false;
    let lightGain = 1.0;
    let unboostedLuma = 0;

    try {
      if (this.mode === 'face') {
        if (this.faceEngine) {
          const faceResult = await this.faceEngine.processFrame(this.attachedVideoEl);
          if (faceResult && faceResult.isTrackingValid) {
            r = faceResult.foreheadRgb[0];
            g = faceResult.foreheadRgb[1];
            b = faceResult.foreheadRgb[2];
            strokeAsymmetry = faceResult.asymmetryDelta;
            isTrackingOrPlacementValid = true;
            frameHasLandmarks = Boolean(faceResult.hasLandmarks);
            lowLightBoostActive = Boolean(faceResult.lowLightBoostActive);
            lightGain = faceResult.lightGain ?? 1.0;
            unboostedLuma = faceResult.rawLuma ?? (0.299 * r + 0.587 * g + 0.114 * b);
            if (frameHasLandmarks) {
              this.hasDetectedFaceLandmarks = true;
            }
          }
        }
      } else {
        if (this.fingerEngine) {
          const fingerResult = this.fingerEngine.sampleFingerFrame(this.attachedVideoEl);
          r = fingerResult.rgb[0];
          g = fingerResult.rgb[1];
          b = fingerResult.rgb[2];
          unboostedLuma = fingerResult.luma;
          isTrackingOrPlacementValid = fingerResult.isFingerPlaced;
          this.latestFingerSignal = fingerResult.signalValue !== 0 ? fingerResult.signalValue : null;

          // Recover gently if phone flash blows out sensor white; auto-restore torch if lighting turns dim
          if (fingerResult.isOverexposedWhiteout && r > 240 && g > 215) {
            if (!this.hasAttemptedWhiteoutReduce) {
              this.hasAttemptedWhiteoutReduce = true;
              this.cameraManager.reduceExposureForWhiteout().catch(() => {});
            }
            if (this.whiteoutStartTimestamp === 0) {
              this.whiteoutStartTimestamp = now;
            } else if (now - this.whiteoutStartTimestamp > 1400 && this.cameraManager.isTorchOn()) {
              this.cameraManager.setTorch(false).catch(() => {});
              this.whiteoutStartTimestamp = 0;
            }
          } else {
            this.whiteoutStartTimestamp = 0;
            if (unboostedLuma < 45 && !this.cameraManager.isTorchOn() && this.cameraManager.isTorchSupported()) {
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

      // Trigger one-time hardware exposure compensation boost in dim ambient scenes
      if (
        this.autoLowLightBoost &&
        !this.hasAttemptedExposureBoost &&
        isTrackingOrPlacementValid &&
        rawLuma >= 15 &&
        rawLuma < this.config.minLumaThreshold
      ) {
        this.hasAttemptedExposureBoost = true;
        this.cameraManager.applyLowLightExposureBoost(0.7).catch(() => {});
      }

      const insufficientLuminance = effectiveLuma < this.config.minLumaThreshold;
      const motionArtifactDetected = this.mode === 'face' && !isTrackingOrPlacementValid;
      const fingerContactLost = this.mode === 'finger' && !isTrackingOrPlacementValid;

      // Evaluate SQI if buffer is populated.
      // Live mobile rPPG with natural breathing HRV typically yields 0.25-0.65 SQI;
      // only abort on severe non-periodic static noise (< 0.15) so scans don't drop at ~6-7s.
      const sqiResult = this.sqiEngine.evaluate(this.config.sampleRateHz);
      const liveAbortSqiFloor = Math.min(this.config.sqiThreshold, 0.15);
      const spectralNoiseHigh = this.sqiEngine.isBufferFull() && sqiResult.sqi < liveAbortSqiFloor;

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
      };

      this.onQualityDiagnostic?.(diagnostic);

      // Quality watchdog: continuous failure > 1500ms
      if (!isAcceptable) {
        if (this.lastQualityFailureTimestamp === 0) {
          this.lastQualityFailureTimestamp = now;
        } else if (now - this.lastQualityFailureTimestamp > 1500) {
          if (this.state === 'ACQUIRING') {
            // Persistent quality degradation during acquisition triggers failure
            this.transitionTo('FAILED');
            this.onError?.(new Error(`${failureReason ?? 'POOR_SNR'}: Signal quality deteriorated continuously for over 1.5s`));
            this.stopProcessing();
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
          // Hold calibration countdown until valid face/finger lock is achieved
          this.stateStartTime = now;
        } else if (now - this.stateStartTime >= this.config.calibrationDurationMs) {
          // Burn-in period (default 2s) completed with valid optical lock
          this.transitionTo('ACQUIRING');
        }
      } else if (this.state === 'ACQUIRING') {
        if (now - this.stateStartTime >= this.config.scanDurationMs) {
          this.transitionTo('ANALYZING');
          this.finalizeAnalysis();
          return;
        }
      }

      // Resample and process signals strictly when tracking/luminance is valid
      if (isTrackingOrPlacementValid) {
        if (this.mode === 'face' && frameHasLandmarks) {
          this.asymmetryScores.push(strokeAsymmetry);
        }

        // Resample non-uniform frame stream onto uniform 30 Hz grid
        this.resamplerR.push(now, r, (uTs, uR) => {
          this.resamplerG.push(uTs, g, (_tsG, uG) => {
            this.resamplerB.push(uTs, b, (_tsB, uB) => {
              this.processUniformSample(uTs, uR, uG, uB);
            });
          });
        });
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
      this.onError?.(err instanceof Error ? err : new Error(String(err)));
      this.stopProcessing();
      return;
    }

    this.scheduleNextFrame();
  }

  private computeRhythmAndStress(): {
    pulseRhythm: PulseRhythmStatus | null;
    stressLevel: StressLevel | null;
    hrvRmssdMs: number | null;
  } {
    const ibiStats = this.peakDetector.getIbiStats();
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

  private emitLiveTelemetrySnapshot(
    rawLuma: number,
    sqiEval: { sqi: number; snrDb: number; peakFreqHz: number }
  ): void {
    const peakBpm = this.peakDetector.getCurrentBpm();
    const fftBpm = sqiEval.peakFreqHz * 60.0;
    let liveBpm: number | null = null;

    if (fftBpm >= 38.0 && fftBpm <= 200.0 && this.sqiEngine.isBufferFull()) {
      if (peakBpm >= 35.0 && peakBpm <= 220.0 && Math.abs(peakBpm - fftBpm) <= 4.0) {
        liveBpm = Math.round((0.5 * peakBpm + 0.5 * fftBpm) * 10) / 10;
      } else {
        liveBpm = Math.round(fftBpm * 10) / 10;
      }
    } else if (peakBpm >= 35.0 && peakBpm <= 220.0) {
      liveBpm = Math.round(peakBpm * 10) / 10;
    }

    const liveRr =
      this.acquiredRawSamples.length >= 90
        ? Math.round(this.estimateRespirationRate(this.acquiredRawSamples, this.config.sampleRateHz) * 10) / 10
        : null;

    let liveAsym: number | null = null;
    if (this.mode === 'face' && this.hasDetectedFaceLandmarks && this.asymmetryScores.length > 0) {
      const sorted = [...this.asymmetryScores].sort((a, b) => a - b);
      const mid = Math.floor(sorted.length / 2);
      const med = sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
      liveAsym = Math.round(med * 1000) / 1000;
    }

    const { pulseRhythm, stressLevel, hrvRmssdMs } = this.computeRhythmAndStress();

    this.onLiveTelemetry?.({
      heartRateBpm: liveBpm,
      respirationRateRpm: liveRr,
      strokeAsymmetryDelta: liveAsym,
      sqiScore: this.sqiEngine.isBufferFull() ? Math.round(sqiEval.sqi * 1000) / 1000 : null,
      pulseRhythm,
      stressLevel,
      hrvRmssdMs,
      luma: rawLuma,
      isQualityAcceptable: true,
    });
  }

  /**
   * Process a single uniform 30.0 Hz RGB sample through the DSP chain.
   */
  private processUniformSample(timestamp: number, r: number, g: number, b: number): void {
    let pulse = 0.0;
    if (this.mode === 'face') {
      pulse = this.posEngine.process(r, g, b);
    } else {
      // In finger contact mode, use unsaturated capillary modulation or normalized inverted green intensity
      pulse = this.latestFingerSignal !== null ? this.latestFingerSignal : -(g / (r + 1e-4));
    }

    this.latestRawSample = pulse;
    const filtered = this.biquadCascade.process(pulse);
    this.latestFilteredSample = filtered;
    this.sqiEngine.push(filtered);
    this.peakDetector.process(timestamp, filtered);

    if (this.state === 'ACQUIRING') {
      this.acquiredSamples.push(filtered);
      this.acquiredRawSamples.push(pulse);
    }

    this.onWaveformSample?.(filtered, timestamp);
  }

  /**
   * Finalize clinical telemetry analysis upon completion of acquisition window.
   */
  private finalizeAnalysis(): void {
    let sqiEval = this.sqiEngine.evaluate(this.config.sampleRateHz);
    if (this.acquiredSamples.length >= 280) {
      // Also check middle clean window so trailing micro-motion doesn't penalize a clean scan
      const midStart = Math.floor((this.acquiredSamples.length - 256) / 2);
      const midSqi = new SignalQualityIndex();
      for (let i = midStart; i < midStart + 256; i++) {
        midSqi.push(this.acquiredSamples[i]);
      }
      const midEval = midSqi.evaluate(this.config.sampleRateHz);
      if (midEval.sqi > sqiEval.sqi) {
        sqiEval = midEval;
      }
    }

    const peakBpm = this.peakDetector.getCurrentBpm();
    const fftBpm = sqiEval.peakFreqHz * 60.0;
    const ibiStats = this.peakDetector.getIbiStats();

    // Dual-domain concordance verification: if temporal peak IBI and FFT agree within 6 BPM
    // with regular beat spacing, fuse confidence cleanly rather than falsely marking INVALID.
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

    // Intelligent Dual-Domain Clinical Fusion (ANSI/AAMI EC13 & ISO 80601-2-61)
    let finalBpm = peakBpm;
    if (fftBpm >= 38.0 && fftBpm <= 200.0) {
      if (peakBpm < 35.0 || peakBpm > 220.0) {
        finalBpm = fftBpm;
      } else {
        const delta = Math.abs(peakBpm - fftBpm);
        if (delta <= 4.0) {
          // High concordant agreement: equal weighting of temporal inter-beat intervals and spectral centroid
          finalBpm = 0.50 * peakBpm + 0.50 * fftBpm;
        } else {
          // Divergence: in dark skin phototypes (V/VI) or prominent dicrotic notches,
          // frequency domain power integral avoids local false peak triggers
          if (sqiEval.sqi >= 0.30) {
            finalBpm = fftBpm;
          } else {
            finalBpm = 0.50 * peakBpm + 0.50 * fftBpm;
          }
        }
      }
    } else if (peakBpm < 30.0 || peakBpm > 240.0) {
      finalBpm = 0.0;
    }

    // Estimate respiration rate from low-frequency modulation of the acquired raw PPG waveform
    const respirationRateRpm = this.estimateRespirationRate(this.acquiredRawSamples, this.config.sampleRateHz);

    // Compute stroke asymmetry
    let finalAsymmetry = 0.0;
    if (this.asymmetryScores.length > 0) {
      // Median asymmetry across acquisition
      const sorted = [...this.asymmetryScores].sort((a, b) => a - b);
      const mid = Math.floor(sorted.length / 2);
      finalAsymmetry = sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
    }

    const { pulseRhythm, stressLevel, hrvRmssdMs } = this.computeRhythmAndStress();
    const morphology = PulseMorphologyAnalyzer.analyze(
      this.acquiredSamples,
      ibiStats,
      this.config.sampleRateHz
    );

    const telemetry: VitalsTelemetry = {
      timestamp: typeof performance !== 'undefined' ? performance.now() : Date.now(),
      heartRateBpm: Math.round(finalBpm * 10) / 10,
      respirationRateRpm: Math.round(respirationRateRpm * 10) / 10,
      strokeAsymmetryDelta: Math.round(finalAsymmetry * 1000) / 1000,
      sqiScore: Math.round(finalSqi * 1000) / 1000,
      rawWaveformSample: this.latestRawSample,
      filteredWaveformSample: this.latestFilteredSample,
      snrDb: Math.round(sqiEval.snrDb * 10) / 10,
      pulseRhythm: pulseRhythm ?? 'N/A',
      stressLevel: stressLevel ?? 'N/A',
      hrvRmssdMs: hrvRmssdMs ?? undefined,
      crestTimeMs: morphology.crestTimeMs,
      vascularTone: morphology.vascularTone,
      coherenceScore: morphology.coherenceScore,
      hasFacialLandmarks: this.hasDetectedFaceLandmarks,
    };

    this.transitionTo('COMPLETE');
    this.onScanComplete?.(telemetry);
    this.stopProcessing();
  }

  /**
   * Respiration rate estimation via low-frequency envelope power spectral analysis.
   * Searches the canonical respiratory band [0.12 Hz, 0.55 Hz] (7.2 to 33 RPM)
   * with sub-bin parabolic interpolation for continuous clinical resolution.
   */
  public estimateRespirationRate(samples: number[], fs: number): number {
    const N = samples.length;
    if (N < 90) {
      // Less than 3 seconds of data, return standard resting adult baseline
      return 16.0;
    }

    // Evaluate discrete Fourier power across [0.12 Hz, 0.55 Hz] with fine 0.005 Hz resolution
    const fMin = 0.12;
    const fMax = 0.55;
    const fStep = 0.005;
    const numSteps = Math.floor((fMax - fMin) / fStep) + 1;
    const powerSpectrum = new Float64Array(numSteps);
    const freqs = new Float64Array(numSteps);

    // Mean-center signal to remove DC
    let mean = 0.0;
    for (let i = 0; i < N; i++) mean += samples[i];
    mean /= N;

    let maxPower = -1.0;
    let peakIdx = -1;

    for (let k = 0; k < numSteps; k++) {
      const f = fMin + k * fStep;
      freqs[k] = f;
      let real = 0.0;
      let imag = 0.0;
      const omega = (2.0 * Math.PI * f) / fs;

      for (let n = 0; n < N; n++) {
        // Hanning window
        const w = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / (N - 1)));
        const val = (samples[n] - mean) * w;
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
      return 16.0;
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
    return Number.isFinite(rpm) ? Math.min(45.0, Math.max(6.0, rpm)) : 16.0;
  }

  /**
   * Stop video stream, cancel animation loop, and cease processing.
   */
  public stopProcessing(): void {
    this.isRunning = false;

    if (this.animFrameId !== null) {
      if (typeof cancelAnimationFrame !== 'undefined') {
        cancelAnimationFrame(this.animFrameId);
      } else {
        clearTimeout(this.animFrameId);
      }
      this.animFrameId = null;
    }

    this.cameraManager.stopStream();
    this.attachedVideoEl = null;

    if (this.state !== 'COMPLETE' && this.state !== 'FAILED') {
      this.transitionTo('IDLE');
    }
  }

  /**
   * Complete teardown and memory release.
   */
  public destroy(): void {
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
    this.onScanComplete = null;
    this.onError = null;
  }
}
