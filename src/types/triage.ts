/**
 * TriageLens Core Type Definitions
 * 
 * Strict contracts, enums, diagnostic payloads, telemetry interfaces,
 * session storage records, baseline comparisons, and companion AI guidance types.
 */

export type ScanMode = 'face' | 'finger';

export type TriageState =
  | 'IDLE'
  | 'STARTING'
  | 'CALIBRATING'
  | 'ACQUIRING'
  | 'ANALYZING'
  | 'COMPLETE'
  | 'FAILED';

export type FailureReason =
  | 'LOW_LIGHT'
  | 'MOTION_ARTIFACT'
  | 'FINGER_OFF'
  | 'POOR_SNR'
  | 'CAMERA_ERROR';

export type PulseRhythmStatus = 'Regular' | 'Irregular' | 'N/A';

export type StressLevel = 'Low' | 'Moderate' | 'Elevated' | 'N/A';

export type VascularToneStatus = 'Supple' | 'Normal' | 'Stiff' | 'N/A';

export type LightingCondition =
  | 'OPTIMAL'
  | 'DIM'
  | 'BACKLIT'
  | 'UNEVEN_SHADOW'
  | 'OVEREXPOSED'
  | 'FLICKER_OR_NOISE';

/**
 * Verified vital sign telemetry payload emitted upon acquisition and analysis.
 */
export interface VitalsTelemetry {
  timestamp: number;
  heartRateBpm: number;
  respirationRateRpm: number;
  strokeAsymmetryDelta: number;
  sqiScore: number;
  rawWaveformSample: number;
  filteredWaveformSample: number;
  snrDb?: number;
  pulseRhythm?: PulseRhythmStatus;
  stressLevel?: StressLevel;
  hrvRmssdMs?: number;
  crestTimeMs?: number;
  vascularTone?: VascularToneStatus;
  coherenceScore?: number;
  hasFacialLandmarks?: boolean;
  lightingCondition?: LightingCondition;
  lightingHint?: string;
  /** Where the final vitals came from: local on-device DSP or the optional VitalLens cloud model. */
  analysisSource?: 'local' | 'vitallens';
  /** VitalLens model name when analysisSource is 'vitallens'. */
  cloudModel?: string;
  /** Short note when VitalLens cloud was requested but skipped or failed. */
  cloudNote?: string;
}

/**
 * Real-time intermediate telemetry emitted during active acceptable acquisition.
 */
export interface LiveTelemetrySnapshot {
  heartRateBpm: number | null;
  respirationRateRpm: number | null;
  strokeAsymmetryDelta: number | null;
  sqiScore: number | null;
  pulseRhythm: PulseRhythmStatus | null;
  stressLevel: StressLevel | null;
  hrvRmssdMs: number | null;
  luma: number;
  isQualityAcceptable: boolean;
  lightingCondition?: LightingCondition;
  lightingHint?: string;
}

/**
 * Real-time per-frame signal and hardware quality diagnostic.
 */
export interface QualityDiagnostic {
  isAcceptable: boolean;
  reason?: FailureReason;
  luma: number;
  rawLuma?: number;
  lowLightBoostActive?: boolean;
  lightGain?: number;
  motionArtifactDetected?: boolean;
  insufficientLuminance?: boolean;
  fingerContactLost?: boolean;
  spectralNoiseHigh?: boolean;
  lightingCondition?: LightingCondition;
  lightingHint?: string;
  trackingHint?: string;
}

/**
 * Scan coordinator configuration options.
 */
export interface CoordinatorConfig {
  scanDurationMs: number;
  calibrationDurationMs: number;
  sampleRateHz: number;
  sqiThreshold: number;
  asymmetryAlertThreshold: number;
  minLumaThreshold: number;
  autoLowLightBoost?: boolean;
  qualityFailureTimeoutMs?: number;
}

/**
 * Strongly typed camera hardware errors.
 */
export type CameraErrorCode =
  | 'CAMERA_PERMISSION_DENIED'
  | 'CAMERA_NOT_FOUND'
  | 'TORCH_NOT_SUPPORTED'
  | 'CAMERA_ERROR';

export class CameraStreamError extends Error {
  public readonly code: CameraErrorCode;

  constructor(code: CameraErrorCode, message?: string) {
    super(message ?? code);
    this.name = 'CameraStreamError';
    this.code = code;
    Object.setPrototypeOf(this, CameraStreamError.prototype);
  }
}

/**
 * Results returned from per-frame facial tracking.
 */
export type NerveZoneId = 'temporal' | 'zygomatic' | 'buccal' | 'marginal' | 'cervical';

export interface NerveZoneStatus {
  id: NerveZoneId;
  label: string;
  /** Plain-English facial region where this branch of the facial nerve runs. */
  region: string;
  visible: boolean;
}

export interface NerveZoneOverlay extends NerveZoneStatus {
  /** Polylines in normalized video coordinates [0..1]. */
  paths: Array<Array<{ x: number; y: number }>>;
  /** Point where the short on-screen label sits, in normalized coordinates. */
  labelPoint: { x: number; y: number };
}

export interface FacePoseEstimate {
  /** Approximate head turn in degrees (+ = nose moved toward the right of the frame). */
  yawDeg: number;
  /** Approximate chin tilt in degrees (+ = chin toward chest). */
  pitchDeg: number;
  /** Eye-line roll in degrees (+ = right side of image lower). */
  rollDeg: number;
  /** Face bounding box area as a fraction of the frame. */
  faceArea: number;
  centered: boolean;
  angleOk: boolean;
  /** Calm instruction when the face needs to move or turn. */
  guidance?: string;
}

export interface FaceTrackingResult {
  foreheadRgb: [number, number, number];
  /** Unscaled raw optical RGB before any low-light exposure boost (prevents gain drift in POS rPPG). */
  rawForeheadRgb?: [number, number, number];
  /** Pure forehead-only unscaled RGB (isolated backup channel immune to glasses/beards/cheek shadows). */
  foreheadOnlyRgb?: [number, number, number];
  /** Exact monotonic timestamp (ms) when pixels were sampled from the video frame. */
  capturedAtMs?: number;
  luma: number;
  rawLuma?: number;
  lowLightBoostActive?: boolean;
  lightGain?: number;
  asymmetryDelta: number;
  isTrackingValid: boolean;
  motionDetected: boolean;
  hasLandmarks?: boolean;
  lightingCondition?: LightingCondition;
  lightingHint?: string;
  trackingHint?: string;
  facePose?: FacePoseEstimate;
  nerveZones?: NerveZoneStatus[];
  nerveOverlay?: NerveZoneOverlay[];
}

/**
 * Results returned from per-frame rear-camera finger sampling.
 */
export interface FingerSampleResult {
  isFingerPlaced: boolean;
  signalValue: number;
  rgb: [number, number, number];
  luma: number;
  timestamp: number;
  isPlacementValid?: boolean;
  isOverexposedWhiteout?: boolean;
}

export interface NormalizedLandmark {
  x: number;
  y: number;
  z: number;
}

/**
 * Persistent telemetry record stored in local database/storage.
 */
export interface TriageSessionRecord {
  id: string;
  timestamp: number;
  /** Epoch ms when this record was saved on this device. Used for local retention expiry. */
  savedAt?: number;
  mode: ScanMode;
  telemetry: VitalsTelemetry;
  durationMs: number;
  qualitySummary: {
    averageSqi: number;
    averageLuma: number;
    acceptableRate: number;
  };
  notes?: string;
}

/**
 * Delta comparison between an active scan and a previous baseline session.
 */
export interface VitalsBaselineDelta {
  deltaHeartRateBpm: number;
  deltaRespirationRateRpm: number;
  deltaStrokeAsymmetry: number;
  timeSinceBaselineMs: number;
  hasElevatedHeartRate: boolean;
  hasElevatedRespiration: boolean;
  hasAsymmetryAlert: boolean;
}

/**
 * Input configuration passed to the AI Triage Companion service.
 */
export interface TriageCompanionInput {
  telemetry: VitalsTelemetry;
  mode: ScanMode;
  language?: string;
  tone?: 'calm' | 'clinical' | 'emergency';
  baselineDelta?: VitalsBaselineDelta;
  patientContext?: string;
  age?: number;
  sex?: string;
}

/**
 * Guidance and speech payload generated by the AI Triage Companion.
 */
export interface TriageCompanionOutput {
  summaryText: string;
  guidanceText: string;
  severityLevel: 'NORMAL' | 'ELEVATED' | 'CRITICAL' | 'INVALID';
  actionableAdvice: string[];
  audioBase64?: string;
  audioMimeType?: string;
  isOfflineFallback: boolean;
  generatedAt: number;
}
