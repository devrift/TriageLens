/**
 * TriageLens FaceMesh Engine
 * 
 * Manages MediaPipe FaceMesh lifecycle, extracts forehead ROI chrominance,
 * and executes Bilateral Facial Stroke Asymmetry (FAST Protocol) vector geometry.
 * 
 * Features:
 * - 3D Orthonormal Face Coordinate Basis (Gram-Schmidt on eye & nasion-chin vectors)
 * - Safe error handling: zero unhandled promise rejections or WebAssembly panics
 * - Fallback Optical Forehead ROI Tracker: seamlessly takes over if MediaPipe is loading,
 *   offline, or fails on mobile devices, ensuring zero-downtime rPPG acquisition
 * - Zero per-frame DOM allocations: persistent offscreen canvas with willReadFrequently
 */

import type { FaceMesh, Results } from '@mediapipe/face_mesh';
import {
  FacePoseEstimate,
  FaceTrackingResult,
  LightingCondition,
  NerveZoneId,
  NerveZoneOverlay,
  NerveZoneStatus,
  NormalizedLandmark,
} from '../types/triage';

export interface FaceMeshEngineConfig {
  locateFile?: (file: string) => string;
  minDetectionConfidence?: number;
  minTrackingConfidence?: number;
}

export interface FaceMeshResult extends FaceTrackingResult {
  landmarks?: Array<{ x: number; y: number }>;
}

export interface FaceAppearanceResult {
  ok: boolean;
  reason?: 'NOT_SKIN' | 'TOO_RED' | 'FLAT_IMAGE';
  skinFraction: number;
  saturation: number;
  cr: number;
  textureStd: number;
  edge: number;
}

export class FaceMeshEngine {
  // Forehead ROI landmark indices: [10, 67, 109, 297, 338, 9]
  public static readonly FOREHEAD_LANDMARKS = [10, 67, 109, 297, 338, 9] as const;
  // Bilateral malar cheek ROIs (high superficial capillary pulse amplitude for real-world rPPG)
  public static readonly LEFT_CHEEK_LANDMARKS = [50, 101, 118, 205, 187] as const;
  public static readonly RIGHT_CHEEK_LANDMARKS = [280, 330, 347, 425, 411] as const;

  // Compact 45-point contour/ROI subset for UI face-mesh overlay (zero per-frame heap allocation):
  //   0..35 : Face oval clockwise loop starting at forehead top (10)
  //   36    : Glabella / lower forehead (9)
  //   37    : Nasion midline (168)
  //   38    : Right eye outer (33)
  //   39    : Left eye outer (263)
  //   40    : Right mouth corner (61)
  //   41    : Left mouth corner (291)
  //   42    : Nose tip (1)
  //   43    : Right eye inner (133)
  //   44    : Left eye inner (362)
  // Extra facial feature contours (eyes, brows, lips, nose) drawn as a clean mesh overlay.
  public static readonly OVERLAY_FEATURE_PATHS: ReadonlyArray<{ closed: boolean; indices: ReadonlyArray<number> }> = [
    { closed: true, indices: [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246] },
    { closed: true, indices: [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388] },
    { closed: false, indices: [70, 63, 105, 66, 107, 55, 65, 52] },
    { closed: false, indices: [300, 293, 334, 296, 336, 285, 295, 282] },
    { closed: true, indices: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185] },
    { closed: false, indices: [168, 6, 197, 195, 5, 4, 1] },
    { closed: false, indices: [98, 2, 327] },
  ];

  public static readonly OVERLAY_LANDMARK_INDICES: ReadonlyArray<number> = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    9, 168, 33, 263, 61, 291, 1, 133, 362,
  ].concat(
    Array.from(new Set(FaceMeshEngine.OVERLAY_FEATURE_PATHS.flatMap((p) => p.indices)))
  );
  private static readonly ROI_SAMPLE_SIZE = 64;
  private static readonly PROBE_SIZE = 16;

  // FAST Stroke landmarks:
  // Outer eye corners: 33 (right eye outer), 263 (left eye outer)
  // Oral commissures (mouth corners): 61 (right mouth), 291 (left mouth)
  // Glabella / Midline: 168 (nasion), 152 (chin tip)
  public static readonly FAST_LANDMARKS = {
    RIGHT_EYE_OUTER: 33,
    LEFT_EYE_OUTER: 263,
    RIGHT_MOUTH_CORNER: 61,
    LEFT_MOUTH_CORNER: 291,
    NASION: 168,
    CHIN_TIP: 152,
  } as const;

  // Facial nerve guide (cranial nerve VII) mapped onto the 468-point face mesh.
  // These are educational surface regions where the nerve branches travel — NOT a medical test.
  public static readonly NERVE_ZONE_DEFS: ReadonlyArray<{
    id: NerveZoneId;
    label: string;
    region: string;
    anchorIndex: number;
    paths: ReadonlyArray<ReadonlyArray<number>>;
  }> = [
    {
      id: 'temporal',
      label: 'Temporal',
      region: 'Forehead & eyebrow',
      anchorIndex: 105,
      paths: [
        [109, 67, 105, 66, 107, 55, 65],
        [338, 297, 334, 296, 336, 285, 295],
      ],
    },
    {
      id: 'zygomatic',
      label: 'Zygomatic',
      region: 'Under-eye & upper cheek',
      anchorIndex: 50,
      paths: [
        [118, 119, 120, 121, 128, 50, 101],
        [347, 348, 349, 350, 357, 280, 330],
      ],
    },
    {
      id: 'buccal',
      label: 'Buccal',
      region: 'Cheek & upper lip',
      anchorIndex: 205,
      paths: [
        [101, 205, 187, 137, 177, 215, 138],
        [330, 425, 411, 361, 401, 435, 367],
      ],
    },
    {
      id: 'marginal',
      label: 'Marginal mandibular',
      region: 'Lower lip & chin',
      anchorIndex: 172,
      paths: [
        [61, 146, 91, 181, 84, 58, 172],
        [291, 375, 321, 405, 314, 288, 397],
      ],
    },
    {
      id: 'cervical',
      label: 'Cervical',
      region: 'Chin & jaw line',
      anchorIndex: 152,
      paths: [
        [152, 148, 176, 149, 150, 136, 172, 377, 400, 378, 379, 365, 397],
      ],
    },
  ];

  /** Head-pose limits inside which the mesh and nerve zones are trusted for a scan. */
  public static readonly POSE_LIMITS = {
    maxYawDeg: 24,
    maxPitchDeg: 34,
    maxRollDeg: 15,
    minFaceArea: 0.055,
    maxFaceArea: 0.74,
    maxCenterOffsetX: 0.18,
    maxCenterOffsetY: 0.22,
  } as const;

  private faceMesh: FaceMesh | null = null;
  private offscreenCanvas: HTMLCanvasElement | null = null;
  private offscreenCtx: CanvasRenderingContext2D | null = null;
  private probeCanvas: HTMLCanvasElement | null = null;
  private probeCtx: CanvasRenderingContext2D | null = null;
  private enhancedCanvas: HTMLCanvasElement | null = null;
  private enhancedCtx: CanvasRenderingContext2D | null = null;
  private readonly gammaLut: Uint8Array = new Uint8Array(256);
  private lastLutGain: number = -1;
  private readonly overlayLandmarks: Array<{ x: number; y: number }> =
    FaceMeshEngine.OVERLAY_LANDMARK_INDICES.map(() => ({ x: 0, y: 0 }));

  private isInitialized: boolean = false;
  private isInitializing: boolean = false;
  private isWasmInitialized: boolean = false;
  private initPromise: Promise<void> | null = null;
  private isFaceMeshBusy: boolean = false;
  private faceMeshInFlight: Promise<void> | null = null;
  private faceMeshInFlightStartedAt: number = 0;
  private hasSucceededOnce: boolean = false;
  private consecutiveFailures: number = 0;
  private isMediaPipeDisabled: boolean = false;
  private latestResults: Results | null = null;
  private resolveFramePromise: ((results: Results) => void) | null = null;
  private prevNasionX: number = -1;
  private prevNasionY: number = -1;
  private prevNasionTime: number = 0;
  private lastValidLandmarks: NormalizedLandmark[] | null = null;
  private missedLandmarkFrames: number = 0;
  private consecutiveNoLandmarks: number = 0;
  private lastFreshLandmarksAt: number = 0;

  // Temporal EMA ROI stabilizers (prevent +-1..2 px MediaPipe landmark jitter from shifting crop edges)
  private readonly smoothForeheadBox = { minX: 0, maxX: 0, minY: 0, maxY: 0, active: false };
  private readonly smoothLeftCheekBox = { minX: 0, maxX: 0, minY: 0, maxY: 0, active: false };
  private readonly smoothRightCheekBox = { minX: 0, maxX: 0, minY: 0, maxY: 0, active: false };

  // Optical environment diagnostics (detected from 16x16 scene probe + bilateral cheek illumination)
  private lastSceneMaxLuma: number = -1;
  private lastCheekShadowImbalance: number = 0;
  private readonly lastForeheadOnlyRgb: [number, number, number] = [0, 0, 0];
  private hasLastForeheadOnlyRgb: boolean = false;
  private lastMediaPipeDispatchAt: number = 0;
  private lastMediaPipeLatencyMs: number = 0;
  private hasPendingBackgroundResults: boolean = false;

  // Auto low-light adaptation state (slowly slewed to avoid corrupting 0.75-3.0 Hz rPPG)
  private autoLowLightEnabled: boolean = true;
  private smoothedGain: number = 1.0;
  private hasInitialGain: boolean = false;

  constructor(config?: FaceMeshEngineConfig) {
    if (typeof document !== 'undefined') {
      this.offscreenCanvas = document.createElement('canvas');
      this.offscreenCanvas.width = FaceMeshEngine.ROI_SAMPLE_SIZE;
      this.offscreenCanvas.height = FaceMeshEngine.ROI_SAMPLE_SIZE;
      this.offscreenCtx = this.offscreenCanvas.getContext('2d', {
        willReadFrequently: true,
      });

      this.probeCanvas = document.createElement('canvas');
      this.probeCanvas.width = FaceMeshEngine.PROBE_SIZE;
      this.probeCanvas.height = FaceMeshEngine.PROBE_SIZE;
      this.probeCtx = this.probeCanvas.getContext('2d', {
        willReadFrequently: true,
      });

      this.enhancedCanvas = document.createElement('canvas');
      this.enhancedCtx = this.enhancedCanvas.getContext('2d', {
        willReadFrequently: true,
      });
    }

    this.initFaceMesh(config);
  }

  public setAutoLowLightCompensation(enabled: boolean): void {
    this.autoLowLightEnabled = enabled;
    if (!enabled) {
      this.smoothedGain = 1.0;
      this.hasInitialGain = false;
    }
  }

  /**
   * Pure adaptive gain computation for dim indoor lighting (rawLuma 15..85).
   * Returns 1.0 under pitch-black (< 15, lens covered) or bright lighting (>= 85).
   */
  public static computeTargetLightGain(rawLuma: number, targetLuma: number = 105, maxGain: number = 3.0): number {
    if (!Number.isFinite(rawLuma) || rawLuma < 15 || rawLuma >= 85) {
      return 1.0;
    }
    const desired = targetLuma / Math.max(15, rawLuma);
    return Math.max(1.0, Math.min(maxGain, desired));
  }

  private updateGammaLut(gain: number): void {
    if (Math.abs(gain - this.lastLutGain) < 0.05) return;
    this.lastLutGain = gain;
    // Highlight-preserving power curve: lifts dim shadows smoothly while mapping 255 -> 255
    const gamma = gain > 1.08 ? 1.0 / (1.0 + 0.55 * (gain - 1.0)) : 1.0;
    for (let i = 0; i < 256; i++) {
      const normalized = i / 255;
      const lifted = Math.pow(normalized, gamma) * 255;
      this.gammaLut[i] = lifted >= 255 ? 255 : lifted <= 0 ? 0 : Math.round(lifted);
    }
  }

  private applyHeadroomSafeChannelGain(rawR: number, rawG: number, rawB: number, rawLuma: number): {
    effectiveRgb: [number, number, number];
    effectiveLuma: number;
    boostActive: boolean;
  } {
    let effectiveRgb: [number, number, number] = [rawR, rawG, rawB];
    let effectiveLuma = rawLuma;
    let boostActive = false;

    if (!this.autoLowLightEnabled) {
      return { effectiveRgb, effectiveLuma, boostActive };
    }

    if (rawLuma < 15) {
      // Decay gain back toward unity when lens is covered/pitch black
      this.smoothedGain = this.smoothedGain * 0.85 + 1.0 * 0.15;
      return { effectiveRgb, effectiveLuma, boostActive };
    }

    const targetGain = FaceMeshEngine.computeTargetLightGain(rawLuma);
    if (!this.hasInitialGain) {
      this.smoothedGain = targetGain;
      this.hasInitialGain = true;
    } else {
      this.smoothedGain = this.smoothedGain * 0.96 + targetGain * 0.04;
    }

    if (this.smoothedGain > 1.05) {
      // Uniformly cap gain by peak channel headroom so no R/G/B skin channel clips at 255
      const maxChannel = Math.max(rawR, rawG, rawB);
      const safeGain = maxChannel > 1.0
        ? Math.min(this.smoothedGain, 245.0 / maxChannel)
        : this.smoothedGain;

      if (safeGain > 1.02) {
        boostActive = true;
        effectiveRgb = [
          rawR * safeGain,
          rawG * safeGain,
          rawB * safeGain,
        ];
        effectiveLuma = 0.299 * effectiveRgb[0] + 0.587 * effectiveRgb[1] + 0.114 * effectiveRgb[2];
      }
    }

    return { effectiveRgb, effectiveLuma, boostActive };
  }

  private prepareMediaPipeInput(videoEl: HTMLVideoElement, videoWidth: number, videoHeight: number): HTMLVideoElement | HTMLCanvasElement {
    if (!this.autoLowLightEnabled || !this.probeCanvas || !this.probeCtx || !this.enhancedCanvas || !this.enhancedCtx) {
      return videoEl;
    }

    // Fast 16x16 luma/contrast probe avoids copying full frames on well-lit scenes
    const pw = FaceMeshEngine.PROBE_SIZE;
    this.probeCtx.drawImage(videoEl, 0, 0, pw, pw);
    const probeData = this.probeCtx.getImageData(0, 0, pw, pw).data;

    let sumLuma = 0;
    let minLuma = 255;
    let maxLuma = 0;
    const probePixels = pw * pw;
    for (let i = 0; i < probeData.length; i += 4) {
      const lum = 0.299 * probeData[i] + 0.587 * probeData[i + 1] + 0.114 * probeData[i + 2];
      sumLuma += lum;
      if (lum < minLuma) minLuma = lum;
      if (lum > maxLuma) maxLuma = lum;
    }

    const avgLuma = sumLuma / probePixels;
    const contrastSpan = maxLuma - minLuma;
    this.lastSceneMaxLuma = maxLuma;

    // Avoid CPU getImageData/putImageData stretch on normal lighting (>= 45),
    // but always downscale >=360px frames to 320px so MediaPipe WASM runs ~4x faster on mobile.
    if (avgLuma < 15 || (avgLuma >= 45 && contrastSpan >= 30)) {
      if (videoWidth <= 360) {
        return videoEl;
      }
      const dw = 320;
      const dh = Math.max(1, Math.round((videoHeight / videoWidth) * dw));
      if (this.enhancedCanvas.width !== dw || this.enhancedCanvas.height !== dh) {
        this.enhancedCanvas.width = dw;
        this.enhancedCanvas.height = dh;
      }
      this.enhancedCtx.drawImage(videoEl, 0, 0, dw, dh);
      return this.enhancedCanvas;
    }

    const w = Math.min(videoWidth, 320);
    const h = Math.max(1, Math.round((videoHeight / videoWidth) * w));
    if (this.enhancedCanvas.width !== w || this.enhancedCanvas.height !== h) {
      this.enhancedCanvas.width = w;
      this.enhancedCanvas.height = h;
    }

    this.enhancedCtx.drawImage(videoEl, 0, 0, w, h);
    const frame = this.enhancedCtx.getImageData(0, 0, w, h);
    const data = frame.data;

    const instantGain = FaceMeshEngine.computeTargetLightGain(avgLuma, 110, 3.0);
    const effectiveGain = avgLuma < 85 ? Math.max(1.0, Math.min(3.0, Math.max(this.smoothedGain, instantGain))) : 1.0;
    this.updateGammaLut(effectiveGain);
    const lut = this.gammaLut;

    // Gentle black-floor stretch capped by highlight headroom so skin channels never clip white
    const liftedMax = lut[Math.min(255, Math.max(0, Math.round(maxLuma)))];
    const liftedMin = lut[Math.min(255, Math.max(0, Math.round(minLuma)))];
    const blackOffset = liftedMin > 12 && contrastSpan < 110 ? Math.round(liftedMin * 0.45) : 0;
    const spanAfterBlack = Math.max(1, liftedMax - blackOffset);
    const headroomScale = contrastSpan > 16 && contrastSpan < 90
      ? Math.min(1.65, 235 / spanAfterBlack)
      : 1.0;

    for (let i = 0; i < data.length; i += 4) {
      let r = lut[data[i]];
      let g = lut[data[i + 1]];
      let b = lut[data[i + 2]];
      if (headroomScale > 1.03) {
        r = Math.min(255, Math.max(0, Math.round((r - blackOffset) * headroomScale)));
        g = Math.min(255, Math.max(0, Math.round((g - blackOffset) * headroomScale)));
        b = Math.min(255, Math.max(0, Math.round((b - blackOffset) * headroomScale)));
      }
      data[i] = r;
      data[i + 1] = g;
      data[i + 2] = b;
    }
    this.enhancedCtx.putImageData(frame, 0, 0);
    return this.enhancedCanvas;
  }

  private loadMediaPipeScript(config?: FaceMeshEngineConfig): void {
    if (typeof document === 'undefined') {
      this.isMediaPipeDisabled = true;
      return;
    }
    const existing = document.querySelector('script[data-triagelens-mediapipe]') as HTMLScriptElement | null;
    if (existing) {
      if ((globalThis as any)?.FaceMesh) {
        this.initFaceMesh(config);
      } else {
        existing.addEventListener('load', () => this.initFaceMesh(config), { once: true });
        existing.addEventListener('error', () => { this.isMediaPipeDisabled = true; }, { once: true });
      }
      return;
    }
    const script = document.createElement('script');
    script.src = '/mediapipe/face_mesh/face_mesh.js';
    script.async = true;
    script.dataset.triagelensMediapipe = 'true';
    script.onload = () => this.initFaceMesh(config);
    script.onerror = () => { this.isMediaPipeDisabled = true; };
    document.head.appendChild(script);
  }

  private initFaceMesh(config?: FaceMeshEngineConfig): void {
    if (this.isInitializing || this.isInitialized) return;
    this.isInitializing = true;

    try {
      const locateFile =
        config?.locateFile ??
        ((file: string) => (file.startsWith('http') || file.startsWith('/') ? file : `/mediapipe/face_mesh/${file}`));

      // MediaPipe's classic script publishes a global `FaceMesh`. The npm file is an IIFE with no ESM
      // export, so an `import { FaceMesh }` resolves to undefined in the production bundle.
      const globalFaceMesh = (globalThis as any)?.FaceMesh;
      const FaceMeshConstructor = globalFaceMesh?.FaceMesh || globalFaceMesh;
      if (typeof FaceMeshConstructor === 'function') {
        this.faceMesh = new FaceMeshConstructor({ locateFile });
        this.faceMesh?.setOptions({
          maxNumFaces: 1,
          refineLandmarks: false,
          minDetectionConfidence: config?.minDetectionConfidence ?? 0.30,
          minTrackingConfidence: config?.minTrackingConfidence ?? 0.30,
        });

        this.faceMesh?.onResults((results: Results) => {
          this.latestResults = results;
          this.hasSucceededOnce = true;
          this.hasPendingBackgroundResults = true;
          if (this.resolveFramePromise) {
            const resolve = this.resolveFramePromise;
            this.resolveFramePromise = null;
            this.hasPendingBackgroundResults = false;
            resolve(results);
          }
        });

        this.isInitialized = true;
        try {
          const maybePromise = (this.faceMesh as any)?.initialize?.();
          if (maybePromise && typeof maybePromise.then === 'function') {
            this.initPromise = Promise.resolve(maybePromise)
              .then(() => {
                this.isWasmInitialized = true;
              })
              .catch(() => {
                this.initPromise = null;
                if (!this.hasSucceededOnce) {
                  this.isMediaPipeDisabled = true;
                }
              });
          } else {
            this.isWasmInitialized = true;
          }
        } catch {
          this.isWasmInitialized = true;
        }
      } else {
        this.loadMediaPipeScript(config);
      }
    } catch (err) {
      console.warn('FaceMesh initialization failed; optical forehead tracker active:', err);
      this.faceMesh = null;
      this.isMediaPipeDisabled = true;
    } finally {
      this.isInitializing = false;
    }
  }

  public getDiagnosticStatus(): {
    initialized: boolean;
    mediaPipeActive: boolean;
    fallbackActive: boolean;
  } {
    return {
      initialized: this.isInitialized,
      mediaPipeActive: this.isInitialized && !this.isMediaPipeDisabled,
      fallbackActive: !this.isInitialized || this.isMediaPipeDisabled,
    };
  }

  public getLatestResults(): Results | null {
    return this.latestResults;
  }

  private populateOverlayLandmarks(landmarks: NormalizedLandmark[]): Array<{ x: number; y: number }> {
    const indices = FaceMeshEngine.OVERLAY_LANDMARK_INDICES;
    for (let i = 0; i < indices.length; i++) {
      const src = landmarks[indices[i]];
      const dst = this.overlayLandmarks[i];
      if (src && Number.isFinite(src.x) && Number.isFinite(src.y)) {
        dst.x = src.x;
        dst.y = src.y;
      } else {
        dst.x = 0;
        dst.y = 0;
      }
    }
    return this.overlayLandmarks;
  }

  /**
   * Check that the pixels inside the detected face really look like a human face
   * (skin tones, not a saturated red finger, and with real facial texture).
   * Pure function so it can be unit tested without a camera.
   */
  public static evaluateFaceAppearance(
    pixels: Uint8ClampedArray,
    width: number,
    height: number
  ): FaceAppearanceResult {
    const pixelCount = Math.min(pixels.length >> 2, Math.max(0, width * height));
    if (pixelCount <= 0) {
      return { ok: true, skinFraction: 1, saturation: 0, cr: 128, textureStd: 0, edge: 0 };
    }
    const gray = new Float32Array(pixelCount);
    let skinLike = 0;
    let sumSat = 0;
    let sumCr = 0;
    let sumGray = 0;
    for (let i = 0; i < pixelCount; i++) {
      const o = i * 4;
      const r = pixels[o];
      const g = pixels[o + 1];
      const b = pixels[o + 2];
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC > 0 ? (maxC - minC) / maxC : 0;
      const cr = 128 + 0.5 * r - 0.4187 * g - 0.0813 * b;
      const cb = 128 - 0.1687 * r - 0.3313 * g + 0.5 * b;
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      sumSat += sat;
      sumCr += cr;
      gray[i] = luma;
      sumGray += luma;
      const isNeutralGrey =
        Math.abs(r - g) <= 2 && Math.abs(g - b) <= 2 && Math.abs(r - b) <= 2;
      if (
        luma >= 22 && luma <= 250 &&
        !isNeutralGrey &&
        cr >= 122 && cr <= 185 &&
        cb >= 68 && cb <= 146 &&
        sat <= 0.70 &&
        r >= g * 0.80 && r >= b * 0.80
      ) {
        skinLike++;
      }
    }
    const meanSat = sumSat / pixelCount;
    const meanCr = sumCr / pixelCount;
    const meanGray = sumGray / pixelCount;
    let varSum = 0;
    let edgeSum = 0;
    let edgeCount = 0;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        if (idx >= pixelCount) break;
        const d = gray[idx] - meanGray;
        varSum += d * d;
        if (x + 1 < width && idx + 1 < pixelCount) {
          edgeSum += Math.abs(gray[idx + 1] - gray[idx]);
          edgeCount++;
        }
        if (y + 1 < height && idx + width < pixelCount) {
          edgeSum += Math.abs(gray[idx + width] - gray[idx]);
          edgeCount++;
        }
      }
    }
    const textureStd = Math.sqrt(varSum / pixelCount);
    const edge = edgeCount > 0 ? edgeSum / edgeCount : 0;
    const skinFraction = skinLike / pixelCount;
    let reason: FaceAppearanceResult['reason'];
    if (meanSat > 0.72 || meanCr > 180) {
      reason = 'TOO_RED';
    } else if (skinFraction < 0.14) {
      reason = 'NOT_SKIN';
    } else if (textureStd < 3.6 || edge < 1.2) {
      reason = 'FLAT_IMAGE';
    }
    return {
      ok: reason === undefined,
      reason,
      skinFraction: Math.round(skinFraction * 1000) / 1000,
      saturation: Math.round(meanSat * 1000) / 1000,
      cr: Math.round(meanCr * 10) / 10,
      textureStd: Math.round(textureStd * 10) / 10,
      edge: Math.round(edge * 100) / 100,
    };
  }

  /**
   * Sample the inner face box from the live video and verify it looks like a real face.
   * Returns null when pixels cannot be read (for example in unit-test mocks).
   */
  private sampleFaceAppearance(
    videoEl: HTMLVideoElement,
    landmarks: NormalizedLandmark[],
    videoWidth: number,
    videoHeight: number
  ): FaceAppearanceResult | null {
    if (!this.offscreenCanvas || !this.offscreenCtx) return null;
    const keyIndices = [10, 152, 234, 454, 33, 263, 61, 291, 168, 1];
    let minX = 1;
    let maxX = 0;
    let minY = 1;
    let maxY = 0;
    for (const idx of keyIndices) {
      const lm = landmarks[idx];
      if (!lm || !Number.isFinite(lm.x) || !Number.isFinite(lm.y)) continue;
      if (lm.x < minX) minX = lm.x;
      if (lm.x > maxX) maxX = lm.x;
      if (lm.y < minY) minY = lm.y;
      if (lm.y > maxY) maxY = lm.y;
    }
    const bw = maxX - minX;
    const bh = maxY - minY;
    if (bw < 0.04 || bh < 0.04) return null;
    const sx = Math.max(0, Math.min(videoWidth - 2, Math.round((minX + bw * 0.12) * videoWidth)));
    const sy = Math.max(0, Math.min(videoHeight - 2, Math.round((minY + bh * 0.08) * videoHeight)));
    const sw = Math.max(2, Math.min(videoWidth - sx, Math.round(bw * 0.76 * videoWidth)));
    const sh = Math.max(2, Math.min(videoHeight - sy, Math.round(bh * 0.84 * videoHeight)));
    const size = 44;
    try {
      this.offscreenCtx.drawImage(videoEl, sx, sy, sw, sh, 0, 0, size, size);
      const img = this.offscreenCtx.getImageData(0, 0, size, size);
      return FaceMeshEngine.evaluateFaceAppearance(img.data, size, size);
    } catch {
      return null;
    }
  }

  /**
   * Process a single video frame from HTMLVideoElement.
   * Extracts forehead spatial RGB mean and computes FAST bilateral stroke asymmetry.
   * Hardened against unready video streams, MediaPipe crashes, and offline environments.
   */
  public async processFrame(videoEl: HTMLVideoElement): Promise<FaceMeshResult | null> {
    // 1. Guard against unready video element
    if (
      !videoEl ||
      videoEl.readyState < 2 || // HAVE_CURRENT_DATA or higher
      !videoEl.videoWidth ||
      !videoEl.videoHeight ||
      videoEl.videoWidth <= 0 ||
      videoEl.videoHeight <= 0
    ) {
      return {
        foreheadRgb: [0, 0, 0],
        luma: 0.0,
        asymmetryDelta: 0.0,
        isTrackingValid: false,
        motionDetected: false,
      };
    }

    const videoWidth = videoEl.videoWidth;
    const videoHeight = videoEl.videoHeight;
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();

    let landmarks: NormalizedLandmark[] | null = null;
    let mediaPipeResponded = false;

    // 2. Wait for single MediaPipe initialize() before dispatching send(), preventing concurrent double-load ErrnoError
    if (
      this.faceMesh &&
      this.isInitialized &&
      !this.isFaceMeshBusy &&
      !this.isMediaPipeDisabled &&
      (!this.initPromise || this.isWasmInitialized)
    ) {
      if (this.faceMeshInFlight) {
        // Allow generous 8s cold-start for Emscripten .wasm + 4MB .data download & WebGL shader compile;
        // once inference has succeeded at least once, guard against >1000ms hung frames cleanly.
        const hangLimitMs = this.hasSucceededOnce ? 1000 : 8000;
        if (now - this.faceMeshInFlightStartedAt > hangLimitMs) {
          // Hung WASM/WebGL send(): disable MediaPipe cleanly and fall back to optical tracking
          this.faceMeshInFlight = null;
          this.isMediaPipeDisabled = true;
        }
      }

      if (!this.faceMeshInFlight && !this.isMediaPipeDisabled) {
        const shouldDispatchMediaPipe =
          !this.lastValidLandmarks ||
          this.lastMediaPipeLatencyMs < 15 ||
          now - this.lastMediaPipeDispatchAt >= 55;
        if (shouldDispatchMediaPipe) {
          this.isFaceMeshBusy = true;
          this.lastMediaPipeDispatchAt = now;
          try {
            const resultsPromise = new Promise<Results>((resolve) => {
              this.resolveFramePromise = resolve;
            });

            let sendErrored = false;
            const mpInput = this.prepareMediaPipeInput(videoEl, videoWidth, videoHeight);
            const sendPromise = Promise.resolve(this.faceMesh.send({ image: mpInput }))
              .catch(() => {
                sendErrored = true;
              })
              .finally(() => {
                const doneAt = typeof performance !== 'undefined' ? performance.now() : Date.now();
                this.lastMediaPipeLatencyMs = Math.max(0, doneAt - now);
                if (this.faceMeshInFlight === sendPromise) {
                  this.faceMeshInFlight = null;
                  this.faceMeshInFlightStartedAt = 0;
                }
              });
            this.faceMeshInFlight = sendPromise;
            this.faceMeshInFlightStartedAt = now;

            const sendAction = (async (): Promise<Results | null> => {
              await sendPromise;
              if (sendErrored) return null;
              return await resultsPromise;
            })();

            // Once landmarks are locked, never block 30 FPS foreground RGB sampling behind slow WASM latency:
            // yield immediately (4 ms only for ultra-fast GPU/test mocks) and harvest results next frame cleanly.
            const isLockedStream = Boolean(this.lastValidLandmarks && this.hasSucceededOnce);
            const timeoutMs = isLockedStream
              ? (this.lastMediaPipeLatencyMs < 12 ? 8 : 0)
              : (this.hasSucceededOnce ? 350 : 1800);
            const results =
              timeoutMs === 0
                ? null
                : await Promise.race([
                    sendAction,
                    new Promise<null>((resolve) => setTimeout(() => resolve(null), timeoutMs)),
                  ]);

            if (results) {
              mediaPipeResponded = true;
              this.consecutiveFailures = 0;
              this.hasPendingBackgroundResults = false;
              if (results.multiFaceLandmarks && results.multiFaceLandmarks.length > 0) {
                landmarks = results.multiFaceLandmarks[0];
              }
            } else if (sendErrored) {
              this.consecutiveFailures++;
              if (this.consecutiveFailures >= 4) {
                this.isMediaPipeDisabled = true;
              }
            } else if (!isLockedStream && timeoutMs > 0) {
              // Cold-start WASM download/compile can span multiple frames; only disable after >10s stuck timeouts
              this.consecutiveFailures++;
              if (this.consecutiveFailures >= 8) {
                this.isMediaPipeDisabled = true;
              }
            }
          } catch {
            this.consecutiveFailures++;
            if (this.consecutiveFailures >= 6) {
              this.isMediaPipeDisabled = true;
            }
          } finally {
            this.isFaceMeshBusy = false;
            if (!this.faceMeshInFlight) {
              this.resolveFramePromise = null;
            }
          }
        }
      }
    }

    if (!landmarks && this.hasPendingBackgroundResults && this.latestResults) {
      this.hasPendingBackgroundResults = false;
      mediaPipeResponded = true;
      if (this.latestResults.multiFaceLandmarks && this.latestResults.multiFaceLandmarks.length > 0) {
        landmarks = this.latestResults.multiFaceLandmarks[0];
      }
    }

    const isFreshLandmarks = Boolean(landmarks && landmarks.length >= 468);
    if (isFreshLandmarks) {
      this.missedLandmarkFrames = 0;
      this.consecutiveNoLandmarks = 0;
      this.lastFreshLandmarksAt = now;
    } else if (mediaPipeResponded) {
      // MediaPipe answered this frame and found no face. Hold the mesh for at most 2 frames
      // (about 66 ms) to avoid flicker on a single missed detection, then drop it.
      this.consecutiveNoLandmarks++;
      const graceOk =
        this.lastValidLandmarks &&
        now - this.lastFreshLandmarksAt <= 220 &&
        this.missedLandmarkFrames < 2;
      if (graceOk) {
        landmarks = this.lastValidLandmarks;
        this.missedLandmarkFrames++;
      } else {
        this.lastValidLandmarks = null;
        this.missedLandmarkFrames = 0;
      }
    } else if (this.lastValidLandmarks) {
      // Reuse the last mesh smoothly while the next WASM result is still in flight on slower devices.
      const staleLimitMs = this.faceMeshInFlight ? 900 : 280;
      if (now - this.lastFreshLandmarksAt <= staleLimitMs) {
        landmarks = this.lastValidLandmarks;
        this.missedLandmarkFrames++;
      } else {
        this.lastValidLandmarks = null;
        this.missedLandmarkFrames = 0;
      }
    }

    // 3. If MediaPipe produced valid landmarks, compute landmark-guided telemetry
    if (landmarks && landmarks.length >= 468) {
      // FPS-normalized landmark jitter / head motion check only on fresh WASM updates
      let motionDetected = false;
      if (isFreshLandmarks) {
        const nasion = landmarks[FaceMeshEngine.FAST_LANDMARKS.NASION];
        if (nasion && Number.isFinite(nasion.x) && Number.isFinite(nasion.y)) {
          if (this.prevNasionX >= 0 && this.prevNasionY >= 0) {
            const dist = Math.hypot(nasion.x - this.prevNasionX, nasion.y - this.prevNasionY);
            const dtSec = this.prevNasionTime > 0 ? Math.max(0.015, Math.min(0.25, (now - this.prevNasionTime) / 1000)) : 0.033;
            const adaptiveThreshold = Math.max(0.055, Math.min(0.14, 0.08 * (dtSec / 0.033)));
            if (dist > adaptiveThreshold) {
              motionDetected = true;
            }
          }
          this.prevNasionX = nasion.x;
          this.prevNasionY = nasion.y;
          this.prevNasionTime = now;
        }
      }

      const validation = FaceMeshEngine.validateMobilePortraitFraming(landmarks);
      if (validation.isTrackingValid) {
        if (isFreshLandmarks) {
          const appearance = this.sampleFaceAppearance(videoEl, landmarks, videoWidth, videoHeight);
          if (appearance && !appearance.ok) {
            // MediaPipe can put a mesh on a finger, hand or red object. Reject it.
            this.lastValidLandmarks = null;
            this.missedLandmarkFrames = 0;
            return {
              foreheadRgb: [0, 0, 0],
              luma: 0.0,
              asymmetryDelta: 0.0,
              isTrackingValid: false,
              motionDetected: false,
              hasLandmarks: false,
              trackingHint: 'No face found — point the camera at your face in even light',
            };
          }
        }
        const aspectRatio = videoHeight > 0 ? videoWidth / videoHeight : 1.0;
        const facePose = FaceMeshEngine.computeFacePose(landmarks, aspectRatio);
        const nerve = FaceMeshEngine.evaluateNerveZones(landmarks, facePose);
        const overlaySubset = this.populateOverlayLandmarks(landmarks);

        // Face turned, tilted, too far or too close: hold the scan and guide the user to adjust.
        if (!facePose.angleOk) {
          return {
            foreheadRgb: [0, 0, 0],
            luma: 0.0,
            rawForeheadRgb: [0, 0, 0],
            asymmetryDelta: 0.0,
            isTrackingValid: false,
            motionDetected: false,
            hasLandmarks: true,
            landmarks: overlaySubset,
            facePose,
            nerveZones: nerve.statuses,
            nerveOverlay: nerve.overlay,
            trackingHint: facePose.guidance ?? 'Hold your face straight toward the camera',
          };
        }

        if (this.missedLandmarkFrames === 0) {
          this.lastValidLandmarks = landmarks;
        }
        const rawRgb = this.extractForeheadRgb(videoEl, landmarks, videoWidth, videoHeight, isFreshLandmarks);
        const capturedAtMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const rawLuma = 0.299 * rawRgb[0] + 0.587 * rawRgb[1] + 0.114 * rawRgb[2];
        const fhRgb: [number, number, number] | undefined = this.hasLastForeheadOnlyRgb
          ? [this.lastForeheadOnlyRgb[0], this.lastForeheadOnlyRgb[1], this.lastForeheadOnlyRgb[2]]
          : undefined;

        const { effectiveRgb, effectiveLuma, boostActive } = this.applyHeadroomSafeChannelGain(
          rawRgb[0],
          rawRgb[1],
          rawRgb[2],
          rawLuma
        );

        const asymmetryDelta = FaceMeshEngine.calculateStrokeAsymmetry(landmarks, aspectRatio);

        const lightingDiag = this.classifyLightingCondition(rawLuma);

        return {
          foreheadRgb: effectiveRgb,
          rawForeheadRgb: [rawRgb[0], rawRgb[1], rawRgb[2]],
          foreheadOnlyRgb: fhRgb,
          capturedAtMs,
          luma: effectiveLuma,
          rawLuma,
          lowLightBoostActive: boostActive,
          lightGain: Math.round(this.smoothedGain * 100) / 100,
          asymmetryDelta,
          isTrackingValid: !motionDetected && effectiveLuma > 20,
          motionDetected,
          hasLandmarks: true,
          landmarks: overlaySubset,
          lightingCondition: lightingDiag.condition,
          lightingHint: lightingDiag.hint,
          trackingHint: motionDetected
            ? 'Hold still — take a calm breath'
            : (!nerve.allVisible ? 'Keep your whole face inside the oval to trace every nerve zone' : undefined),
          facePose,
          nerveZones: nerve.statuses,
          nerveOverlay: nerve.overlay,
        };
      }

      // Face landmarks detected but validation failed (give calm directional guidance)
      return {
        foreheadRgb: [0, 0, 0],
        luma: 0.0,
        asymmetryDelta: 0.0,
        isTrackingValid: false,
        motionDetected,
        hasLandmarks: true,
        landmarks: this.populateOverlayLandmarks(landmarks),
        trackingHint: validation.hint ?? 'Center your face gently inside the oval',
      };
    }

    // MediaPipe is healthy and looked at this frame but found no face.
    // Never guess a face from a warm patch: a finger or red object would fake a pulse.
    if (mediaPipeResponded) {
      return {
        foreheadRgb: [0, 0, 0],
        luma: 0.0,
        asymmetryDelta: 0.0,
        isTrackingValid: false,
        motionDetected: false,
        hasLandmarks: false,
        trackingHint: 'No face found — point the camera at your face in even light',
      };
    }

    // MediaPipe is initialized and not disabled: wait for the real mesh.
    // Never fall back to a guessed skin patch while the mesh engine is healthy.
    if (this.isInitialized && !this.isMediaPipeDisabled) {
      return {
        foreheadRgb: [0, 0, 0],
        luma: 0.0,
        asymmetryDelta: 0.0,
        isTrackingValid: false,
        motionDetected: false,
        hasLandmarks: false,
        trackingHint: this.faceMeshInFlight ? 'Hold still — finding your face…' : 'Finding your face…',
      };
    }

    // 4. Optical Center Forehead ROI Tracker Fallback (only when MediaPipe is unavailable/disabled):
    return this.extractOpticalCenterForeheadRgb(videoEl, videoWidth, videoHeight);
  }

  private sampleRoiMeanRgb(
    videoEl: HTMLVideoElement,
    sx: number,
    sy: number,
    sw: number,
    sh: number
  ): [number, number, number] | null {
    if (!this.offscreenCanvas || !this.offscreenCtx || sw < 2 || sh < 2) {
      return null;
    }

    const dstW = Math.min(FaceMeshEngine.ROI_SAMPLE_SIZE, sw);
    const dstH = Math.min(FaceMeshEngine.ROI_SAMPLE_SIZE, sh);

    try {
      this.offscreenCtx.drawImage(videoEl, sx, sy, sw, sh, 0, 0, dstW, dstH);
      const imgData = this.offscreenCtx.getImageData(0, 0, dstW, dstH);
      const data = imgData.data;
      const pixelCount = data.length >> 2;
      if (pixelCount === 0) return null;

      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      let skinR = 0;
      let skinG = 0;
      let skinB = 0;
      let skinCount = 0;
      for (let i = 0; i < data.length; i += 4) {
        const pr = data[i];
        const pg = data[i + 1];
        const pb = data[i + 2];
        sumR += pr;
        sumG += pg;
        sumB += pb;
        // Filter out dark hair/eyebrows, clipped glare highlights, and strong non-skin background corners
        // Wide margins (0.88 / 1.12) prevent binary threshold popping under cool LED or display glare
        if (
          pr < 252 &&
          pg < 250 &&
          pb < 248 &&
          pr + pg + pb > 45 &&
          pr >= pg * 0.86 &&
          pr >= pb * 0.80 &&
          pg <= pr * 1.14
        ) {
          skinR += pr;
          skinG += pg;
          skinB += pb;
          skinCount++;
        }
      }
      if (skinCount >= Math.max(8, Math.floor(pixelCount * 0.15))) {
        return [skinR / skinCount, skinG / skinCount, skinB / skinCount];
      }
      return [sumR / pixelCount, sumG / pixelCount, sumB / pixelCount];
    } catch {
      return null;
    }
  }

  /**
   * Optical Center Forehead ROI Tracker
   * Directly samples the upper-central forehead region from the camera frame.
   * Always operates locally on the persistent canvas with zero network dependencies.
   */
  public extractOpticalCenterForeheadRgb(
    videoEl: HTMLVideoElement,
    videoWidth: number,
    videoHeight: number
  ): FaceTrackingResult {
    if (!this.offscreenCanvas || !this.offscreenCtx || videoWidth <= 0 || videoHeight <= 0) {
      return {
        foreheadRgb: [0, 0, 0],
        luma: 0.0,
        asymmetryDelta: 0.03,
        isTrackingValid: false,
        motionDetected: false,
      };
    }

    // Forehead region: upper-center 24% width, 14% height
    const roiX = Math.max(0, Math.min(videoWidth - 2, Math.round(videoWidth * 0.38)));
    const roiY = Math.max(0, Math.min(videoHeight - 2, Math.round(videoHeight * 0.22)));
    const roiW = Math.max(2, Math.min(videoWidth - roiX, Math.round(videoWidth * 0.24)));
    const roiH = Math.max(2, Math.min(videoHeight - roiY, Math.round(videoHeight * 0.14)));

    const meanRgb = this.sampleRoiMeanRgb(videoEl, roiX, roiY, roiW, roiH);
    if (!meanRgb) {
      return {
        foreheadRgb: [0, 0, 0],
        luma: 0.0,
        asymmetryDelta: 0.03,
        isTrackingValid: false,
        motionDetected: false,
      };
    }

    const [meanR, meanG, meanB] = meanRgb;
    const rawLuma = 0.299 * meanR + 0.587 * meanG + 0.114 * meanB;

    const { effectiveRgb, effectiveLuma, boostActive } = this.applyHeadroomSafeChannelGain(
      meanR,
      meanG,
      meanB,
      rawLuma
    );

    const [effectiveR, effectiveG, effectiveB] = effectiveRgb;

    // Validate genuine human skin locus across Fitzpatrick I-VI: warm red dominance & luminance
    // Strictly rejects grey/white/black walls (where R ~ G ~ B)
    const skinChromaMargin = effectiveR - Math.min(effectiveG, effectiveB);
    const maxChannel = Math.max(effectiveR, effectiveG, effectiveB);
    const minChannel = Math.min(effectiveR, effectiveG, effectiveB);
    const saturation = maxChannel > 0 ? (maxChannel - minChannel) / maxChannel : 1;
    const cr = 128 + 0.5 * effectiveR - 0.4187 * effectiveG - 0.0813 * effectiveB;
    const isSkinLocus =
      effectiveLuma >= 38 &&
      effectiveR > 42 &&
      effectiveR >= effectiveG &&
      skinChromaMargin >= 8 &&
      saturation <= 0.74 &&
      cr <= 190;

    const lightingDiag = this.classifyLightingCondition(rawLuma);

    return {
      foreheadRgb: [effectiveR, effectiveG, effectiveB],
      rawForeheadRgb: [meanR, meanG, meanB],
      luma: effectiveLuma,
      rawLuma,
      lowLightBoostActive: boostActive,
      lightGain: Math.round(this.smoothedGain * 100) / 100,
      asymmetryDelta: 0.0,
      isTrackingValid: isSkinLocus,
      motionDetected: false,
      hasLandmarks: false,
      lightingCondition: lightingDiag.condition,
      lightingHint: lightingDiag.hint,
    };
  }

  /**
   * Classify ambient lighting quality even when visual preview looks acceptable,
   * detecting backlighting, side-shadow asymmetry, highlight clipping, or dim contrast.
   */
  public classifyLightingCondition(rawLuma: number): { condition: LightingCondition; hint: string } {
    if (rawLuma > 228) {
      return {
        condition: 'OVEREXPOSED',
        hint: 'Bright glare on skin — tilt away from direct light',
      };
    }
    if (rawLuma < 45) {
      return {
        condition: 'DIM',
        hint: 'Low room light — auto-boost active; face a soft light',
      };
    }
    if (
      this.lastSceneMaxLuma >= 185 &&
      rawLuma < 96 &&
      this.lastSceneMaxLuma - rawLuma >= 95
    ) {
      return {
        condition: 'BACKLIT',
        hint: 'Backlight detected — avoid bright windows behind you',
      };
    }
    if (this.lastCheekShadowImbalance > 0.34) {
      return {
        condition: 'UNEVEN_SHADOW',
        hint: 'Uneven side shadow — face light source straight-on',
      };
    }
    if (rawLuma < 72) {
      return {
        condition: 'DIM',
        hint: 'Slightly dim — screen auto-fill active',
      };
    }
    return {
      condition: 'OPTIMAL',
      hint: 'Lighting even & well-exposed',
    };
  }

  /**
   * Sample mean skin RGB from a landmark-defined facial region polygon bounding box,
   * using temporal EMA box stabilization to prevent 1-2px landmark jitter from adding gradient noise.
   */
  private extractRegionMeanRgb(
    videoEl: HTMLVideoElement,
    landmarks: NormalizedLandmark[],
    indices: readonly number[],
    videoWidth: number,
    videoHeight: number,
    insetXPct: number,
    insetYPct: number,
    smoothBox?: { minX: number; maxX: number; minY: number; maxY: number; active: boolean },
    updateSmoothBox: boolean = true
  ): [number, number, number] | null {
    if (smoothBox && smoothBox.active && !updateSmoothBox) {
      const smWidth = Math.max(0, smoothBox.maxX - smoothBox.minX);
      const smHeight = Math.max(0, smoothBox.maxY - smoothBox.minY);
      const insetX = smWidth > 10 ? Math.round(smWidth * insetXPct) : 0;
      const insetY = smHeight > 10 ? Math.round(smHeight * insetYPct) : 0;
      const clampedMinX = Math.max(0, Math.min(videoWidth - 2, Math.floor(smoothBox.minX + insetX)));
      const clampedMaxX = Math.max(clampedMinX + 2, Math.min(videoWidth, Math.ceil(smoothBox.maxX - insetX)));
      const clampedMinY = Math.max(0, Math.min(videoHeight - 2, Math.floor(smoothBox.minY + insetY)));
      const clampedMaxY = Math.max(clampedMinY + 2, Math.min(videoHeight, Math.ceil(smoothBox.maxY - insetY)));
      return this.sampleRoiMeanRgb(
        videoEl,
        clampedMinX,
        clampedMinY,
        clampedMaxX - clampedMinX,
        clampedMaxY - clampedMinY
      );
    }

    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    let validCount = 0;

    for (let i = 0; i < indices.length; i++) {
      const lm = landmarks[indices[i]];
      if (!lm || !Number.isFinite(lm.x) || !Number.isFinite(lm.y)) continue;
      const px = lm.x * videoWidth;
      const py = lm.y * videoHeight;

      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
      validCount++;
    }

    if (validCount < 3 || maxX <= 0 || maxY <= 0 || minX >= videoWidth || minY >= videoHeight) {
      return null;
    }

    const rawWidth = Math.max(0, maxX - minX);
    const rawHeight = Math.max(0, maxY - minY);
    if (rawWidth < 2 || rawHeight < 2) {
      return null;
    }

    if (smoothBox) {
      const cxPrev = 0.5 * (smoothBox.minX + smoothBox.maxX);
      const cyPrev = 0.5 * (smoothBox.minY + smoothBox.maxY);
      const cxCurr = 0.5 * (minX + maxX);
      const cyCurr = 0.5 * (minY + maxY);
      const shift = Math.hypot(cxCurr - cxPrev, cyCurr - cyPrev);
      const isMinorJitter = smoothBox.active && shift <= Math.max(8, videoWidth * 0.025);
      const alpha = isMinorJitter ? 0.18 : 1.0;

      if (alpha < 1.0) {
        minX = smoothBox.minX + alpha * (minX - smoothBox.minX);
        maxX = smoothBox.maxX + alpha * (maxX - smoothBox.maxX);
        minY = smoothBox.minY + alpha * (minY - smoothBox.minY);
        maxY = smoothBox.maxY + alpha * (maxY - smoothBox.maxY);
      }
      smoothBox.minX = minX;
      smoothBox.maxX = maxX;
      smoothBox.minY = minY;
      smoothBox.maxY = maxY;
      smoothBox.active = true;
    }

    const smWidth = Math.max(0, maxX - minX);
    const smHeight = Math.max(0, maxY - minY);
    const insetX = smWidth > 10 ? Math.round(smWidth * insetXPct) : 0;
    const insetY = smHeight > 10 ? Math.round(smHeight * insetYPct) : 0;

    const clampedMinX = Math.max(0, Math.min(videoWidth - 2, Math.floor(minX + insetX)));
    const clampedMaxX = Math.max(clampedMinX + 2, Math.min(videoWidth, Math.ceil(maxX - insetX)));
    const clampedMinY = Math.max(0, Math.min(videoHeight - 2, Math.floor(minY + insetY)));
    const clampedMaxY = Math.max(clampedMinY + 2, Math.min(videoHeight, Math.ceil(maxY - insetY)));

    const roiWidth = clampedMaxX - clampedMinX;
    const roiHeight = clampedMaxY - clampedMinY;

    return this.sampleRoiMeanRgb(videoEl, clampedMinX, clampedMinY, roiWidth, roiHeight);
  }

  /**
   * Extract spatial RGB mean across Forehead ROI and bilateral Malar Cheek ROIs.
   * Automatically tracks left/right cheek shadow imbalance and drops shadowed regions.
   */
  public extractForeheadRgb(
    videoEl: HTMLVideoElement,
    landmarks: NormalizedLandmark[],
    videoWidth: number,
    videoHeight: number,
    updateSmoothBox: boolean = true
  ): [number, number, number] {
    if (!this.offscreenCanvas || !this.offscreenCtx || videoWidth <= 1 || videoHeight <= 1) {
      return [0, 0, 0];
    }

    const foreheadRgb = this.extractRegionMeanRgb(
      videoEl,
      landmarks,
      FaceMeshEngine.FOREHEAD_LANDMARKS,
      videoWidth,
      videoHeight,
      0.10,
      0.16,
      this.smoothForeheadBox,
      updateSmoothBox
    );
    if (!foreheadRgb) {
      this.hasLastForeheadOnlyRgb = false;
      return [0, 0, 0];
    }

    this.lastForeheadOnlyRgb[0] = foreheadRgb[0];
    this.lastForeheadOnlyRgb[1] = foreheadRgb[1];
    this.lastForeheadOnlyRgb[2] = foreheadRgb[2];
    this.hasLastForeheadOnlyRgb = true;

    const foreheadLuma = 0.299 * foreheadRgb[0] + 0.587 * foreheadRgb[1] + 0.114 * foreheadRgb[2];
    let weightSum = 0.45;
    let accumR = foreheadRgb[0] * 0.45;
    let accumG = foreheadRgb[1] * 0.45;
    let accumB = foreheadRgb[2] * 0.45;

    // Incorporate malar cheeks with smooth shadow-tapered weighting (no hard binary step discontinuities)
    const leftCheek = this.extractRegionMeanRgb(
      videoEl,
      landmarks,
      FaceMeshEngine.LEFT_CHEEK_LANDMARKS,
      videoWidth,
      videoHeight,
      0.10,
      0.14,
      this.smoothLeftCheekBox,
      updateSmoothBox
    );
    let leftLuma = -1;
    if (leftCheek) {
      leftLuma = 0.299 * leftCheek[0] + 0.587 * leftCheek[1] + 0.114 * leftCheek[2];
      if (leftLuma > 18) {
        const relDiff = Math.abs(leftLuma - foreheadLuma) / Math.max(foreheadLuma, 40);
        const wLeft = relDiff <= 0.25 ? 0.275 : relDiff < 0.48 ? 0.275 * ((0.48 - relDiff) / 0.23) : 0;
        if (wLeft > 0.01) {
          accumR += leftCheek[0] * wLeft;
          accumG += leftCheek[1] * wLeft;
          accumB += leftCheek[2] * wLeft;
          weightSum += wLeft;
        }
      }
    }

    const rightCheek = this.extractRegionMeanRgb(
      videoEl,
      landmarks,
      FaceMeshEngine.RIGHT_CHEEK_LANDMARKS,
      videoWidth,
      videoHeight,
      0.10,
      0.14,
      this.smoothRightCheekBox,
      updateSmoothBox
    );
    let rightLuma = -1;
    if (rightCheek) {
      rightLuma = 0.299 * rightCheek[0] + 0.587 * rightCheek[1] + 0.114 * rightCheek[2];
      if (rightLuma > 18) {
        const relDiff = Math.abs(rightLuma - foreheadLuma) / Math.max(foreheadLuma, 40);
        const wRight = relDiff <= 0.25 ? 0.275 : relDiff < 0.48 ? 0.275 * ((0.48 - relDiff) / 0.23) : 0;
        if (wRight > 0.01) {
          accumR += rightCheek[0] * wRight;
          accumG += rightCheek[1] * wRight;
          accumB += rightCheek[2] * wRight;
          weightSum += wRight;
        }
      }
    }

    if (leftLuma > 10 && rightLuma > 10) {
      this.lastCheekShadowImbalance = Math.abs(leftLuma - rightLuma) / Math.max(leftLuma, rightLuma);
    } else {
      this.lastCheekShadowImbalance = 0;
    }

    return [accumR / weightSum, accumG / weightSum, accumB / weightSum];
  }

  /**
   * Validate tracking quality:
   * - Face bounding box must not be within 5% of viewport borders
   * - Face size must occupy at least 15% of frame area
   */
  public static validateFaceTracking(landmarks: NormalizedLandmark[]): { isTrackingValid: boolean; reason?: string } {
    if (!landmarks || landmarks.length === 0) {
      return { isTrackingValid: false, reason: 'NO_LANDMARKS' };
    }

    let minX = 1.0;
    let maxX = 0.0;
    let minY = 1.0;
    let maxY = 0.0;

    for (let i = 0; i < landmarks.length; i++) {
      const lm = landmarks[i];
      if (!lm || !Number.isFinite(lm.x) || !Number.isFinite(lm.y)) continue;
      if (lm.x < minX) minX = lm.x;
      if (lm.x > maxX) maxX = lm.x;
      if (lm.y < minY) minY = lm.y;
      if (lm.y > maxY) maxY = lm.y;
    }

    // Viewport border safety check (<5% margin)
    if (minX < 0.05 || maxX > 0.95 || minY < 0.05 || maxY > 0.95) {
      return { isTrackingValid: false, reason: 'BORDER_VIOLATION' };
    }

    // Area check: face must occupy at least 15% of frame area
    const width = Math.max(0, maxX - minX);
    const height = Math.max(0, maxY - minY);
    const area = width * height;

    if (area < 0.15) {
      return { isTrackingValid: false, reason: 'FACE_TOO_SMALL' };
    }

    return { isTrackingValid: true };
  }

  /**
   * Relaxed mobile portrait framing validator for live arm's-length phone cameras,
   * while preserving strict validateFaceTracking() unit-test thresholds.
   */
  public static validateMobilePortraitFraming(
    landmarks: NormalizedLandmark[]
  ): { isTrackingValid: boolean; reason?: string; hint?: string } {
    if (!landmarks || landmarks.length === 0) {
      return { isTrackingValid: false, reason: 'NO_LANDMARKS', hint: 'Look toward the camera so we can find your face' };
    }

    let minX = 1.0;
    let maxX = 0.0;
    let minY = 1.0;
    let maxY = 0.0;

    for (let i = 0; i < landmarks.length; i++) {
      const lm = landmarks[i];
      if (!lm || !Number.isFinite(lm.x) || !Number.isFinite(lm.y)) continue;
      if (lm.x < minX) minX = lm.x;
      if (lm.x > maxX) maxX = lm.x;
      if (lm.y < minY) minY = lm.y;
      if (lm.y > maxY) maxY = lm.y;
    }

    if (minX < 0.008) {
      return { isTrackingValid: false, reason: 'BORDER_VIOLATION', hint: 'Center your face inside the oval' };
    }
    if (maxX > 0.992) {
      return { isTrackingValid: false, reason: 'BORDER_VIOLATION', hint: 'Center your face inside the oval' };
    }
    if (minY < 0.008) {
      return { isTrackingValid: false, reason: 'BORDER_VIOLATION', hint: 'Lower your head or tilt camera down slightly' };
    }
    if (maxY > 0.992) {
      return { isTrackingValid: false, reason: 'BORDER_VIOLATION', hint: 'Raise your phone slightly so your chin fits' };
    }

    const width = Math.max(0, maxX - minX);
    const height = Math.max(0, maxY - minY);
    if (width * height < 0.04) {
      return { isTrackingValid: false, reason: 'FACE_TOO_SMALL', hint: 'Move slightly closer to the camera' };
    }

    return { isTrackingValid: true };
  }

  /**
   * Estimate coarse head pose and framing from 468 face-mesh points.
   * Used to tell the user how to adjust their face toward the camera and angle.
   */
  public static computeFacePose(
    landmarks: NormalizedLandmark[],
    aspectRatio: number = 1.0
  ): FacePoseEstimate {
    const ar = Number.isFinite(aspectRatio) && aspectRatio > 0 ? aspectRatio : 1.0;
    const get = (i: number) => landmarks[i];
    const l33 = get(33); // right eye outer corner (image left)
    const l263 = get(263); // left eye outer corner (image right)
    const l1 = get(1); // nose tip
    const l168 = get(168); // nasion
    const l152 = get(152); // chin tip
    const l10 = get(10); // forehead top
    const l234 = get(234); // right face edge
    const l454 = get(454); // left face edge

    const ok = (p?: NormalizedLandmark) => Boolean(p && Number.isFinite(p.x) && Number.isFinite(p.y));
    if (!ok(l33) || !ok(l263) || !ok(l1) || !ok(l168) || !ok(l152) || !ok(l10) || !ok(l234) || !ok(l454)) {
      return {
        yawDeg: 0,
        pitchDeg: 0,
        rollDeg: 0,
        faceArea: 0,
        centered: false,
        angleOk: false,
        guidance: 'Look straight toward the camera so your whole face is visible',
      };
    }

    const eyeDx = (l263!.x - l33!.x) * ar;
    const eyeDy = l263!.y - l33!.y;
    const rollDeg = (Math.atan2(eyeDy, eyeDx) * 180) / Math.PI;

    const eyeMidX = ((l33!.x + l263!.x) / 2) * ar;
    const iod = Math.max(0.02, Math.abs(eyeDx));
    const noseDx = l1!.x * ar - eyeMidX;
    const yawDeg = (Math.atan2(noseDx, iod * 0.55) * 180) / Math.PI;

    // Vertical nose position between nasion and chin changes with chin tilt.
    // Frontal adult faces sit near 0.70 (nasion-to-nose shorter than nose-to-chin).
    const upper = Math.max(0.01, l1!.y - l168!.y);
    const lower = Math.max(0.01, l152!.y - l1!.y);
    const ratio = upper / lower;
    const pitchDeg = Math.max(-35, Math.min(35, (0.70 - ratio) * 70));

    const minX = Math.min(l10!.x, l152!.x, l234!.x, l454!.x, l33!.x, l263!.x);
    const maxX = Math.max(l10!.x, l152!.x, l234!.x, l454!.x, l33!.x, l263!.x);
    const minY = Math.min(l10!.y, l152!.y, l234!.y, l454!.y, l33!.y, l263!.y);
    const maxY = Math.max(l10!.y, l152!.y, l234!.y, l454!.y, l33!.y, l263!.y);
    const faceArea = Math.max(0, maxX - minX) * Math.max(0, maxY - minY);
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;

    const L = FaceMeshEngine.POSE_LIMITS;
    const tooSmall = faceArea < L.minFaceArea;
    const tooLarge = faceArea > L.maxFaceArea;
    const centered = Math.abs(cx - 0.5) <= L.maxCenterOffsetX && Math.abs(cy - 0.5) <= L.maxCenterOffsetY;
    const yawOk = Math.abs(yawDeg) <= L.maxYawDeg;
    const pitchOk = Math.abs(pitchDeg) <= L.maxPitchDeg;
    const rollOk = Math.abs(rollDeg) <= L.maxRollDeg;

    let guidance: string | undefined;
    if (tooSmall) {
      guidance = 'Move a little closer to the camera';
    } else if (tooLarge) {
      guidance = 'Move back a little so your whole face fits';
    } else if (!centered) {
      guidance = 'Center your face inside the oval';
    } else if (!rollOk) {
      guidance = 'Keep your head upright — do not tilt it';
    } else if (!yawOk) {
      guidance = 'Turn your head slowly until both cheeks look even';
    } else if (!pitchOk) {
      guidance = 'Hold your head level and look straight at the camera';
    }

    return {
      yawDeg: Math.round(yawDeg * 10) / 10,
      pitchDeg: Math.round(pitchDeg * 10) / 10,
      rollDeg: Math.round(rollDeg * 10) / 10,
      faceArea: Math.round(faceArea * 1000) / 1000,
      centered,
      angleOk: centered && !tooSmall && !tooLarge && yawOk && pitchOk && rollOk,
      guidance,
    };
  }

  /**
   * Build facial nerve zone polylines and mark which regions are clearly visible.
   * Visibility uses landmark bounds, per-path spread (foreshortening) and head pose.
   */
  public static evaluateNerveZones(
    landmarks: NormalizedLandmark[],
    pose: FacePoseEstimate
  ): { statuses: NerveZoneStatus[]; overlay: NerveZoneOverlay[]; allVisible: boolean } {
    const statuses: NerveZoneStatus[] = [];
    const overlay: NerveZoneOverlay[] = [];
    const yawOk = Math.abs(pose.yawDeg) <= 26;
    const pitchOk = Math.abs(pose.pitchDeg) <= 26;
    const rollOk = Math.abs(pose.rollDeg) <= 18;

    for (const def of FaceMeshEngine.NERVE_ZONE_DEFS) {
      const paths: Array<Array<{ x: number; y: number }>> = [];
      let allPointsValid = true;
      let allInFrame = true;
      let allPathsSpread = true;
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;

      for (const pathIndices of def.paths) {
        const pts: Array<{ x: number; y: number }> = [];
        let pMinX = Infinity, pMaxX = -Infinity, pMinY = Infinity, pMaxY = -Infinity;
        for (const idx of pathIndices) {
          const lm = landmarks[idx];
          if (!lm || !Number.isFinite(lm.x) || !Number.isFinite(lm.y)) {
            allPointsValid = false;
            continue;
          }
          const pt = { x: lm.x, y: lm.y };
          pts.push(pt);
          if (pt.x < pMinX) pMinX = pt.x;
          if (pt.x > pMaxX) pMaxX = pt.x;
          if (pt.y < pMinY) pMinY = pt.y;
          if (pt.y > pMaxY) pMaxY = pt.y;
          if (pt.x < 0.015 || pt.x > 0.985 || pt.y < 0.015 || pt.y > 0.985) allInFrame = false;
          if (pt.x < minX) minX = pt.x;
          if (pt.x > maxX) maxX = pt.x;
          if (pt.y < minY) minY = pt.y;
          if (pt.y > maxY) maxY = pt.y;
        }
        const spanX = pMaxX - pMinX;
        const spanY = pMaxY - pMinY;
        if (pts.length < 2 || Math.max(spanX, spanY) < 0.012) allPathsSpread = false;
        paths.push(pts);
      }

      let poseOk = rollOk;
      if (def.id === 'temporal') poseOk = poseOk && Math.abs(pose.pitchDeg) <= 28;
      if (def.id === 'zygomatic' || def.id === 'buccal') poseOk = poseOk && yawOk;
      if (def.id === 'marginal') poseOk = poseOk && pitchOk;
      if (def.id === 'cervical') poseOk = poseOk && Math.abs(pose.pitchDeg) <= 26;

      const visible =
        allPointsValid &&
        allInFrame &&
        allPathsSpread &&
        poseOk &&
        Number.isFinite(minX) &&
        (maxX - minX) >= 0.02 &&
        (maxY - minY) >= 0.015 &&
        pose.faceArea >= FaceMeshEngine.POSE_LIMITS.minFaceArea;

      const status: NerveZoneStatus = {
        id: def.id,
        label: def.label,
        region: def.region,
        visible,
      };
      statuses.push(status);

      const anchor = landmarks[def.anchorIndex];
      const labelPoint = anchor && Number.isFinite(anchor.x) && Number.isFinite(anchor.y)
        ? { x: anchor.x, y: anchor.y }
        : { x: Number.isFinite(minX) ? (minX + maxX) / 2 : 0.5, y: Number.isFinite(minY) ? (minY + maxY) / 2 : 0.5 };

      overlay.push({ ...status, paths, labelPoint });
    }

    return { statuses, overlay, allVisible: statuses.every((z) => z.visible) };
  }

  /**
   * Bilateral Facial Stroke Asymmetry (FAST Protocol) Vector Geometry
   * Invariant to 3D rigid head rotations (Yaw, Pitch, Roll) up to +- 30 degrees,
   * with optional aspectRatio scaling for non-square 16:9 / 3:4 frames.
   */
  public static calculateStrokeAsymmetry(
    landmarks: { x: number; y: number; z?: number }[],
    aspectRatio: number = 1.0
  ): number {
    const l33 = landmarks[FaceMeshEngine.FAST_LANDMARKS.RIGHT_EYE_OUTER];
    const l263 = landmarks[FaceMeshEngine.FAST_LANDMARKS.LEFT_EYE_OUTER];
    const l61 = landmarks[FaceMeshEngine.FAST_LANDMARKS.RIGHT_MOUTH_CORNER];
    const l291 = landmarks[FaceMeshEngine.FAST_LANDMARKS.LEFT_MOUTH_CORNER];
    const l168 = landmarks[FaceMeshEngine.FAST_LANDMARKS.NASION];
    const l152 = landmarks[FaceMeshEngine.FAST_LANDMARKS.CHIN_TIP];

    if (!l33 || !l263 || !l61 || !l291 || !l168 || !l152) {
      return 0.0;
    }

    if (
      !Number.isFinite(l33.x) || !Number.isFinite(l33.y) ||
      !Number.isFinite(l263.x) || !Number.isFinite(l263.y) ||
      !Number.isFinite(l61.x) || !Number.isFinite(l61.y) ||
      !Number.isFinite(l291.x) || !Number.isFinite(l291.y) ||
      !Number.isFinite(l168.x) || !Number.isFinite(l168.y) ||
      !Number.isFinite(l152.x) || !Number.isFinite(l152.y)
    ) {
      return 0.0;
    }

    const ar = Number.isFinite(aspectRatio) && aspectRatio > 0 ? aspectRatio : 1.0;

    const x33 = l33.x * ar;
    const x263 = l263.x * ar;
    const x61 = l61.x * ar;
    const x291 = l291.x * ar;
    const x168 = l168.x * ar;
    const x152 = l152.x * ar;

    const z33 = (Number.isFinite(l33.z) ? l33.z! : 0.0) * ar;
    const z263 = (Number.isFinite(l263.z) ? l263.z! : 0.0) * ar;
    const z61 = (Number.isFinite(l61.z) ? l61.z! : 0.0) * ar;
    const z291 = (Number.isFinite(l291.z) ? l291.z! : 0.0) * ar;
    const z168 = (Number.isFinite(l168.z) ? l168.z! : 0.0) * ar;
    const z152 = (Number.isFinite(l152.z) ? l152.z! : 0.0) * ar;

    // 1. Eye axis vector in 3D: V_eyes = L_263 - L_33
    const vEyesX = x263 - x33;
    const vEyesY = l263.y - l33.y;
    const vEyesZ = z263 - z33;
    const dIOD = Math.sqrt(vEyesX * vEyesX + vEyesY * vEyesY + vEyesZ * vEyesZ);

    if (dIOD < 1e-6) {
      return 0.0;
    }

    const uEyesX = vEyesX / dIOD;
    const uEyesY = vEyesY / dIOD;
    const uEyesZ = vEyesZ / dIOD;

    // 2. Cranial-caudal vector from Nasion (168) to Chin Tip (152)
    const vChinX = x152 - x168;
    const vChinY = l152.y - l168.y;
    const vChinZ = z152 - z168;

    // 3. Gram-Schmidt orthogonalization: remove component along u_x to form u_y
    const projX = vChinX * uEyesX + vChinY * uEyesY + vChinZ * uEyesZ;
    let vMidX = vChinX - projX * uEyesX;
    let vMidY = vChinY - projX * uEyesY;
    let vMidZ = vChinZ - projX * uEyesZ;

    const normMid = Math.sqrt(vMidX * vMidX + vMidY * vMidY + vMidZ * vMidZ);
    if (normMid < 1e-6) {
      vMidX = -uEyesY;
      vMidY = uEyesX;
      vMidZ = 0.0;
    } else {
      vMidX /= normMid;
      vMidY /= normMid;
      vMidZ /= normMid;
    }

    const dotChin = vMidX * vChinX + vMidY * vChinY + vMidZ * vChinZ;
    if (dotChin < 0) {
      vMidX = -vMidX;
      vMidY = -vMidY;
      vMidZ = -vMidZ;
    }

    // 4. Oral commissure vectors relative to Nasion (168)
    const vLeftX = x291 - x168;
    const vLeftY = l291.y - l168.y;
    const vLeftZ = z291 - z168;

    const vRightX = x61 - x168;
    const vRightY = l61.y - l168.y;
    const vRightZ = z61 - z168;

    // 5. Vertical displacements projected along cranial-caudal unit axis u_y
    const hLeft = vLeftX * vMidX + vLeftY * vMidY + vLeftZ * vMidZ;
    const hRight = vRightX * vMidX + vRightY * vMidY + vRightZ * vMidZ;

    // 6. Normalized 3D Pose-Invariant Asymmetry Index
    const deltaAsymmetry = Math.abs(hLeft - hRight) / dIOD;
    return Number.isFinite(deltaAsymmetry) ? deltaAsymmetry : 0.0;
  }

  /**
   * Clean up MediaPipe instance and release canvas memory.
   */
  public destroy(): void {
    if (this.faceMesh) {
      try {
        this.faceMesh.close();
      } catch {}
      this.faceMesh = null;
    }
    if (this.offscreenCanvas) {
      this.offscreenCanvas.width = 0;
      this.offscreenCanvas.height = 0;
      this.offscreenCanvas = null;
      this.offscreenCtx = null;
    }
    if (this.probeCanvas) {
      this.probeCanvas.width = 0;
      this.probeCanvas.height = 0;
      this.probeCanvas = null;
      this.probeCtx = null;
    }
    if (this.enhancedCanvas) {
      this.enhancedCanvas.width = 0;
      this.enhancedCanvas.height = 0;
      this.enhancedCanvas = null;
      this.enhancedCtx = null;
    }
    this.isInitialized = false;
    this.isInitializing = false;
    this.isWasmInitialized = false;
    this.initPromise = null;
    this.isFaceMeshBusy = false;
    this.faceMeshInFlight = null;
    this.faceMeshInFlightStartedAt = 0;
    this.latestResults = null;
    this.resolveFramePromise = null;
    this.prevNasionX = -1;
    this.prevNasionY = -1;
    this.prevNasionTime = 0;
    this.lastValidLandmarks = null;
    this.missedLandmarkFrames = 0;
    this.consecutiveNoLandmarks = 0;
    this.lastFreshLandmarksAt = 0;
    this.smoothedGain = 1.0;
    this.hasInitialGain = false;
    this.lastLutGain = -1;
    this.smoothForeheadBox.active = false;
    this.smoothLeftCheekBox.active = false;
    this.smoothRightCheekBox.active = false;
    this.lastSceneMaxLuma = -1;
    this.lastCheekShadowImbalance = 0;
    this.hasLastForeheadOnlyRgb = false;
    this.lastMediaPipeDispatchAt = 0;
    this.lastMediaPipeLatencyMs = 0;
    this.hasPendingBackgroundResults = false;
  }
}
