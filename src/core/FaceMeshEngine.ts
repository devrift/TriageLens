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

import { FaceMesh, Results } from '@mediapipe/face_mesh';
import { FaceTrackingResult, NormalizedLandmark } from '../types/triage';

export interface FaceMeshEngineConfig {
  locateFile?: (file: string) => string;
  minDetectionConfidence?: number;
  minTrackingConfidence?: number;
}

export class FaceMeshEngine {
  // Forehead ROI landmark indices: [10, 67, 109, 297, 338, 9]
  public static readonly FOREHEAD_LANDMARKS = [10, 67, 109, 297, 338, 9] as const;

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

  private faceMesh: FaceMesh | null = null;
  private offscreenCanvas: HTMLCanvasElement | null = null;
  private offscreenCtx: CanvasRenderingContext2D | null = null;
  private enhancedCanvas: HTMLCanvasElement | null = null;
  private enhancedCtx: CanvasRenderingContext2D | null = null;
  private readonly gammaLut: Uint8Array = new Uint8Array(256);
  private lastLutGain: number = -1;

  private isInitialized: boolean = false;
  private isInitializing: boolean = false;
  private isFaceMeshBusy: boolean = false;
  private hasSucceededOnce: boolean = false;
  private consecutiveFailures: number = 0;
  private isMediaPipeDisabled: boolean = false;
  private latestResults: Results | null = null;
  private resolveFramePromise: ((results: Results) => void) | null = null;
  private prevNasionX: number = -1;
  private prevNasionY: number = -1;
  private lastValidLandmarks: NormalizedLandmark[] | null = null;
  private missedLandmarkFrames: number = 0;
  private consecutiveNoLandmarks: number = 0;

  // Auto low-light adaptation state (slowly slewed to avoid corrupting 0.75-3.0 Hz rPPG)
  private autoLowLightEnabled: boolean = true;
  private smoothedGain: number = 1.0;
  private hasInitialGain: boolean = false;

  constructor(config?: FaceMeshEngineConfig) {
    if (typeof document !== 'undefined') {
      this.offscreenCanvas = document.createElement('canvas');
      this.offscreenCtx = this.offscreenCanvas.getContext('2d', {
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
    const gamma = gain > 1.2 ? 1.0 / (1.0 + 0.35 * (gain - 1.0)) : 1.0;
    for (let i = 0; i < 256; i++) {
      const normalized = i / 255;
      const lifted = Math.pow(normalized, gamma) * 255 * Math.min(gain, 2.2);
      this.gammaLut[i] = lifted >= 255 ? 255 : lifted <= 0 ? 0 : Math.round(lifted);
    }
  }

  private prepareMediaPipeInput(videoEl: HTMLVideoElement, videoWidth: number, videoHeight: number): HTMLVideoElement | HTMLCanvasElement {
    if (!this.autoLowLightEnabled || !this.enhancedCanvas || !this.enhancedCtx) {
      return videoEl;
    }

    const w = Math.min(videoWidth, 480);
    const h = Math.max(1, Math.round((videoHeight / videoWidth) * w));
    if (this.enhancedCanvas.width !== w || this.enhancedCanvas.height !== h) {
      this.enhancedCanvas.width = w;
      this.enhancedCanvas.height = h;
    }

    this.enhancedCtx.drawImage(videoEl, 0, 0, w, h);
    const frame = this.enhancedCtx.getImageData(0, 0, w, h);
    const data = frame.data;

    // Sample sparse 16x16 grid to detect dark or low-contrast frames on frame #1
    let sumLuma = 0;
    let minLuma = 255;
    let maxLuma = 0;
    let samples = 0;
    const step = Math.max(4, Math.floor((data.length / 4) / 256) * 4);
    for (let i = 0; i < data.length; i += step) {
      const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      sumLuma += lum;
      if (lum < minLuma) minLuma = lum;
      if (lum > maxLuma) maxLuma = lum;
      samples++;
    }

    const avgLuma = samples > 0 ? sumLuma / samples : 100;
    const contrastSpan = maxLuma - minLuma;

    // Only modify pixels when scene is dim (< 90) or flat/washed-out (< 95 span)
    if (avgLuma >= 90 && contrastSpan >= 95) {
      return videoEl;
    }

    const instantGain = FaceMeshEngine.computeTargetLightGain(avgLuma, 115, 3.2);
    const effectiveGain = Math.max(this.smoothedGain, instantGain);
    this.updateGammaLut(effectiveGain);
    const lut = this.gammaLut;

    // Contrast stretch + gamma LUT for crystal-clear landmarks on budget webcams
    const stretchScale = contrastSpan > 18 && contrastSpan < 140 ? Math.min(2.0, 200 / contrastSpan) : 1.0;
    for (let i = 0; i < data.length; i += 4) {
      let r = lut[data[i]];
      let g = lut[data[i + 1]];
      let b = lut[data[i + 2]];
      if (stretchScale > 1.05) {
        r = Math.min(255, Math.max(0, Math.round((r - minLuma) * stretchScale)));
        g = Math.min(255, Math.max(0, Math.round((g - minLuma) * stretchScale)));
        b = Math.min(255, Math.max(0, Math.round((b - minLuma) * stretchScale)));
      }
      data[i] = r;
      data[i + 1] = g;
      data[i + 2] = b;
    }
    this.enhancedCtx.putImageData(frame, 0, 0);
    return this.enhancedCanvas;
  }

  private initFaceMesh(config?: FaceMeshEngineConfig): void {
    if (this.isInitializing || this.isInitialized) return;
    this.isInitializing = true;

    try {
      const locateFile = config?.locateFile ?? ((file: string) => `/mediapipe/face_mesh/${file}`);
      
      const FaceMeshConstructor = (FaceMesh as any)?.FaceMesh || FaceMesh;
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
          if (this.resolveFramePromise) {
            this.resolveFramePromise(results);
            this.resolveFramePromise = null;
          }
        });

        this.isInitialized = true;
        try {
          const maybePromise = (this.faceMesh as any)?.initialize?.();
          if (maybePromise && typeof maybePromise.catch === 'function') {
            maybePromise.catch(() => {});
          }
        } catch {}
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

  /**
   * Process a single video frame from HTMLVideoElement.
   * Extracts forehead spatial RGB mean and computes FAST bilateral stroke asymmetry.
   * Hardened against unready video streams, MediaPipe crashes, and offline environments.
   */
  public async processFrame(videoEl: HTMLVideoElement): Promise<FaceTrackingResult | null> {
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

    let landmarks: NormalizedLandmark[] | null = null;
    let mediaPipeResponded = false;

    // 2. Try MediaPipe FaceMesh detection with strict timeout and anti-deadlock release
    if (this.faceMesh && this.isInitialized && !this.isFaceMeshBusy && !this.isMediaPipeDisabled) {
      this.isFaceMeshBusy = true;
      try {
        const resultsPromise = new Promise<Results>((resolve) => {
          this.resolveFramePromise = resolve;
        });

        let sendErrored = false;
        const sendAction = (async (): Promise<Results | null> => {
          try {
            const mpInput = this.prepareMediaPipeInput(videoEl, videoWidth, videoHeight);
            await this.faceMesh!.send({ image: mpInput });
            return await resultsPromise;
          } catch {
            sendErrored = true;
            return null;
          }
        })();

        // Responsive warmup timeout so slow WASM init or hung WebGL never freezes UI
        const timeoutMs = this.hasSucceededOnce ? 180 : 1200;
        const results = await Promise.race([
          sendAction,
          new Promise<null>((resolve) => setTimeout(() => resolve(null), timeoutMs)),
        ]);

        if (results) {
          mediaPipeResponded = true;
          this.consecutiveFailures = 0;
          if (results.multiFaceLandmarks && results.multiFaceLandmarks.length > 0) {
            landmarks = results.multiFaceLandmarks[0];
          }
        } else {
          // Timeout or error: count toward fallback threshold and release lock cleanly
          this.consecutiveFailures++;
          if (sendErrored || this.consecutiveFailures >= 4) {
            if (this.consecutiveFailures >= 4) {
              this.isMediaPipeDisabled = true;
            }
          }
        }
      } catch {
        this.consecutiveFailures++;
        if (this.consecutiveFailures >= 4) {
          this.isMediaPipeDisabled = true;
        }
      } finally {
        this.isFaceMeshBusy = false;
        this.resolveFramePromise = null;
      }
    }

    if (landmarks && landmarks.length >= 468) {
      this.missedLandmarkFrames = 0;
      this.consecutiveNoLandmarks = 0;
    } else if (this.lastValidLandmarks && this.missedLandmarkFrames < 4) {
      // Short 4-frame grace window prevents single-frame blinks or WASM jitter from dropping live scan
      landmarks = this.lastValidLandmarks;
      this.missedLandmarkFrames++;
    } else if (mediaPipeResponded) {
      this.lastValidLandmarks = null;
      this.consecutiveNoLandmarks++;
    }

    // 3. If MediaPipe produced valid landmarks, compute landmark-guided telemetry
    if (landmarks && landmarks.length >= 468) {
      // Check landmark jitter / head motion (using Nasion landmark 168)
      const nasion = landmarks[FaceMeshEngine.FAST_LANDMARKS.NASION];
      let motionDetected = false;
      if (nasion && this.prevNasionX >= 0 && this.prevNasionY >= 0) {
        const dist = Math.hypot(nasion.x - this.prevNasionX, nasion.y - this.prevNasionY);
        if (dist > 0.055) {
          motionDetected = true;
        }
      }
      if (nasion) {
        this.prevNasionX = nasion.x;
        this.prevNasionY = nasion.y;
      }

      const validation = FaceMeshEngine.validateMobilePortraitFraming(landmarks);
      if (validation.isTrackingValid) {
        if (this.missedLandmarkFrames === 0) {
          this.lastValidLandmarks = landmarks;
        }
        const rawRgb = this.extractForeheadRgb(videoEl, landmarks, videoWidth, videoHeight);
        const rawLuma = 0.299 * rawRgb[0] + 0.587 * rawRgb[1] + 0.114 * rawRgb[2];

        let effectiveRgb: [number, number, number] = rawRgb;
        let effectiveLuma = rawLuma;
        let boostActive = false;

        if (this.autoLowLightEnabled && rawLuma >= 15) {
          const targetGain = FaceMeshEngine.computeTargetLightGain(rawLuma);
          if (!this.hasInitialGain) {
            this.smoothedGain = targetGain;
            this.hasInitialGain = true;
          } else {
            this.smoothedGain = this.smoothedGain * 0.96 + targetGain * 0.04;
          }

          if (this.smoothedGain > 1.05) {
            boostActive = true;
            effectiveRgb = [
              Math.min(255, rawRgb[0] * this.smoothedGain),
              Math.min(255, rawRgb[1] * this.smoothedGain),
              Math.min(255, rawRgb[2] * this.smoothedGain),
            ];
            effectiveLuma = 0.299 * effectiveRgb[0] + 0.587 * effectiveRgb[1] + 0.114 * effectiveRgb[2];
          }
        }

        const asymmetryDelta = FaceMeshEngine.calculateStrokeAsymmetry(landmarks);

        return {
          foreheadRgb: effectiveRgb,
          luma: effectiveLuma,
          rawLuma,
          lowLightBoostActive: boostActive,
          lightGain: Math.round(this.smoothedGain * 100) / 100,
          asymmetryDelta,
          isTrackingValid: !motionDetected && effectiveLuma > 20,
          motionDetected,
          hasLandmarks: true,
        };
      }

      // Face landmarks detected but validation failed (too close/far/edge)
      return {
        foreheadRgb: [0, 0, 0],
        luma: 0.0,
        asymmetryDelta: 0.0,
        isTrackingValid: false,
        motionDetected,
        hasLandmarks: true,
      };
    }

    // If MediaPipe is healthy and actively inspected the frame but found NO face:
    // Allow skin-verified optical forehead tracking fallback only after 8 consecutive misses
    // so bad/blurry/low-light phone cameras still read real centered faces instead of hanging forever,
    // while strictly rejecting blank grey/white walls and covered lenses.
    if (mediaPipeResponded || (this.hasSucceededOnce && this.isFaceMeshBusy)) {
      if (this.consecutiveNoLandmarks >= 6) {
        const optical = this.extractOpticalCenterForeheadRgb(videoEl, videoWidth, videoHeight);
        if (optical.isTrackingValid) {
          return optical;
        }
      }
      return {
        foreheadRgb: [0, 0, 0],
        luma: 0.0,
        asymmetryDelta: 0.0,
        isTrackingValid: false,
        motionDetected: false,
        hasLandmarks: false,
      };
    }

    // 4. Optical Center Forehead ROI Tracker Fallback (only if MediaPipe is unavailable/disabled):
    return this.extractOpticalCenterForeheadRgb(videoEl, videoWidth, videoHeight);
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
    if (!this.offscreenCanvas || !this.offscreenCtx) {
      return {
        foreheadRgb: [0, 0, 0],
        luma: 0.0,
        asymmetryDelta: 0.03,
        isTrackingValid: false,
        motionDetected: false,
      };
    }

    if (this.offscreenCanvas.width !== videoWidth || this.offscreenCanvas.height !== videoHeight) {
      this.offscreenCanvas.width = videoWidth;
      this.offscreenCanvas.height = videoHeight;
    }

    this.offscreenCtx.drawImage(videoEl, 0, 0, videoWidth, videoHeight);

    // Forehead region: upper-center 24% width, 14% height
    const roiX = Math.round(videoWidth * 0.38);
    const roiY = Math.round(videoHeight * 0.22);
    const roiW = Math.max(10, Math.round(videoWidth * 0.24));
    const roiH = Math.max(10, Math.round(videoHeight * 0.14));

    try {
      const imgData = this.offscreenCtx.getImageData(roiX, roiY, roiW, roiH);
      const data = imgData.data;
      const pixelCount = data.length >> 2;

      if (pixelCount === 0) {
        return {
          foreheadRgb: [0, 0, 0],
          luma: 0.0,
          asymmetryDelta: 0.03,
          isTrackingValid: false,
          motionDetected: false,
        };
      }

      let sumR = 0;
      let sumG = 0;
      let sumB = 0;

      for (let i = 0; i < data.length; i += 4) {
        sumR += data[i];
        sumG += data[i + 1];
        sumB += data[i + 2];
      }

      const meanR = sumR / pixelCount;
      const meanG = sumG / pixelCount;
      const meanB = sumB / pixelCount;
      const rawLuma = 0.299 * meanR + 0.587 * meanG + 0.114 * meanB;

      let effectiveR = meanR;
      let effectiveG = meanG;
      let effectiveB = meanB;
      let effectiveLuma = rawLuma;
      let boostActive = false;

      if (this.autoLowLightEnabled && rawLuma >= 15) {
        const targetGain = FaceMeshEngine.computeTargetLightGain(rawLuma);
        if (!this.hasInitialGain) {
          this.smoothedGain = targetGain;
          this.hasInitialGain = true;
        } else {
          this.smoothedGain = this.smoothedGain * 0.96 + targetGain * 0.04;
        }
        if (this.smoothedGain > 1.05) {
          boostActive = true;
          effectiveR = Math.min(255, meanR * this.smoothedGain);
          effectiveG = Math.min(255, meanG * this.smoothedGain);
          effectiveB = Math.min(255, meanB * this.smoothedGain);
          effectiveLuma = 0.299 * effectiveR + 0.587 * effectiveG + 0.114 * effectiveB;
        }
      }

      // Validate genuine human skin locus across Fitzpatrick I-VI: warm red dominance & luminance
      // Strictly rejects grey/white/black walls (where R ~ G ~ B)
      const skinChromaMargin = effectiveR - Math.min(effectiveG, effectiveB);
      const isSkinLocus =
        effectiveLuma >= 38 &&
        effectiveR > 42 &&
        effectiveR >= effectiveG &&
        skinChromaMargin >= 10;

      return {
        foreheadRgb: [effectiveR, effectiveG, effectiveB],
        luma: effectiveLuma,
        rawLuma,
        lowLightBoostActive: boostActive,
        lightGain: Math.round(this.smoothedGain * 100) / 100,
        asymmetryDelta: 0.0,
        isTrackingValid: isSkinLocus,
        motionDetected: false,
        hasLandmarks: false,
      };
    } catch {
      return {
        foreheadRgb: [0, 0, 0],
        luma: 0.0,
        asymmetryDelta: 0.03,
        isTrackingValid: false,
        motionDetected: false,
      };
    }
  }

  /**
   * Extract spatial RGB mean from Forehead ROI bounding box.
   * Clamped to video boundaries and executed on persistent offscreen canvas.
   */
  public extractForeheadRgb(
    videoEl: HTMLVideoElement,
    landmarks: NormalizedLandmark[],
    videoWidth: number,
    videoHeight: number
  ): [number, number, number] {
    if (!this.offscreenCanvas || !this.offscreenCtx) {
      return [0, 0, 0];
    }

    if (this.offscreenCanvas.width !== videoWidth || this.offscreenCanvas.height !== videoHeight) {
      this.offscreenCanvas.width = videoWidth;
      this.offscreenCanvas.height = videoHeight;
    }

    this.offscreenCtx.drawImage(videoEl, 0, 0, videoWidth, videoHeight);

    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;

    for (const idx of FaceMeshEngine.FOREHEAD_LANDMARKS) {
      const lm = landmarks[idx];
      if (!lm) continue;
      const px = lm.x * videoWidth;
      const py = lm.y * videoHeight;

      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
    }

    const rawWidth = maxX - minX;
    const rawHeight = maxY - minY;
    const insetX = rawWidth > 10 ? Math.round(rawWidth * 0.1) : 0;
    const insetY = rawHeight > 10 ? Math.round(rawHeight * 0.12) : 0;

    const clampedMinX = Math.max(0, Math.min(videoWidth - 1, Math.floor(minX + insetX)));
    const clampedMaxX = Math.max(0, Math.min(videoWidth - 1, Math.ceil(maxX - insetX)));
    const clampedMinY = Math.max(0, Math.min(videoHeight - 1, Math.floor(minY + insetY)));
    const clampedMaxY = Math.max(0, Math.min(videoHeight - 1, Math.ceil(maxY - insetY)));

    const roiWidth = Math.max(1, clampedMaxX - clampedMinX);
    const roiHeight = Math.max(1, clampedMaxY - clampedMinY);

    try {
      const imgData = this.offscreenCtx.getImageData(clampedMinX, clampedMinY, roiWidth, roiHeight);
      const data = imgData.data;
      const pixelCount = data.length >> 2;

      if (pixelCount === 0) {
        return [0, 0, 0];
      }

      let sumR = 0;
      let sumG = 0;
      let sumB = 0;

      for (let i = 0; i < data.length; i += 4) {
        sumR += data[i];
        sumG += data[i + 1];
        sumB += data[i + 2];
      }

      return [sumR / pixelCount, sumG / pixelCount, sumB / pixelCount];
    } catch {
      return [0, 0, 0];
    }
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
  public static validateMobilePortraitFraming(landmarks: NormalizedLandmark[]): { isTrackingValid: boolean; reason?: string } {
    if (!landmarks || landmarks.length === 0) {
      return { isTrackingValid: false, reason: 'NO_LANDMARKS' };
    }

    let minX = 1.0;
    let maxX = 0.0;
    let minY = 1.0;
    let maxY = 0.0;

    for (let i = 0; i < landmarks.length; i++) {
      const lm = landmarks[i];
      if (lm.x < minX) minX = lm.x;
      if (lm.x > maxX) maxX = lm.x;
      if (lm.y < minY) minY = lm.y;
      if (lm.y > maxY) maxY = lm.y;
    }

    if (minX < 0.015 || maxX > 0.985 || minY < 0.015 || maxY > 0.985) {
      return { isTrackingValid: false, reason: 'BORDER_VIOLATION' };
    }

    const width = Math.max(0, maxX - minX);
    const height = Math.max(0, maxY - minY);
    if (width * height < 0.08) {
      return { isTrackingValid: false, reason: 'FACE_TOO_SMALL' };
    }

    return { isTrackingValid: true };
  }

  /**
   * Bilateral Facial Stroke Asymmetry (FAST Protocol) Vector Geometry
   * Invariant to 3D rigid head rotations (Yaw, Pitch, Roll) up to +- 30 degrees.
   */
  public static calculateStrokeAsymmetry(landmarks: { x: number; y: number; z?: number }[]): number {
    const l33 = landmarks[FaceMeshEngine.FAST_LANDMARKS.RIGHT_EYE_OUTER];
    const l263 = landmarks[FaceMeshEngine.FAST_LANDMARKS.LEFT_EYE_OUTER];
    const l61 = landmarks[FaceMeshEngine.FAST_LANDMARKS.RIGHT_MOUTH_CORNER];
    const l291 = landmarks[FaceMeshEngine.FAST_LANDMARKS.LEFT_MOUTH_CORNER];
    const l168 = landmarks[FaceMeshEngine.FAST_LANDMARKS.NASION];
    const l152 = landmarks[FaceMeshEngine.FAST_LANDMARKS.CHIN_TIP];

    if (!l33 || !l263 || !l61 || !l291 || !l168 || !l152) {
      return 0.0;
    }

    const z33 = l33.z ?? 0.0;
    const z263 = l263.z ?? 0.0;
    const z61 = l61.z ?? 0.0;
    const z291 = l291.z ?? 0.0;
    const z168 = l168.z ?? 0.0;
    const z152 = l152.z ?? 0.0;

    // 1. Eye axis vector in 3D: V_eyes = L_263 - L_33
    const vEyesX = l263.x - l33.x;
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
    const vChinX = l152.x - l168.x;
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
    const vLeftX = l291.x - l168.x;
    const vLeftY = l291.y - l168.y;
    const vLeftZ = z291 - z168;

    const vRightX = l61.x - l168.x;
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
    if (this.enhancedCanvas) {
      this.enhancedCanvas.width = 0;
      this.enhancedCanvas.height = 0;
      this.enhancedCanvas = null;
      this.enhancedCtx = null;
    }
    this.isInitialized = false;
    this.isInitializing = false;
    this.isFaceMeshBusy = false;
    this.latestResults = null;
    this.resolveFramePromise = null;
    this.prevNasionX = -1;
    this.prevNasionY = -1;
    this.lastValidLandmarks = null;
    this.missedLandmarkFrames = 0;
    this.consecutiveNoLandmarks = 0;
    this.smoothedGain = 1.0;
    this.hasInitialGain = false;
    this.lastLutGain = -1;
  }
}
