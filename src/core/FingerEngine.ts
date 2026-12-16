/**
 * TriageLens FingerEngine
 * 
 * Rear camera contact photoplethysmography (PPG) sampler.
 * Evaluates capillary transillumination over persistent 32x32 offscreen canvas.
 * Handles flash overexposure / LED hotspot glare via unsaturated crimson pixel masking.
 * Zero-allocation during active sampling.
 */

import { FingerSampleResult } from '../types/triage';

export class FingerEngine {
  public static readonly CANVAS_SIZE: number = 32;

  // Contact gate thresholds: R > 130, G < 100, R / (G + eps) > 1.8
  public static readonly MIN_RED_INTENSITY: number = 130.0;
  public static readonly MAX_GREEN_INTENSITY: number = 100.0;
  public static readonly MIN_RED_TO_GREEN_RATIO: number = 1.8;

  private offscreenCanvas: HTMLCanvasElement | null = null;
  private offscreenCtx: CanvasRenderingContext2D | null = null;
  private wasUsingUnsaturated: boolean = false;

  // Static pre-allocated result object for zero GC pause
  private readonly cachedResult: FingerSampleResult = {
    isFingerPlaced: false,
    signalValue: 0.0,
    rgb: [0, 0, 0],
    luma: 0.0,
    isPlacementValid: false,
    isOverexposedWhiteout: false,
    timestamp: 0,
  };

  constructor() {
    if (typeof document !== 'undefined') {
      this.offscreenCanvas = document.createElement('canvas');
      this.offscreenCanvas.width = FingerEngine.CANVAS_SIZE;
      this.offscreenCanvas.height = FingerEngine.CANVAS_SIZE;
      this.offscreenCtx = this.offscreenCanvas.getContext('2d', {
        willReadFrequently: true,
      });
    }
  }

  public reset(): void {
    this.wasUsingUnsaturated = false;
  }

  /**
   * Pure mathematical validator for capillary transillumination gate.
   * Capillary transillumination under white LED light saturates human tissue in deep red
   * while absorbing green.
   */
  public static validateContact(r: number, g: number, _b?: number, luma?: number): boolean {
    const isRedSaturated = r > FingerEngine.MIN_RED_INTENSITY;
    const isGreenAbsorbed = g < FingerEngine.MAX_GREEN_INTENSITY;
    const ratio = r / (g + 1e-6);
    const isRatioValid = ratio > FingerEngine.MIN_RED_TO_GREEN_RATIO;
    const calculatedLuma = luma !== undefined ? luma : (0.299 * r + 0.587 * g + 0.114 * (_b ?? 0));
    const isLumaSane = calculatedLuma > 30.0 && calculatedLuma < 252.0;

    return isRedSaturated && isGreenAbsorbed && isRatioValid && isLumaSane;
  }

  private setInvalidResult(timestamp: number): FingerSampleResult {
    this.cachedResult.rgb[0] = 0;
    this.cachedResult.rgb[1] = 0;
    this.cachedResult.rgb[2] = 0;
    this.cachedResult.luma = 0;
    this.cachedResult.isFingerPlaced = false;
    this.cachedResult.isPlacementValid = false;
    this.cachedResult.isOverexposedWhiteout = false;
    this.cachedResult.signalValue = 0;
    this.cachedResult.timestamp = timestamp;
    return this.cachedResult;
  }

  /**
   * Sample the central 65% region of the rear camera feed scaled onto 32x32,
   * filtering out localized flash white-out glare pixels to isolate true pulsatile capillary tissue.
   */
  public sampleFingerFrame(videoEl: HTMLVideoElement): FingerSampleResult {
    const timestamp = typeof performance !== 'undefined' ? performance.now() : Date.now();

    if (
      !this.offscreenCanvas ||
      !this.offscreenCtx ||
      !videoEl ||
      (videoEl.readyState !== undefined && videoEl.readyState < 2) ||
      !videoEl.videoWidth ||
      !videoEl.videoHeight ||
      videoEl.videoWidth <= 0 ||
      videoEl.videoHeight <= 0
    ) {
      return this.setInvalidResult(timestamp);
    }

    const vw = videoEl.videoWidth;
    const vh = videoEl.videoHeight;

    // Sample wider 65% crop so the peripheral crimson tissue ring is captured even if center LED clips white
    const cropSize = Math.max(1, Math.floor(Math.min(vw, vh) * 0.65));
    const sx = Math.max(0, Math.floor((vw - cropSize) / 2));
    const sy = Math.max(0, Math.floor((vh - cropSize) / 2));

    let data: Uint8ClampedArray;
    try {
      this.offscreenCtx.drawImage(
        videoEl,
        sx,
        sy,
        cropSize,
        cropSize,
        0,
        0,
        FingerEngine.CANVAS_SIZE,
        FingerEngine.CANVAS_SIZE
      );

      const imgData = this.offscreenCtx.getImageData(
        0,
        0,
        FingerEngine.CANVAS_SIZE,
        FingerEngine.CANVAS_SIZE
      );
      data = imgData.data;
    } catch {
      return this.setInvalidResult(timestamp);
    }

    const totalPixels = FingerEngine.CANVAS_SIZE * FingerEngine.CANVAS_SIZE; // 1024

    let sumR = 0;
    let sumG = 0;
    let sumB = 0;

    let unsatR = 0;
    let unsatG = 0;
    let unsatB = 0;
    let unsatCount = 0;

    for (let i = 0; i < data.length; i += 4) {
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      sumR += r;
      sumG += g;
      sumB += b;

      // Unsaturated crimson pixel: clear red dominance without clipped whiteout glare
      if (r > g + 16 && r > b + 16 && g < 195 && (r < 252 || g < 170)) {
        unsatR += r;
        unsatG += g;
        unsatB += b;
        unsatCount++;
      }
    }

    const globalR = sumR / totalPixels;
    const globalG = sumG / totalPixels;
    const globalB = sumB / totalPixels;

    // Smooth continuous blend weight avoids DC step jumps if pixel count crosses threshold
    const useUnsaturated = this.wasUsingUnsaturated ? unsatCount >= 40 : unsatCount >= 80;
    this.wasUsingUnsaturated = useUnsaturated;
    const unsatBlend = useUnsaturated ? Math.min(1.0, Math.max(0.0, (unsatCount - 32) / 64.0)) : 0.0;

    const uR = unsatCount > 0 ? unsatR / unsatCount : globalR;
    const uG = unsatCount > 0 ? unsatG / unsatCount : globalG;
    const uB = unsatCount > 0 ? unsatB / unsatCount : globalB;

    let meanR = globalR + unsatBlend * (uR - globalR);
    let meanG = globalG + unsatBlend * (uG - globalG);
    let meanB = globalB + unsatBlend * (uB - globalB);
    let luma = 0.299 * meanR + 0.587 * meanG + 0.114 * meanB;

    const isOverexposedWhiteout =
      globalR > 215 && globalG > 160 && !useUnsaturated;

    // Adaptive uniform normalization for dim-torch or melanin-rich dark skin readings:
    // Scales R, G, B uniformly so green-to-red pulsatile modulation is never flattened.
    const rgRatio = meanR / (meanG + 1e-6);
    if (
      meanR >= 28 &&
      meanR <= FingerEngine.MIN_RED_INTENSITY &&
      rgRatio >= 1.55 &&
      meanR > meanB * 1.45 &&
      luma >= 10
    ) {
      const gain = Math.min(4.8, Math.min(180 / meanR, 245 / meanR));
      meanR *= gain;
      meanG *= gain;
      meanB *= gain;
      luma = 0.299 * meanR + 0.587 * meanG + 0.114 * meanB;
    }

    // High-LED crimson finger where R is bright (135..255) and G lifted (85..190) due to phone flash,
    // while still clearly separated from white paper (R - G >= 32 && R / G >= 1.32)
    const isFlashCrimsonFinger =
      meanR >= 135 &&
      meanG >= 85 &&
      meanG < 190 &&
      (meanR - meanG) >= 32 &&
      rgRatio >= 1.32 &&
      (meanR - meanB) >= 24;

    const isPlacementValid =
      FingerEngine.validateContact(meanR, meanG, meanB, luma) || isFlashCrimsonFinger;

    // Select the unclipped high-SNR optical channel (fixes phones where R clips @ 255 or G dark-floors < 10)
    let signalValue = 0.0;
    if (isPlacementValid) {
      if (meanG >= 10 && meanR < 248) {
        signalValue = -(meanG / (meanR + 1e-4));
      } else if (meanG >= 10) {
        signalValue = -(meanG / 255.0);
      } else {
        signalValue = -(meanR / 255.0);
      }
    }

    // Capillary perfusion luminance uses red-channel weighting when valid finger contact is present
    // because hemoglobin absorbs green (making BT.601 luma artificially < 80 on healthy red fingers).
    const capillaryLuma = isPlacementValid ? Math.max(luma, meanR * 0.72) : luma;

    this.cachedResult.rgb[0] = meanR;
    this.cachedResult.rgb[1] = meanG;
    this.cachedResult.rgb[2] = meanB;
    this.cachedResult.luma = Math.min(245, capillaryLuma);
    this.cachedResult.isFingerPlaced = isPlacementValid;
    this.cachedResult.isPlacementValid = isPlacementValid;
    this.cachedResult.isOverexposedWhiteout = isOverexposedWhiteout;
    this.cachedResult.signalValue = signalValue;
    this.cachedResult.timestamp = timestamp;

    return this.cachedResult;
  }

  public destroy(): void {
    this.wasUsingUnsaturated = false;
    if (this.offscreenCanvas) {
      this.offscreenCanvas.width = 0;
      this.offscreenCanvas.height = 0;
      this.offscreenCanvas = null;
      this.offscreenCtx = null;
    }
  }
}
