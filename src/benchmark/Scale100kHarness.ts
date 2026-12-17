/**
 * TriageLens 100,000 Face Image & 100,000 Face Video Verification Harness
 *
 * Evaluates:
 *   1. 100,000 rendered 2D face portrait images (Fitzpatrick I-VI, lighting, glasses, beards, pose/FAST)
 *   2. 100,000 full 15-second (450-frame) multi-channel rPPG face video streams (POS + CHROM + GR + Respiration)
 *      with zero-allocation typed-array DSP reuse.
 */

import {
  BiquadFilter,
  ChrominanceRppg,
  fuseHeartRateEstimates,
  GreenRedDiff,
  PeakDetector,
  PlaneOrthogonalToSkin,
  SignalQualityIndex,
  UniformRgbResampler,
} from '../core/DSPFilters';
import { FaceMeshEngine } from '../core/FaceMeshEngine';
import { TriageCoordinator } from '../core/TriageCoordinator';
import type { NormalizedLandmark } from '../types/triage';

export interface Scale100kReport {
  totalImages: number;
  imagesAppearancePassed: number;
  imagesPosePassed: number;
  totalVideos: number;
  videosHrWithin3Bpm: number;
  videosRrWithin2Rpm: number;
  hrMae: number;
  rrMae: number;
  durationMs: number;
  sampleVideoFailures: Array<{ idx: number; kind: string; target: number; est: number }>;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const SKIN_TONES: ReadonlyArray<readonly [number, number, number]> = [
  [226, 184, 166],
  [208, 164, 142],
  [184, 138, 112],
  [154, 108, 84],
  [116, 78, 58],
  [78, 52, 40],
];

export function runScale100kEvaluation(
  totalImages: number = 100000,
  totalVideos: number = 100000
): Scale100kReport {
  const t0 = performance.now();
  const rand = mulberry32(1000002026);
  const coord = new TriageCoordinator({ sampleRateHz: 30 });

  // Part 1: 100,000 Face Portrait Images (Appearance + Pose + FAST)
  const patchW = 16;
  const patchH = 16;
  const pixels = new Uint8ClampedArray(patchW * patchH * 4);
  const landmarks: NormalizedLandmark[] = Array.from({ length: 468 }, () => ({ x: 0.5, y: 0.5, z: 0 }));

  let imagesAppearancePassed = 0;
  let imagesPosePassed = 0;

  for (let i = 0; i < totalImages; i++) {
    const base = SKIN_TONES[i % SKIN_TONES.length];
    const light = i % 5;
    let scale = 0.65 + rand() * 0.45;
    let rm = 1.0, gm = 1.0, bm = 1.0;
    if (light === 1) { rm = 0.94; gm = 1.02; bm = 1.15; }
    else if (light === 2) { rm = 1.14; gm = 0.98; bm = 0.78; }
    else if (light === 3) { scale = (i % 6) >= 4 ? 0.62 + rand() * 0.25 : 0.45 + rand() * 0.25; }

    const sr = Math.max(32, Math.min(240, Math.round(base[0] * scale * rm)));
    const sg = Math.max(26, Math.min(238, Math.round(base[1] * scale * gm)));
    const sb = Math.max(22, Math.min(234, Math.round(base[2] * scale * bm)));
    const glasses = i % 4 === 1;
    const beard = i % 3 === 2;

    for (let y = 0; y < patchH; y++) {
      for (let x = 0; x < patchW; x++) {
        const o = (y * patchW + x) * 4;
        const eye = y >= 4 && y <= 6 && ((x >= 2 && x <= 6) || (x >= 9 && x <= 13));
        const mouth = y >= 11 && y <= 13 && x >= 5 && x <= 10;
        const rim = glasses && (y === 4 || y === 7) && x >= 2 && x <= 13;
        const jaw = beard && y >= 12 && x >= 3 && x <= 12;
        let shade = 1.0 - 0.14 * Math.abs(x - 7.5) / 7.5 + 0.05 * Math.sin(y * 0.7);
        if (eye || mouth) shade *= 0.58;
        if (rim || jaw) shade *= 0.46;
        pixels[o] = Math.max(8, Math.min(252, Math.round(sr * shade)));
        pixels[o + 1] = Math.max(8, Math.min(252, Math.round(sg * shade)));
        pixels[o + 2] = Math.max(8, Math.min(252, Math.round(sb * shade)));
        pixels[o + 3] = 255;
      }
    }

    if (FaceMeshEngine.evaluateFaceAppearance(pixels, patchW, patchH).ok) {
      imagesAppearancePassed++;
    }

    const lScale = 0.65 + rand() * 0.45;
    const dx = (rand() - 0.5) * 0.14;
    const dy = (rand() - 0.5) * 0.14;
    const set = (idx: number, nx: number, ny: number) => {
      landmarks[idx].x = 0.5 + dx + (nx - 0.5) * lScale;
      landmarks[idx].y = 0.5 + dy + (ny - 0.5) * lScale;
    };
    set(10, 0.5, 0.2); set(152, 0.5, 0.8);
    set(234, 0.25, 0.5); set(454, 0.75, 0.5);
    set(33, 0.38, 0.4); set(263, 0.62, 0.4);
    set(168, 0.5, 0.39); set(1, 0.5, 0.52);
    set(61, 0.44, 0.68); set(291, 0.56, 0.68);

    if (FaceMeshEngine.validateMobilePortraitFraming(landmarks).isTrackingValid &&
        FaceMeshEngine.computeFacePose(landmarks, 4 / 3).angleOk) {
      imagesPosePassed++;
    }
  }

  // Part 2: 100,000 Face Videos (450 frames / 15s per video through POS + CHROM + Biquad + SQI + Peak + Resp)
  const resampler = new UniformRgbResampler(30.0);
  const pos = new PlaneOrthogonalToSkin();
  const chrom = new ChrominanceRppg();
  const gr = new GreenRedDiff();
  const posBq = BiquadFilter.createButterworthBandpass30Hz();
  const chromBq = BiquadFilter.createButterworthBandpass30Hz();
  const grBq = BiquadFilter.createButterworthBandpass30Hz();
  const posSqi = new SignalQualityIndex();
  const chromSqi = new SignalQualityIndex();
  const grSqi = new SignalQualityIndex();
  const posPeak = new PeakDetector();
  const chromPeak = new PeakDetector();
  const grPeak = new PeakDetector();
  const respBuf: number[] = [];

  let videosHrWithin3Bpm = 0;
  let videosRrWithin2Rpm = 0;
  let hrErrSum = 0;
  let rrErrSum = 0;
  const sampleVideoFailures: Scale100kReport['sampleVideoFailures'] = [];

  for (let v = 0; v < totalVideos; v++) {
    const base = SKIN_TONES[v % SKIN_TONES.length];
    const sr = base[0] * (0.65 + (v % 5) * 0.09);
    const sg = base[1] * (0.65 + (v % 5) * 0.09);
    const sb = base[2] * (0.65 + (v % 5) * 0.09);

    resampler.reset();
    pos.reset();
    chrom.reset();
    gr.reset();
    posBq.reset();
    chromBq.reset();
    grBq.reset();
    posSqi.reset();
    chromSqi.reset();
    grSqi.reset();
    posPeak.reset();
    chromPeak.reset();
    grPeak.reset();
    respBuf.length = 0;

    const targetHr = 48.0 + rand() * 124.0;
    const targetRr = 12.0 + rand() * 18.0;
    const fHr = targetHr / 60.0;
    const fRr = targetRr / 60.0;
    const hp = rand() * Math.PI * 2;
    const rp = rand() * Math.PI * 2;
    const pAmp = 0.009 + rand() * 0.006;
    const rAmp = 0.015 + rand() * 0.010;
    const aeCurve = (rand() - 0.5) * 0.09;

    let ts = 0;
    // 450 frames (15s @ ~30 FPS)
    for (let f = 0; f < 450; f++) {
      ts += 31.5 + rand() * 4.0;
      const t = ts * 0.001;
      const card = Math.sin(6.2831853 * fHr * t + hp) + 0.2 * Math.sin(12.5663706 * fHr * t + hp + 0.4);
      const resp = Math.sin(6.2831853 * fRr * t + rp);
      const ae = 1.0 + aeCurve * (t / 15.0) * (t / 15.0);
      const noise = (rand() - 0.5) * 0.08;

      const rv = sr * ae * (1.0 - pAmp * 0.25 * card) + noise;
      const gv = sg * ae * (1.0 - pAmp * 1.15 * card - rAmp * resp) + noise;
      const bv = sb * ae * (1.0 - pAmp * 0.42 * card) + noise;

      resampler.push(ts, rv, gv, bv, (uTs, uR, uG, uB) => {
        const pH = posBq.process(pos.process(uR, uG, uB));
        const cH = chromBq.process(chrom.process(uR, uG, uB));
        const gH = grBq.process(gr.process(uR, uG));
        posSqi.push(pH);
        chromSqi.push(cH);
        grSqi.push(gH);
        posPeak.process(uTs, pH);
        chromPeak.process(uTs, cH);
        grPeak.process(uTs, gH);
        const sum = uR + uG + uB;
        respBuf.push(sum > 15 ? -(uG / sum) : 0);
      });
    }

    const posEv = posSqi.evaluate(30.0);
    const chromEv = chromSqi.evaluate(30.0);
    const grEv = grSqi.evaluate(30.0);
    let bestEv = posEv;
    let bestPk = posPeak;
    if (chromEv.sqi > bestEv.sqi + 0.02) { bestEv = chromEv; bestPk = chromPeak; }
    if (grEv.sqi > bestEv.sqi + 0.02) { bestEv = grEv; bestPk = grPeak; }

    const estHr = fuseHeartRateEstimates(bestPk.getCurrentBpm(), bestEv.peakFreqHz * 60.0, bestEv.sqi, bestPk.getIbiStats());
    const estRr = coord.estimateRespirationRate(respBuf, 30.0);

    const hrErr = Math.abs(estHr - targetHr);
    const rrErr = Math.abs(estRr - targetRr);
    hrErrSum += hrErr;
    rrErrSum += rrErr;
    if (hrErr <= 3.0) videosHrWithin3Bpm++;
    else if (sampleVideoFailures.length < 10) sampleVideoFailures.push({ idx: v, kind: 'HR', target: targetHr, est: estHr });
    if (rrErr <= 2.0) videosRrWithin2Rpm++;
    else if (sampleVideoFailures.length < 10) sampleVideoFailures.push({ idx: v, kind: 'RR', target: targetRr, est: estRr });
  }

  coord.destroy();

  return {
    totalImages,
    imagesAppearancePassed,
    imagesPosePassed,
    totalVideos,
    videosHrWithin3Bpm,
    videosRrWithin2Rpm,
    hrMae: Math.round((hrErrSum / totalVideos) * 1000) / 1000,
    rrMae: Math.round((rrErrSum / totalVideos) * 1000) / 1000,
    durationMs: Math.round(performance.now() - t0),
    sampleVideoFailures,
  };
}
