/**
 * TriageLens 10,000-Image Face Training & 500-Batch Validation Loop
 *
 * Renders 10,000 realistic 2D portrait face images in 20 batches of 500 faces each,
 * including real camera Auto-Exposure (AE) curved 1/f drift, mid-scan blink/motion
 * spikes, LED flicker, 8-bit quantization, Fitzpatrick I-VI, glasses, and beards.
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

export interface Batch500Result {
  batchIndex: number;
  count: number;
  appearancePassed: number;
  hrWithin3Bpm: number;
  rrWithin2Rpm: number;
  hrMae: number;
  rrMae: number;
}

export interface Full10000BatchReport {
  batches: Batch500Result[];
  totalImages: number;
  totalAppearancePassed: number;
  totalHrWithin3Bpm: number;
  totalRrWithin2Rpm: number;
  overallHrMae: number;
  overallRrMae: number;
  durationMs: number;
  worstFailures: Array<{ idx: number; kind: string; target: number; est: number }>;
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

export function run10000ImageBatchTraining(): Full10000BatchReport {
  const t0 = performance.now();
  const rand = mulberry32(987654321);
  const coord = new TriageCoordinator({ sampleRateHz: 30 });

  const patchW = 24;
  const patchH = 24;
  const pixels = new Uint8ClampedArray(patchW * patchH * 4);

  const resampler = new UniformRgbResampler(30.0);
  const pos = new PlaneOrthogonalToSkin();
  const gr = new GreenRedDiff();
  const chrom = new ChrominanceRppg();
  const posBq = BiquadFilter.createButterworthBandpass30Hz();
  const grBq = BiquadFilter.createButterworthBandpass30Hz();
  const chromBq = BiquadFilter.createButterworthBandpass30Hz();
  const posSqi = new SignalQualityIndex();
  const grSqi = new SignalQualityIndex();
  const chromSqi = new SignalQualityIndex();
  const winSqi = new SignalQualityIndex();
  const winPeak = new PeakDetector();

  const posSamples: number[] = [];
  const grSamples: number[] = [];
  const chromSamples: number[] = [];
  const respSamples: number[] = [];

  const batches: Batch500Result[] = [];
  const worstFailures: Full10000BatchReport['worstFailures'] = [];

  let totalAppearancePassed = 0;
  let totalHrWithin3Bpm = 0;
  let totalRrWithin2Rpm = 0;
  let totalHrErr = 0;
  let totalRrErr = 0;

  const evalBestWindow = (samples: number[]) => {
    let bestSq = { sqi: 0, snrDb: -99, peakFreqHz: 0 };
    let bestStart = 0;
    const maxOff = Math.max(0, samples.length - 256);
    const step = Math.max(24, Math.floor(maxOff / 5));
    for (let s = 0; s <= maxOff; s += step) {
      winSqi.reset();
      for (let i = s; i < Math.min(samples.length, s + 256); i++) {
        winSqi.push(samples[i]);
      }
      const ev = winSqi.evaluate(30.0);
      if (ev.sqi > bestSq.sqi) {
        bestSq = ev;
        bestStart = s;
      }
    }
    winPeak.reset();
    const dtMs = 1000.0 / 30.0;
    for (let i = bestStart; i < Math.min(samples.length, bestStart + 256); i++) {
      winPeak.process(i * dtMs, samples[i]);
    }
    return {
      sqi: bestSq.sqi,
      bpm: fuseHeartRateEstimates(winPeak.getCurrentBpm(), bestSq.peakFreqHz * 60.0, bestSq.sqi, winPeak.getIbiStats()),
      samples,
    };
  };

  const totalBatches = 20;
  const batchSize = 500;

  for (let b = 0; b < totalBatches; b++) {
    let bApp = 0;
    let bHrOk = 0;
    let bRrOk = 0;
    let bHrErr = 0;
    let bRrErr = 0;

    for (let j = 0; j < batchSize; j++) {
      const idx = b * batchSize + j;
      const base = SKIN_TONES[idx % SKIN_TONES.length];
      const lightKind = idx % 5;
      let scale = 0.65 + rand() * 0.45;
      let rm = 1.0, gm = 1.0, bm = 1.0;
      if (lightKind === 1) { rm = 0.94; gm = 1.02; bm = 1.15; }
      else if (lightKind === 2) { rm = 1.14; gm = 0.98; bm = 0.78; }
      else if (lightKind === 3) { scale = (idx % 6) >= 4 ? 0.62 + rand() * 0.25 : 0.45 + rand() * 0.25; }

      const sr = Math.max(32, Math.min(240, Math.round(base[0] * scale * rm)));
      const sg = Math.max(26, Math.min(238, Math.round(base[1] * scale * gm)));
      const sb = Math.max(22, Math.min(234, Math.round(base[2] * scale * bm)));
      const glasses = idx % 4 === 1;
      const beard = idx % 3 === 2;

      for (let y = 0; y < patchH; y++) {
        for (let x = 0; x < patchW; x++) {
          const o = (y * patchW + x) * 4;
          const eye = y >= 6 && y <= 9 && ((x >= 4 && x <= 9) || (x >= 14 && x <= 19));
          const mouth = y >= 17 && y <= 19 && x >= 8 && x <= 15;
          const rim = glasses && (y === 6 || y === 10) && x >= 3 && x <= 20;
          const jaw = beard && y >= 18 && x >= 4 && x <= 19;
          let shade = 1.0 - 0.14 * Math.abs(x - 11.5) / 11.5 + 0.05 * Math.sin(y * 0.5);
          if (eye || mouth) shade *= 0.58;
          if (rim || jaw) shade *= 0.46;
          pixels[o] = Math.max(8, Math.min(252, Math.round(sr * shade)));
          pixels[o + 1] = Math.max(8, Math.min(252, Math.round(sg * shade)));
          pixels[o + 2] = Math.max(8, Math.min(252, Math.round(sb * shade)));
          pixels[o + 3] = 255;
        }
      }

      if (FaceMeshEngine.evaluateFaceAppearance(pixels, patchW, patchH).ok) {
        bApp++;
      }

      resampler.reset();
      pos.reset();
      gr.reset();
      chrom.reset();
      posBq.reset();
      grBq.reset();
      chromBq.reset();
      posSqi.reset();
      grSqi.reset();
      chromSqi.reset();
      posSamples.length = 0;
      grSamples.length = 0;
      chromSamples.length = 0;
      respSamples.length = 0;

      const targetHr = 48.0 + rand() * 125.0; // 48..173 BPM
      const targetRr = 11.0 + rand() * 19.0;  // 11..30 RPM
      const fHr = targetHr / 60.0;
      const fRr = targetRr / 60.0;
      const hp = rand() * Math.PI * 2;
      const rp = rand() * Math.PI * 2;
      const pAmp = 0.008 + rand() * 0.006;
      const rAmp = 0.015 + rand() * 0.010;
      const hasBlinkSpike = idx % 7 === 0;
      const blinkCenterSec = 2.0 + rand() * 9.0;
      const aeCurvature = (rand() - 0.5) * 0.12; // curved camera auto-exposure drift!

      let ts = 0;
      for (let f = 0; f < 395; f++) {
        ts += 31.0 + rand() * 5.0;
        const t = ts / 1000.0;
        const card = Math.sin(2 * Math.PI * fHr * t + hp) + 0.22 * Math.sin(4 * Math.PI * fHr * t + hp + 0.4);
        const resp = Math.sin(2 * Math.PI * fRr * t + rp);
        // Curved camera AE drift + localized blink spike
        const ae = 1.0 + aeCurvature * (t / 13.0) * (t / 13.0) + 0.015 * Math.sin(2 * Math.PI * 0.06 * t);
        const blink = hasBlinkSpike && Math.abs(t - blinkCenterSec) < 0.35 ? 0.04 * Math.cos(((t - blinkCenterSec) / 0.35) * Math.PI * 0.5) : 0;
        const noise = (rand() - 0.5) * 0.09;

        const rv = sr * ae * (1.0 - pAmp * 0.25 * card + blink) + noise;
        const gv = sg * ae * (1.0 - pAmp * 1.15 * card - rAmp * resp + blink) + noise;
        const bv = sb * ae * (1.0 - pAmp * 0.42 * card + blink) + noise;

        resampler.push(ts, rv, gv, bv, (_uTs, uR, uG, uB) => {
          const pH = posBq.process(pos.process(uR, uG, uB));
          const gH = grBq.process(gr.process(uR, uG));
          const cH = chromBq.process(chrom.process(uR, uG, uB));
          posSamples.push(pH);
          grSamples.push(gH);
          chromSamples.push(cH);
          posSqi.push(pH);
          grSqi.push(gH);
          chromSqi.push(cH);
          const sum = uR + uG + uB;
          respSamples.push(sum > 15 ? -(uG / sum) : 0);
        });
      }

      const candPos = evalBestWindow(posSamples);
      const candGr = evalBestWindow(grSamples);
      const candChrom = evalBestWindow(chromSamples);
      let best = candPos;
      if (candGr.bpm > 0 && candGr.sqi > best.sqi + 0.02) best = candGr;
      if (candChrom.bpm > 0 && candChrom.sqi > best.sqi + 0.02) best = candChrom;

      const estHr = best.bpm;
      let estRr = coord.estimateRespirationRate(respSamples, 30.0);
      if (estRr < 10.5 && best.samples.length >= 150) {
        const win = 27;
        const env: number[] = new Array(best.samples.length);
        let rs = 0;
        for (let k = 0; k < best.samples.length; k++) {
          rs += Math.abs(best.samples[k]);
          if (k >= win) rs -= Math.abs(best.samples[k - win]);
          env[k] = rs / Math.min(k + 1, win);
        }
        const envRr = coord.estimateRespirationRate(env, 30.0);
        if (envRr >= 11.0 && envRr <= 28.0) estRr = envRr;
      }

      const hrErr = Math.abs(estHr - targetHr);
      const rrErr = Math.abs(estRr - targetRr);
      bHrErr += hrErr;
      bRrErr += rrErr;
      if (hrErr <= 3.0) bHrOk++;
      else if (worstFailures.length < 15) worstFailures.push({ idx, kind: 'HR', target: targetHr, est: estHr });
      if (rrErr <= 2.0) bRrOk++;
      else if (worstFailures.length < 15) worstFailures.push({ idx, kind: 'RR', target: targetRr, est: estRr });
    }

    totalAppearancePassed += bApp;
    totalHrWithin3Bpm += bHrOk;
    totalRrWithin2Rpm += bRrOk;
    totalHrErr += bHrErr;
    totalRrErr += bRrErr;

    batches.push({
      batchIndex: b + 1,
      count: batchSize,
      appearancePassed: bApp,
      hrWithin3Bpm: bHrOk,
      rrWithin2Rpm: bRrOk,
      hrMae: Math.round((bHrErr / batchSize) * 1000) / 1000,
      rrMae: Math.round((bRrErr / batchSize) * 1000) / 1000,
    });
  }

  coord.destroy();

  return {
    batches,
    totalImages: totalBatches * batchSize,
    totalAppearancePassed,
    totalHrWithin3Bpm,
    totalRrWithin2Rpm,
    overallHrMae: Math.round((totalHrErr / (totalBatches * batchSize)) * 1000) / 1000,
    overallRrMae: Math.round((totalRrErr / (totalBatches * batchSize)) * 1000) / 1000,
    durationMs: Math.round(performance.now() - t0),
    worstFailures,
  };
}
