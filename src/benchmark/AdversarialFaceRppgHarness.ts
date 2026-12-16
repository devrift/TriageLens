import {
  BiquadFilter,
  fuseHeartRateEstimates,
  GreenRedDiff,
  PeakDetector,
  PlaneOrthogonalToSkin,
  SignalQualityIndex,
  UniformRgbResampler,
} from '../core/DSPFilters';
import { FaceMeshEngine } from '../core/FaceMeshEngine';

export interface AdversarialResult {
  totalSessions: number;
  within3Bpm: number;
  within5Bpm: number;
  accuracy3Pct: number;
  accuracy5Pct: number;
  mae: number;
  worstCases: Array<{
    idx: number;
    targetBpm: number;
    estBpm: number;
    sqi: number;
    peakBpm: number;
    fftBpm: number;
    lighting: string;
  }>;
}

function makeLandmarks(jx: number, jy: number) {
  const lms = new Array(468).fill(null).map(() => ({ x: 0.5 + jx, y: 0.5 + jy, z: 0 }));
  lms[10] = { x: 0.5 + jx, y: 0.2 + jy, z: 0 };
  lms[152] = { x: 0.5 + jx, y: 0.8 + jy, z: 0 };
  lms[234] = { x: 0.25 + jx, y: 0.5 + jy, z: 0 };
  lms[454] = { x: 0.75 + jx, y: 0.5 + jy, z: 0 };
  lms[109] = { x: 0.42 + jx, y: 0.22 + jy, z: 0 };
  lms[67] = { x: 0.37 + jx, y: 0.25 + jy, z: 0 };
  lms[338] = { x: 0.58 + jx, y: 0.22 + jy, z: 0 };
  lms[297] = { x: 0.63 + jx, y: 0.25 + jy, z: 0 };
  lms[9] = { x: 0.5 + jx, y: 0.34 + jy, z: 0 };
  lms[50] = { x: 0.31 + jx, y: 0.52 + jy, z: 0 };
  lms[101] = { x: 0.38 + jx, y: 0.5 + jy, z: 0 };
  lms[118] = { x: 0.34 + jx, y: 0.47 + jy, z: 0 };
  lms[205] = { x: 0.41 + jx, y: 0.58 + jy, z: 0 };
  lms[187] = { x: 0.32 + jx, y: 0.6 + jy, z: 0 };
  lms[280] = { x: 0.69 + jx, y: 0.52 + jy, z: 0 };
  lms[330] = { x: 0.62 + jx, y: 0.5 + jy, z: 0 };
  lms[347] = { x: 0.66 + jx, y: 0.47 + jy, z: 0 };
  lms[425] = { x: 0.59 + jx, y: 0.58 + jy, z: 0 };
  lms[411] = { x: 0.68 + jx, y: 0.6 + jy, z: 0 };
  lms[168] = { x: 0.5 + jx, y: 0.39 + jy, z: 0 };
  lms[33] = { x: 0.38 + jx, y: 0.4 + jy, z: 0 };
  lms[263] = { x: 0.62 + jx, y: 0.4 + jy, z: 0 };
  lms[61] = { x: 0.44 + jx, y: 0.67 + jy, z: 0 };
  lms[291] = { x: 0.56 + jx, y: 0.67 + jy, z: 0 };
  return lms;
}

/**
 * Simulates realistic, brutal camera & human physiological distortions across 200+ face rPPG sessions:
 *  - Duplicate-frame 60Hz RAF polling over 18-30 FPS hardware cameras
 *  - True human HRV / RSA (+-5 BPM continuous sinus arrhythmia FM sweep)
 *  - Warm tungsten 2700K bulbs (low noisy Blue channel), cool LED, dim rooms, and daylight
 *  - Auto-exposure 0.4-0.85 Hz brightness pumping + specular white glare flashes
 *  - 8-bit quantization + spatial shading gradients + +-1.5px MediaPipe jitter
 */
export function runAdversarialFaceBenchmark(sessionCount: number = 120): AdversarialResult {
  let seed = 20261216;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0xffffffff - 0.5;
  };

  const lightingProfiles = [
    { name: 'warm_tungsten', base: [168, 108, 52] as [number, number, number], bNoise: 1.8, pulseAmp: 0.35 },
    { name: 'cool_screen_glow', base: [136, 135, 138] as [number, number, number], bNoise: 1.5, pulseAmp: 0.32 },
    { name: 'dim_room', base: [74, 58, 46] as [number, number, number], bNoise: 1.4, pulseAmp: 0.28 },
    { name: 'cheek_hover_shadow', base: [152, 118, 98] as [number, number, number], bNoise: 1.4, pulseAmp: 0.36 },
    { name: 'cool_led_flicker', base: [142, 134, 136] as [number, number, number], bNoise: 1.6, pulseAmp: 0.32 },
    { name: 'daylight', base: [194, 152, 130] as [number, number, number], bNoise: 0.9, pulseAmp: 0.45 },
    { name: 'darker_skin_indoor', base: [92, 66, 50] as [number, number, number], bNoise: 1.5, pulseAmp: 0.26 },
  ];

  const rgbResampler = new UniformRgbResampler(30.0);
  const pos = new PlaneOrthogonalToSkin();
  const bandpass = BiquadFilter.createButterworthBandpass30Hz();
  const peakDetector = new PeakDetector();
  const sqi = new SignalQualityIndex();

  const grDiff = new GreenRedDiff();
  const grBandpass = BiquadFilter.createButterworthBandpass30Hz();
  const grPeakDetector = new PeakDetector();
  const grSqi = new SignalQualityIndex();

  const w = 80;
  const h = 60;
  const frameRgba = new Uint8ClampedArray(w * h * 4);
  const engine = new FaceMeshEngine();
  (engine as any).offscreenCanvas = { width: 64, height: 64 };
  (engine as any).offscreenCtx = {
    drawImage: (_v: any, sx: number, sy: number, sw: number, sh: number) => {
      (engine as any)._roi = { sx, sy, sw, sh };
    },
    getImageData: (_x: number, _y: number, rw: number, rh: number) => {
      const roi = (engine as any)._roi;
      const out = new Uint8ClampedArray(rw * rh * 4);
      for (let py = 0; py < rh; py++) {
        const srcY = Math.min(h - 1, Math.max(0, Math.floor(roi.sy + (py / rh) * roi.sh)));
        for (let px = 0; px < rw; px++) {
          const srcX = Math.min(w - 1, Math.max(0, Math.floor(roi.sx + (px / rw) * roi.sw)));
          const sOff = (srcY * w + srcX) * 4;
          const dOff = (py * rw + px) * 4;
          out[dOff] = frameRgba[sOff];
          out[dOff + 1] = frameRgba[sOff + 1];
          out[dOff + 2] = frameRgba[sOff + 2];
          out[dOff + 3] = 255;
        }
      }
      return { data: out };
    },
  };
  const video = { readyState: 4, videoWidth: w, videoHeight: h, currentTime: 0 } as HTMLVideoElement;

  let within3 = 0;
  let within5 = 0;
  let errSum = 0;
  const worstCases: AdversarialResult['worstCases'] = [];

  for (let s = 0; s < sessionCount; s++) {
    const profile = lightingProfiles[s % lightingProfiles.length];
    const targetBpm = 52 + ((s * 7.3) % 115); // 52 .. 167 BPM
    const camFps = 18 + (s % 4) * 4; // 18, 22, 26, 30 FPS camera
    const rafFps = 60; // 60 Hz display RAF polling!

    rgbResampler.reset();
    pos.reset();
    bandpass.reset();
    peakDetector.reset();
    sqi.reset();
    grDiff.reset();
    grBandpass.reset();
    grPeakDetector.reset();
    grSqi.reset();
    (engine as any).smoothForeheadBox.active = false;
    (engine as any).smoothLeftCheekBox.active = false;
    (engine as any).smoothRightCheekBox.active = false;

    const totalRafFrames = 17 * rafFps;
    let lastCamFrameIdx = -1;
    let lastProcessedVideoTime = -1;
    let phaseAccum = 0;
    let prevT = 0;
    let lastLms = makeLandmarks(0, 0);

    for (let f = 0; f < totalRafFrames; f++) {
      const tMs = (f / rafFps) * 1000.0;
      const tSec = tMs / 1000.0;
      const camFrameIdx = Math.floor(tSec * camFps);
      let isFreshLms = false;

      // Camera only renders new pixels & advances currentTime when camFrameIdx advances
      if (camFrameIdx !== lastCamFrameIdx) {
        lastCamFrameIdx = camFrameIdx;
        const camT = camFrameIdx / camFps;
        (video as any).currentTime = camT + 0.001;
        const dt = camT - prevT;
        prevT = camT;

        // Real human HRV / RSA (+-4.5 BPM smooth sinus arrhythmia)
        const rsaBpm = 4.5 * Math.sin(2 * Math.PI * 0.22 * camT);
        phaseAccum += 2 * Math.PI * ((targetBpm + rsaBpm) / 60.0) * dt;
        const pulse = Math.sin(phaseAccum) + 0.25 * Math.sin(2 * phaseAccum + 0.4);

        // Specular reflection / auto-exposure brightness pump + 0.78 Hz sway
        const aePump = 1.0 + 0.045 * Math.sin(2 * Math.PI * 0.45 * camT + s);
        const swayLum = 1.0 + 0.03 * Math.sin(2 * Math.PI * 0.78 * camT);
        const specularPulse = 0.75 * Math.sin(2 * Math.PI * 0.85 * camT + 1.1);

        // MediaPipe landmarks update at ~12 Hz with +-1.5px jitter
        if (camFrameIdx % 2 === 0) {
          isFreshLms = true;
          lastLms = makeLandmarks(
            0.008 * Math.sin(2 * Math.PI * 0.8 * camT) + rand() * 0.006,
            0.008 * Math.cos(2 * Math.PI * 0.6 * camT) + rand() * 0.006
          );
        }

        // Strong frame-level correlated noise matching real compressed webcam SNR (-3 dB to +4 dB):
        const burst = (camFrameIdx % 110 >= 15 && camFrameIdx % 110 <= 24) ? 1.8 * Math.sin(2 * Math.PI * 2.1 * camT) : 0;
        const frameNoiseR =
          rand() * 1.6 +
          0.55 * Math.sin(2 * Math.PI * 0.82 * camT + s) +
          0.45 * Math.cos(2 * Math.PI * 1.42 * camT + s * 1.7) +
          burst;
        const frameNoiseG =
          rand() * 1.4 +
          0.48 * Math.sin(2 * Math.PI * 0.82 * camT + s + 0.35) +
          0.38 * Math.cos(2 * Math.PI * 1.42 * camT + s * 1.7 + 0.2) +
          burst * 0.9;
        const frameNoiseB =
          rand() * (profile.bNoise * 1.4) +
          0.65 * Math.cos(2 * Math.PI * 1.08 * camT + s) +
          0.50 * Math.sin(2 * Math.PI * 1.78 * camT + s * 0.9) +
          burst * 1.1;

        // Spatial 8-bit textured face + realistic small dermal pulse (0.26-0.45 gray levels)
        for (let py = 0; py < h; py++) {
          const ny = py / h;
          const shade = (ny - 0.5) * 28;
          for (let px = 0; px < w; px++) {
            const nx = px / w;
            const sideBias =
              profile.name === 'cheek_hover_shadow' && nx < 0.43
                ? 36 + 8 * Math.sin(2 * Math.PI * 0.35 * camT)
                : 0;
            const isCheek = ny >= 0.45 && ny <= 0.62 && (nx <= 0.42 || nx >= 0.58);
            const pScale = (isCheek ? 1.45 : 1.0) * profile.pulseAmp;
            const illum = aePump * swayLum;
            const off = (py * w + px) * 4;

            frameRgba[off] = Math.round(
              Math.min(250, Math.max(12, (profile.base[0] - shade - sideBias) * illum + pScale * 0.32 * pulse + specularPulse + frameNoiseR + rand() * 1.2))
            );
            frameRgba[off + 1] = Math.round(
              Math.min(250, Math.max(10, (profile.base[1] - shade * 0.8 - sideBias * 0.85) * illum - pScale * 1.0 * pulse + specularPulse + frameNoiseG + rand() * 1.2))
            );
            frameRgba[off + 2] = Math.round(
              Math.min(250, Math.max(8, (profile.base[2] - shade * 0.6 - sideBias * 0.7) * illum + pScale * 0.16 * pulse + specularPulse + frameNoiseB + rand() * profile.bNoise * 1.8))
            );
            frameRgba[off + 3] = 255;
          }
        }
      }

      // Skip redundant RAF duplicate frames just like upgraded TriageCoordinator!
      if (video.currentTime > 0 && video.currentTime === lastProcessedVideoTime) {
        continue;
      }
      lastProcessedVideoTime = video.currentTime;

      const rgb = engine.extractForeheadRgb(video, lastLms, w, h, isFreshLms);
      rgbResampler.push(tMs, rgb[0], rgb[1], rgb[2], (uTs, uR, uG, uB) => {
        const hPos = pos.process(uR, uG, uB);
        const fvPos = bandpass.process(hPos);
        const hGr = grDiff.process(uR, uG);
        const fvGr = grBandpass.process(hGr);
        if (uTs >= 2000) {
          sqi.push(fvPos);
          peakDetector.process(uTs, fvPos);
          grSqi.push(fvGr);
          grPeakDetector.process(uTs, fvGr);
        }
      });
    }

    const posEval = sqi.evaluate(30.0);
    const grEval = grSqi.evaluate(30.0);
    const useGr = grEval.sqi > posEval.sqi + 0.03;

    const chosenEval = useGr ? grEval : posEval;
    const chosenPeak = useGr ? grPeakDetector : peakDetector;
    const peakBpm = chosenPeak.getCurrentBpm();
    const fftBpm = chosenEval.peakFreqHz * 60.0;
    const estBpm = fuseHeartRateEstimates(peakBpm, fftBpm, chosenEval.sqi, chosenPeak.getIbiStats());

    const err = Math.abs(estBpm - targetBpm);
    errSum += err;
    if (err <= 3.0) within3++;
    if (err <= 5.0) within5++;
    if (err > 5.0) {
      worstCases.push({
        idx: s,
        targetBpm: Number(targetBpm.toFixed(1)),
        estBpm: Number(estBpm.toFixed(1)),
        sqi: Number(chosenEval.sqi.toFixed(2)),
        peakBpm: Number(peakBpm.toFixed(1)),
        fftBpm: Number(fftBpm.toFixed(1)),
        lighting: `${profile.name}(${useGr ? 'GR' : 'POS'})`,
      });
    }
  }

  engine.destroy();
  return {
    totalSessions: sessionCount,
    within3Bpm: within3,
    within5Bpm: within5,
    accuracy3Pct: (within3 / sessionCount) * 100,
    accuracy5Pct: (within5 / sessionCount) * 100,
    mae: errSum / sessionCount,
    worstCases: worstCases.slice(0, 12),
  };
}
