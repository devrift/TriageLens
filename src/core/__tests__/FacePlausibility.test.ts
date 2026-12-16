import { describe, expect, it } from 'vitest';
import { FaceMeshEngine } from '../FaceMeshEngine';

function makePixels(
  width: number,
  height: number,
  fill: (px: number, py: number) => [number, number, number]
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const px = i % width;
    const py = Math.floor(i / width);
    const [r, g, b] = fill(px, py);
    const o = i * 4;
    out[o] = r;
    out[o + 1] = g;
    out[o + 2] = b;
    out[o + 3] = 255;
  }
  return out;
}

/** Skin-toned face patch with dark eye and mouth bands (real texture). */
function facePixels(width = 44, height = 44): Uint8ClampedArray {
  return makePixels(width, height, (px, py) => {
    const dark =
      (py >= Math.floor(height * 0.28) && py <= Math.floor(height * 0.4) && px >= Math.floor(width * 0.15) && px <= Math.floor(width * 0.85)) ||
      (py >= Math.floor(height * 0.66) && py <= Math.floor(height * 0.76) && px >= Math.floor(width * 0.28) && px <= Math.floor(width * 0.72));
    return dark ? [92, 66, 54] : [180, 130, 110];
  });
}

/** Saturated red finger over the lens with a soft brightness gradient. */
function fingerPixels(width = 44, height = 44): Uint8ClampedArray {
  return makePixels(width, height, (px, py) => {
    const shade = 0.82 + 0.18 * (px / width) + 0.05 * Math.sin(py * 0.6);
    return [Math.round(205 * shade), Math.round(38 * shade), Math.round(28 * shade)];
  });
}

function spreadLandmarks(): Array<{ x: number; y: number; z: number }> {
  return Array.from({ length: 468 }, (_, i) => ({
    x: 0.22 + (i / 468) * 0.56,
    y: 0.18 + (i / 468) * 0.64,
    z: 0,
  }));
}

function wireMockEngine(
  engine: FaceMeshEngine,
  pixels: Uint8ClampedArray,
  resultsQueue: Array<Array<{ x: number; y: number; z: number }>>
): void {
  (engine as any).offscreenCanvas = { width: 64, height: 64 };
  (engine as any).offscreenCtx = {
    drawImage: () => {},
    getImageData: (_x: number, _y: number, w: number, h: number) => {
      // Return the test pattern sized to the requested sample box.
      const out = new Uint8ClampedArray(w * h * 4);
      const srcW = Math.round(Math.sqrt(pixels.length / 4));
      for (let i = 0; i < w * h; i++) {
        const px = i % w;
        const py = Math.floor(i / w);
        const s = (py % srcW) * srcW + (px % srcW);
        out[i * 4] = pixels[s * 4];
        out[i * 4 + 1] = pixels[s * 4 + 1];
        out[i * 4 + 2] = pixels[s * 4 + 2];
        out[i * 4 + 3] = 255;
      }
      return { data: out };
    },
  };
  let onResultsCb: ((res: any) => void) | null = null;
  let call = 0;
  (engine as any).isInitialized = true;
  (engine as any).isMediaPipeDisabled = false;
  (engine as any).hasSucceededOnce = true;
  (engine as any).faceMesh = {
    onResults: (cb: any) => {
      onResultsCb = cb;
    },
    send: async () => {
      const lm = resultsQueue[Math.min(call, resultsQueue.length - 1)];
      call++;
      onResultsCb?.({ multiFaceLandmarks: lm.length > 0 ? [lm] : [] });
    },
    close: () => {},
  };
  (engine as any).faceMesh.onResults((results: any) => {
    (engine as any).latestResults = results;
    (engine as any).hasSucceededOnce = true;
    if ((engine as any).resolveFramePromise) {
      const resolve = (engine as any).resolveFramePromise;
      (engine as any).resolveFramePromise = null;
      resolve(results);
    }
  });
}

describe('Face plausibility guard (no fake mesh on a finger or wall)', () => {
  it('accepts a textured, skin-toned face patch', () => {
    const res = FaceMeshEngine.evaluateFaceAppearance(facePixels(), 44, 44);
    expect(res.ok).toBe(true);
    expect(res.reason).toBeUndefined();
    expect(res.skinFraction).toBeGreaterThan(0.8);
  });

  it('rejects a saturated red finger over the lens', () => {
    const res = FaceMeshEngine.evaluateFaceAppearance(fingerPixels(), 44, 44);
    expect(res.ok).toBe(false);
    expect(res.reason).toBe('TOO_RED');
  });

  it('rejects a flat grey wall and a flat skin-coloured surface', () => {
    const wall = makePixels(44, 44, () => [120, 120, 120]);
    expect(FaceMeshEngine.evaluateFaceAppearance(wall, 44, 44).reason).toBe('NOT_SKIN');

    const flatSkin = makePixels(44, 44, () => [180, 130, 110]);
    expect(FaceMeshEngine.evaluateFaceAppearance(flatSkin, 44, 44).reason).toBe('FLAT_IMAGE');
  });

  it('rejects MediaPipe landmarks when the pixels under the mesh are a red finger', async () => {
    const engine = new FaceMeshEngine();
    wireMockEngine(engine, fingerPixels(), [spreadLandmarks()]);
    const video = { readyState: 4, videoWidth: 640, videoHeight: 480 } as HTMLVideoElement;
    const res = await engine.processFrame(video);
    expect(res?.isTrackingValid).toBe(false);
    expect(res?.hasLandmarks).toBe(false);
    expect(res?.trackingHint).toContain('No face found');
    engine.destroy();
  });

  it('drops the old mesh after two empty MediaPipe frames (no frozen mesh)', async () => {
    const engine = new FaceMeshEngine();
    wireMockEngine(engine, facePixels(), [spreadLandmarks(), [], []]);
    const video = { readyState: 4, videoWidth: 640, videoHeight: 480 } as HTMLVideoElement;
    const first = await engine.processFrame(video);
    expect(first?.hasLandmarks).toBe(true);
    await engine.processFrame(video); // one-frame grace keeps the mesh briefly
    const third = await engine.processFrame(video);
    expect(third?.hasLandmarks).toBe(false);
    expect(third?.isTrackingValid).toBe(false);
    expect(third?.trackingHint).toContain('No face found');
    engine.destroy();
  });

  it('optical fallback rejects a saturated red finger patch', () => {
    const engine = new FaceMeshEngine();
    (engine as any).offscreenCanvas = { width: 64, height: 64 };
    (engine as any).offscreenCtx = {
      drawImage: () => {},
      getImageData: () => ({ data: fingerPixels(64, 64) }),
    };
    const res = engine.extractOpticalCenterForeheadRgb({ videoWidth: 640, videoHeight: 480 } as any, 640, 480);
    expect(res.isTrackingValid).toBe(false);
    engine.destroy();
  });
});
