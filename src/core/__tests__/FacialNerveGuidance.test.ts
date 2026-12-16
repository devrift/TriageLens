import { describe, expect, it } from 'vitest';
import { FaceMeshEngine } from '../FaceMeshEngine';
import type { NormalizedLandmark } from '../../types/triage';

/**
 * Build a frontal 468-point face with valid core landmarks and every facial-nerve zone
 * point spread over its real surface region (left/right mirrored paths).
 */
function buildNerveFace(dx = 0, dy = 0, scale = 1): NormalizedLandmark[] {
  const lms: NormalizedLandmark[] = Array.from({ length: 468 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  const set = (i: number, x: number, y: number) => {
    lms[i] = { x: 0.5 + (x - 0.5) * scale + dx, y: 0.5 + (y - 0.5) * scale + dy, z: 0 };
  };

  // Zone paths
  FaceMeshEngine.NERVE_ZONE_DEFS.forEach((zone, zi) => {
    zone.paths.forEach((path, pi) => {
      path.forEach((idx, k) => {
        const side = pi === 0 ? -1 : 1;
        const x = 0.5 + side * (0.10 + k * 0.014);
        const y = 0.22 + zi * 0.085 + k * 0.004;
        set(idx, x, y);
      });
    });
  });

  // Face oval and core landmarks
  set(10, 0.5, 0.2);
  set(152, 0.5, 0.8);
  set(234, 0.25, 0.5);
  set(454, 0.75, 0.5);
  set(33, 0.38, 0.4);
  set(263, 0.62, 0.4);
  set(168, 0.5, 0.39);
  set(1, 0.5, 0.52);
  set(61, 0.44, 0.68);
  set(291, 0.56, 0.68);
  set(109, 0.42, 0.22);
  set(67, 0.37, 0.24);
  set(338, 0.58, 0.22);
  set(297, 0.63, 0.24);
  set(9, 0.5, 0.33);

  return lms;
}

function rotate(lms: NormalizedLandmark[], deg: number): NormalizedLandmark[] {
  const a = (deg * Math.PI) / 180;
  const c = Math.cos(a);
  const s = Math.sin(a);
  return lms.map((p) => ({
    ...p,
    x: 0.5 + (p.x - 0.5) * c - (p.y - 0.5) * s,
    y: 0.5 + (p.x - 0.5) * s + (p.y - 0.5) * c,
  }));
}

describe('Facial nerve map and face angle guidance', () => {
  it('marks all five facial nerve zones as traced on a centered frontal face', () => {
    const lms = buildNerveFace();
    const pose = FaceMeshEngine.computeFacePose(lms, 1.0);
    expect(pose.angleOk).toBe(true);
    expect(pose.guidance).toBeUndefined();
    expect(Math.abs(pose.yawDeg)).toBeLessThan(2);
    expect(Math.abs(pose.rollDeg)).toBeLessThan(2);

    const nerve = FaceMeshEngine.evaluateNerveZones(lms, pose);
    expect(nerve.statuses).toHaveLength(5);
    expect(nerve.allVisible).toBe(true);
    expect(nerve.statuses.every((z) => z.visible)).toBe(true);
    expect(nerve.overlay.every((z) => z.paths.length >= 1 && z.paths.every((p) => p.length >= 2))).toBe(true);
    expect(nerve.overlay.map((z) => z.id)).toEqual(['temporal', 'zygomatic', 'buccal', 'marginal', 'cervical']);
  });

  it('asks the user to turn their head when yaw is too far and hides the compressed cheek zones', () => {
    const lms = buildNerveFace();
    lms[1] = { x: 0.68, y: 0.52, z: 0 };
    const pose = FaceMeshEngine.computeFacePose(lms, 1.0);
    expect(Math.abs(pose.yawDeg)).toBeGreaterThan(24);
    expect(pose.angleOk).toBe(false);
    expect(pose.guidance).toContain('Turn your head');

    const nerve = FaceMeshEngine.evaluateNerveZones(lms, pose);
    const byId = Object.fromEntries(nerve.statuses.map((z) => [z.id, z.visible]));
    expect(byId.zygomatic).toBe(false);
    expect(byId.buccal).toBe(false);
    expect(nerve.allVisible).toBe(false);
  });

  it('asks the user to move closer when the face is too small and to move back when too large', () => {
    const small = FaceMeshEngine.computeFacePose(buildNerveFace(0, 0, 0.35), 1.0);
    expect(small.angleOk).toBe(false);
    expect(small.guidance).toContain('closer');

    const huge = FaceMeshEngine.computeFacePose(buildNerveFace(0, 0, 1.75), 1.0);
    expect(huge.faceArea).toBeGreaterThan(0.72);
    expect(huge.guidance).toContain('Move back');
  });

  it('asks the user to center the face when shifted in frame', () => {
    const pose = FaceMeshEngine.computeFacePose(buildNerveFace(0.24, 0), 1.0);
    expect(pose.centered).toBe(false);
    expect(pose.angleOk).toBe(false);
    expect(pose.guidance).toContain('Center your face');
  });

  it('asks the user to keep the head upright on a 20 degree roll and hides rolled zones', () => {
    const rolled = rotate(buildNerveFace(), 20);
    const pose = FaceMeshEngine.computeFacePose(rolled, 1.0);
    expect(Math.abs(pose.rollDeg)).toBeGreaterThan(15);
    expect(pose.angleOk).toBe(false);
    expect(pose.guidance).toContain('upright');

    const nerve = FaceMeshEngine.evaluateNerveZones(rolled, pose);
    expect(nerve.allVisible).toBe(false);
  });

  it('holds the scan and returns the adjust hint through the engine when the face is turned', async () => {
    const engine = new FaceMeshEngine();
    const width = 160;
    const height = 120;

    (engine as any).offscreenCanvas = { width: 64, height: 64 };
    (engine as any).offscreenCtx = {
      drawImage: () => {},
      getImageData: (_x: number, _y: number, w: number, h: number) => {
        const out = new Uint8ClampedArray(w * h * 4);
        for (let i = 0; i < w * h; i++) {
          const px = i % w;
          const py = Math.floor(i / w);
          const dark =
            (py >= Math.floor(h * 0.25) && py <= Math.floor(h * 0.38) && px >= Math.floor(w * 0.18) && px <= Math.floor(w * 0.82)) ||
            (py >= Math.floor(h * 0.62) && py <= Math.floor(h * 0.72) && px >= Math.floor(w * 0.3) && px <= Math.floor(w * 0.7));
          const o = i * 4;
          out[o] = dark ? 92 : 180;
          out[o + 1] = dark ? 66 : 130;
          out[o + 2] = dark ? 54 : 110;
          out[o + 3] = 255;
        }
        return { data: out };
      },
    };
    (engine as any).probeCanvas = null;
    (engine as any).probeCtx = null;

    const turned = buildNerveFace();
    turned[1] = { x: 0.68, y: 0.52, z: 0 };
    let onResultsCb: ((res: any) => void) | null = null;
    (engine as any).isInitialized = true;
    (engine as any).isMediaPipeDisabled = false;
    (engine as any).faceMesh = {
      onResults: (cb: any) => { onResultsCb = cb; },
      send: async () => { onResultsCb?.({ multiFaceLandmarks: [turned] }); },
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

    const video = { readyState: 4, videoWidth: width, videoHeight: height } as HTMLVideoElement;
    const res = await engine.processFrame(video);
    expect(res).not.toBeNull();
    expect(res!.isTrackingValid).toBe(false);
    expect(res!.hasLandmarks).toBe(true);
    expect(res!.trackingHint).toContain('Turn your head');
    expect(res!.nerveOverlay?.length).toBe(5);
    expect(res!.facePose?.angleOk).toBe(false);
    engine.destroy();
  });
});
