import { describe, expect, it, vi } from 'vitest';
import { TriageCoordinator } from '../../core/TriageCoordinator';
import {
  analyzeWithVitalLens,
  buildVitalLensPayload,
  VitalLensCloudError,
  VITALLENS_FRAME_BYTES,
} from '../vitalLensCloud';

function makeFrames(count: number): Uint8Array[] {
  return Array.from({ length: count }, (_, f) => {
    const frame = new Uint8Array(VITALLENS_FRAME_BYTES);
    frame.fill(f % 256);
    return frame;
  });
}

function okResponse(overrides: any = {}) {
  return {
    ok: true,
    status: 200,
    json: async () => ({
      vitals: {
        heart_rate: { value: 74.2, confidence: 0.91 },
        respiratory_rate: { value: 14.5, confidence: 0.8 },
        hrv_rmssd: { value: 38.4, confidence: 0.7 },
        hrv_sdnn: { value: null, confidence: null },
      },
      processing_status: { face_detected: true, signal_quality: 'optimal', issues: [] },
      model_used: 'vitallens-2.0',
      ...overrides,
    }),
  } as unknown as Response;
}

describe('VitalLens cloud client', () => {
  it('builds a raw RGB24 payload with exact frame byte length', () => {
    const frames = makeFrames(20);
    const payload = buildVitalLensPayload(frames, 30);
    expect(payload.process_signals).toBe(true);
    expect(payload.fps).toBe(30);
    const decoded = Buffer.from(payload.video, 'base64');
    expect(decoded.length).toBe(20 * VITALLENS_FRAME_BYTES);
    expect(decoded[0]).toBe(0);
    expect(decoded[VITALLENS_FRAME_BYTES]).toBe(1);
  });

  it('rejects too few frames or wrong frame size', () => {
    expect(() => buildVitalLensPayload(makeFrames(5), 30)).toThrow(VitalLensCloudError);
    expect(() => buildVitalLensPayload([new Uint8Array(10)], 30)).toThrow(VitalLensCloudError);
  });

  it('parses a valid VitalLens response', async () => {
    const fetchMock = vi.fn(async () => okResponse());
    const res = await analyzeWithVitalLens(makeFrames(20), 30, 'test-key', fetchMock as any);
    expect(res.heartRateBpm).toBeCloseTo(74.2, 1);
    expect(res.respirationRateRpm).toBeCloseTo(14.5, 1);
    expect(res.hrvRmssdMs).toBeCloseTo(38.4, 1);
    expect(res.hrvSdnnMs).toBeUndefined();
    expect(res.modelUsed).toBe('vitallens-2.0');
    expect(res.signalQuality).toBe('optimal');
    const call = fetchMock.mock.calls[0] as any[];
    expect(call[0]).toBe('https://api.rouast.com/vitallens-v3/file');
    expect(call[1].headers['x-api-key']).toBe('test-key');
  });

  it('rejects missing key, bad key, quota and low quality', async () => {
    await expect(analyzeWithVitalLens(makeFrames(20), 30, '  ', vi.fn() as any)).rejects.toMatchObject({ code: 'NO_KEY' });

    const authFetch = vi.fn(async () => ({ ok: false, status: 403, json: async () => ({ detail: 'bad key' }) } as any));
    await expect(analyzeWithVitalLens(makeFrames(20), 30, 'k', authFetch as any)).rejects.toMatchObject({ code: 'AUTH' });

    const quotaFetch = vi.fn(async () => ({ ok: false, status: 429, json: async () => ({}) } as any));
    await expect(analyzeWithVitalLens(makeFrames(20), 30, 'k', quotaFetch as any)).rejects.toMatchObject({ code: 'QUOTA' });

    const lowFetch = vi.fn(async () =>
      okResponse({
        vitals: { heart_rate: { value: null, confidence: 0.1 } },
        processing_status: { face_detected: true, signal_quality: 'low', issues: ['low_ppg_quality'] },
      })
    );
    await expect(analyzeWithVitalLens(makeFrames(20), 30, 'k', lowFetch as any)).rejects.toMatchObject({ code: 'LOW_QUALITY' });
  });

  it('merges cloud vitals over local telemetry and marks the source', () => {
    const coordinator = new TriageCoordinator();
    const local: any = {
      timestamp: 1,
      heartRateBpm: 70,
      respirationRateRpm: 15,
      strokeAsymmetryDelta: 0,
      sqiScore: 0.5,
      rawWaveformSample: 0,
      filteredWaveformSample: 0,
      pulseRhythm: 'Regular',
      stressLevel: 'Moderate',
      hasFacialLandmarks: true,
    };
    const merged = (coordinator as any).mergeCloudTelemetry(local, {
      heartRateBpm: 74.2,
      respirationRateRpm: 14.5,
      hrvRmssdMs: 38.4,
      confidence: 0.91,
      signalQuality: 'optimal',
      faceDetected: true,
      modelUsed: 'vitallens-2.0',
      issues: [],
    });
    expect(merged.heartRateBpm).toBe(74.2);
    expect(merged.respirationRateRpm).toBe(14.5);
    expect(merged.hrvRmssdMs).toBe(38.4);
    expect(merged.stressLevel).toBe('Moderate');
    expect(merged.sqiScore).toBe(0.91);
    expect(merged.analysisSource).toBe('vitallens');
    expect(merged.cloudModel).toBe('vitallens-2.0');
    coordinator.destroy();
  });

  it('reports network failure clearly', async () => {
    const netFetch = vi.fn(async () => {
      throw new Error('offline');
    });
    await expect(analyzeWithVitalLens(makeFrames(20), 30, 'k', netFetch as any)).rejects.toMatchObject({ code: 'NETWORK' });
  });
});
