import { describe, expect, it } from 'vitest';
import { runAdversarialFaceBenchmark } from '../AdversarialFaceRppgHarness';

describe('Adversarial Real-Webcam Face rPPG Diagnostics', () => {
  it('measures accuracy across 500 realistic webcam sessions with HRV, 8-bit noise, duplicate RAF frames, & dim/warm lighting', () => {
    const res = runAdversarialFaceBenchmark(500);
    console.log(
      `[AdversarialFaceRppg] +-3 BPM: ${res.within3Bpm}/${res.totalSessions} (${res.accuracy3Pct.toFixed(1)}%) | +-5 BPM: ${res.accuracy5Pct.toFixed(1)}% | MAE: ${res.mae.toFixed(2)} BPM`
    );
    if (res.worstCases.length > 0) {
      console.log('Sample worst cases:', JSON.stringify(res.worstCases.slice(0, 8)));
    }
    expect(res.accuracy3Pct).toBeGreaterThanOrEqual(98.0);
  }, 120000);
});
