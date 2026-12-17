import { describe, expect, it } from 'vitest';
import { run10000ImageBatchTraining } from '../Batch500ImageTrainer';

describe('10,000-Image Face Training & 500-Batch Validation', () => {
  it('trains and verifies 10,000 realistic face images in 20 batches of 500 with AE drift and blinks', () => {
    const report = run10000ImageBatchTraining();

    console.log('\n=======================================================================');
    console.log('  TRIAGELENS 10,000-IMAGE FACE TRAINING REPORT (20 x 500 BATCHES)      ');
    console.log('=======================================================================');
    for (const b of report.batches) {
      console.log(
        `[Batch ${String(b.batchIndex).padStart(2, '0')}/20 | 500 imgs] Face: ${b.appearancePassed}/500 | HR <=3 BPM: ${b.hrWithin3Bpm}/500 (MAE ${b.hrMae}) | RR <=2 RPM: ${b.rrWithin2Rpm}/500 (MAE ${b.rrMae})`
      );
    }
    console.log('-----------------------------------------------------------------------');
    console.log(`TOTAL (10,000 faces): Face ${report.totalAppearancePassed}/10000 | HR ${report.totalHrWithin3Bpm}/10000 (MAE ${report.overallHrMae} BPM) | RR ${report.totalRrWithin2Rpm}/10000 (MAE ${report.overallRrMae} RPM) | ${(report.durationMs / 1000).toFixed(2)}s`);
    if (report.worstFailures.length > 0) {
      console.log('Sample failures:', JSON.stringify(report.worstFailures.slice(0, 6)));
    }
    console.log('=======================================================================\n');

    expect(report.totalAppearancePassed).toBe(10000);
    expect(report.totalHrWithin3Bpm).toBeGreaterThanOrEqual(9900);
    expect(report.totalRrWithin2Rpm).toBeGreaterThanOrEqual(9900);
    expect(report.overallHrMae).toBeLessThan(0.5);
    expect(report.overallRrMae).toBeLessThan(0.3);
  }, 180000);
});
