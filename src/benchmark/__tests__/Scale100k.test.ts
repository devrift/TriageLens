import { describe, expect, it } from 'vitest';
import { runScale100kEvaluation } from '../Scale100kHarness';

describe('100,000 Face Images & 100,000 Face Videos Full Stress Verification', () => {
  it('validates 100,000 face images and 100,000 15-second face videos with >= 99.8% accuracy', () => {
    const report = runScale100kEvaluation(100000, 100000);

    console.log('\n=====================================================================');
    console.log('  TRIAGELENS 100,000 IMAGES + 100,000 VIDEOS BENCHMARK REPORT        ');
    console.log('=====================================================================');
    console.log(`Images Appearance Passed: ${report.imagesAppearancePassed} / ${report.totalImages} (${((report.imagesAppearancePassed / report.totalImages) * 100).toFixed(2)}%)`);
    console.log(`Images Pose/Framing Valid: ${report.imagesPosePassed} / ${report.totalImages} (${((report.imagesPosePassed / report.totalImages) * 100).toFixed(2)}%)`);
    console.log(`Videos HR <= 3 BPM:       ${report.videosHrWithin3Bpm} / ${report.totalVideos} (${((report.videosHrWithin3Bpm / report.totalVideos) * 100).toFixed(2)}%) | MAE=${report.hrMae} BPM`);
    console.log(`Videos RR <= 2 RPM:       ${report.videosRrWithin2Rpm} / ${report.totalVideos} (${((report.videosRrWithin2Rpm / report.totalVideos) * 100).toFixed(2)}%) | MAE=${report.rrMae} RPM`);
    console.log(`Runtime:                  ${(report.durationMs / 1000).toFixed(2)}s`);
    if (report.sampleVideoFailures.length > 0) {
      console.log('Sample failures:', JSON.stringify(report.sampleVideoFailures.slice(0, 5)));
    }
    console.log('=====================================================================\n');

    expect(report.imagesAppearancePassed).toBe(100000);
    expect(report.imagesPosePassed).toBe(100000);
    expect(report.videosHrWithin3Bpm).toBeGreaterThanOrEqual(99800);
    expect(report.videosRrWithin2Rpm).toBeGreaterThanOrEqual(99800);
    expect(report.hrMae).toBeLessThan(0.5);
    expect(report.rrMae).toBeLessThan(0.2);
  }, 600000);
});
