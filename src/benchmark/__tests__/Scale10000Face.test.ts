import { describe, expect, it } from 'vitest';
import { runScale10000FaceEvaluation } from '../Scale10000FaceHarness';

describe('10,000-Face Full Readiness Suite (Appearance, Pose, rPPG, RR, Age-Aware Clinical Triage)', () => {
  it('validates 10,000 diverse faces across Fitzpatrick I-VI, lighting, glasses/beard, ages 3-72, and negative controls', () => {
    const report = runScale10000FaceEvaluation(10000);

    console.log('\n===============================================================');
    console.log('   TRIAGELENS 10,000-FACE READINESS & ACCURACY VERIFICATION    ');
    console.log('===============================================================');
    console.log(`Total Faces Evaluated:    ${report.totalFaces}`);
    console.log(`Appearance Accepted:      ${report.appearanceAccepted} / ${report.totalFaces} (${((report.appearanceAccepted / report.totalFaces) * 100).toFixed(2)}%)`);
    console.log(`Pose/Landmark Valid:      ${report.landmarksValid} / ${report.totalFaces} (${((report.landmarksValid / report.totalFaces) * 100).toFixed(2)}%)`);
    console.log(`Heart Rate <= 3 BPM:      ${report.hrWithin3Bpm} / ${report.totalFaces} (${((report.hrWithin3Bpm / report.totalFaces) * 100).toFixed(2)}%) | MAE=${report.hrMae} BPM | r=${report.hrPearsonR}`);
    console.log(`Respiration <= 2 RPM:     ${report.rrWithin2Rpm} / ${report.totalFaces} (${((report.rrWithin2Rpm / report.totalFaces) * 100).toFixed(2)}%) | MAE=${report.rrMae} RPM`);
    console.log(`FAST Asymmetry <= 0.03:   ${report.asymWithin003} / ${report.totalFaces}`);
    console.log(`Age Clinical Triage:      ${report.triageConsistent} / ${report.totalFaces}`);
    console.log(`Negative Controls Rejected: ${report.negativeControlsRejected} / 4`);
    console.log(`Runtime:                  ${(report.durationMs / 1000).toFixed(2)}s`);
    if (report.sampleFailures.length > 0) {
      console.log('Sample failures:', JSON.stringify(report.sampleFailures.slice(0, 5)));
    }
    console.log('===============================================================\n');

    expect(report.appearanceAccepted).toBe(10000);
    expect(report.landmarksValid).toBe(10000);
    expect(report.hrWithin3Bpm).toBeGreaterThanOrEqual(9950);
    expect(report.hrMae).toBeLessThan(1.0);
    expect(report.hrPearsonR).toBeGreaterThanOrEqual(0.99);
    expect(report.rrWithin2Rpm).toBeGreaterThanOrEqual(9950);
    expect(report.rrMae).toBeLessThan(0.5);
    expect(report.asymWithin003).toBe(10000);
    expect(report.triageConsistent).toBe(10000);
    expect(report.negativeControlsRejected).toBe(4);
  }, 180000);
});
