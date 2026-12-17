/**
 * TriageLens AI Companion Service
 * 
 * Non-UI clinical guidance and optional audio summary generator.
 * Operates offline deterministically by default; when online it calls the
 * server-side Vercel `/api/companion` proxy. API keys live only on the server.
 * 
 * Invariants:
 *   - NEVER transmits raw camera frames, video, or pixel buffers (numerical telemetry only).
 *   - NEVER reads or embeds API keys on the client.
 *   - Always provides a robust, calm, deterministic offline fallback.
 */

import {
  TriageCompanionInput,
  TriageCompanionOutput,
  VitalsTelemetry,
} from '../types/triage';

const VALID_SEVERITIES: ReadonlyArray<TriageCompanionOutput['severityLevel']> = [
  'NORMAL',
  'ELEVATED',
  'CRITICAL',
  'INVALID',
];

/**
 * Emergency sentence added to every CRITICAL result. Kept in one place so the
 * offline path, the proxy path, and the UI all use the same wording.
 */
export const EMERGENCY_ADVICE =
  'This reading is marked critical. Call your local emergency number now (for example 911 in the US, 112 in the EU, or 999 in the UK). Do not use this app to decide about treatment.';

export const MEDICAL_DISCLAIMER =
  'TriageLens is a screening and wellness tool only. It is not a medical device and does not diagnose disease. In an emergency, call your local emergency number.';

export interface AgeAdjustedVitalsRanges {
  cohortLabel: string;
  age?: number;
  sex?: string;
  hrNormalMin: number;
  hrNormalMax: number;
  hrLow: number;
  hrElevatedHigh: number;
  hrCriticalLow: number;
  hrCriticalHigh: number;
  rrNormalMin: number;
  rrNormalMax: number;
  rrLow: number;
  rrElevatedHigh: number;
  rrCriticalLow: number;
  rrCriticalHigh: number;
  rmssdLowStressFloor: number;
  rmssdModerateFloor: number;
  clinicalNote: string;
}

/**
 * Age- and sex-adjusted resting physiological reference bands so pediatric,
 * adolescent, adult, and senior readings are interpreted accurately.
 */
export function getAgeAdjustedVitalsRanges(age?: number, sex?: string): AgeAdjustedVitalsRanges {
  const validAge =
    typeof age === 'number' && Number.isFinite(age) && age >= 1 && age <= 120
      ? Math.round(age)
      : undefined;
  const cleanSex = typeof sex === 'string' && sex.trim() ? sex.trim().toLowerCase() : undefined;

  if (validAge !== undefined && validAge <= 5) {
    return {
      cohortLabel: 'early childhood (1-5 yrs)',
      age: validAge,
      sex: cleanSex,
      hrNormalMin: 80,
      hrNormalMax: 130,
      hrLow: 75,
      hrElevatedHigh: 135,
      hrCriticalLow: 60,
      hrCriticalHigh: 165,
      rrNormalMin: 20,
      rrNormalMax: 30,
      rrLow: 16,
      rrElevatedHigh: 32,
      rrCriticalLow: 12,
      rrCriticalHigh: 40,
      rmssdLowStressFloor: 45,
      rmssdModerateFloor: 24,
      clinicalNote: `Age ${validAge} normal resting range is ~80-130 BPM pulse and 20-30 RPM breathing.`,
    };
  }

  if (validAge !== undefined && validAge <= 12) {
    return {
      cohortLabel: 'school age (6-12 yrs)',
      age: validAge,
      sex: cleanSex,
      hrNormalMin: 70,
      hrNormalMax: 115,
      hrLow: 65,
      hrElevatedHigh: 115,
      hrCriticalLow: 55,
      hrCriticalHigh: 145,
      rrNormalMin: 16,
      rrNormalMax: 25,
      rrLow: 12,
      rrElevatedHigh: 26,
      rrCriticalLow: 10,
      rrCriticalHigh: 34,
      rmssdLowStressFloor: 45,
      rmssdModerateFloor: 24,
      clinicalNote: `Age ${validAge} normal resting range is ~70-115 BPM pulse and 16-25 RPM breathing.`,
    };
  }

  if (validAge !== undefined && validAge <= 17) {
    return {
      cohortLabel: 'adolescent (13-17 yrs)',
      age: validAge,
      sex: cleanSex,
      hrNormalMin: 60,
      hrNormalMax: 105,
      hrLow: 55,
      hrElevatedHigh: 105,
      hrCriticalLow: 45,
      hrCriticalHigh: 135,
      rrNormalMin: 12,
      rrNormalMax: 22,
      rrLow: 10,
      rrElevatedHigh: 24,
      rrCriticalLow: 8,
      rrCriticalHigh: 30,
      rmssdLowStressFloor: 42,
      rmssdModerateFloor: 22,
      clinicalNote: `Age ${validAge} normal resting range is ~60-105 BPM pulse and 12-22 RPM breathing.`,
    };
  }

  if (validAge !== undefined && validAge >= 65) {
    return {
      cohortLabel: 'older adult (65+ yrs)',
      age: validAge,
      sex: cleanSex,
      hrNormalMin: 55,
      hrNormalMax: 95,
      hrLow: 50,
      hrElevatedHigh: 100,
      hrCriticalLow: 42,
      hrCriticalHigh: 130,
      rrNormalMin: 12,
      rrNormalMax: 22,
      rrLow: 10,
      rrElevatedHigh: 24,
      rrCriticalLow: 8,
      rrCriticalHigh: 28,
      rmssdLowStressFloor: 28,
      rmssdModerateFloor: 16,
      clinicalNote: `Age ${validAge} resting baseline expects 55-95 BPM pulse and 12-22 RPM breathing; lower HRV RMSSD is normal with healthy aging.`,
    };
  }

  const sexNote =
    cleanSex === 'female'
      ? 'Adult females typically average 2-5 BPM higher within 55-100 BPM.'
      : '';
  return {
    cohortLabel: validAge !== undefined ? `adult (${validAge} yrs)` : 'adult',
    age: validAge,
    sex: cleanSex,
    hrNormalMin: 55,
    hrNormalMax: 100,
    hrLow: 50,
    hrElevatedHigh: 100,
    hrCriticalLow: 40,
    hrCriticalHigh: 140,
    rrNormalMin: 12,
    rrNormalMax: 20,
    rrLow: 10,
    rrElevatedHigh: 24,
    rrCriticalLow: 8,
    rrCriticalHigh: 28,
    rmssdLowStressFloor: 40,
    rmssdModerateFloor: 20,
    clinicalNote: sexNote || 'Adult resting reference is 55-100 BPM pulse and 12-20 RPM breathing.',
  };
}


/**
 * Whitelist strictly numerical/clinical telemetry fields so zero pixel buffers,
 * camera frames, or unexpected properties can ever leave the device.
 */
function buildSanitizedTelemetryPayload(telemetry: VitalsTelemetry): Record<string, unknown> {
  return {
    timestamp: telemetry.timestamp,
    heartRateBpm: telemetry.heartRateBpm,
    respirationRateRpm: telemetry.respirationRateRpm,
    strokeAsymmetryDelta: telemetry.strokeAsymmetryDelta,
    sqiScore: telemetry.sqiScore,
    snrDb: telemetry.snrDb,
    pulseRhythm: telemetry.pulseRhythm,
    stressLevel: telemetry.stressLevel,
    hrvRmssdMs: telemetry.hrvRmssdMs,
    crestTimeMs: telemetry.crestTimeMs,
    vascularTone: telemetry.vascularTone,
    coherenceScore: telemetry.coherenceScore,
    hasFacialLandmarks: telemetry.hasFacialLandmarks,
    lightingCondition: telemetry.lightingCondition,
  };
}

function normalizeSeverity(
  rawSeverity: unknown,
  offlineFloor: TriageCompanionOutput['severityLevel']
): TriageCompanionOutput['severityLevel'] {
  if (offlineFloor === 'INVALID' || offlineFloor === 'CRITICAL' || offlineFloor === 'NORMAL') {
    return offlineFloor;
  }
  if (typeof rawSeverity === 'string') {
    const upper = rawSeverity.trim().toUpperCase() as TriageCompanionOutput['severityLevel'];
    if (VALID_SEVERITIES.includes(upper)) {
      if (offlineFloor === 'ELEVATED' && upper === 'NORMAL') {
        return 'ELEVATED';
      }
      return upper;
    }
  }
  return offlineFloor;
}

/**
 * Determine triage severity and generate calm, structured offline clinical guidance.
 */
export function generateOfflineGuidance(input: TriageCompanionInput): TriageCompanionOutput {
  const { telemetry, mode, baselineDelta, patientContext, age, sex } = input;
  const ranges = getAgeAdjustedVitalsRanges(age, sex);
  const {
    heartRateBpm,
    respirationRateRpm,
    strokeAsymmetryDelta,
    sqiScore,
    vascularTone,
    crestTimeMs,
    coherenceScore,
  } = telemetry;

  const actionableAdvice: string[] = [];
  let severityLevel: TriageCompanionOutput['severityLevel'] = 'NORMAL';

  // 1. Quality / Reliability Check
  const isSqiPoor =
    !Number.isFinite(sqiScore) ||
    !Number.isFinite(heartRateBpm) ||
    sqiScore < 0.38 ||
    heartRateBpm <= 0;
  if (isSqiPoor) {
    severityLevel = 'INVALID';
    const lightIssue = telemetry.lightingCondition;
    let causeHint = 'Optical signal-to-noise ratio was insufficient.';
    let primaryFix = 'Ensure steady lighting without rapid flickering or backlighting.';
    if (lightIssue === 'BACKLIT') {
      causeHint = 'Strong backlighting darkened facial skin contrast relative to the background.';
      primaryFix = 'Turn around so light faces you rather than shining behind your head.';
    } else if (lightIssue === 'UNEVEN_SHADOW') {
      causeHint = 'Uneven side lighting cast shadows across one cheek.';
      primaryFix = 'Face a light source straight-on so both cheeks are lit evenly.';
    } else if (lightIssue === 'FLICKER_OR_NOISE') {
      causeHint = 'High-frequency room light flicker or camera brightness hunting disrupted pulse extraction.';
      primaryFix = 'Step away from flickering LED bulbs or bright screens and hold completely still.';
    } else if (lightIssue === 'OVEREXPOSED') {
      causeHint = 'Direct bright glare clipped facial skin channels near white.';
      primaryFix = 'Step out of harsh direct light or tilt slightly away from lamps.';
    } else if (lightIssue === 'DIM') {
      causeHint = 'Low room luminance reduced capillary color contrast.';
      primaryFix = 'Move into softer bright room light or enable screen fill boost.';
    }

    return {
      summaryText: 'Scan reading has high optical noise. Vitals could not be verified with high confidence.',
      guidanceText: `${causeHint} Please rest comfortably, adjust lighting, keep still, and repeat the scan.`,
      severityLevel,
      actionableAdvice: [
        primaryFix,
        'Keep head or finger relaxed against the camera without moving.',
        'Repeat the 15-second scan for an accurate reading.',
      ],
      isOfflineFallback: true,
      generatedAt: Date.now(),
    };
  }

  const safeAsymmetry = Number.isFinite(strokeAsymmetryDelta) ? strokeAsymmetryDelta : 0;
  const hasValidRr = Number.isFinite(respirationRateRpm) && respirationRateRpm > 0;
  // A zero asymmetry value without face landmarks means "not checked", not "normal".
  const hasSymmetryCheck = mode === 'face' && telemetry.hasFacialLandmarks !== false;

  // 2. Stroke Asymmetry (FAST Protocol) Check
  const hasSevereAsymmetry = hasSymmetryCheck && safeAsymmetry >= 0.12;
  const hasModerateAsymmetry = hasSymmetryCheck && safeAsymmetry >= 0.10 && safeAsymmetry < 0.12;

  const ctx = (patientContext || '').toLowerCase();
  const isPostExercise = ctx.includes('workout') || ctx.includes('exercise');
  const isStressed = ctx.includes('stress') || ctx.includes('anxious');
  const isFeverish = ctx.includes('fever');
  const isSymptomatic = ctx.includes('dizzy') || ctx.includes('chest') || ctx.includes('short');

  // 3. Age-Adjusted Heart Rate Triage (context-aware: post-workout adds physiological headroom)
  const postWorkoutHrCap = Math.min(200, Math.max(145, (ranges.age ? 220 - ranges.age : 185) * 0.8));
  const isHighHr = isPostExercise ? heartRateBpm > postWorkoutHrCap : heartRateBpm > ranges.hrElevatedHigh;
  const isCriticalHr =
    (isPostExercise ? heartRateBpm > Math.min(205, postWorkoutHrCap + 30) : heartRateBpm > ranges.hrCriticalHigh) ||
    heartRateBpm < ranges.hrCriticalLow;
  const isLowHr = heartRateBpm > 0 && heartRateBpm < ranges.hrLow;

  // 4. Age-Adjusted Respiration Rate Triage
  const isHighRr = hasValidRr && (isPostExercise ? respirationRateRpm > ranges.rrElevatedHigh + 6 : respirationRateRpm > ranges.rrElevatedHigh);
  const isLowRr = hasValidRr && respirationRateRpm < ranges.rrLow;
  const isCriticalRr = hasValidRr && (respirationRateRpm >= ranges.rrCriticalHigh || respirationRateRpm < ranges.rrCriticalLow);

  if (
    hasSevereAsymmetry ||
    isCriticalHr ||
    isCriticalRr ||
    (isSymptomatic && (heartRateBpm > ranges.hrElevatedHigh + 10 || heartRateBpm < ranges.hrLow - 2)) ||
    (isFeverish && heartRateBpm > ranges.hrCriticalHigh - 5)
  ) {
    severityLevel = 'CRITICAL';
  } else if (hasModerateAsymmetry || isHighHr || isLowHr || isHighRr || isLowRr || isSymptomatic) {
    severityLevel = 'ELEVATED';
  }

  // Construct structured guidance text
  const observations: string[] = [];

  if (!hasSymmetryCheck) {
    observations.push('Facial symmetry was not checked because no 3D face landmarks were detected.');
  }

  if (hasSevereAsymmetry) {
    observations.push('Observable bilateral asymmetry was detected along the facial oral commissures (FAST screen alert).');
    actionableAdvice.push('Perform the FAST check: smile, raise both arms, and speak a simple sentence.');
    actionableAdvice.push('If facial drooping or arm weakness is new or sudden, call your local emergency number now.');
  } else if (hasModerateAsymmetry) {
    observations.push('Mild facial asymmetry noted. This can be normal baseline expression or minor head angle.');
  }

  if (isCriticalHr) {
    observations.push(`Heart rate is recorded at ${heartRateBpm} BPM, which is outside expected resting limits for ${ranges.cohortLabel} (${ranges.hrNormalMin}-${ranges.hrNormalMax} BPM).`);
    actionableAdvice.push('Sit down calmly, rest for 5 minutes, and seek clinical advice if experiencing chest tightness or dizziness.');
  } else if (isPostExercise && heartRateBpm > ranges.hrNormalMax) {
    observations.push(`Heart rate is ${heartRateBpm} BPM, consistent with normal post-workout cardiovascular recovery.`);
    actionableAdvice.push('Cool down gradually, hydrate with water, and re-scan after 10 minutes of seated rest.');
  } else if (isFeverish && heartRateBpm > ranges.hrNormalMax) {
    observations.push(`Heart rate is elevated at ${heartRateBpm} BPM for ${ranges.cohortLabel}, which commonly accompanies a febrile response.`);
    actionableAdvice.push('Rest comfortably, stay hydrated with fluids, monitor your temperature, and consult a clinician if fever or rapid pulse persists.');
  } else if (isStressed && heartRateBpm > ranges.hrNormalMax) {
    observations.push(`Heart rate is mildly elevated at ${heartRateBpm} BPM, consistent with acute stress or sympathetic activation.`);
    actionableAdvice.push('Take 2 minutes of slow paced breathing (4-second inhale, 6-second exhale) and re-scan once settled.');
  } else if (isHighHr) {
    observations.push(`Heart rate is elevated at ${heartRateBpm} BPM for ${ranges.cohortLabel} (tachycardia pattern; typical rest ${ranges.hrNormalMin}-${ranges.hrNormalMax} BPM).`);
    actionableAdvice.push('Remain seated, breathe slowly, and hydrate if you have recently been active or stressed.');
  } else if (isLowHr) {
    observations.push(`Heart rate is lower than normal for ${ranges.cohortLabel} at ${heartRateBpm} BPM (bradycardia pattern; expected ${ranges.hrNormalMin}-${ranges.hrNormalMax} BPM).`);
  } else {
    observations.push(`Heart rate is within normal resting range for ${ranges.cohortLabel} at ${heartRateBpm} BPM (${ranges.hrNormalMin}-${ranges.hrNormalMax} BPM).`);
  }

  if (isSymptomatic) {
    actionableAdvice.unshift('Because you noted symptoms (dizziness, chest discomfort, or shortness of breath), remain seated and consult a clinician if symptoms persist.');
  }

  if (isHighRr) {
    observations.push(`Respiration rate is elevated at ${respirationRateRpm} breaths per minute for ${ranges.cohortLabel} (typical ${ranges.rrNormalMin}-${ranges.rrNormalMax} RPM).`);
    actionableAdvice.push('Focus on steady, deep abdominal breaths to help regulate breathing cadence.');
  } else if (isLowRr) {
    observations.push(`Respiration rate is lower than normal at ${respirationRateRpm} breaths per minute (expected ${ranges.rrNormalMin}-${ranges.rrNormalMax} RPM).`);
  } else if (hasValidRr) {
    observations.push(`Respiration is regular for ${ranges.cohortLabel} at ${respirationRateRpm} breaths per minute.`);
  }

  if (telemetry.hrvRmssdMs !== undefined && Number.isFinite(telemetry.hrvRmssdMs)) {
    const rmssd = telemetry.hrvRmssdMs;
    const ageStressLabel =
      rmssd >= ranges.rmssdLowStressFloor
        ? 'calm parasympathetic balance'
        : rmssd >= ranges.rmssdModerateFloor
          ? 'moderate autonomic balance'
          : 'elevated autonomic load';
    observations.push(`Heart rate variability (${rmssd} ms RMSSD) reflects ${ageStressLabel} for ${ranges.cohortLabel}.`);
  }

  if (vascularTone && vascularTone !== 'N/A' && crestTimeMs !== undefined) {
    observations.push(`Pulse wave morphology shows ${vascularTone.toLowerCase()} vascular tone (${crestTimeMs} ms systolic crest time).`);
  }

  if (coherenceScore !== undefined) {
    observations.push(`Cardiorespiratory coherence measured ${coherenceScore}%.`);
  }

  if (baselineDelta && baselineDelta.timeSinceBaselineMs > 0) {
    if (baselineDelta.hasElevatedHeartRate) {
      observations.push(`Heart rate has elevated by +${baselineDelta.deltaHeartRateBpm} BPM compared to your earlier baseline.`);
    } else if (baselineDelta.deltaHeartRateBpm <= -4) {
      observations.push(`Heart rate is ${Math.abs(baselineDelta.deltaHeartRateBpm)} BPM calmer than your previous baseline.`);
    }
  }

  if (severityLevel === 'CRITICAL') {
    // Always put the emergency instruction first for critical results.
    actionableAdvice.unshift(EMERGENCY_ADVICE);
  }

  if (actionableAdvice.length === 0) {
    actionableAdvice.push('Vitals are consistent with normal resting physiological baselines.');
    actionableAdvice.push('Save or share this snapshot to track longitudinal trends.');
  }

  const rrSummary = hasValidRr ? `${respirationRateRpm} RPM` : 'RR N/A';
  const asymSummary = hasSymmetryCheck ? `Asymmetry Δ ${safeAsymmetry}` : 'Symmetry not checked';
  const summaryText = `Telemetry complete: ${heartRateBpm} BPM, ${rrSummary}, ${asymSummary}.`;
  const guidanceText = `${observations.join(' ')} ${MEDICAL_DISCLAIMER}`.trim();

  return {
    summaryText,
    guidanceText,
    severityLevel,
    actionableAdvice,
    isOfflineFallback: true,
    generatedAt: Date.now(),
  };
}

/**
 * Determine the Vercel Companion serverless endpoint URL.
 * Uses relative `/api/companion` on deployed HTTPS origins and the production
 * Vercel endpoint when running inside Capacitor Android WebView or local dev.
 */
function getCompanionEndpointUrl(): string {
  if (typeof window !== 'undefined' && window.location) {
    const { protocol, hostname } = window.location;
    if (protocol === 'https:' && hostname && hostname !== 'localhost' && hostname !== '127.0.0.1') {
      return '/api/companion';
    }
  }
  return 'https://tagemeds.vercel.app/api/companion';
}

const GUIDANCE_CACHE_TTL_MS = 10 * 60_000;
const guidanceCache = new Map<string, { expiresAt: number; value: TriageCompanionOutput }>();

const COMMON_ALLOWED_NUMBERS = [
  '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16',
  '17', '18', '19', '20', '21', '22', '23', '24', '25', '26', '27', '28', '30', '32', '34', '35',
  '38', '40', '42', '45', '48', '50', '55', '60', '65', '70', '72', '75', '80', '85', '90', '95',
  '100', '105', '110', '115', '120', '125', '130', '135', '140', '145', '150', '160', '165',
  '170', '175', '180', '200', '911', '112', '999',
];

function collectAllowedNumbers(value: unknown): Set<string> {
  const allowed = new Set<string>(COMMON_ALLOWED_NUMBERS);
  const visit = (v: unknown): void => {
    if (typeof v === 'number' && Number.isFinite(v)) {
      allowed.add(String(v));
      allowed.add(String(Math.round(v)));
      allowed.add(v.toFixed(1));
      allowed.add(v.toFixed(2));
    } else if (typeof v === 'string') {
      for (const m of v.match(/\d+(?:\.\d+)?/g) || []) allowed.add(m);
    } else if (Array.isArray(v)) {
      for (const item of v) visit(item);
    } else if (v && typeof v === 'object') {
      for (const item of Object.values(v as Record<string, unknown>)) visit(item);
    }
  };
  visit(value);
  return allowed;
}

function isGroundedText(text: string, allowed: Set<string>): boolean {
  return (text.match(/\d+(?:\.\d+)?/g) || []).every((m) => allowed.has(m));
}

function clampText(value: unknown, maxLength: number): string {
  if (typeof value !== 'string') return '';
  const clean = value.replace(/\s+/g, ' ').trim();
  return clean.length <= maxLength ? clean : `${clean.slice(0, maxLength - 1).trimEnd()}…`;
}

/**
 * Query the server-side Vercel `/api/companion` function with numerical telemetry only.
 * Returns null if the server reports `{ unconfigured: true }`, is unreachable, or returns
 * text with numbers that are not in the scan data (hallucination guard).
 */
async function queryVercelCompanionProxy(
  input: TriageCompanionInput,
  offlineFloor: TriageCompanionOutput['severityLevel']
): Promise<TriageCompanionOutput | null> {
  const endpoint = getCompanionEndpointUrl();
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 6000);
  const lightingNote =
    input.telemetry.lightingCondition && input.telemetry.lightingCondition !== 'OPTIMAL'
      ? `Optical lighting note: ${input.telemetry.lightingCondition}${input.telemetry.lightingHint ? ` (${input.telemetry.lightingHint})` : ''}`
      : '';
  const combinedContext = [input.patientContext, lightingNote].filter(Boolean).join('. ') || undefined;

  const ranges = getAgeAdjustedVitalsRanges(input.age, input.sex);
  const payload = {
    mode: input.mode,
    age: ranges.age,
    sex: ranges.sex,
    referenceRange: {
      cohort: ranges.cohortLabel,
      normalHrBpm: `${ranges.hrNormalMin}-${ranges.hrNormalMax}`,
      normalRrRpm: `${ranges.rrNormalMin}-${ranges.rrNormalMax}`,
      note: ranges.clinicalNote,
    },
    telemetry: buildSanitizedTelemetryPayload(input.telemetry),
    baselineDelta: input.baselineDelta,
    patientContext: combinedContext,
  };

  try {
    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      return null;
    }

    const parsed = (await response.json()) as Record<string, unknown>;
    if (!parsed || parsed.unconfigured === true) {
      return null;
    }

    if (typeof parsed.summaryText !== 'string' || typeof parsed.guidanceText !== 'string') {
      return null;
    }

    const summaryText = clampText(parsed.summaryText, 160);
    const guidanceText = clampText(parsed.guidanceText, 320);
    if (!summaryText || !guidanceText) return null;

    const advice = Array.isArray(parsed.actionableAdvice)
      ? parsed.actionableAdvice
          .map((a) => clampText(a, 140))
          .filter((a) => a.length > 0)
          .slice(0, 3)
      : [];

    const allowedNumbers = collectAllowedNumbers(payload);
    if (!isGroundedText(`${summaryText} ${guidanceText} ${advice.join(' ')}`, allowedNumbers)) {
      // AI mentioned a number that is not in the scan data: reject it and use offline rules.
      return null;
    }

    const severityLevel = normalizeSeverity(parsed.severityLevel, offlineFloor);
    const finalAdvice = advice.length > 0 ? advice : ['Rest comfortably.'];
    if (severityLevel === 'CRITICAL' && !finalAdvice.includes(EMERGENCY_ADVICE)) {
      finalAdvice.unshift(EMERGENCY_ADVICE);
    }

    return {
      summaryText,
      guidanceText,
      severityLevel,
      actionableAdvice: finalAdvice,
      isOfflineFallback: false,
      generatedAt: typeof parsed.generatedAt === 'number' ? parsed.generatedAt : Date.now(),
    };
  } finally {
    clearTimeout(timeoutId);
  }
}

/**
 * Request online companion guidance via the Vercel `/api/companion` proxy,
 * gracefully falling back to deterministic offline analysis on error.
 */
export async function getTriageGuidance(input: TriageCompanionInput): Promise<TriageCompanionOutput> {
  const offlineGuidance = generateOfflineGuidance(input);

  // Never send invalid/noisy scans to external LLMs
  if (offlineGuidance.severityLevel === 'INVALID') {
    return offlineGuidance;
  }

  // If offline or fetch unavailable, return instant offline clinical guidance
  const isOnline = typeof navigator === 'undefined' || navigator.onLine !== false;
  if (!isOnline || typeof fetch !== 'function') {
    return offlineGuidance;
  }

  // Reuse recent identical results so repeated taps do not spend API credits.
  const cacheKey = JSON.stringify({
    mode: input.mode,
    age: input.age,
    sex: input.sex,
    telemetry: buildSanitizedTelemetryPayload(input.telemetry),
    baselineDelta: input.baselineDelta,
    patientContext: input.patientContext,
  });
  const cached = guidanceCache.get(cacheKey);
  if (cached && Date.now() <= cached.expiresAt) {
    return cached.value;
  }
  if (cached) guidanceCache.delete(cacheKey);

  // 1. Prefer server-side Vercel proxy so API keys never ship in client/APK bundles
  try {
    const proxyResult = await queryVercelCompanionProxy(input, offlineGuidance.severityLevel);
    if (proxyResult) {
      if (guidanceCache.size > 30) guidanceCache.clear();
      guidanceCache.set(cacheKey, { expiresAt: Date.now() + GUIDANCE_CACHE_TTL_MS, value: proxyResult });
      return proxyResult;
    }
  } catch {
    // Fall through to deterministic offline fallback
  }

  // The proxy is the only online path. Never call AI providers directly from the client.
  return offlineGuidance;
}

/**
 * Text-to-Speech (TTS) voice guidance options.
 */
export interface TtsSpeechOptions {
  rate?: number;
  pitch?: number;
  lang?: string;
  volume?: number;
}

/**
 * Speak clinical guidance audio via Web Speech API with safe offline/headless fallback.
 * Zero external network calls required.
 */
export function speakGuidance(text: string, options?: TtsSpeechOptions): Promise<boolean> {
  return new Promise((resolve) => {
    if (typeof window === 'undefined' || !window.speechSynthesis || typeof SpeechSynthesisUtterance === 'undefined') {
      // Graceful resolution in headless / Node environment
      resolve(false);
      return;
    }

    try {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = options?.rate ?? 0.95; // Calm, deliberate clinical pacing
      utterance.pitch = options?.pitch ?? 1.0;
      utterance.volume = options?.volume ?? 1.0;
      utterance.lang = options?.lang ?? 'en-US';

      utterance.onend = () => resolve(true);
      utterance.onerror = () => resolve(false);

      window.speechSynthesis.speak(utterance);
    } catch {
      resolve(false);
    }
  });
}

/**
 * Cancel any ongoing speech synthesis audio.
 */
export function stopSpeaking(): void {
  if (typeof window !== 'undefined' && window.speechSynthesis) {
    try {
      window.speechSynthesis.cancel();
    } catch {}
  }
}
