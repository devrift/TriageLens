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
  };
}

function normalizeSeverity(
  rawSeverity: unknown,
  offlineFloor: TriageCompanionOutput['severityLevel']
): TriageCompanionOutput['severityLevel'] {
  if (offlineFloor === 'INVALID' || offlineFloor === 'CRITICAL') {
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
  const { telemetry, mode, baselineDelta, patientContext } = input;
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
  const hasModerateAsymmetry = hasSymmetryCheck && safeAsymmetry >= 0.08 && safeAsymmetry < 0.12;

  const ctx = (patientContext || '').toLowerCase();
  const isPostExercise = ctx.includes('workout') || ctx.includes('exercise');
  const isStressed = ctx.includes('stress') || ctx.includes('anxious');
  const isFeverish = ctx.includes('fever');
  const isSymptomatic = ctx.includes('dizzy') || ctx.includes('chest') || ctx.includes('short');

  // 3. Heart Rate Triage (context-aware: post-workout <= 145 is expected physiological recovery)
  const isHighHr = isPostExercise ? heartRateBpm > 145 : heartRateBpm > 100;
  const isCriticalHr = (isPostExercise ? heartRateBpm > 175 : heartRateBpm > 140) || heartRateBpm < 40;
  const isLowHr = heartRateBpm > 0 && heartRateBpm < 50;

  // 4. Respiration Rate Triage
  const isHighRr = hasValidRr && (isPostExercise ? respirationRateRpm > 30 : respirationRateRpm > 24);
  const isLowRr = hasValidRr && respirationRateRpm < 10;

  if (
    hasSevereAsymmetry ||
    isCriticalHr ||
    (isSymptomatic && (heartRateBpm > 110 || heartRateBpm < 48)) ||
    (isFeverish && heartRateBpm > 135)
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
    observations.push(`Heart rate is recorded at ${heartRateBpm} BPM, which is significantly outside typical resting ranges.`);
    actionableAdvice.push('Sit down calmly, rest for 5 minutes, and seek clinical advice if experiencing chest tightness or dizziness.');
  } else if (isPostExercise && heartRateBpm > 100) {
    observations.push(`Heart rate is ${heartRateBpm} BPM, consistent with normal post-workout cardiovascular recovery.`);
    actionableAdvice.push('Cool down gradually, hydrate with water, and re-scan after 10 minutes of seated rest.');
  } else if (isFeverish && heartRateBpm > 100) {
    observations.push(`Heart rate is elevated at ${heartRateBpm} BPM, which commonly accompanies a febrile response.`);
    actionableAdvice.push('Rest comfortably, stay hydrated with fluids, monitor your temperature, and consult a clinician if fever or rapid pulse persists.');
  } else if (isStressed && heartRateBpm > 100) {
    observations.push(`Heart rate is mildly elevated at ${heartRateBpm} BPM, consistent with acute stress or sympathetic activation.`);
    actionableAdvice.push('Take 2 minutes of slow paced breathing (4-second inhale, 6-second exhale) and re-scan once settled.');
  } else if (isHighHr) {
    observations.push(`Heart rate is elevated at ${heartRateBpm} BPM (tachycardia pattern).`);
    actionableAdvice.push('Remain seated, breathe slowly, and hydrate if you have recently been active or stressed.');
  } else if (isLowHr) {
    observations.push(`Heart rate is resting at ${heartRateBpm} BPM (bradycardia pattern).`);
  } else {
    observations.push(`Heart rate is within normal resting range at ${heartRateBpm} BPM.`);
  }

  if (isSymptomatic) {
    actionableAdvice.unshift('Because you noted symptoms (dizziness, chest discomfort, or shortness of breath), remain seated and consult a clinician if symptoms persist.');
  }

  if (isHighRr) {
    observations.push(`Respiration rate is elevated at ${respirationRateRpm} breaths per minute.`);
    actionableAdvice.push('Focus on steady, deep abdominal breaths to help regulate breathing cadence.');
  } else if (isLowRr) {
    observations.push(`Respiration rate is slow at ${respirationRateRpm} breaths per minute.`);
  } else if (hasValidRr) {
    observations.push(`Respiration is regular at ${respirationRateRpm} breaths per minute.`);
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
  '0', '1', '2', '3', '4', '5', '6', '8', '10', '12', '15', '20', '24', '30', '35', '40',
  '45', '48', '50', '60', '72', '90', '100', '110', '120', '140', '150', '160', '180', '200',
  '911', '112', '999',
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

  const payload = {
    mode: input.mode,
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
