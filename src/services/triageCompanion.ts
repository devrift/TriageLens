/**
 * TriageLens AI Companion Service
 * 
 * Non-UI clinical guidance and optional audio summary generator.
 * Operates offline deterministically by default; connects to Gemini or OpenRouter
 * when API keys are configured in environment variables (.env.local).
 * 
 * Invariants:
 *   - NEVER transmits raw camera frames, video, or pixel buffers (numerical telemetry only).
 *   - NEVER logs or reveals API key secret values.
 *   - Always provides a robust, calm, deterministic offline fallback.
 */

import {
  TriageCompanionInput,
  TriageCompanionOutput,
  VitalsTelemetry,
} from '../types/triage';

declare const __GEMINI_API_KEY__: string | undefined;
declare const __OPENROUTER_API_KEY__: string | undefined;

const VALID_SEVERITIES: ReadonlyArray<TriageCompanionOutput['severityLevel']> = [
  'NORMAL',
  'ELEVATED',
  'CRITICAL',
  'INVALID',
];

function sanitizeKey(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined;
  const trimmed = value.trim();
  if (!trimmed || trimmed === 'undefined' || trimmed === 'null') return undefined;
  return trimmed;
}

/**
 * Safely inspect environment keys without logging or leaking secrets.
 */
function getApiKeys(): { geminiKey?: string; openRouterKey?: string } {
  let geminiKey: string | undefined;
  let openRouterKey: string | undefined;

  try {
    if (typeof __GEMINI_API_KEY__ !== 'undefined') {
      geminiKey = sanitizeKey(__GEMINI_API_KEY__);
    }
    if (typeof __OPENROUTER_API_KEY__ !== 'undefined') {
      openRouterKey = sanitizeKey(__OPENROUTER_API_KEY__);
    }
  } catch {}

  try {
    const metaEnv = (import.meta as { env?: Record<string, unknown> })?.env;
    if (metaEnv) {
      geminiKey = geminiKey || sanitizeKey(metaEnv.VITE_GEMINI_API_KEY) || sanitizeKey(metaEnv.GEMINI_API_KEY);
      openRouterKey =
        openRouterKey || sanitizeKey(metaEnv.VITE_OPENROUTER_API_KEY) || sanitizeKey(metaEnv.OPENROUTER_API_KEY);
    }
  } catch {}

  try {
    if (typeof process !== 'undefined' && process.env) {
      geminiKey = geminiKey || sanitizeKey(process.env.VITE_GEMINI_API_KEY) || sanitizeKey(process.env.GEMINI_API_KEY);
      openRouterKey =
        openRouterKey || sanitizeKey(process.env.VITE_OPENROUTER_API_KEY) || sanitizeKey(process.env.OPENROUTER_API_KEY);
    }
  } catch {}

  return { geminiKey, openRouterKey };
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
  };
}

function parseJsonResponse(rawText: string): Record<string, unknown> {
  const cleaned = rawText
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  const parsed = JSON.parse(cleaned);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Malformed AI JSON payload');
  }
  return parsed as Record<string, unknown>;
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
    return {
      summaryText: 'Scan reading has high optical noise. Vitals could not be verified with high confidence.',
      guidanceText: 'Optical signal-to-noise ratio was insufficient. Please rest comfortably in a well-lit area, keep still, and repeat the scan.',
      severityLevel,
      actionableAdvice: [
        'Ensure steady lighting without rapid flickering or backlighting.',
        'Keep head or finger relaxed against the camera without moving.',
        'Repeat the 15-second scan for an accurate reading.',
      ],
      isOfflineFallback: true,
      generatedAt: Date.now(),
    };
  }

  const safeAsymmetry = Number.isFinite(strokeAsymmetryDelta) ? strokeAsymmetryDelta : 0;
  const hasValidRr = Number.isFinite(respirationRateRpm) && respirationRateRpm > 0;

  // 2. Stroke Asymmetry (FAST Protocol) Check
  const hasSevereAsymmetry = safeAsymmetry >= 0.12 && mode === 'face';
  const hasModerateAsymmetry = safeAsymmetry >= 0.08 && safeAsymmetry < 0.12 && mode === 'face';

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

  if (hasSevereAsymmetry) {
    observations.push('Observable bilateral asymmetry was detected along the facial oral commissures (FAST screen alert).');
    actionableAdvice.push('Perform the FAST check: smile, raise both arms, and speak a simple sentence.');
    actionableAdvice.push('If facial drooping or arm weakness is new or sudden, contact emergency medical services (911/112) promptly.');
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

  if (actionableAdvice.length === 0) {
    actionableAdvice.push('Vitals are consistent with normal resting physiological baselines.');
    actionableAdvice.push('Save or share this snapshot to track longitudinal trends.');
  }

  const rrSummary = hasValidRr ? `${respirationRateRpm} RPM` : 'RR N/A';
  const summaryText = `Telemetry complete: ${heartRateBpm} BPM, ${rrSummary}, Asymmetry Δ ${safeAsymmetry}.`;
  const guidanceText = observations.join(' ');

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

/**
 * Query the server-side Vercel `/api/companion` function with numerical telemetry only.
 * Returns null if the server reports `{ unconfigured: true }` or is unreachable.
 */
async function queryVercelCompanionProxy(
  input: TriageCompanionInput,
  offlineFloor: TriageCompanionOutput['severityLevel']
): Promise<TriageCompanionOutput | null> {
  const endpoint = getCompanionEndpointUrl();
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 6000);

  try {
    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
      body: JSON.stringify({
        mode: input.mode,
        telemetry: buildSanitizedTelemetryPayload(input.telemetry),
        baselineDelta: input.baselineDelta,
        patientContext: input.patientContext,
      }),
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

    const advice = Array.isArray(parsed.actionableAdvice)
      ? parsed.actionableAdvice.filter((a): a is string => typeof a === 'string' && a.trim().length > 0)
      : [];

    return {
      summaryText: parsed.summaryText.trim() || 'Vitals telemetry analyzed.',
      guidanceText: parsed.guidanceText.trim() || 'Telemetry processed.',
      severityLevel: normalizeSeverity(parsed.severityLevel, offlineFloor),
      actionableAdvice: advice.length > 0 ? advice : ['Rest comfortably.'],
      isOfflineFallback: false,
      generatedAt: typeof parsed.generatedAt === 'number' ? parsed.generatedAt : Date.now(),
    };
  } finally {
    clearTimeout(timeoutId);
  }
}

/**
 * Request online companion guidance via the Vercel `/api/companion` proxy (or configured
 * Node/test keys), gracefully falling back to deterministic offline analysis on error.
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

  // 1. Prefer server-side Vercel proxy so API keys never ship in client/APK bundles
  try {
    const proxyResult = await queryVercelCompanionProxy(input, offlineGuidance.severityLevel);
    if (proxyResult) {
      return proxyResult;
    }
  } catch {
    // Fall through to optional direct Node/server keys or deterministic offline fallback
  }

  const { geminiKey, openRouterKey } = getApiKeys();
  if (!geminiKey && !openRouterKey) {
    return offlineGuidance;
  }

  // 2. Prioritize OpenRouter then Gemini when keys exist in non-browser server environments
  if (openRouterKey) {
    try {
      return await queryOpenRouterCompanion(input, openRouterKey, offlineGuidance.severityLevel);
    } catch {
      // If OpenRouter fails, attempt Gemini if key exists
    }
  }

  if (geminiKey) {
    try {
      return await queryGeminiCompanion(input, geminiKey, offlineGuidance.severityLevel);
    } catch {
      // Fall through to offline guidance
    }
  }

  return offlineGuidance;
}

/**
 * Query Google Gemini API with numerical vital signs telemetry (zero video frames transmitted).
 */
async function queryGeminiCompanion(
  input: TriageCompanionInput,
  apiKey: string,
  offlineFloor: TriageCompanionOutput['severityLevel']
): Promise<TriageCompanionOutput> {
  const endpoint = 'https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent';
  const safeTelemetry = buildSanitizedTelemetryPayload(input.telemetry);

  const prompt = `You are TriageLens, a calm, reassuring, clinical triage AI assistant.
Analyze these non-invasive vital signs collected client-side via optical telemetry:
- Scan Mode: ${input.mode}
- Heart Rate: ${safeTelemetry.heartRateBpm} BPM
- Respiration Rate: ${safeTelemetry.respirationRateRpm} RPM
- Facial Asymmetry Delta: ${safeTelemetry.strokeAsymmetryDelta} (normal < 0.05, alert >= 0.12)
- HRV RMSSD: ${safeTelemetry.hrvRmssdMs ?? 'N/A'} ms
- Vascular Tone / Crest Time: ${safeTelemetry.vascularTone ?? 'N/A'} (${safeTelemetry.crestTimeMs ?? 'N/A'} ms)
- Cardiorespiratory Coherence: ${safeTelemetry.coherenceScore ?? 'N/A'}%
- Signal Quality Index: ${safeTelemetry.sqiScore}
${input.patientContext ? `- Patient Self-Reported Context: ${input.patientContext}` : ''}
${input.baselineDelta ? `- Baseline HR delta: ${input.baselineDelta.deltaHeartRateBpm} BPM` : ''}

Respond STRICTLY in valid JSON matching this schema:
{
  "summaryText": "short 1-sentence summary",
  "guidanceText": "calm, non-alarmist explanation of vitals",
  "severityLevel": "NORMAL" | "ELEVATED" | "CRITICAL" | "INVALID",
  "actionableAdvice": ["step 1", "step 2"]
}`;

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 4000);

  try {
    const response = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-goog-api-key': apiKey,
      },
      signal: controller.signal,
      body: JSON.stringify({
        contents: [{ parts: [{ text: prompt }] }],
        generationConfig: { responseMimeType: 'application/json', temperature: 0.2 },
      }),
    });

    if (!response.ok) {
      throw new Error(`Gemini request failed: ${response.status}`);
    }

    const json = await response.json();
    const rawText = json?.candidates?.[0]?.content?.parts?.[0]?.text;
    if (typeof rawText !== 'string' || !rawText.trim()) throw new Error('Empty Gemini response');

    const parsed = parseJsonResponse(rawText);
    const advice = Array.isArray(parsed.actionableAdvice)
      ? parsed.actionableAdvice.filter((a): a is string => typeof a === 'string' && a.trim().length > 0)
      : [];

    return {
      summaryText: typeof parsed.summaryText === 'string' && parsed.summaryText.trim()
        ? parsed.summaryText
        : 'Vitals telemetry analyzed.',
      guidanceText: typeof parsed.guidanceText === 'string' && parsed.guidanceText.trim()
        ? parsed.guidanceText
        : 'All metrics analyzed successfully.',
      severityLevel: normalizeSeverity(parsed.severityLevel, offlineFloor),
      actionableAdvice: advice.length > 0 ? advice : ['Rest comfortably.'],
      isOfflineFallback: false,
      generatedAt: Date.now(),
    };
  } finally {
    clearTimeout(timeoutId);
  }
}

/**
 * Query OpenRouter API with strictly sanitized numerical vital signs telemetry.
 */
async function queryOpenRouterCompanion(
  input: TriageCompanionInput,
  apiKey: string,
  offlineFloor: TriageCompanionOutput['severityLevel']
): Promise<TriageCompanionOutput> {
  const endpoint = 'https://openrouter.ai/api/v1/chat/completions';

  const systemPrompt = `You are TriageLens, a calm, non-alarmist clinical triage assistant. Provide objective, reassuring analysis in JSON with fields: summaryText, guidanceText, severityLevel ('NORMAL'|'ELEVATED'|'CRITICAL'|'INVALID'), actionableAdvice (array).`;
  const userContent = JSON.stringify({
    mode: input.mode,
    telemetry: buildSanitizedTelemetryPayload(input.telemetry),
    patientContext: input.patientContext,
    baselineDelta: input.baselineDelta,
  });

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 4000);

  try {
    const response = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      signal: controller.signal,
      body: JSON.stringify({
        model: 'openai/gpt-4o-mini',
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: userContent },
        ],
        response_format: { type: 'json_object' },
        temperature: 0.2,
      }),
    });

    if (!response.ok) {
      throw new Error(`OpenRouter request failed: ${response.status}`);
    }

    const json = await response.json();
    const content = json?.choices?.[0]?.message?.content;
    if (typeof content !== 'string' || !content.trim()) throw new Error('Empty OpenRouter response');

    const parsed = parseJsonResponse(content);
    const advice = Array.isArray(parsed.actionableAdvice)
      ? parsed.actionableAdvice.filter((a): a is string => typeof a === 'string' && a.trim().length > 0)
      : [];

    return {
      summaryText: typeof parsed.summaryText === 'string' && parsed.summaryText.trim()
        ? parsed.summaryText
        : 'Vitals telemetry analyzed.',
      guidanceText: typeof parsed.guidanceText === 'string' && parsed.guidanceText.trim()
        ? parsed.guidanceText
        : 'Telemetry processed.',
      severityLevel: normalizeSeverity(parsed.severityLevel, offlineFloor),
      actionableAdvice: advice.length > 0 ? advice : ['Rest comfortably.'],
      isOfflineFallback: false,
      generatedAt: Date.now(),
    };
  } finally {
    clearTimeout(timeoutId);
  }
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
