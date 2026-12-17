/**
 * Vercel Serverless Function: /api/companion
 *
 * Keeps GEMINI_API_KEY and OPENROUTER_API_KEY strictly server-side on Vercel.
 * Accepts numerical telemetry ONLY (never camera frames or pixel buffers),
 * applies the deterministic clinical safety floor, and returns TriageCompanionOutput.
 */

interface CompanionRequestBody {
  mode?: 'face' | 'finger';
  age?: number;
  sex?: string;
  telemetry?: Record<string, unknown>;
  baselineDelta?: Record<string, unknown>;
  patientContext?: string;
}

type SeverityLevel = 'NORMAL' | 'ELEVATED' | 'CRITICAL' | 'INVALID';

const VALID_SEVERITIES: ReadonlyArray<SeverityLevel> = [
  'NORMAL',
  'ELEVATED',
  'CRITICAL',
  'INVALID',
];

const EMERGENCY_ADVICE =
  'This reading is marked critical. Call your local emergency number now (for example 911 in the US, 112 in the EU, or 999 in the UK). Do not use this app to decide about treatment.';

// Only the official web origin, Capacitor WebView origins, and local dev may call this API.
function isAllowedOrigin(origin: string): boolean {
  if (origin === 'https://tagemeds.vercel.app' || origin === 'https://www.tagemeds.vercel.app') {
    return true;
  }
  // Capacitor Android / iOS WebView origins
  if (origin === 'https://localhost' || origin === 'http://localhost' || origin === 'capacitor://localhost' || origin === 'ionic://localhost') {
    return true;
  }
  // Local dev servers with any port
  return /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin);
}

// Best-effort in-memory rate limit per client IP.
// Serverless instances can restart or scale, so treat this as a first layer of defense.
const RATE_LIMIT_WINDOW_MS = 60_000;
const RATE_LIMIT_MAX_REQUESTS = 8;

// Low-cost, fast models. Small prompts + capped output tokens keep API credit use low.
const OPENROUTER_MODEL = 'google/gemini-2.5-flash-lite';
const GEMINI_MODEL = 'gemini-2.5-flash-lite';
const MAX_OUTPUT_TOKENS = 220;
const CACHE_TTL_MS = 10 * 60_000;
const companionCache = new Map<string, { expiresAt: number; value: Record<string, unknown> }>();

function getCachedCompanion(key: string): Record<string, unknown> | null {
  const hit = companionCache.get(key);
  if (!hit) return null;
  if (Date.now() > hit.expiresAt) {
    companionCache.delete(key);
    return null;
  }
  return hit.value;
}

function setCachedCompanion(key: string, value: Record<string, unknown>): void {
  if (companionCache.size > 300) companionCache.clear();
  companionCache.set(key, { expiresAt: Date.now() + CACHE_TTL_MS, value });
}

// Numbers the model may mention without inventing them (small thresholds, rounding, and clinical age bands).
const COMMON_ALLOWED_NUMBERS = [
  '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16',
  '17', '18', '19', '20', '21', '22', '23', '24', '25', '26', '27', '28', '30', '32', '34', '35',
  '38', '40', '42', '45', '48', '50', '55', '60', '65', '70', '72', '75', '80', '85', '90', '95',
  '100', '105', '110', '115', '120', '125', '130', '135', '140', '145', '150', '160', '165',
  '170', '175', '180', '200', '911', '112', '999',
];

function collectAllowedNumbers(payload: unknown): Set<string> {
  const allowed = new Set<string>(COMMON_ALLOWED_NUMBERS);
  const visit = (value: unknown): void => {
    if (typeof value === 'number' && Number.isFinite(value)) {
      allowed.add(String(value));
      allowed.add(String(Math.round(value)));
      allowed.add(value.toFixed(1));
      allowed.add(value.toFixed(2));
    } else if (typeof value === 'string') {
      const matches = value.match(/\d+(?:\.\d+)?/g) || [];
      for (const m of matches) allowed.add(m);
    } else if (Array.isArray(value)) {
      for (const v of value) visit(v);
    } else if (value && typeof value === 'object') {
      for (const v of Object.values(value as Record<string, unknown>)) visit(v);
    }
  };
  visit(payload);
  return allowed;
}

function isGroundedText(text: string, allowed: Set<string>): boolean {
  const matches = text.match(/\d+(?:\.\d+)?/g) || [];
  return matches.every((m) => allowed.has(m));
}

function clampText(value: unknown, maxLength: number): string {
  if (typeof value !== 'string') return '';
  const clean = value.replace(/\s+/g, ' ').trim();
  if (clean.length <= maxLength) return clean;
  return `${clean.slice(0, maxLength - 1).trimEnd()}…`;
}

const LLM_RULES =
  'You are TriageLens, a careful non-diagnostic screening assistant. ' +
  '1) Evaluate optical accuracy from sqiScore, snrDb, coherenceScore, hasFacialLandmarks, and lightingCondition. ' +
  '2) Compare pulse, breathing rate, and HRV stress against the provided age, sex, and referenceRange. ' +
  'Always state the normal range for this age. If pulse or breathing is below normal, explicitly say "lower than normal"; only say "elevated" if above the normal range. ' +
  'Use ONLY numbers present in the input data or referenceRange. Never invent diagnoses, diseases, or medicines. ' +
  'Keep summaryText under 140 characters and guidanceText under 260 characters. Return 1 to 3 short actionableAdvice items. Strict JSON only: ' +
  '{"summaryText":"","guidanceText":"","severityLevel":"NORMAL|ELEVATED|CRITICAL|INVALID","actionableAdvice":[""]}.';

function normalizeLlmOutput(
  parsed: Record<string, unknown>,
  floor: SeverityLevel,
  payload: unknown
) {
  const allowed = collectAllowedNumbers(payload);
  const summaryText = clampText(parsed.summaryText, 160);
  const guidanceText = clampText(parsed.guidanceText, 320);
  if (!summaryText || !guidanceText) {
    throw new Error('Incomplete AI response');
  }
  const advice = Array.isArray(parsed.actionableAdvice)
    ? parsed.actionableAdvice
        .map((a) => clampText(a, 140))
        .filter((a) => a.length > 0)
        .slice(0, 3)
    : [];
  const allText = `${summaryText} ${guidanceText} ${advice.join(' ')}`;
  if (!isGroundedText(allText, allowed)) {
    throw new Error('Ungrounded numbers in AI response');
  }
  return {
    summaryText,
    guidanceText,
    severityLevel: normalizeSeverity(parsed.severityLevel, floor),
    actionableAdvice: advice.length > 0 ? advice : ['Rest comfortably.'],
    isOfflineFallback: false,
    generatedAt: Date.now(),
  };
}
const rateLimitStore = new Map<string, number[]>();

function getClientIp(req: any): string {
  const forwarded = req?.headers?.['x-forwarded-for'];
  const raw = Array.isArray(forwarded) ? forwarded[0] : forwarded;
  if (typeof raw === 'string' && raw.trim()) {
    return raw.split(',')[0].trim();
  }
  return req?.socket?.remoteAddress || 'unknown';
}

function isRateLimited(ip: string, now: number = Date.now()): boolean {
  const hits = (rateLimitStore.get(ip) || []).filter((t) => now - t < RATE_LIMIT_WINDOW_MS);
  if (hits.length >= RATE_LIMIT_MAX_REQUESTS) {
    rateLimitStore.set(ip, hits);
    return true;
  }
  hits.push(now);
  rateLimitStore.set(ip, hits);
  // Keep the map small on a long-lived instance
  if (rateLimitStore.size > 5000) {
    rateLimitStore.clear();
  }
  return false;
}

function sanitizeKey(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined;
  const trimmed = value.trim();
  if (!trimmed || trimmed === 'undefined' || trimmed === 'null') return undefined;
  return trimmed;
}

function setCorsHeaders(res: any, origin?: string): void {
  if (origin && isAllowedOrigin(origin)) {
    res.setHeader('Access-Control-Allow-Origin', origin);
    res.setHeader('Vary', 'Origin');
  }
  res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  res.setHeader('Cache-Control', 'no-store, max-age=0');
}

function sanitizeTelemetry(raw: Record<string, unknown>): Record<string, unknown> {
  return {
    timestamp: raw.timestamp,
    heartRateBpm: raw.heartRateBpm,
    respirationRateRpm: raw.respirationRateRpm,
    strokeAsymmetryDelta: raw.strokeAsymmetryDelta,
    sqiScore: raw.sqiScore,
    snrDb: raw.snrDb,
    pulseRhythm: raw.pulseRhythm,
    stressLevel: raw.stressLevel,
    hrvRmssdMs: raw.hrvRmssdMs,
    crestTimeMs: raw.crestTimeMs,
    vascularTone: raw.vascularTone,
    coherenceScore: raw.coherenceScore,
    hasFacialLandmarks: raw.hasFacialLandmarks,
    lightingCondition: raw.lightingCondition,
  };
}

function getServerAgeRanges(age?: number) {
  const validAge = typeof age === 'number' && Number.isFinite(age) && age >= 1 && age <= 120 ? Math.round(age) : undefined;
  if (validAge !== undefined && validAge <= 5) {
    return { cohort: 'early childhood (1-5 yrs)', age: validAge, hrNormalMin: 80, hrNormalMax: 130, hrLow: 75, hrHigh: 135, hrCritLow: 60, hrCritHigh: 165, rrNormalMin: 20, rrNormalMax: 30, rrLow: 16, rrHigh: 32, rrCritLow: 12, rrCritHigh: 40 };
  }
  if (validAge !== undefined && validAge <= 12) {
    return { cohort: 'school age (6-12 yrs)', age: validAge, hrNormalMin: 70, hrNormalMax: 115, hrLow: 65, hrHigh: 115, hrCritLow: 55, hrCritHigh: 145, rrNormalMin: 16, rrNormalMax: 25, rrLow: 12, rrHigh: 26, rrCritLow: 10, rrCritHigh: 34 };
  }
  if (validAge !== undefined && validAge <= 17) {
    return { cohort: 'adolescent (13-17 yrs)', age: validAge, hrNormalMin: 60, hrNormalMax: 105, hrLow: 55, hrHigh: 105, hrCritLow: 45, hrCritHigh: 135, rrNormalMin: 12, rrNormalMax: 22, rrLow: 10, rrHigh: 24, rrCritLow: 8, rrCritHigh: 30 };
  }
  if (validAge !== undefined && validAge >= 65) {
    return { cohort: 'older adult (65+ yrs)', age: validAge, hrNormalMin: 55, hrNormalMax: 95, hrLow: 50, hrHigh: 100, hrCritLow: 42, hrCritHigh: 130, rrNormalMin: 12, rrNormalMax: 22, rrLow: 10, rrHigh: 24, rrCritLow: 8, rrCritHigh: 28 };
  }
  return { cohort: validAge !== undefined ? `adult (${validAge} yrs)` : 'adult', age: validAge, hrNormalMin: 55, hrNormalMax: 100, hrLow: 50, hrHigh: 100, hrCritLow: 40, hrCritHigh: 140, rrNormalMin: 12, rrNormalMax: 20, rrLow: 10, rrHigh: 24, rrCritLow: 8, rrCritHigh: 28 };
}

function computeClinicalFloor(
  mode: string,
  telemetry: Record<string, unknown>,
  patientContext?: string,
  age?: number
): SeverityLevel {
  const hr = Number(telemetry.heartRateBpm);
  const rr = Number(telemetry.respirationRateRpm);
  const asym = Number(telemetry.strokeAsymmetryDelta);
  const sqi = Number(telemetry.sqiScore);

  if (!Number.isFinite(sqi) || !Number.isFinite(hr) || sqi < 0.38 || hr <= 0) {
    return 'INVALID';
  }

  const ranges = getServerAgeRanges(age);
  const ctx = (patientContext || '').toLowerCase();
  const isPostExercise = ctx.includes('workout') || ctx.includes('exercise');
  const isFeverish = ctx.includes('fever');
  const isSymptomatic = ctx.includes('dizzy') || ctx.includes('chest') || ctx.includes('short');

  const safeAsym = Number.isFinite(asym) ? asym : 0;
  const hasSevereAsymmetry = safeAsym >= 0.12 && mode === 'face';
  const hasModerateAsymmetry = safeAsym >= 0.10 && safeAsym < 0.12 && mode === 'face';

  const postWorkoutCap = Math.min(200, Math.max(145, (ranges.age ? 220 - ranges.age : 185) * 0.8));
  const isCriticalHr = (isPostExercise ? hr > Math.min(205, postWorkoutCap + 30) : hr > ranges.hrCritHigh) || hr < ranges.hrCritLow;
  const isHighHr = isPostExercise ? hr > postWorkoutCap : hr > ranges.hrHigh;
  const isLowHr = hr > 0 && hr < ranges.hrLow;

  const hasValidRr = Number.isFinite(rr) && rr > 0;
  const isHighRr = hasValidRr && (isPostExercise ? rr > ranges.rrHigh + 6 : rr > ranges.rrHigh);
  const isLowRr = hasValidRr && rr < ranges.rrLow;
  const isCriticalRr = hasValidRr && (rr >= ranges.rrCritHigh || rr < ranges.rrCritLow);

  if (
    hasSevereAsymmetry ||
    isCriticalHr ||
    isCriticalRr ||
    (isSymptomatic && (hr > ranges.hrHigh + 10 || hr < ranges.hrLow - 2)) ||
    (isFeverish && hr > ranges.hrCritHigh - 5)
  ) {
    return 'CRITICAL';
  }

  if (hasModerateAsymmetry || isHighHr || isLowHr || isHighRr || isLowRr || isSymptomatic) {
    return 'ELEVATED';
  }

  return 'NORMAL';
}

function normalizeSeverity(rawSeverity: unknown, floor: SeverityLevel): SeverityLevel {
  if (floor === 'INVALID' || floor === 'CRITICAL' || floor === 'NORMAL') {
    return floor;
  }
  if (typeof rawSeverity === 'string') {
    const upper = rawSeverity.trim().toUpperCase() as SeverityLevel;
    if (VALID_SEVERITIES.includes(upper)) {
      if (floor === 'ELEVATED' && upper === 'NORMAL') {
        return 'ELEVATED';
      }
      return upper;
    }
  }
  return floor;
}

function parseLlmJson(rawText: string): Record<string, unknown> {
  const cleaned = rawText
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/i, '')
    .trim();
  const parsed = JSON.parse(cleaned);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Malformed LLM JSON');
  }
  return parsed as Record<string, unknown>;
}

const MAX_REQUEST_BYTES = 16 * 1024;

async function readRequestBody(req: any): Promise<CompanionRequestBody> {
  if (req.body && typeof req.body === 'object') {
    const size = Buffer.byteLength(JSON.stringify(req.body), 'utf8');
    if (size > MAX_REQUEST_BYTES) {
      throw new Error('Request body too large');
    }
    return req.body as CompanionRequestBody;
  }
  if (typeof req.body === 'string' && req.body.trim()) {
    if (Buffer.byteLength(req.body, 'utf8') > MAX_REQUEST_BYTES) {
      throw new Error('Request body too large');
    }
    return JSON.parse(req.body) as CompanionRequestBody;
  }

  const chunks: Uint8Array[] = [];
  let totalBytes = 0;
  for await (const chunk of req) {
    const buf = typeof chunk === 'string' ? Buffer.from(chunk) : chunk;
    totalBytes += buf.length;
    if (totalBytes > MAX_REQUEST_BYTES) {
      throw new Error('Request body too large');
    }
    chunks.push(buf);
  }
  const raw = Buffer.concat(chunks).toString('utf8').trim();
  return raw ? (JSON.parse(raw) as CompanionRequestBody) : {};
}

function sanitizeBaselineDelta(raw: unknown): Record<string, unknown> | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const b = raw as Record<string, unknown>;
  const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);
  return {
    deltaHeartRateBpm: num(b.deltaHeartRateBpm),
    deltaRespirationRateRpm: num(b.deltaRespirationRateRpm),
    deltaStrokeAsymmetry: num(b.deltaStrokeAsymmetry),
    timeSinceBaselineMs: num(b.timeSinceBaselineMs),
    hasElevatedHeartRate: Boolean(b.hasElevatedHeartRate),
    hasElevatedRespiration: Boolean(b.hasElevatedRespiration),
    hasAsymmetryAlert: Boolean(b.hasAsymmetryAlert),
  };
}

async function callOpenRouter(
  payload: { mode: string; telemetry: Record<string, unknown>; baselineDelta?: Record<string, unknown>; patientContext?: string },
  apiKey: string,
  floor: SeverityLevel
) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 6000);
  try {
    const response = await fetch('https://openrouter.ai/api/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      signal: controller.signal,
      body: JSON.stringify({
        model: OPENROUTER_MODEL,
        messages: [
          { role: 'system', content: LLM_RULES },
          { role: 'user', content: JSON.stringify(payload) },
        ],
        response_format: { type: 'json_object' },
        temperature: 0.1,
        max_tokens: MAX_OUTPUT_TOKENS,
      }),
    });

    if (!response.ok) {
      throw new Error(`OpenRouter failed (${response.status})`);
    }

    const json = (await response.json()) as any;
    const content = json?.choices?.[0]?.message?.content;
    if (typeof content !== 'string' || !content.trim()) {
      throw new Error('Empty OpenRouter response');
    }

    return normalizeLlmOutput(parseLlmJson(content), floor, payload);
  } finally {
    clearTimeout(timeoutId);
  }
}

async function callGemini(
  payload: { mode: string; telemetry: Record<string, unknown>; baselineDelta?: Record<string, unknown>; patientContext?: string },
  apiKey: string,
  floor: SeverityLevel
) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 6000);
  try {
    const prompt = `${LLM_RULES}\n\nInput data:\n${JSON.stringify(payload)}`;
    const response = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_MODEL}:generateContent`,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-goog-api-key': apiKey,
        },
        signal: controller.signal,
        body: JSON.stringify({
          contents: [{ parts: [{ text: prompt }] }],
          generationConfig: {
            responseMimeType: 'application/json',
            temperature: 0.1,
            maxOutputTokens: MAX_OUTPUT_TOKENS,
          },
        }),
      }
    );

    if (!response.ok) {
      throw new Error(`Gemini failed (${response.status})`);
    }

    const json = (await response.json()) as any;
    const rawText = json?.candidates?.[0]?.content?.parts?.[0]?.text;
    if (typeof rawText !== 'string' || !rawText.trim()) {
      throw new Error('Empty Gemini response');
    }

    return normalizeLlmOutput(parseLlmJson(rawText), floor, payload);
  } finally {
    clearTimeout(timeoutId);
  }
}

export default async function handler(req: any, res: any): Promise<void> {
  const originHeader = req?.headers?.origin;
  const origin = typeof originHeader === 'string' && originHeader.trim() ? originHeader.trim() : undefined;
  setCorsHeaders(res, origin);

  // Reject browser calls from unknown websites (requests without Origin, such as server or native calls, are allowed).
  if (origin && !isAllowedOrigin(origin)) {
    res.status(403).json({ error: 'Forbidden origin' });
    return;
  }

  if (req.method === 'OPTIONS') {
    res.status(204).end();
    return;
  }

  if (req.method !== 'POST') {
    res.status(405).json({ error: 'Method Not Allowed' });
    return;
  }

  if (isRateLimited(getClientIp(req))) {
    res.setHeader('Retry-After', '60');
    res.status(429).json({ error: 'Too many requests' });
    return;
  }

  const geminiKey = sanitizeKey(
    process.env.GEMINI_API_KEY ||
    process.env.VITE_GEMINI_API_KEY ||
    process.env.GOOGLE_API_KEY
  );
  const openRouterKey = sanitizeKey(
    process.env.OPENROUTER_API_KEY ||
    process.env.VITE_OPENROUTER_API_KEY
  );
  if (!geminiKey && !openRouterKey) {
    res.status(200).json({ unconfigured: true });
    return;
  }

  let body: CompanionRequestBody;
  try {
    body = await readRequestBody(req);
  } catch (err: any) {
    const tooLarge = err instanceof Error && err.message === 'Request body too large';
    res.status(tooLarge ? 413 : 400).json({ error: tooLarge ? 'Request body too large' : 'Invalid JSON request body' });
    return;
  }

  const mode = body.mode === 'finger' ? 'finger' : 'face';
  if (!body.telemetry || typeof body.telemetry !== 'object' || Array.isArray(body.telemetry)) {
    res.status(400).json({ error: 'Missing telemetry object' });
    return;
  }

  const safeTelemetry = sanitizeTelemetry(body.telemetry);
  const patientContext = typeof body.patientContext === 'string' ? body.patientContext.slice(0, 200) : undefined;
  const age = typeof body.age === 'number' && Number.isFinite(body.age) && body.age >= 1 && body.age <= 120
    ? Math.round(body.age)
    : undefined;
  const sex = typeof body.sex === 'string' && body.sex.trim() ? body.sex.trim().toLowerCase().slice(0, 20) : undefined;
  const ranges = getServerAgeRanges(age);
  const floor = computeClinicalFloor(mode, safeTelemetry, patientContext, age);

  if (floor === 'INVALID') {
    res.status(200).json({
      summaryText: 'Scan reading has high optical noise. Vitals could not be verified with high confidence.',
      guidanceText: 'Optical signal-to-noise ratio was insufficient. Please rest comfortably in a well-lit area, keep still, and repeat the scan.',
      severityLevel: 'INVALID',
      actionableAdvice: [
        'Ensure steady lighting without rapid flickering or backlighting.',
        'Keep head or finger relaxed against the camera without moving.',
        'Repeat the 15-second scan for an accurate reading.',
      ],
      isOfflineFallback: false,
      generatedAt: Date.now(),
    });
    return;
  }

  const sanitizedPayload = {
    mode,
    age,
    sex,
    referenceRange: {
      cohort: ranges.cohort,
      normalHrBpm: `${ranges.hrNormalMin}-${ranges.hrNormalMax}`,
      normalRrRpm: `${ranges.rrNormalMin}-${ranges.rrNormalMax}`,
    },
    telemetry: safeTelemetry,
    baselineDelta: sanitizeBaselineDelta(body.baselineDelta),
    patientContext,
  };

  // Serve repeated identical requests from memory to save API credits.
  const cacheKey = `${JSON.stringify(sanitizedPayload)}|${floor}`;
  const cached = getCachedCompanion(cacheKey);
  if (cached) {
    res.status(200).json(cached);
    return;
  }

  const addEmergencyAdviceIfNeeded = (result: any): any => {
    if (result && result.severityLevel === 'CRITICAL' && Array.isArray(result.actionableAdvice)) {
      if (!result.actionableAdvice.includes(EMERGENCY_ADVICE)) {
        result.actionableAdvice.unshift(EMERGENCY_ADVICE);
      }
    }
    return result;
  };

  if (openRouterKey) {
    try {
      const result = addEmergencyAdviceIfNeeded(await callOpenRouter(sanitizedPayload, openRouterKey, floor));
      setCachedCompanion(cacheKey, result);
      res.status(200).json(result);
      return;
    } catch {
      // Fall through to Gemini if configured
    }
  }

  if (geminiKey) {
    try {
      const result = addEmergencyAdviceIfNeeded(await callGemini(sanitizedPayload, geminiKey, floor));
      setCachedCompanion(cacheKey, result);
      res.status(200).json(result);
      return;
    } catch {
      // Fall through
    }
  }

  res.status(502).json({ error: 'Companion upstream unavailable' });
}
