/**
 * Vercel Serverless Function: /api/companion
 *
 * Keeps GEMINI_API_KEY and OPENROUTER_API_KEY strictly server-side on Vercel.
 * Accepts numerical telemetry ONLY (never camera frames or pixel buffers),
 * applies the deterministic clinical safety floor, and returns TriageCompanionOutput.
 */

interface CompanionRequestBody {
  mode?: 'face' | 'finger';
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
const RATE_LIMIT_MAX_REQUESTS = 20;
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
  };
}

function computeClinicalFloor(
  mode: string,
  telemetry: Record<string, unknown>,
  patientContext?: string
): SeverityLevel {
  const hr = Number(telemetry.heartRateBpm);
  const rr = Number(telemetry.respirationRateRpm);
  const asym = Number(telemetry.strokeAsymmetryDelta);
  const sqi = Number(telemetry.sqiScore);

  if (!Number.isFinite(sqi) || !Number.isFinite(hr) || sqi < 0.38 || hr <= 0) {
    return 'INVALID';
  }

  const ctx = (patientContext || '').toLowerCase();
  const isPostExercise = ctx.includes('workout') || ctx.includes('exercise');
  const isFeverish = ctx.includes('fever');
  const isSymptomatic = ctx.includes('dizzy') || ctx.includes('chest') || ctx.includes('short');

  const safeAsym = Number.isFinite(asym) ? asym : 0;
  const hasSevereAsymmetry = safeAsym >= 0.12 && mode === 'face';
  const hasModerateAsymmetry = safeAsym >= 0.08 && safeAsym < 0.12 && mode === 'face';

  const isCriticalHr = (isPostExercise ? hr > 175 : hr > 140) || hr < 40;
  const isHighHr = isPostExercise ? hr > 145 : hr > 100;
  const isLowHr = hr > 0 && hr < 50;

  const hasValidRr = Number.isFinite(rr) && rr > 0;
  const isHighRr = hasValidRr && (isPostExercise ? rr > 30 : rr > 24);
  const isLowRr = hasValidRr && rr < 10;

  if (
    hasSevereAsymmetry ||
    isCriticalHr ||
    (isSymptomatic && (hr > 110 || hr < 48)) ||
    (isFeverish && hr > 135)
  ) {
    return 'CRITICAL';
  }

  if (hasModerateAsymmetry || isHighHr || isLowHr || isHighRr || isLowRr || isSymptomatic) {
    return 'ELEVATED';
  }

  return 'NORMAL';
}

function normalizeSeverity(rawSeverity: unknown, floor: SeverityLevel): SeverityLevel {
  if (floor === 'INVALID' || floor === 'CRITICAL') {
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
  const timeoutId = setTimeout(() => controller.abort(), 5000);
  try {
    const systemPrompt =
      `You are TriageLens, a calm, non-alarmist clinical triage assistant. Provide objective, reassuring analysis in JSON with fields: summaryText, guidanceText, severityLevel ('NORMAL'|'ELEVATED'|'CRITICAL'|'INVALID'), actionableAdvice (array).`;
    const response = await fetch('https://openrouter.ai/api/v1/chat/completions', {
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
          { role: 'user', content: JSON.stringify(payload) },
        ],
        response_format: { type: 'json_object' },
        temperature: 0.2,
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

    const parsed = parseLlmJson(content);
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
      severityLevel: normalizeSeverity(parsed.severityLevel, floor),
      actionableAdvice: advice.length > 0 ? advice : ['Rest comfortably.'],
      isOfflineFallback: false,
      generatedAt: Date.now(),
    };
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
  const timeoutId = setTimeout(() => controller.abort(), 5000);
  try {
    const t = payload.telemetry;
    const prompt = `You are TriageLens, a calm, reassuring, clinical triage AI assistant.
Analyze these non-invasive vital signs collected client-side via optical telemetry:
- Scan Mode: ${payload.mode}
- Heart Rate: ${t.heartRateBpm} BPM
- Respiration Rate: ${t.respirationRateRpm} RPM
- Facial Asymmetry Delta: ${t.strokeAsymmetryDelta} (normal < 0.05, alert >= 0.12)
- HRV RMSSD: ${t.hrvRmssdMs ?? 'N/A'} ms
- Vascular Tone / Crest Time: ${t.vascularTone ?? 'N/A'} (${t.crestTimeMs ?? 'N/A'} ms)
- Cardiorespiratory Coherence: ${t.coherenceScore ?? 'N/A'}%
- Signal Quality Index: ${t.sqiScore}
${payload.patientContext ? `- Patient Self-Reported Context: ${payload.patientContext}` : ''}
${payload.baselineDelta ? `- Baseline HR delta: ${payload.baselineDelta.deltaHeartRateBpm} BPM` : ''}

Respond STRICTLY in valid JSON matching this schema:
{
  "summaryText": "short 1-sentence summary",
  "guidanceText": "calm, non-alarmist explanation of vitals",
  "severityLevel": "NORMAL" | "ELEVATED" | "CRITICAL" | "INVALID",
  "actionableAdvice": ["step 1", "step 2"]
}`;

    const response = await fetch(
      'https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent',
      {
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

    const parsed = parseLlmJson(rawText);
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
      severityLevel: normalizeSeverity(parsed.severityLevel, floor),
      actionableAdvice: advice.length > 0 ? advice : ['Rest comfortably.'],
      isOfflineFallback: false,
      generatedAt: Date.now(),
    };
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

  const geminiKey = sanitizeKey(process.env.GEMINI_API_KEY);
  const openRouterKey = sanitizeKey(process.env.OPENROUTER_API_KEY);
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
  const floor = computeClinicalFloor(mode, safeTelemetry, patientContext);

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
    telemetry: safeTelemetry,
    baselineDelta: sanitizeBaselineDelta(body.baselineDelta),
    patientContext,
  };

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
      const result = await callOpenRouter(sanitizedPayload, openRouterKey, floor);
      res.status(200).json(addEmergencyAdviceIfNeeded(result));
      return;
    } catch {
      // Fall through to Gemini if configured
    }
  }

  if (geminiKey) {
    try {
      const result = await callGemini(sanitizedPayload, geminiKey, floor);
      res.status(200).json(addEmergencyAdviceIfNeeded(result));
      return;
    } catch {
      // Fall through
    }
  }

  res.status(502).json({ error: 'Companion upstream unavailable' });
}
