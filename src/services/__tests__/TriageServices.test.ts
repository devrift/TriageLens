import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import {
  saveSession,
  listSessions,
  getSession,
  getLatestSession,
  deleteSession,
  clearSessions,
  compareWithBaseline,
  computeBaselineStats,
  exportSessionsToJson,
  exportSessionsToCsv,
  TRIAGE_STORAGE_KEY,
} from '../triageStore';
import {
  generateOfflineGuidance,
  getTriageGuidance,
  speakGuidance,
  stopSpeaking,
} from '../triageCompanion';
import companionHandler from '../../../api/companion';
import { VitalsTelemetry } from '../../types/triage';

describe('Triage Services Test Suite', () => {
  beforeEach(() => {
    clearSessions();
  });

  const sampleTelemetry: VitalsTelemetry = {
    timestamp: 1700000000000,
    heartRateBpm: 72.0,
    respirationRateRpm: 16.0,
    strokeAsymmetryDelta: 0.02,
    sqiScore: 0.88,
    rawWaveformSample: 0.15,
    filteredWaveformSample: 0.12,
    snrDb: 12.5,
  };

  describe('triageStore: Local Session Persistence & Baseline Comparison', () => {
    it('saves a session and retrieves it in listSessions', () => {
      const record = saveSession({
        mode: 'face',
        telemetry: sampleTelemetry,
        durationMs: 15000,
      });

      expect(record.id).toBeDefined();
      expect(record.mode).toBe('face');
      expect(record.telemetry.heartRateBpm).toBe(72.0);

      const sessions = listSessions();
      expect(sessions.length).toBe(1);
      expect(sessions[0].id).toBe(record.id);
    });

    it('retrieves session by id and gets latest session', () => {
      const r1 = saveSession({
        mode: 'face',
        telemetry: { ...sampleTelemetry, heartRateBpm: 70.0 },
      });
      const r2 = saveSession({
        mode: 'finger',
        telemetry: { ...sampleTelemetry, heartRateBpm: 75.0 },
      });

      expect(getLatestSession()?.id).toBe(r2.id);
      expect(getSession(r1.id)?.telemetry.heartRateBpm).toBe(70.0);
    });

    it('deletes specific session and clears all sessions', () => {
      const r1 = saveSession({ mode: 'face', telemetry: sampleTelemetry });
      const r2 = saveSession({ mode: 'finger', telemetry: sampleTelemetry });

      expect(listSessions().length).toBe(2);
      const deleted = deleteSession(r1.id);
      expect(deleted).toBe(true);
      expect(listSessions().length).toBe(1);
      expect(listSessions()[0].id).toBe(r2.id);

      clearSessions();
      expect(listSessions().length).toBe(0);
    });

    it('compares active scan with previous baseline accurately', () => {
      const baseline: VitalsTelemetry = {
        ...sampleTelemetry,
        timestamp: 1700000000000,
        heartRateBpm: 70.0,
        respirationRateRpm: 15.0,
        strokeAsymmetryDelta: 0.02,
      };

      const currentElevated: VitalsTelemetry = {
        ...sampleTelemetry,
        timestamp: 1700000600000,
        heartRateBpm: 95.0, // +25 BPM
        respirationRateRpm: 22.0, // +7 RPM
        strokeAsymmetryDelta: 0.03,
      };

      const delta = compareWithBaseline(currentElevated, baseline);
      expect(delta.deltaHeartRateBpm).toBe(25.0);
      expect(delta.deltaRespirationRateRpm).toBe(7.0);
      expect(delta.hasElevatedHeartRate).toBe(true);
      expect(delta.hasElevatedRespiration).toBe(true);
      expect(delta.hasAsymmetryAlert).toBe(false);
      expect(delta.timeSinceBaselineMs).toBe(600000);
    });

    it('flags asymmetry alert when stroke asymmetry delta reaches alert threshold', () => {
      const baseline: VitalsTelemetry = { ...sampleTelemetry, strokeAsymmetryDelta: 0.03 };
      const currentAsymmetric: VitalsTelemetry = { ...sampleTelemetry, strokeAsymmetryDelta: 0.13 };

      const delta = compareWithBaseline(currentAsymmetric, baseline);
      expect(delta.hasAsymmetryAlert).toBe(true);
      expect(delta.deltaStrokeAsymmetry).toBe(0.10);
    });
  });

  describe('triageCompanion: Offline Clinical Guidance & Rule Engine', () => {
    it('generates NORMAL severity output on healthy resting vitals', () => {
      const output = generateOfflineGuidance({
        mode: 'face',
        telemetry: sampleTelemetry,
      });

      expect(output.severityLevel).toBe('NORMAL');
      expect(output.isOfflineFallback).toBe(true);
      expect(output.actionableAdvice.length).toBeGreaterThan(0);
      expect(output.summaryText).toContain('72 BPM');
    });

    it('generates CRITICAL alert on FAST bilateral facial asymmetry (>= 0.12)', () => {
      const output = generateOfflineGuidance({
        mode: 'face',
        telemetry: { ...sampleTelemetry, strokeAsymmetryDelta: 0.14 },
      });

      expect(output.severityLevel).toBe('CRITICAL');
      expect(output.guidanceText).toContain('FAST');
      expect(output.actionableAdvice.some((a) => a.includes('FAST check'))).toBe(true);
    });

    it('generates ELEVATED alert on tachycardia (> 100 BPM)', () => {
      const output = generateOfflineGuidance({
        mode: 'finger',
        telemetry: { ...sampleTelemetry, heartRateBpm: 115.0 },
      });

      expect(output.severityLevel).toBe('ELEVATED');
      expect(output.guidanceText).toContain('tachycardia');
    });

    it('treats 115 BPM calmly with post_workout context as normal exercise recovery', () => {
      const output = generateOfflineGuidance({
        mode: 'finger',
        patientContext: 'post_workout',
        telemetry: { ...sampleTelemetry, heartRateBpm: 115.0 },
      });

      expect(output.severityLevel).toBe('NORMAL');
      expect(output.guidanceText).toContain('post-workout cardiovascular recovery');
    });

    it('generates INVALID alert on poor optical SQI (< 0.50)', () => {
      const output = generateOfflineGuidance({
        mode: 'face',
        telemetry: { ...sampleTelemetry, sqiScore: 0.35 },
      });

      expect(output.severityLevel).toBe('INVALID');
      expect(output.guidanceText).toContain('Optical signal-to-noise ratio was insufficient');
    });

    it('getTriageGuidance returns deterministic output without throwing when offline or unconfigured', async () => {
      const originalNavigator = globalThis.navigator;
      const originalFetch = globalThis.fetch;
      const origOpenRouter = process.env.OPENROUTER_API_KEY;
      const origGemini = process.env.GEMINI_API_KEY;

      try {
        delete process.env.OPENROUTER_API_KEY;
        delete process.env.GEMINI_API_KEY;
        Object.defineProperty(globalThis, 'navigator', {
          value: { onLine: false },
          configurable: true,
        });
        const fetchSpy = vi.fn();
        globalThis.fetch = fetchSpy as any;

        const output = await getTriageGuidance({
          mode: 'face',
          telemetry: sampleTelemetry,
        });

        expect(output).toBeDefined();
        expect(output.summaryText).toBeDefined();
        expect(output.isOfflineFallback).toBe(true);
        expect(['NORMAL', 'ELEVATED', 'CRITICAL', 'INVALID']).toContain(output.severityLevel);
        expect(fetchSpy).not.toHaveBeenCalled();
      } finally {
        Object.defineProperty(globalThis, 'navigator', {
          value: originalNavigator,
          configurable: true,
        });
        globalThis.fetch = originalFetch;
        if (origOpenRouter !== undefined) process.env.OPENROUTER_API_KEY = origOpenRouter;
        if (origGemini !== undefined) process.env.GEMINI_API_KEY = origGemini;
      }
    });

    it('speakGuidance resolves safely without throwing when speechSynthesis is unavailable in headless test environment', async () => {
      const result = await speakGuidance('Test calm clinical guidance');
      expect(typeof result).toBe('boolean');
      expect(() => stopSpeaking()).not.toThrow();
    });

    it('speakGuidance interacts with mock speechSynthesis when present in browser environment', async () => {
      const originalWindow = globalThis.window;
      const mockSpeak = vi.fn((utterance: any) => {
        utterance.onend?.();
      });
      const mockCancel = vi.fn();

      (globalThis as any).window = {
        speechSynthesis: {
          speak: mockSpeak,
          cancel: mockCancel,
        },
      };
      (globalThis as any).SpeechSynthesisUtterance = class MockUtterance {
        text: string;
        rate: number = 1.0;
        pitch: number = 1.0;
        volume: number = 1.0;
        lang: string = 'en-US';
        onend?: () => void;
        onerror?: () => void;
        constructor(text: string) {
          this.text = text;
        }
      };

      const result = await speakGuidance('Breathe deeply and stay calm.', { rate: 0.9 });
      expect(result).toBe(true);
      expect(mockSpeak).toHaveBeenCalled();
      expect(mockCancel).toHaveBeenCalled();

      stopSpeaking();
      expect(mockCancel).toHaveBeenCalledTimes(2);

      // Restore
      (globalThis as any).window = originalWindow;
      delete (globalThis as any).SpeechSynthesisUtterance;
    });
  });

  describe('triageStore: Resilience, Quota Handling, Baseline Stats & Exports', () => {
    const originalWindow = globalThis.window;

    afterEach(() => {
      if (originalWindow !== undefined) {
        (globalThis as any).window = originalWindow;
      } else {
        delete (globalThis as any).window;
      }
      clearSessions();
    });

    it('filters out corrupted JSON entries and handles malformed storage payloads', () => {
      const storeMap = new Map<string, string>();
      storeMap.set(
        TRIAGE_STORAGE_KEY,
        JSON.stringify([
          null,
          { id: '', mode: 'face', timestamp: 1700000000000, telemetry: sampleTelemetry },
          { id: 'bad-mode', mode: 'ear', timestamp: 1700000000000, telemetry: sampleTelemetry },
          { id: 'bad-hr', mode: 'face', timestamp: 1700000000000, telemetry: { ...sampleTelemetry, heartRateBpm: 'NaN' } },
          { id: 'good-1', mode: 'face', timestamp: 1700000000000, telemetry: sampleTelemetry, durationMs: 15000, qualitySummary: { averageSqi: 0.9, averageLuma: 120, acceptableRate: 1 } },
        ])
      );
      (globalThis as any).window = {
        localStorage: {
          getItem: (k: string) => storeMap.get(k) ?? null,
          setItem: (k: string, v: string) => storeMap.set(k, v),
          removeItem: (k: string) => storeMap.delete(k),
        },
      };

      const valid = listSessions();
      expect(valid).toHaveLength(1);
      expect(valid[0].id).toBe('good-1');

      storeMap.set(TRIAGE_STORAGE_KEY, '{corrupt json');
      expect(listSessions()).toEqual([]);

      storeMap.set(TRIAGE_STORAGE_KEY, JSON.stringify({ notAnArray: true }));
      expect(listSessions()).toEqual([]);
    });

    it('trims older records progressively when localStorage throws QuotaExceededError', () => {
      const storeMap = new Map<string, string>();
      const existing = Array.from({ length: 30 }, (_, i) => ({
        id: `old-${i}`,
        timestamp: 1700000000000 + i,
        mode: 'face',
        telemetry: sampleTelemetry,
        durationMs: 15000,
        qualitySummary: { averageSqi: 0.9, averageLuma: 120, acceptableRate: 1 },
      }));
      storeMap.set(TRIAGE_STORAGE_KEY, JSON.stringify(existing));

      (globalThis as any).window = {
        localStorage: {
          getItem: (k: string) => storeMap.get(k) ?? null,
          setItem: (k: string, v: string) => {
            const parsed = JSON.parse(v);
            if (Array.isArray(parsed) && parsed.length > 6) {
              throw new Error('QuotaExceededError');
            }
            storeMap.set(k, v);
          },
          removeItem: (k: string) => storeMap.delete(k),
        },
      };

      const saved = saveSession({ mode: 'finger', telemetry: { ...sampleTelemetry, heartRateBpm: 68 } });
      const after = listSessions();
      expect(after[0].id).toBe(saved.id);
      expect(after.length).toBeLessThanOrEqual(6);
    });

    it('falls back to memory safely when localStorage rejects all writes', () => {
      (globalThis as any).window = {
        localStorage: {
          getItem: () => null,
          setItem: () => {
            throw new Error('QuotaExceededError');
          },
          removeItem: () => {},
        },
      };

      const saved = saveSession({ mode: 'face', telemetry: sampleTelemetry });
      const sessions = listSessions();
      expect(sessions).toHaveLength(1);
      expect(sessions[0].id).toBe(saved.id);
    });

    it('computes accurate rolling baseline stats ignoring zero/invalid readings', () => {
      expect(computeBaselineStats([])).toEqual({
        scanCount: 0,
        validHeartRateCount: 0,
        averageHeartRateBpm: null,
        averageRespirationRateRpm: null,
        averageSqi: null,
        averageStrokeAsymmetry: null,
      });

      saveSession({ mode: 'face', telemetry: { ...sampleTelemetry, heartRateBpm: 60, respirationRateRpm: 14, sqiScore: 0.8, strokeAsymmetryDelta: 0.02 } });
      saveSession({ mode: 'finger', telemetry: { ...sampleTelemetry, heartRateBpm: 80, respirationRateRpm: 18, sqiScore: 0.9, strokeAsymmetryDelta: 0.04 } });
      saveSession({ mode: 'face', telemetry: { ...sampleTelemetry, heartRateBpm: 0, respirationRateRpm: 0, sqiScore: 0.2, strokeAsymmetryDelta: 0.0 } });

      const stats = computeBaselineStats();
      expect(stats.scanCount).toBe(3);
      expect(stats.validHeartRateCount).toBe(2);
      expect(stats.averageHeartRateBpm).toBe(70);
      expect(stats.averageRespirationRateRpm).toBe(16);
      expect(stats.averageSqi).toBe(0.633);
      expect(stats.averageStrokeAsymmetry).toBe(0.02);
    });

    it('exports JSON and RFC-4180 CSV with formula-injection protection', () => {
      const r1 = saveSession({
        mode: 'face',
        telemetry: { ...sampleTelemetry, hrvRmssdMs: 42, crestTimeMs: 145, vascularTone: 'Supple', coherenceScore: 84 },
        notes: '=CMD("calc"), "quoted"\nline2',
      });

      const jsonStr = exportSessionsToJson();
      const parsed = JSON.parse(jsonStr);
      expect(parsed).toHaveLength(1);
      expect(parsed[0].id).toBe(r1.id);

      const csv = exportSessionsToCsv();
      const lines = csv.split('\n');
      expect(lines[0]).toContain('id,timestamp,isoTime,mode,heartRateBpm');
      expect(csv).toContain('"\'=CMD(""calc""), ""quoted""');
      expect(csv).toContain('Supple');
    });
  });

  describe('triageCompanion: Context Rules, Safety Floor & Zero-Pixel Network Guard', () => {
    const originalFetch = globalThis.fetch;
    const origOpenRouter = process.env.OPENROUTER_API_KEY;
    const origGemini = process.env.GEMINI_API_KEY;

    afterEach(() => {
      globalThis.fetch = originalFetch;
      if (origOpenRouter === undefined) delete process.env.OPENROUTER_API_KEY;
      else process.env.OPENROUTER_API_KEY = origOpenRouter;
      if (origGemini === undefined) delete process.env.GEMINI_API_KEY;
      else process.env.GEMINI_API_KEY = origGemini;
      vi.restoreAllMocks();
    });

    it('handles fever, stressed, and zero-RR readings calmly and accurately', () => {
      const feverOut = generateOfflineGuidance({
        mode: 'face',
        patientContext: 'fever',
        telemetry: { ...sampleTelemetry, heartRateBpm: 112, respirationRateRpm: 0 },
      });
      expect(feverOut.severityLevel).toBe('ELEVATED');
      expect(feverOut.guidanceText).toContain('febrile');
      expect(feverOut.guidanceText).not.toContain('0 breaths per minute');
      expect(feverOut.summaryText).toContain('RR N/A');

      const stressedOut = generateOfflineGuidance({
        mode: 'face',
        patientContext: 'stressed',
        telemetry: { ...sampleTelemetry, heartRateBpm: 108 },
      });
      expect(stressedOut.severityLevel).toBe('ELEVATED');
      expect(stressedOut.guidanceText).toContain('stress');
    });

    it('never transmits raw pixel buffers and enforces CRITICAL safety floor over LLM responses', async () => {
      let capturedBody = '';
      globalThis.fetch = vi.fn(async (_url: any, init: any) => {
        capturedBody = String(init?.body || '');
        return {
          ok: true,
          status: 200,
          json: async () => ({
            summaryText: 'LLM summary',
            guidanceText: 'Calm advice',
            severityLevel: 'NORMAL',
            actionableAdvice: ['Smile check'],
          }),
        } as any;
      });

      const telemetryWithExtra = {
        ...sampleTelemetry,
        strokeAsymmetryDelta: 0.14,
        rawFramePixels: [255, 0, 0],
        imageData: 'secret-frame',
      } as any;

      const output = await getTriageGuidance({
        mode: 'face',
        telemetry: telemetryWithExtra,
      });

      expect(capturedBody).not.toContain('rawFramePixels');
      expect(capturedBody).not.toContain('secret-frame');
      expect(output.isOfflineFallback).toBe(false);
      // FAST severe asymmetry must NEVER be downgraded to NORMAL by an LLM
      expect(output.severityLevel).toBe('CRITICAL');
      // Critical results always carry the emergency instruction first
      expect(output.actionableAdvice[0]).toMatch(/emergency number/i);
    });

    it('never calls external AI providers directly from client code even when env keys exist', async () => {
      process.env.OPENROUTER_API_KEY = 'test-key-should-not-be-used';
      process.env.GEMINI_API_KEY = 'test-key-should-not-be-used';
      const urls: string[] = [];
      globalThis.fetch = vi.fn(async (url: any) => {
        urls.push(String(url));
        return { ok: false, status: 502, json: async () => ({ error: 'down' }) } as any;
      });

      const output = await getTriageGuidance({ mode: 'face', telemetry: sampleTelemetry });
      expect(output.isOfflineFallback).toBe(true);
      for (const u of urls) {
        expect(u).not.toContain('openrouter.ai');
        expect(u).not.toContain('generativelanguage.googleapis.com');
      }
    });

    it('marks symmetry as not checked when no face landmarks were detected', () => {
      const out = generateOfflineGuidance({
        mode: 'face',
        telemetry: { ...sampleTelemetry, strokeAsymmetryDelta: 0, hasFacialLandmarks: false },
      });
      expect(out.summaryText).toContain('Symmetry not checked');
      expect(out.guidanceText).toContain('not checked');
    });

    it('adds emergency advice for CRITICAL results', () => {
      const out = generateOfflineGuidance({
        mode: 'face',
        telemetry: { ...sampleTelemetry, heartRateBpm: 165 },
      });
      expect(out.severityLevel).toBe('CRITICAL');
      expect(out.actionableAdvice[0]).toMatch(/emergency number/i);
    });

    it('short-circuits invalid low-SQI scans without calling external LLM APIs', async () => {
      process.env.OPENROUTER_API_KEY = 'test-key';
      const fetchSpy = vi.fn();
      globalThis.fetch = fetchSpy as any;

      const output = await getTriageGuidance({
        mode: 'face',
        telemetry: { ...sampleTelemetry, sqiScore: 0.2 },
      });

      expect(output.severityLevel).toBe('INVALID');
      expect(output.isOfflineFallback).toBe(true);
      expect(fetchSpy).not.toHaveBeenCalled();
    });

    it('uses Vercel /api/companion proxy when online without client API keys and falls back on unconfigured', async () => {
      delete process.env.OPENROUTER_API_KEY;
      delete process.env.GEMINI_API_KEY;

      let capturedUrl = '';
      let capturedBody = '';
      globalThis.fetch = vi.fn(async (url: any, init: any) => {
        capturedUrl = String(url);
        capturedBody = String(init?.body || '');
        return {
          ok: true,
          status: 200,
          json: async () => ({
            summaryText: 'Proxy AI summary',
            guidanceText: 'Your resting vitals look steady.',
            severityLevel: 'NORMAL',
            actionableAdvice: ['Keep hydrating'],
            isOfflineFallback: false,
            generatedAt: Date.now(),
          }),
        } as any;
      });

      const onlineOut = await getTriageGuidance({
        mode: 'face',
        telemetry: { ...sampleTelemetry, rawFramePixels: [1, 2, 3] } as any,
      });
      expect(capturedUrl).toContain('/api/companion');
      expect(capturedBody).not.toContain('rawFramePixels');
      expect(onlineOut.isOfflineFallback).toBe(false);
      expect(onlineOut.summaryText).toBe('Proxy AI summary');

      // When proxy returns { unconfigured: true }, falls back cleanly to offline guidance
      globalThis.fetch = vi.fn(async () => ({
        ok: true,
        status: 200,
        json: async () => ({ unconfigured: true }),
      })) as any;

      const fallbackOut = await getTriageGuidance({
        mode: 'face',
        // Different timestamp avoids the in-memory guidance cache from the call above.
        telemetry: { ...sampleTelemetry, timestamp: 1700000000777 },
      });
      expect(fallbackOut.isOfflineFallback).toBe(true);
      expect(fallbackOut.severityLevel).toBe('NORMAL');
    });

    it('rejects AI text that mentions numbers missing from the scan data and uses offline guidance', async () => {
      globalThis.fetch = vi.fn(async () => ({
        ok: true,
        status: 200,
        json: async () => ({
          summaryText: 'Your blood oxygen is 31337 percent.',
          guidanceText: 'Everything is fine.',
          severityLevel: 'NORMAL',
          actionableAdvice: ['Rest'],
        }),
      })) as any;

      const out = await getTriageGuidance({
        mode: 'face',
        telemetry: { ...sampleTelemetry, timestamp: 1700000000123, heartRateBpm: 73 },
      });
      expect(out.isOfflineFallback).toBe(true);
      expect(out.summaryText).not.toContain('31337');
      expect(out.guidanceText).not.toContain('31337');
    });

    it('Vercel api/companion handler validates methods, unconfigured state, and server-side LLM safety floor', async () => {
      const createRes = () => {
        const res: any = {
          statusCode: 200,
          headers: {} as Record<string, string>,
          body: undefined as any,
          setHeader(k: string, v: string) {
            res.headers[k] = v;
          },
          status(code: number) {
            res.statusCode = code;
            return res;
          },
          json(payload: any) {
            res.body = payload;
            return res;
          },
          end() {
            return res;
          },
        };
        return res;
      };

      // 405 on GET
      const getRes = createRes();
      await companionHandler({ method: 'GET' }, getRes);
      expect(getRes.statusCode).toBe(405);

      // 403 on unknown browser origin
      const badOriginRes = createRes();
      await companionHandler({ method: 'POST', headers: { origin: 'https://evil.example.com' }, body: {} }, badOriginRes);
      expect(badOriginRes.statusCode).toBe(403);

      // 200 { unconfigured: true } when no env keys
      delete process.env.OPENROUTER_API_KEY;
      delete process.env.GEMINI_API_KEY;
      const unconfRes = createRes();
      await companionHandler({ method: 'POST', body: { mode: 'face', telemetry: sampleTelemetry } }, unconfRes);
      expect(unconfRes.statusCode).toBe(200);
      expect(unconfRes.body).toEqual({ unconfigured: true });

      // Server-side OpenRouter call strips extra pixels and enforces CRITICAL floor
      process.env.OPENROUTER_API_KEY = 'server-secret-test';
      let upstreamBody = '';
      globalThis.fetch = vi.fn(async (_url: any, init: any) => {
        upstreamBody = String(init?.body || '');
        return {
          ok: true,
          status: 200,
          json: async () => ({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    summaryText: 'Server AI analysis',
                    guidanceText: 'Seek care promptly.',
                    severityLevel: 'NORMAL',
                    actionableAdvice: ['Perform FAST check'],
                  }),
                },
              },
            ],
          }),
        } as any;
      });

      const okRes = createRes();
      await companionHandler(
        {
          method: 'POST',
          body: {
            mode: 'face',
            telemetry: { ...sampleTelemetry, strokeAsymmetryDelta: 0.15, imageData: 'pixel-leak-test' },
          },
        },
        okRes
      );

      expect(okRes.statusCode).toBe(200);
      expect(upstreamBody).not.toContain('pixel-leak-test');
      expect(okRes.body.isOfflineFallback).toBe(false);
      expect(okRes.body.severityLevel).toBe('CRITICAL');
    });

    it('adjusts normal HR and RR ranges by patient age (school child vs adult vs older adult) without breaking grounding', async () => {
      const childOut = generateOfflineGuidance({
        mode: 'face',
        age: 7,
        sex: 'female',
        telemetry: { ...sampleTelemetry, heartRateBpm: 108, respirationRateRpm: 23, sqiScore: 0.9 },
      });
      const adultOut = generateOfflineGuidance({
        mode: 'face',
        age: 40,
        sex: 'male',
        telemetry: { ...sampleTelemetry, heartRateBpm: 108, respirationRateRpm: 23, sqiScore: 0.9 },
      });
      const seniorOut = generateOfflineGuidance({
        mode: 'face',
        age: 72,
        telemetry: { ...sampleTelemetry, heartRateBpm: 72, respirationRateRpm: 17, hrvRmssdMs: 22, sqiScore: 0.9 },
      });

      expect(childOut.severityLevel).toBe('NORMAL');
      expect(childOut.guidanceText).toContain('school age');
      expect(adultOut.severityLevel).toBe('ELEVATED');
      expect(adultOut.guidanceText).toContain('tachycardia');
      expect(seniorOut.severityLevel).toBe('NORMAL');
      expect(seniorOut.guidanceText).toContain('older adult');

      // Ensure /api/companion passes age + referenceRange cleanly and accepts age-range integers without hallucination false-rejects
      process.env.OPENROUTER_API_KEY = 'server-secret-test';
      let sentPayload = '';
      globalThis.fetch = vi.fn(async (_url: any, init: any) => {
        sentPayload = String(init?.body || '');
        return {
          ok: true,
          status: 200,
          json: async () => ({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    summaryText: 'Age 7 reading: 108 BPM within 70-115 BPM child band.',
                    guidanceText: 'For a 7 year old, 108 BPM pulse and 23 RPM breathing sit inside expected rest limits.',
                    severityLevel: 'NORMAL',
                    actionableAdvice: ['Rest calmly and hydrate if active recently.'],
                  }),
                },
              },
            ],
          }),
        } as any;
      });

      const { default: companionHandler } = await import('../../../api/companion');
      const ageRes: any = {
        statusCode: 200,
        headers: {} as Record<string, string>,
        body: null as any,
        setHeader(k: string, v: string) { this.headers[k] = v; },
        status(code: number) { this.statusCode = code; return this; },
        json(payload: any) { this.body = payload; return this; },
        end() { return this; },
      };

      await companionHandler(
        {
          method: 'POST',
          body: {
            mode: 'face',
            age: 7,
            sex: 'female',
            telemetry: { ...sampleTelemetry, heartRateBpm: 108, respirationRateRpm: 23, sqiScore: 0.9 },
          },
        },
        ageRes
      );

      expect(ageRes.statusCode).toBe(200);
      expect(ageRes.body.isOfflineFallback).toBe(false);
      expect(ageRes.body.severityLevel).toBe('NORMAL');
      expect(sentPayload).toContain('70-115');
    });
  });
});
