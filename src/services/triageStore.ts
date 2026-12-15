/**
 * TriageLens Local Session Storage & Baseline Analysis
 * 
 * Offline-first session history persistence with safe automatic in-memory fallback.
 * Strictly stores verified numerical telemetry without raw video frames or PII.
 */

import {
  ScanMode,
  TriageSessionRecord,
  VitalsBaselineDelta,
  VitalsTelemetry,
} from '../types/triage';

export const TRIAGE_STORAGE_KEY = 'triagelens_sessions_v1';
export const MAX_STORED_SESSIONS = 100;
/** Saved scan records are kept on this device for 180 days, then ignored and dropped. */
export const SESSION_RETENTION_MS = 180 * 24 * 60 * 60 * 1000;

export interface BaselineStats {
  scanCount: number;
  validHeartRateCount: number;
  averageHeartRateBpm: number | null;
  averageRespirationRateRpm: number | null;
  averageSqi: number | null;
  averageStrokeAsymmetry: number | null;
}

class MemoryStorageFallback {
  private store = new Map<string, string>();

  public getItem(key: string): string | null {
    return this.store.get(key) ?? null;
  }

  public setItem(key: string, value: string): void {
    this.store.set(key, value);
  }

  public removeItem(key: string): void {
    this.store.delete(key);
  }

  public clear(): void {
    this.store.clear();
  }
}

interface StorageLike {
  getItem(k: string): string | null;
  setItem(k: string, v: string): void;
  removeItem(k: string): void;
}

const inMemoryStore = new MemoryStorageFallback();
let memoryFallbackActive = false;

/**
 * Access safe storage mechanism (localStorage with automatic memory fallback).
 * Uses non-mutating probe so a full quota does not discard existing localStorage reads.
 */
function getStorage(): StorageLike {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      // Non-mutating access check: throws SecurityError in restricted iframes/privacy modes,
      // while preserving read/delete access even when storage quota is at 100%.
      window.localStorage.getItem(TRIAGE_STORAGE_KEY);
      return window.localStorage;
    }
  } catch {
    // Fall back to memory
  }
  return inMemoryStore;
}

/**
 * Generate a unique monotonic session ID.
 */
function generateSessionId(): string {
  const ts = Date.now();
  const rand = Math.floor(Math.random() * 10000).toString().padStart(4, '0');
  return `session_${ts}_${rand}`;
}

function isValidSessionRecord(candidate: unknown): candidate is TriageSessionRecord {
  if (!candidate || typeof candidate !== 'object') return false;
  const s = candidate as Record<string, unknown>;
  if (typeof s.id !== 'string' || s.id.length === 0) return false;
  if (s.mode !== 'face' && s.mode !== 'finger') return false;
  if (typeof s.timestamp !== 'number' || !Number.isFinite(s.timestamp)) return false;

  const t = s.telemetry as Record<string, unknown> | undefined;
  if (!t || typeof t !== 'object') return false;
  if (typeof t.heartRateBpm !== 'number' || !Number.isFinite(t.heartRateBpm)) return false;
  if (typeof t.respirationRateRpm !== 'number' || !Number.isFinite(t.respirationRateRpm)) return false;
  if (typeof t.strokeAsymmetryDelta !== 'number' || !Number.isFinite(t.strokeAsymmetryDelta)) return false;
  if (typeof t.sqiScore !== 'number' || !Number.isFinite(t.sqiScore)) return false;

  return true;
}

function parseSessionsJson(raw: string | null): TriageSessionRecord[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(isValidSessionRecord);
  } catch {
    return [];
  }
}

/**
 * Save a completed vital telemetry scan to local storage.
 */
export function saveSession(
  input: {
    mode: ScanMode;
    telemetry: VitalsTelemetry;
    durationMs?: number;
    qualitySummary?: {
      averageSqi: number;
      averageLuma: number;
      acceptableRate: number;
    };
    notes?: string;
  }
): TriageSessionRecord {
  const storage = getStorage();
  const timestamp = Number.isFinite(input.telemetry.timestamp) && input.telemetry.timestamp > 1_000_000_000_000
    ? input.telemetry.timestamp
    : Date.now();
  const record: TriageSessionRecord = {
    id: generateSessionId(),
    timestamp,
    savedAt: Date.now(),
    mode: input.mode,
    telemetry: input.telemetry,
    durationMs: input.durationMs ?? 15000,
    qualitySummary: input.qualitySummary ?? {
      averageSqi: input.telemetry.sqiScore,
      averageLuma: 128,
      acceptableRate: 1.0,
    },
    notes: input.notes,
  };

  const existing = listSessions();
  const updated = [record, ...existing].slice(0, MAX_STORED_SESSIONS);

  // Progressive quota-safe persistence: full list -> trimmed older sessions -> single record -> memory fallback
  const trimLimits = [updated.length - 1, 20, 10, 5, 1, 0];
  let persisted = false;
  for (const keepOlder of trimLimits) {
    const candidate = keepOlder <= 0 ? [record] : [record, ...existing.slice(0, keepOlder)];
    try {
      storage.setItem(TRIAGE_STORAGE_KEY, JSON.stringify(candidate));
      persisted = true;
      memoryFallbackActive = storage === inMemoryStore;
      break;
    } catch {
      // Retry with smaller slice
    }
  }

  if (!persisted) {
    inMemoryStore.setItem(TRIAGE_STORAGE_KEY, JSON.stringify(updated));
    memoryFallbackActive = true;
  }

  return record;
}

/**
 * List all saved sessions sorted newest first.
 */
export function listSessions(limit?: number): TriageSessionRecord[] {
  const storage = getStorage();
  let valid = parseSessionsJson(storage.getItem(TRIAGE_STORAGE_KEY));

  if (memoryFallbackActive && storage !== inMemoryStore) {
    const memSessions = parseSessionsJson(inMemoryStore.getItem(TRIAGE_STORAGE_KEY));
    if (memSessions.length > 0) {
      const seen = new Set(valid.map((s) => s.id));
      const merged = [...memSessions.filter((s) => !seen.has(s.id)), ...valid];
      valid = merged.slice(0, MAX_STORED_SESSIONS);
    }
  }

  // Drop records saved on this device longer than the retention period ago.
  const now = Date.now();
  valid = valid.filter((s) => {
    if (typeof s.savedAt !== 'number' || !Number.isFinite(s.savedAt)) return true;
    return now - s.savedAt <= SESSION_RETENTION_MS;
  });

  return limit && limit > 0 ? valid.slice(0, limit) : valid;
}

/**
 * Retrieve a specific session by ID.
 */
export function getSession(id: string): TriageSessionRecord | null {
  const sessions = listSessions();
  return sessions.find((s) => s.id === id) ?? null;
}

/**
 * Retrieve the most recent completed scan session.
 */
export function getLatestSession(): TriageSessionRecord | null {
  const sessions = listSessions(1);
  return sessions.length > 0 ? sessions[0] : null;
}

/**
 * Delete a specific session by ID.
 */
export function deleteSession(id: string): boolean {
  const storage = getStorage();
  const sessions = listSessions();
  const filtered = sessions.filter((s) => s.id !== id);
  if (filtered.length === sessions.length) return false;

  try {
    storage.setItem(TRIAGE_STORAGE_KEY, JSON.stringify(filtered));
  } catch {
    inMemoryStore.setItem(TRIAGE_STORAGE_KEY, JSON.stringify(filtered));
    memoryFallbackActive = true;
  }

  if (memoryFallbackActive && storage !== inMemoryStore) {
    inMemoryStore.setItem(TRIAGE_STORAGE_KEY, JSON.stringify(filtered));
  }
  return true;
}

/**
 * Clear all stored triage session history.
 */
export function clearSessions(): void {
  const storage = getStorage();
  try {
    storage.removeItem(TRIAGE_STORAGE_KEY);
  } catch {
    // Ignore storage removal errors
  }
  inMemoryStore.clear();
  memoryFallbackActive = false;
}

/**
 * Compare an active vitals reading against a prior baseline session or reading.
 */
export function compareWithBaseline(
  current: VitalsTelemetry,
  baseline?: VitalsTelemetry | TriageSessionRecord | null
): VitalsBaselineDelta {
  const baselineTelemetry: VitalsTelemetry | null =
    baseline == null
      ? null
      : 'telemetry' in baseline
      ? baseline.telemetry
      : baseline;

  const safeCurrentHr = Number.isFinite(current.heartRateBpm) ? current.heartRateBpm : 0;
  const safeCurrentRr = Number.isFinite(current.respirationRateRpm) ? current.respirationRateRpm : 0;
  const safeCurrentAsym = Number.isFinite(current.strokeAsymmetryDelta) ? current.strokeAsymmetryDelta : 0;
  const safeCurrentTs = Number.isFinite(current.timestamp) ? current.timestamp : 0;

  if (
    !baselineTelemetry ||
    !Number.isFinite(baselineTelemetry.heartRateBpm) ||
    !Number.isFinite(baselineTelemetry.respirationRateRpm) ||
    !Number.isFinite(baselineTelemetry.strokeAsymmetryDelta) ||
    baselineTelemetry.heartRateBpm <= 0
  ) {
    return {
      deltaHeartRateBpm: 0,
      deltaRespirationRateRpm: 0,
      deltaStrokeAsymmetry: 0,
      timeSinceBaselineMs: 0,
      hasElevatedHeartRate: safeCurrentHr > 100,
      hasElevatedRespiration: safeCurrentRr > 24,
      hasAsymmetryAlert: safeCurrentAsym >= 0.12,
    };
  }

  const deltaHeartRateBpm = safeCurrentHr - baselineTelemetry.heartRateBpm;
  const deltaRespirationRateRpm =
    baselineTelemetry.respirationRateRpm > 0 && safeCurrentRr > 0
      ? safeCurrentRr - baselineTelemetry.respirationRateRpm
      : 0;
  const deltaStrokeAsymmetry = safeCurrentAsym - baselineTelemetry.strokeAsymmetryDelta;
  const baselineTs = Number.isFinite(baselineTelemetry.timestamp) ? baselineTelemetry.timestamp : safeCurrentTs;
  const timeSinceBaselineMs = Math.max(0, safeCurrentTs - baselineTs);

  const hasElevatedHeartRate = safeCurrentHr > 100 || deltaHeartRateBpm >= 20;
  const hasElevatedRespiration = safeCurrentRr > 24 || deltaRespirationRateRpm >= 6;
  const hasAsymmetryAlert = safeCurrentAsym >= 0.12 || deltaStrokeAsymmetry >= 0.07;

  return {
    deltaHeartRateBpm: Math.round(deltaHeartRateBpm * 10) / 10,
    deltaRespirationRateRpm: Math.round(deltaRespirationRateRpm * 10) / 10,
    deltaStrokeAsymmetry: Math.round(deltaStrokeAsymmetry * 1000) / 1000,
    timeSinceBaselineMs,
    hasElevatedHeartRate,
    hasElevatedRespiration,
    hasAsymmetryAlert,
  };
}

/**
 * Compute aggregate rolling resting baseline statistics across stored or provided sessions.
 */
export function computeBaselineStats(sessions: TriageSessionRecord[] = listSessions()): BaselineStats {
  if (sessions.length === 0) {
    return {
      scanCount: 0,
      validHeartRateCount: 0,
      averageHeartRateBpm: null,
      averageRespirationRateRpm: null,
      averageSqi: null,
      averageStrokeAsymmetry: null,
    };
  }

  const validHrs = sessions
    .map((s) => s.telemetry.heartRateBpm)
    .filter((hr) => Number.isFinite(hr) && hr > 0);
  const validRrs = sessions
    .map((s) => s.telemetry.respirationRateRpm)
    .filter((rr) => Number.isFinite(rr) && rr > 0);
  const validSqis = sessions
    .map((s) => s.telemetry.sqiScore)
    .filter((sqi) => Number.isFinite(sqi) && sqi >= 0);
  const validAsyms = sessions
    .map((s) => s.telemetry.strokeAsymmetryDelta)
    .filter((asym) => Number.isFinite(asym) && asym >= 0);

  const avg = (vals: number[], decimals: number): number | null => {
    if (vals.length === 0) return null;
    const mean = vals.reduce((sum, v) => sum + v, 0) / vals.length;
    const factor = Math.pow(10, decimals);
    return Math.round(mean * factor) / factor;
  };

  return {
    scanCount: sessions.length,
    validHeartRateCount: validHrs.length,
    averageHeartRateBpm: avg(validHrs, 1),
    averageRespirationRateRpm: avg(validRrs, 1),
    averageSqi: avg(validSqis, 3),
    averageStrokeAsymmetry: avg(validAsyms, 3),
  };
}

/**
 * Escape a value for RFC 4180 CSV and neutralize spreadsheet formula injection.
 */
function escapeCsvCell(value: unknown): string {
  if (value === null || value === undefined) return '';
  let str = String(value);
  if (/^[=+\-@\t\r]/.test(str)) {
    str = `'${str}`;
  }
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/**
 * Export stored or provided sessions as a formatted JSON string.
 */
export function exportSessionsToJson(sessions: TriageSessionRecord[] = listSessions()): string {
  return JSON.stringify(sessions, null, 2);
}

/**
 * Export stored or provided sessions as an RFC 4180 CSV string with formula-injection protection.
 */
export function exportSessionsToCsv(sessions: TriageSessionRecord[] = listSessions()): string {
  const headers = [
    'id',
    'timestamp',
    'isoTime',
    'mode',
    'heartRateBpm',
    'respirationRateRpm',
    'strokeAsymmetryDelta',
    'sqiScore',
    'hrvRmssdMs',
    'crestTimeMs',
    'vascularTone',
    'coherenceScore',
    'durationMs',
    'notes',
  ];

  const rows = sessions.map((s) => {
    const t = s.telemetry;
    const isoTime = Number.isFinite(s.timestamp) ? new Date(s.timestamp).toISOString() : '';
    return [
      escapeCsvCell(s.id),
      escapeCsvCell(s.timestamp),
      escapeCsvCell(isoTime),
      escapeCsvCell(s.mode),
      escapeCsvCell(t.heartRateBpm),
      escapeCsvCell(t.respirationRateRpm),
      escapeCsvCell(t.strokeAsymmetryDelta),
      escapeCsvCell(t.sqiScore),
      escapeCsvCell(t.hrvRmssdMs ?? ''),
      escapeCsvCell(t.crestTimeMs ?? ''),
      escapeCsvCell(t.vascularTone ?? ''),
      escapeCsvCell(t.coherenceScore ?? ''),
      escapeCsvCell(s.durationMs),
      escapeCsvCell(s.notes ?? ''),
    ].join(',');
  });

  return [headers.join(','), ...rows].join('\n');
}
