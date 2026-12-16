/**
 * Optional VitalLens cloud client (direct REST API).
 *
 * VitalLens's accurate deep-learning model runs on Rouast Labs servers.
 * The app sends only 40x40 pixelated RGB face+chest frames, never raw video.
 * This mode is off by default and needs the user's own API key.
 */

export const VITALLENS_FILE_ENDPOINT = 'https://api.rouast.com/vitallens-v3/file';
export const VITALLENS_FRAME_SIZE = 40;
export const VITALLENS_FRAME_BYTES = VITALLENS_FRAME_SIZE * VITALLENS_FRAME_SIZE * 3;

export type VitalLensCloudErrorCode =
  | 'NO_KEY'
  | 'AUTH'
  | 'QUOTA'
  | 'BAD_INPUT'
  | 'NETWORK'
  | 'SERVER'
  | 'LOW_QUALITY';

export class VitalLensCloudError extends Error {
  public readonly code: VitalLensCloudErrorCode;

  constructor(code: VitalLensCloudErrorCode, message: string) {
    super(message);
    this.name = 'VitalLensCloudError';
    this.code = code;
  }
}

export interface VitalLensCloudResult {
  heartRateBpm: number;
  respirationRateRpm: number;
  hrvRmssdMs?: number;
  hrvSdnnMs?: number;
  confidence: number;
  signalQuality: string;
  faceDetected: boolean;
  modelUsed: string;
  issues: string[];
}

function bytesToBase64(bytes: Uint8Array): string {
  const NodeBuffer = (globalThis as any).Buffer;
  if (NodeBuffer && typeof NodeBuffer.from === 'function') {
    return NodeBuffer.from(bytes).toString('base64');
  }
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

/**
 * Build the JSON body for POST /vitallens-v3/file.
 * Each frame must be 40x40 RGB24 (4800 bytes).
 */
export function buildVitalLensPayload(
  frames: Uint8Array[],
  fps: number
): { video: string; fps: number; process_signals: boolean } {
  if (!Array.isArray(frames) || frames.length < 16) {
    throw new VitalLensCloudError('BAD_INPUT', 'Need at least 16 face frames for VitalLens.');
  }
  if (!Number.isFinite(fps) || fps <= 0) {
    throw new VitalLensCloudError('BAD_INPUT', 'Invalid frame rate for VitalLens.');
  }
  const total = frames.length * VITALLENS_FRAME_BYTES;
  const raw = new Uint8Array(total);
  for (let i = 0; i < frames.length; i++) {
    const frame = frames[i];
    if (!frame || frame.length !== VITALLENS_FRAME_BYTES) {
      throw new VitalLensCloudError('BAD_INPUT', 'Each VitalLens frame must be 40x40 RGB (4800 bytes).');
    }
    raw.set(frame, i * VITALLENS_FRAME_BYTES);
  }
  return {
    video: bytesToBase64(raw),
    fps: Math.round(fps * 100) / 100,
    process_signals: true,
  };
}

/**
 * Send collected 40x40 RGB frames to VitalLens and return validated vitals.
 */
export async function analyzeWithVitalLens(
  frames: Uint8Array[],
  fps: number,
  apiKey: string,
  fetchImpl: typeof fetch = fetch
): Promise<VitalLensCloudResult> {
  const key = (apiKey || '').trim();
  if (!key) {
    throw new VitalLensCloudError('NO_KEY', 'Add your VitalLens API key in Settings.');
  }
  const payload = buildVitalLensPayload(frames, fps);

  const controller = typeof AbortController !== 'undefined' ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), 25000) : null;
  let response: Response;
  try {
    response = await fetchImpl(VITALLENS_FILE_ENDPOINT, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-api-key': key,
      },
      body: JSON.stringify(payload),
      signal: controller?.signal,
    });
  } catch (err: any) {
    const msg = err?.name === 'AbortError' ? 'VitalLens request timed out.' : 'Could not reach VitalLens. Check your internet connection.';
    throw new VitalLensCloudError('NETWORK', msg);
  } finally {
    if (timer) clearTimeout(timer);
  }

  let json: any = null;
  try {
    json = await response.json();
  } catch {
    json = null;
  }

  if (!response.ok) {
    const detail =
      (json && (json.detail || json.message || json.error)) ||
      `HTTP ${response.status}`;
    if (response.status === 401 || response.status === 403) {
      throw new VitalLensCloudError('AUTH', `VitalLens rejected the API key (${response.status}).`);
    }
    if (response.status === 429) {
      throw new VitalLensCloudError('QUOTA', 'VitalLens monthly frame limit reached.');
    }
    if (response.status === 400 || response.status === 422) {
      throw new VitalLensCloudError('BAD_INPUT', `VitalLens could not read the frames: ${detail}`);
    }
    throw new VitalLensCloudError('SERVER', `VitalLens server error (${response.status}).`);
  }

  const vitals = json?.vitals ?? {};
  const hrObj = vitals.heart_rate ?? {};
  const rrObj = vitals.respiratory_rate ?? {};
  const rmssdObj = vitals.hrv_rmssd ?? {};
  const sdnnObj = vitals.hrv_sdnn ?? {};
  const status = json?.processing_status ?? {};
  const quality = String(status.signal_quality ?? 'unknown');
  const faceDetected = Boolean(status.face_detected);
  const hr = Number(hrObj.value);
  const rr = Number(rrObj.value);
  const confidence = Number(hrObj.confidence);

  if (!faceDetected || quality === 'unusable' || quality === 'low' || !Number.isFinite(hr) || hr <= 0) {
    throw new VitalLensCloudError(
      'LOW_QUALITY',
      `VitalLens could not get a reliable pulse (${quality}).`
    );
  }

  const rmssd = rmssdObj.value !== null && rmssdObj.value !== undefined ? Number(rmssdObj.value) : NaN;
  const sdnn = sdnnObj.value !== null && sdnnObj.value !== undefined ? Number(sdnnObj.value) : NaN;

  return {
    heartRateBpm: hr,
    respirationRateRpm: Number.isFinite(rr) && rr > 0 ? rr : 0,
    hrvRmssdMs: Number.isFinite(rmssd) && rmssd > 0 ? rmssd : undefined,
    hrvSdnnMs: Number.isFinite(sdnn) && sdnn > 0 ? sdnn : undefined,
    confidence: Number.isFinite(confidence) ? confidence : 0,
    signalQuality: quality,
    faceDetected,
    modelUsed: String(json?.model_used ?? 'vitallens'),
    issues: Array.isArray(status.issues) ? status.issues.map(String) : [],
  };
}
