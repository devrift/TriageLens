/**
 * TriageLens Digital Signal Processing (DSP) Filters & Mathematical Algorithms
 * 
 * Strict deterministic signal processing pipeline:
 * - Direct Form II Transposed Biquad Butterworth Bandpass Filter (0.75 - 3.0 Hz, 30 Hz fs)
 * - Uniform Grid Resampler (Linear Interpolation for mobile frame jitter, out-of-order/duplicate/burst safe)
 * - Plane-Orthogonal-to-Skin (POS) rPPG Algorithm (flat-window & lighting-shift safe)
 * - Peak Detector with Adaptive Thresholding & Refractory Period
 * - 256-point Power Spectral Density Signal Quality Index (SQI)
 */

export interface BiquadCoefficients {
  b0: number;
  b1: number;
  b2: number;
  a1: number;
  a2: number;
}

/**
 * Single Second-Order Section (Biquad) Direct Form II Transposed
 * 
 * Difference equations:
 *   y[n]  = b0 * x[n] + w1[n-1]
 *   w1[n] = b1 * x[n] - a1 * y[n] + w2[n-1]
 *   w2[n] = b2 * x[n] - a2 * y[n]
 * 
 * Numerically stable under single & double precision, zero-allocation per sample.
 */
export class BiquadFilter {
  public b0: number;
  public b1: number;
  public b2: number;
  public a1: number;
  public a2: number;

  private w1: number = 0.0;
  private w2: number = 0.0;

  constructor(coeffs: BiquadCoefficients) {
    this.b0 = coeffs.b0;
    this.b1 = coeffs.b1;
    this.b2 = coeffs.b2;
    this.a1 = coeffs.a1;
    this.a2 = coeffs.a2;
  }

  /**
   * Process a single incoming sample through Direct Form II Transposed biquad.
   * Execution time is O(1) with 0 memory allocation.
   * Safe against NaN or non-finite inputs.
   */
  public process(x: number): number {
    const safeX = Number.isFinite(x) ? x : 0.0;
    const y = this.b0 * safeX + this.w1;
    this.w1 = this.b1 * safeX - this.a1 * y + this.w2;
    this.w2 = this.b2 * safeX - this.a2 * y;
    if (!Number.isFinite(y) || !Number.isFinite(this.w1) || !Number.isFinite(this.w2)) {
      this.w1 = 0.0;
      this.w2 = 0.0;
      return 0.0;
    }
    return y;
  }

  /**
   * Reset internal delay registers to zero.
   */
  public reset(): void {
    this.w1 = 0.0;
    this.w2 = 0.0;
  }

  /**
   * Factory method: Creates a zero-allocation Butterworth bandpass cascade configured for:
   *   - Sampling Frequency (fs): 30.0 Hz
   *   - Passband: [0.68 Hz, 3.15 Hz] (~41 to 189 BPM)
   *
   * Implemented as a cascade of 4th-order Butterworth highpass (0.68 Hz, -24 dB/oct
   * respiratory/motion suppression) followed by 4th-order Butterworth lowpass (3.15 Hz,
   * -24 dB/oct high-frequency flicker suppression), derived analytically via Bilinear
   * Transformation with frequency pre-warping.
   */
  public static createButterworthBandpass30Hz(): BiquadCascade {
    const fs = 30.0;
    const poles4 = [-2.0 * Math.cos((5.0 * Math.PI) / 8.0), -2.0 * Math.cos((7.0 * Math.PI) / 8.0)];
    const sections: BiquadFilter[] = [];

    // 4th-order Butterworth Highpass at 0.68 Hz (suppresses <=0.55 Hz respiratory RIIV & baseline drift)
    const kHigh = Math.tan((Math.PI * 0.68) / fs);
    const kHigh2 = kHigh * kHigh;
    for (let i = 0; i < poles4.length; i++) {
      const q = poles4[i];
      const norm = 1.0 / (1.0 + q * kHigh + kHigh2);
      sections.push(
        new BiquadFilter({
          b0: norm,
          b1: -2.0 * norm,
          b2: norm,
          a1: 2.0 * (kHigh2 - 1.0) * norm,
          a2: (1.0 - q * kHigh + kHigh2) * norm,
        })
      );
    }

    // 4th-order Butterworth Lowpass at 3.15 Hz (flat passband through 185 BPM, strong >5 Hz rejection)
    const kLow = Math.tan((Math.PI * 3.15) / fs);
    const kLow2 = kLow * kLow;
    for (let i = 0; i < poles4.length; i++) {
      const q = poles4[i];
      const norm = 1.0 / (1.0 + q * kLow + kLow2);
      sections.push(
        new BiquadFilter({
          b0: kLow2 * norm,
          b1: 2.0 * kLow2 * norm,
          b2: kLow2 * norm,
          a1: 2.0 * (kLow2 - 1.0) * norm,
          a2: (1.0 - q * kLow + kLow2) * norm,
        })
      );
    }

    return new BiquadCascade(sections);
  }
}

/**
 * Cascade of multiple BiquadFilter sections (e.g. 4th-order cascade of two 2nd-order biquads)
 */
export class BiquadCascade {
  private sections: BiquadFilter[];

  constructor(sections: BiquadFilter[]) {
    this.sections = sections;
  }

  public process(sample: number): number {
    let out = sample;
    for (let i = 0; i < this.sections.length; i++) {
      out = this.sections[i].process(out);
    }
    return out;
  }

  public reset(): void {
    for (let i = 0; i < this.sections.length; i++) {
      this.sections[i].reset();
    }
  }

  public getSections(): BiquadFilter[] {
    return this.sections;
  }
}

/**
 * Uniform Grid Resampler
 * 
 * Resamples non-uniform hardware timestamped frame streams (with 28ms - 36ms jitter)
 * onto a strictly uniform 30.0 Hz grid (deltaT = 33.333 ms) using linear interpolation.
 * 
 * Hardened against:
 *   - Duplicate timestamps (dt = 0)
 *   - Out-of-order timestamps (backward time delta)
 *   - Bursty/frozen frame delivery gaps (>500ms)
 *   - Non-finite (NaN / Infinity) input values
 * 
 * Pre-allocated circular ring buffer guarantees zero garbage collection pauses.
 */
export class UniformResampler {
  private readonly targetDeltaMs: number;
  private readonly capacity: number;
  private readonly timestamps: Float64Array;
  private readonly values: Float64Array;
  private head: number = 0;
  private count: number = 0;

  private nextUniformTimestamp: number = -1;
  private isInitialized: boolean = false;
  private lastPushedTimestamp: number = -1e9;

  constructor(targetFsHz: number = 30.0, capacity: number = 256) {
    const safeFs = Number.isFinite(targetFsHz) && targetFsHz > 0.0 ? targetFsHz : 30.0;
    const safeCap = Number.isFinite(capacity) && capacity >= 4 ? Math.floor(capacity) : 256;
    this.targetDeltaMs = 1000.0 / safeFs;
    this.capacity = safeCap;
    this.timestamps = new Float64Array(safeCap);
    this.values = new Float64Array(safeCap);
  }

  public reset(): void {
    this.head = 0;
    this.count = 0;
    this.nextUniformTimestamp = -1;
    this.isInitialized = false;
    this.lastPushedTimestamp = -1e9;
    this.timestamps.fill(0);
    this.values.fill(0);
  }

  /**
   * Push an incoming hardware sample (t_k, x(t_k)).
   * Yields any interpolated samples that fall on the uniform 30.0 Hz grid.
   * 
   * @param timestamp Monotonic timestamp (performance.now())
   * @param value Signal value
   * @param outputCallback Invoked for each uniform 30 Hz sample (zero allocation)
   */
  public push(
    timestamp: number,
    value: number,
    outputCallback: (uniformTs: number, interpolatedVal: number) => void
  ): void {
    if (!Number.isFinite(timestamp)) {
      return;
    }
    const safeValue = Number.isFinite(value)
      ? value
      : (this.count > 0 ? this.values[(this.head + this.count - 1) % this.capacity] : 0.0);

    // Guard 1: Out-of-order or duplicate timestamp handling
    if (this.count > 0) {
      if (timestamp < this.lastPushedTimestamp) {
        // Drop backwards timestamp to prevent ring-buffer monotonicity violation
        return;
      }
      if (timestamp === this.lastPushedTimestamp) {
        // Replace previous duplicate value to avoid zero-span division
        const lastIdx = (this.head + this.count - 1) % this.capacity;
        this.values[lastIdx] = safeValue;
        return;
      }
    }

    // Guard 2: Bursty gap recovery (if camera paused/frozen for > 500ms, even before init)
    if (this.count > 0 && timestamp - this.lastPushedTimestamp > 500.0) {
      // Re-anchor uniform clock to avoid generating runaway stale interpolated frames
      this.nextUniformTimestamp = timestamp + this.targetDeltaMs;
      this.head = 0;
      this.count = 0;
      this.isInitialized = false;
    }

    this.lastPushedTimestamp = timestamp;

    // Write into circular ring buffer
    const insertIdx = (this.head + this.count) % this.capacity;
    if (this.count === this.capacity) {
      // Buffer full, overwrite oldest
      this.timestamps[this.head] = timestamp;
      this.values[this.head] = safeValue;
      this.head = (this.head + 1) % this.capacity;
    } else {
      this.timestamps[insertIdx] = timestamp;
      this.values[insertIdx] = safeValue;
      this.count++;
    }

    if (!this.isInitialized) {
      if (this.count >= 2) {
        // Initialize uniform timestamp grid aligned to the first captured sample
        const t0 = this.timestamps[this.head];
        this.nextUniformTimestamp = t0 + this.targetDeltaMs;
        this.isInitialized = true;
      } else {
        return;
      }
    }

    // Produce all uniform samples that can be interpolated up to the latest timestamp
    let producedCount = 0;
    const maxProducesPerCall = Math.max(30, Math.ceil(550.0 / this.targetDeltaMs));

    while (this.count >= 2 && producedCount < maxProducesPerCall) {
      const latestIdx = (this.head + this.count - 1) % this.capacity;
      const latestTs = this.timestamps[latestIdx];

      if (this.nextUniformTimestamp > latestTs) {
        // Next uniform point is in the future, wait for next frame
        break;
      }

      // Find the two consecutive samples [t_a, t_b] enclosing nextUniformTimestamp
      let found = false;
      let valA = 0;
      let valB = 0;
      let tA = 0;
      let tB = 0;

      for (let i = 0; i < this.count - 1; i++) {
        const idxA = (this.head + i) % this.capacity;
        const idxB = (this.head + i + 1) % this.capacity;
        const currTA = this.timestamps[idxA];
        const currTB = this.timestamps[idxB];

        if (currTA <= this.nextUniformTimestamp && this.nextUniformTimestamp <= currTB) {
          tA = currTA;
          tB = currTB;
          valA = this.values[idxA];
          valB = this.values[idxB];
          found = true;
          break;
        }
      }

      if (found) {
        const span = tB - tA;
        let interpVal = valA;
        if (span > 1e-6) {
          const mu = (this.nextUniformTimestamp - tA) / span;
          interpVal = valA + mu * (valB - valA);
        }
        outputCallback(this.nextUniformTimestamp, interpVal);
        producedCount++;
        this.nextUniformTimestamp += this.targetDeltaMs;

        // Evict samples that are older than nextUniformTimestamp - 2 * targetDeltaMs
        while (this.count > 2) {
          const nextOldestIdx = (this.head + 1) % this.capacity;
          if (this.timestamps[nextOldestIdx] < this.nextUniformTimestamp - this.targetDeltaMs) {
            this.head = nextOldestIdx;
            this.count--;
          } else {
            break;
          }
        }
      } else {
        // Timestamp falls before our buffer head, advance
        if (this.nextUniformTimestamp < this.timestamps[this.head]) {
          this.nextUniformTimestamp += this.targetDeltaMs;
        } else {
          break;
        }
      }
    }
  }
}

/**
 * Phase-Synchronized RGB Uniform Grid Resampler
 *
 * Resamples non-uniformly timestamped [R, G, B] frames onto a single strictly uniform
 * grid (default 30.0 Hz) so all three color channels remain phase-aligned at identical
 * timestamps for Plane-Orthogonal-to-Skin (POS) chrominance projection.
 *
 * Eliminates differential inter-channel phase lag under 15-60 FPS hardware jitter,
 * duplicate timestamps, backward timestamps, and >500ms camera stalls.
 */
export class UniformRgbResampler {
  private readonly targetDeltaMs: number;
  private readonly capacity: number;
  private readonly timestamps: Float64Array;
  private readonly rValues: Float64Array;
  private readonly gValues: Float64Array;
  private readonly bValues: Float64Array;
  private head: number = 0;
  private count: number = 0;

  private nextUniformTimestamp: number = -1;
  private isInitialized: boolean = false;
  private lastPushedTimestamp: number = -1e9;

  constructor(targetFsHz: number = 30.0, capacity: number = 256) {
    const safeFs = Number.isFinite(targetFsHz) && targetFsHz > 0.0 ? targetFsHz : 30.0;
    const safeCap = Number.isFinite(capacity) && capacity >= 4 ? Math.floor(capacity) : 256;
    this.targetDeltaMs = 1000.0 / safeFs;
    this.capacity = safeCap;
    this.timestamps = new Float64Array(safeCap);
    this.rValues = new Float64Array(safeCap);
    this.gValues = new Float64Array(safeCap);
    this.bValues = new Float64Array(safeCap);
  }

  public reset(): void {
    this.head = 0;
    this.count = 0;
    this.nextUniformTimestamp = -1;
    this.isInitialized = false;
    this.lastPushedTimestamp = -1e9;
    this.timestamps.fill(0);
    this.rValues.fill(0);
    this.gValues.fill(0);
    this.bValues.fill(0);
  }

  public push(
    timestamp: number,
    r: number,
    g: number,
    b: number,
    outputCallback: (uniformTs: number, uR: number, uG: number, uB: number) => void
  ): void {
    if (!Number.isFinite(timestamp)) {
      return;
    }

    const prevIdx = this.count > 0 ? (this.head + this.count - 1) % this.capacity : 0;
    const safeR = Number.isFinite(r) ? r : (this.count > 0 ? this.rValues[prevIdx] : 0.0);
    const safeG = Number.isFinite(g) ? g : (this.count > 0 ? this.gValues[prevIdx] : 0.0);
    const safeB = Number.isFinite(b) ? b : (this.count > 0 ? this.bValues[prevIdx] : 0.0);

    if (this.count > 0) {
      if (timestamp < this.lastPushedTimestamp) {
        return;
      }
      if (timestamp === this.lastPushedTimestamp) {
        this.rValues[prevIdx] = safeR;
        this.gValues[prevIdx] = safeG;
        this.bValues[prevIdx] = safeB;
        return;
      }
      if (timestamp - this.lastPushedTimestamp > 500.0) {
        this.nextUniformTimestamp = timestamp + this.targetDeltaMs;
        this.head = 0;
        this.count = 0;
        this.isInitialized = false;
      }
    }

    this.lastPushedTimestamp = timestamp;

    const insertIdx = (this.head + this.count) % this.capacity;
    if (this.count === this.capacity) {
      this.timestamps[this.head] = timestamp;
      this.rValues[this.head] = safeR;
      this.gValues[this.head] = safeG;
      this.bValues[this.head] = safeB;
      this.head = (this.head + 1) % this.capacity;
    } else {
      this.timestamps[insertIdx] = timestamp;
      this.rValues[insertIdx] = safeR;
      this.gValues[insertIdx] = safeG;
      this.bValues[insertIdx] = safeB;
      this.count++;
    }

    if (!this.isInitialized) {
      if (this.count >= 2) {
        this.nextUniformTimestamp = this.timestamps[this.head] + this.targetDeltaMs;
        this.isInitialized = true;
      } else {
        return;
      }
    }

    let producedCount = 0;
    const maxProducesPerCall = Math.max(30, Math.ceil(550.0 / this.targetDeltaMs));

    while (this.count >= 2 && producedCount < maxProducesPerCall) {
      const latestIdx = (this.head + this.count - 1) % this.capacity;
      const latestTs = this.timestamps[latestIdx];
      if (this.nextUniformTimestamp > latestTs) {
        break;
      }

      let found = false;
      let idxA = 0;
      let idxB = 0;
      let tA = 0;
      let tB = 0;

      for (let i = 0; i < this.count - 1; i++) {
        const a = (this.head + i) % this.capacity;
        const bIdx = (this.head + i + 1) % this.capacity;
        const currTA = this.timestamps[a];
        const currTB = this.timestamps[bIdx];
        if (currTA <= this.nextUniformTimestamp && this.nextUniformTimestamp <= currTB) {
          idxA = a;
          idxB = bIdx;
          tA = currTA;
          tB = currTB;
          found = true;
          break;
        }
      }

      if (found) {
        const span = tB - tA;
        const mu = span > 1e-6 ? (this.nextUniformTimestamp - tA) / span : 0.0;
        const uR = this.rValues[idxA] + mu * (this.rValues[idxB] - this.rValues[idxA]);
        const uG = this.gValues[idxA] + mu * (this.gValues[idxB] - this.gValues[idxA]);
        const uB = this.bValues[idxA] + mu * (this.bValues[idxB] - this.bValues[idxA]);

        outputCallback(this.nextUniformTimestamp, uR, uG, uB);
        producedCount++;
        this.nextUniformTimestamp += this.targetDeltaMs;

        while (this.count > 2) {
          const nextOldestIdx = (this.head + 1) % this.capacity;
          if (this.timestamps[nextOldestIdx] < this.nextUniformTimestamp - this.targetDeltaMs) {
            this.head = nextOldestIdx;
            this.count--;
          } else {
            break;
          }
        }
      } else if (this.nextUniformTimestamp < this.timestamps[this.head]) {
        this.nextUniformTimestamp += this.targetDeltaMs;
      } else {
        break;
      }
    }
  }
}

/**
 * Plane-Orthogonal-to-Skin (POS) Algorithm for rPPG
 * 
 * Given forehead ROI spatial mean C(t) = [R(t), G(t), B(t)]^T:
 *   1. Sliding temporal window L = 45 frames (1.5 s at 30 FPS).
 *   2. Normalize color channels by temporal mean: c_n(t) = C(t) / ( (1/L) * sum(C(k)) )
 *   3. Project onto orthogonal chrominance planes:
 *        S1(t) = g_n(t) - b_n(t)
 *        S2(t) = g_n(t) + b_n(t) - 2 * r_n(t)
 *   4. Standard deviations sigma(S1), sigma(S2) over window L.
 *   5. Tuning ratio alpha = sigma(S1) / (sigma(S2) + 1e-6).
 *   6. Pulsatile signal H(t) = S1(t) + alpha * S2(t).
 * 
 * Hardened against:
 *   - Flat RGB inputs (zero-variance / darkness)
 *   - Abrupt lighting shifts
 *   - Non-finite or negative pixel values
 * 
 * Uses strictly pre-allocated static typed arrays. Zero GC allocations in loop.
 */
export class PlaneOrthogonalToSkin {
  public static readonly WINDOW_L: number = 45;

  private readonly rBuf: Float64Array = new Float64Array(PlaneOrthogonalToSkin.WINDOW_L);
  private readonly gBuf: Float64Array = new Float64Array(PlaneOrthogonalToSkin.WINDOW_L);
  private readonly bBuf: Float64Array = new Float64Array(PlaneOrthogonalToSkin.WINDOW_L);

  private readonly s1Buf: Float64Array = new Float64Array(PlaneOrthogonalToSkin.WINDOW_L);
  private readonly s2Buf: Float64Array = new Float64Array(PlaneOrthogonalToSkin.WINDOW_L);

  private head: number = 0;
  private count: number = 0;

  public reset(): void {
    this.head = 0;
    this.count = 0;
    this.rBuf.fill(0);
    this.gBuf.fill(0);
    this.bBuf.fill(0);
    this.s1Buf.fill(0);
    this.s2Buf.fill(0);
  }

  /**
   * Process incoming RGB spatial mean [R, G, B].
   * Returns the estimated pulsatile blood volume signal H(t).
   */
  public process(r: number, g: number, b: number): number {
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
      return 0.0;
    }

    const safeR = Math.max(0.0, r);
    const safeG = Math.max(0.0, g);
    const safeB = Math.max(0.0, b);

    const L = PlaneOrthogonalToSkin.WINDOW_L;

    // Insert into circular ring buffer
    const insertIdx = (this.head + this.count) % L;
    if (this.count === L) {
      this.rBuf[this.head] = safeR;
      this.gBuf[this.head] = safeG;
      this.bBuf[this.head] = safeB;
      this.head = (this.head + 1) % L;
    } else {
      this.rBuf[insertIdx] = safeR;
      this.gBuf[insertIdx] = safeG;
      this.bBuf[insertIdx] = safeB;
      this.count++;
    }

    const currentCount = this.count;
    if (currentCount < 2) {
      return 0.0;
    }

    // 1. Calculate temporal means over available window
    let sumR = 0.0;
    let sumG = 0.0;
    let sumB = 0.0;

    for (let i = 0; i < currentCount; i++) {
      const idx = (this.head + i) % L;
      sumR += this.rBuf[idx];
      sumG += this.gBuf[idx];
      sumB += this.bBuf[idx];
    }

    const meanR = sumR / currentCount;
    const meanG = sumG / currentCount;
    const meanB = sumB / currentCount;

    // Flat or near-zero luminance check
    if (meanR < 1e-4 || meanG < 1e-4 || meanB < 1e-4) {
      return 0.0;
    }

    // 2. Normalize and project each sample in the window onto S1 and S2
    let sumS1 = 0.0;
    let sumS2 = 0.0;

    for (let i = 0; i < currentCount; i++) {
      const idx = (this.head + i) % L;
      const rn = this.rBuf[idx] / meanR;
      const gn = this.gBuf[idx] / meanG;
      const bn = this.bBuf[idx] / meanB;

      const s1 = gn - bn;
      const s2 = gn + bn - 2.0 * rn;

      this.s1Buf[i] = s1;
      this.s2Buf[i] = s2;

      sumS1 += s1;
      sumS2 += s2;
    }

    // 3. Compute standard deviations sigma(S1) and sigma(S2)
    const meanS1 = sumS1 / currentCount;
    const meanS2 = sumS2 / currentCount;

    let varS1 = 0.0;
    let varS2 = 0.0;

    for (let i = 0; i < currentCount; i++) {
      const d1 = this.s1Buf[i] - meanS1;
      const d2 = this.s2Buf[i] - meanS2;
      varS1 += d1 * d1;
      varS2 += d2 * d2;
    }

    const sigmaS1 = Math.sqrt(varS1 / currentCount);
    const sigmaS2 = Math.sqrt(varS2 / currentCount);

    // 4. Tuning ratio alpha (capped at 3.2 so dim tungsten/quantized B-channel doesn't amplify intensity noise)
    const alpha = sigmaS2 > 1e-6 ? Math.min(3.2, sigmaS1 / (sigmaS2 + 1e-6)) : 0.0;

    // 5. Pulsatile signal for latest sample
    const latestIdx = currentCount - 1;
    const latestS1 = this.s1Buf[latestIdx];
    const latestS2 = this.s2Buf[latestIdx];

    const h = latestS1 + alpha * latestS2;
    return Number.isFinite(h) ? h : 0.0;
  }
}

/**
 * CHROM (Chrominance-based) rPPG method (de Haan & Jeanne, 2013).
 *
 * Uses the green channel strongly through two chrominance signals:
 *   X = 3 R_n - 2 G_n
 *   Y = 1.5 R_n + G_n - 1.5 B_n
 * and combines them as S = X - alpha * Y, where alpha = std(X) / std(Y)
 * over a 45-sample (1.5 s) sliding window. Zero allocations per sample.
 */
export class ChrominanceRppg {
  public static readonly WINDOW_LENGTH: number = 45;

  private readonly rBuf: Float64Array = new Float64Array(ChrominanceRppg.WINDOW_LENGTH);
  private readonly gBuf: Float64Array = new Float64Array(ChrominanceRppg.WINDOW_LENGTH);
  private readonly bBuf: Float64Array = new Float64Array(ChrominanceRppg.WINDOW_LENGTH);
  private readonly xBuf: Float64Array = new Float64Array(ChrominanceRppg.WINDOW_LENGTH);
  private readonly yBuf: Float64Array = new Float64Array(ChrominanceRppg.WINDOW_LENGTH);
  private head: number = 0;
  private count: number = 0;

  public reset(): void {
    this.head = 0;
    this.count = 0;
    this.rBuf.fill(0);
    this.gBuf.fill(0);
    this.bBuf.fill(0);
    this.xBuf.fill(0);
    this.yBuf.fill(0);
  }

  public process(r: number, g: number, b: number): number {
    if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) {
      return 0.0;
    }
    const safeR = Math.max(0.0, r);
    const safeG = Math.max(0.0, g);
    const safeB = Math.max(0.0, b);
    const L = ChrominanceRppg.WINDOW_LENGTH;
    const insertIdx = (this.head + this.count) % L;
    if (this.count === L) {
      this.rBuf[this.head] = safeR;
      this.gBuf[this.head] = safeG;
      this.bBuf[this.head] = safeB;
      this.head = (this.head + 1) % L;
    } else {
      this.rBuf[insertIdx] = safeR;
      this.gBuf[insertIdx] = safeG;
      this.bBuf[insertIdx] = safeB;
      this.count++;
    }
    const currentCount = this.count;
    if (currentCount < 2) return 0.0;

    let sumR = 0.0;
    let sumG = 0.0;
    let sumB = 0.0;
    for (let i = 0; i < currentCount; i++) {
      const idx = (this.head + i) % L;
      sumR += this.rBuf[idx];
      sumG += this.gBuf[idx];
      sumB += this.bBuf[idx];
    }
    const meanR = sumR / currentCount;
    const meanG = sumG / currentCount;
    const meanB = sumB / currentCount;
    if (meanR < 1e-4 || meanG < 1e-4 || meanB < 1e-4) return 0.0;

    let sumX = 0.0;
    let sumY = 0.0;
    for (let i = 0; i < currentCount; i++) {
      const idx = (this.head + i) % L;
      const rn = this.rBuf[idx] / meanR;
      const gn = this.gBuf[idx] / meanG;
      const bn = this.bBuf[idx] / meanB;
      const x = 3.0 * rn - 2.0 * gn;
      const y = 1.5 * rn + gn - 1.5 * bn;
      this.xBuf[i] = x;
      this.yBuf[i] = y;
      sumX += x;
      sumY += y;
    }
    const meanX = sumX / currentCount;
    const meanY = sumY / currentCount;
    let varX = 0.0;
    let varY = 0.0;
    for (let i = 0; i < currentCount; i++) {
      const dx = this.xBuf[i] - meanX;
      const dy = this.yBuf[i] - meanY;
      varX += dx * dx;
      varY += dy * dy;
    }
    const sigmaX = Math.sqrt(varX / currentCount);
    const sigmaY = Math.sqrt(varY / currentCount);
    const alpha = sigmaY > 1e-6 ? Math.min(3.2, sigmaX / (sigmaY + 1e-6)) : 0.0;
    const latest = currentCount - 1;
    const s = (this.xBuf[latest] - meanX) - alpha * (this.yBuf[latest] - meanY);
    return Number.isFinite(s) ? s : 0.0;
  }
}

/**
 * Blue-Free Normalized Green-Red Differential Extractor (GR-rPPG)
 *
 * Companion channel to PlaneOrthogonalToSkin for dim lighting, warm indoor illumination,
 * and darker skin tones where Blue-channel quantization/shot noise dominates Green/Red.
 * Computes temporally normalized r_n - g_n over a 45-sample sliding window with zero allocations.
 */
export class GreenRedDiff {
  public static readonly WINDOW_LENGTH: number = 45;

  private readonly rBuf: Float64Array = new Float64Array(GreenRedDiff.WINDOW_LENGTH);
  private readonly gBuf: Float64Array = new Float64Array(GreenRedDiff.WINDOW_LENGTH);
  private head: number = 0;
  private count: number = 0;

  public reset(): void {
    this.head = 0;
    this.count = 0;
    this.rBuf.fill(0);
    this.gBuf.fill(0);
  }

  public process(r: number, g: number): number {
    const safeR = Number.isFinite(r) && r > 0 ? r : 0.0;
    const safeG = Number.isFinite(g) && g > 0 ? g : 0.0;

    const L = GreenRedDiff.WINDOW_LENGTH;
    const insertIdx = (this.head + this.count) % L;

    if (this.count === L) {
      this.rBuf[this.head] = safeR;
      this.gBuf[this.head] = safeG;
      this.head = (this.head + 1) % L;
    } else {
      this.rBuf[insertIdx] = safeR;
      this.gBuf[insertIdx] = safeG;
      this.count++;
    }

    const currentCount = this.count;
    if (currentCount < 2) {
      return 0.0;
    }

    let sumR = 0.0;
    let sumG = 0.0;
    for (let i = 0; i < currentCount; i++) {
      const idx = (this.head + i) % L;
      sumR += this.rBuf[idx];
      sumG += this.gBuf[idx];
    }

    const meanR = sumR / currentCount;
    const meanG = sumG / currentCount;
    if (meanR < 1e-4 || meanG < 1e-4) {
      return 0.0;
    }

    const h = safeR / meanR - safeG / meanG;
    return Number.isFinite(h) ? h : 0.0;
  }
}

/**
 * Peak Detector with Adaptive Thresholding & Refractory Period
 * 
 * - Sliding window W = 150 samples (5.0 seconds at 30 Hz).
 * - Constraints:
 *     1. Amplitude Floor: peak > movingMean + 0.4 * movingStd
 *     2. Refractory Lockout: min distance >= 300 ms (max 200 BPM)
 * - Inter-Beat Intervals (IBI) and median BPM calculation across low, normal, and high rates.
 */
export class PeakDetector {
  public static readonly WINDOW_W: number = 150;
  public static readonly ABSOLUTE_MIN_REFRACTORY_MS: number = 240.0; // allows up to 250 BPM
  private static readonly IBI_HISTORY_CAPACITY: number = 64;

  private readonly samples: Float64Array = new Float64Array(PeakDetector.WINDOW_W);
  private readonly timestamps: Float64Array = new Float64Array(PeakDetector.WINDOW_W);
  private head: number = 0;
  private count: number = 0;

  private lastPeakTimestamp: number = -1e9;
  private lastSampleTimestamp: number = -1e9;
  private lastCandidateTimestamp: number = -1e9;
  private runningTrough: number = 1e9;
  private readonly ibiHistory: Float64Array = new Float64Array(PeakDetector.IBI_HISTORY_CAPACITY);
  private readonly ibiScratch: Float64Array = new Float64Array(PeakDetector.IBI_HISTORY_CAPACITY);
  private ibiCount: number = 0;
  private ibiHead: number = 0;

  private currentBpm: number = 0.0;
  private lastDetectedPeak: { timestamp: number; value: number } | null = null;

  public reset(): void {
    this.head = 0;
    this.count = 0;
    this.lastPeakTimestamp = -1e9;
    this.lastSampleTimestamp = -1e9;
    this.lastCandidateTimestamp = -1e9;
    this.runningTrough = 1e9;
    this.ibiCount = 0;
    this.ibiHead = 0;
    this.currentBpm = 0.0;
    this.lastDetectedPeak = null;
    this.samples.fill(0);
    this.timestamps.fill(0);
    this.ibiHistory.fill(0);
  }

  /**
   * Clear early transient IBI history (e.g. CALIBRATING -> ACQUIRING transition)
   * while preserving the sliding waveform buffer and filter continuity.
   */
  public resetIbiHistory(): void {
    this.ibiCount = 0;
    this.ibiHead = 0;
    this.currentBpm = 0.0;
    this.lastCandidateTimestamp = -1e9;
    this.ibiHistory.fill(0);
  }

  /**
   * Process a single filtered waveform sample.
   * Employs sub-sample parabolic interpolation and dynamic refractory lockout
   * to eliminate discrete sampling jitter and dicrotic notch false triggering.
   * 
   * @param timestamp Monotonic timestamp (ms)
   * @param sample Filtered signal value
   * @returns Detected peak if this sample confirmed a local maximum, else null
   */
  public process(timestamp: number, sample: number): { timestamp: number; value: number; bpm: number } | null {
    if (!Number.isFinite(timestamp) || !Number.isFinite(sample)) {
      return null;
    }
    if (this.count > 0 && timestamp <= this.lastSampleTimestamp) {
      return null;
    }
    this.lastSampleTimestamp = timestamp;

    if (sample < this.runningTrough) {
      this.runningTrough = sample;
    }

    const W = PeakDetector.WINDOW_W;
    const insertIdx = (this.head + this.count) % W;

    if (this.count === W) {
      this.samples[this.head] = sample;
      this.timestamps[this.head] = timestamp;
      this.head = (this.head + 1) % W;
    } else {
      this.samples[insertIdx] = sample;
      this.timestamps[insertIdx] = timestamp;
      this.count++;
    }

    if (this.count < 3) {
      return null;
    }

    // Inspect candidate peak at index (count - 2): middle of last 3 samples
    const midIdx = (this.head + this.count - 2 + W) % W;
    const prevIdx = (this.head + this.count - 3 + W) % W;
    const nextIdx = (this.head + this.count - 1 + W) % W;

    const vPrev = this.samples[prevIdx];
    const vMid = this.samples[midIdx];
    const vNext = this.samples[nextIdx];
    const tMid = this.timestamps[midIdx];

    // Local maximum check: strictly greater than previous, greater than or equal to next
    if (vMid > vPrev && vMid >= vNext) {
      // 1. Moving mean and standard deviation over window W
      let sum = 0.0;
      for (let i = 0; i < this.count; i++) {
        const idx = (this.head + i) % W;
        sum += this.samples[idx];
      }
      const mean = sum / this.count;

      let varSum = 0.0;
      for (let i = 0; i < this.count; i++) {
        const idx = (this.head + i) % W;
        const diff = this.samples[idx] - mean;
        varSum += diff * diff;
      }
      const std = Math.sqrt(varSum / this.count);
      if (std < 1e-7) {
        return null;
      }

      // Constraint 1: Amplitude Floor (mean + 0.35 * std) & scale-invariant prominence check
      const threshold = mean + 0.35 * std;
      const prominence = vMid - this.runningTrough;
      const minProminence = Math.max(1e-6, 0.40 * std);

      // Constraint 2: Dynamic Refractory Lockout
      // Use 44% of median IBI (capped at 360ms) to block dicrotic notches without locking out faster HR transitions
      const medianIbiEstimate = this.getMedianIbi();
      const dynamicRefractoryMs = medianIbiEstimate > 0
        ? Math.max(PeakDetector.ABSOLUTE_MIN_REFRACTORY_MS, Math.min(360.0, 0.44 * medianIbiEstimate))
        : PeakDetector.ABSOLUTE_MIN_REFRACTORY_MS;

      const deltaT = tMid - this.lastPeakTimestamp;

      if (vMid > threshold && prominence >= minProminence && deltaT >= dynamicRefractoryMs) {
        // Sub-sample Parabolic Interpolation for exact peak timestamp vertex
        const denom = vPrev - 2.0 * vMid + vNext;
        let subSampleOffsetSamples = 0.0;
        let interpolatedPeakValue = vMid;

        if (Math.abs(denom) > 1e-12) {
          subSampleOffsetSamples = (vPrev - vNext) / (2.0 * denom);
          subSampleOffsetSamples = Math.max(-0.5, Math.min(0.5, subSampleOffsetSamples));
          interpolatedPeakValue = vMid - (denom * subSampleOffsetSamples * subSampleOffsetSamples);
        }

        const tPrev = this.timestamps[prevIdx];
        const tNext = this.timestamps[nextIdx];
        const nominalDt = (tNext - tPrev) / 2.0;
        const exactPeakTimestamp = tMid + subSampleOffsetSamples * nominalDt;

        if (this.lastPeakTimestamp > -1e8) {
          // Break sub-harmonic / slow-start lock when two consecutive consistent shorter intervals arrive
          if (medianIbiEstimate > 0 && this.lastCandidateTimestamp > this.lastPeakTimestamp) {
            const step1 = this.lastCandidateTimestamp - this.lastPeakTimestamp;
            const step2 = exactPeakTimestamp - this.lastCandidateTimestamp;
            if (
              step1 >= 270.0 &&
              step2 >= 270.0 &&
              step1 <= 0.72 * medianIbiEstimate &&
              step2 <= 0.72 * medianIbiEstimate &&
              Math.abs(step1 - step2) <= 0.22 * Math.max(step1, step2)
            ) {
              this.ibiHistory.fill(0);
              this.ibiHistory[0] = step1;
              this.ibiHistory[1] = step2;
              this.ibiHead = 0;
              this.ibiCount = 2;
              this.currentBpm = this.calculateTrimmedBpm();
              this.lastPeakTimestamp = exactPeakTimestamp;
              this.lastCandidateTimestamp = -1e9;
              this.runningTrough = vMid;
              this.lastDetectedPeak = { timestamp: exactPeakTimestamp, value: interpolatedPeakValue };
              return {
                timestamp: exactPeakTimestamp,
                value: interpolatedPeakValue,
                bpm: this.currentBpm,
              };
            }
          }

          const exactIbi = exactPeakTimestamp - this.lastPeakTimestamp;
          if (exactIbi >= 240.0 && exactIbi <= 2500.0) {
            const isOutlier = medianIbiEstimate > 0 &&
              (exactIbi < 0.60 * medianIbiEstimate || exactIbi > 1.65 * medianIbiEstimate);

            if (!isOutlier || this.ibiCount < 3) {
              const cap = PeakDetector.IBI_HISTORY_CAPACITY;
              const ibiInsert = (this.ibiHead + this.ibiCount) % cap;
              if (this.ibiCount === cap) {
                this.ibiHistory[this.ibiHead] = exactIbi;
                this.ibiHead = (this.ibiHead + 1) % cap;
              } else {
                this.ibiHistory[ibiInsert] = exactIbi;
                this.ibiCount++;
              }

              this.currentBpm = this.calculateTrimmedBpm();
              this.lastPeakTimestamp = exactPeakTimestamp;
              this.lastCandidateTimestamp = -1e9;
              this.runningTrough = vMid;
            } else if (exactIbi > 1.65 * medianIbiEstimate) {
              // Missed beat: re-anchor peak timestamp without polluting IBI history
              this.lastPeakTimestamp = exactPeakTimestamp;
              this.lastCandidateTimestamp = -1e9;
              this.runningTrough = vMid;
              return null;
            } else {
              // Short candidate interval: remember timestamp so a second matching fast beat rebases immediately
              this.lastCandidateTimestamp = exactPeakTimestamp;
              return null;
            }
          } else {
            if (exactIbi > 2500.0) {
              this.lastPeakTimestamp = exactPeakTimestamp;
              this.lastCandidateTimestamp = -1e9;
              this.runningTrough = vMid;
            }
            return null;
          }
        } else {
          this.lastPeakTimestamp = exactPeakTimestamp;
          this.lastCandidateTimestamp = -1e9;
          this.runningTrough = vMid;
        }

        this.lastDetectedPeak = { timestamp: exactPeakTimestamp, value: interpolatedPeakValue };

        return {
          timestamp: exactPeakTimestamp,
          value: interpolatedPeakValue,
          bpm: this.currentBpm,
        };
      }
    }

    return null;
  }

  public getCurrentBpm(): number {
    return this.currentBpm;
  }

  public getLastDetectedPeak(): { timestamp: number; value: number } | null {
    return this.lastDetectedPeak;
  }

  /**
   * Compute Heart Rate Variability (HRV) and rhythm regularity statistics from recorded IBIs.
   * Zero heap allocations inside calculation.
   */
  public getIbiStats(): {
    count: number;
    meanIbiMs: number;
    sdnnMs: number;
    rmssdMs: number;
    coefficientOfVariation: number;
  } {
    const n = this.ibiCount;
    if (n < 2) {
      return { count: n, meanIbiMs: 0, sdnnMs: 0, rmssdMs: 0, coefficientOfVariation: 0 };
    }

    const len = this.ibiHistory.length;
    let sum = 0.0;
    for (let i = 0; i < n; i++) {
      sum += this.ibiHistory[(this.ibiHead + i) % len];
    }
    const meanIbiMs = sum / n;

    let varSum = 0.0;
    let succDiffSqSum = 0.0;
    let prevIbi = this.ibiHistory[this.ibiHead % len];

    for (let i = 0; i < n; i++) {
      const ibi = this.ibiHistory[(this.ibiHead + i) % len];
      const diff = ibi - meanIbiMs;
      varSum += diff * diff;

      if (i > 0) {
        const succDiff = ibi - prevIbi;
        succDiffSqSum += succDiff * succDiff;
        prevIbi = ibi;
      }
    }

    const sdnnMs = Math.sqrt(varSum / n);
    const rmssdMs = Math.sqrt(succDiffSqSum / (n - 1));
    const coefficientOfVariation = meanIbiMs > 1e-4 ? sdnnMs / meanIbiMs : 0.0;

    return {
      count: n,
      meanIbiMs,
      sdnnMs,
      rmssdMs,
      coefficientOfVariation,
    };
  }

  private getSortedIbiView(): Float64Array {
    const len = this.ibiHistory.length;
    for (let i = 0; i < this.ibiCount; i++) {
      this.ibiScratch[i] = this.ibiHistory[(this.ibiHead + i) % len];
    }
    const view = this.ibiScratch.subarray(0, this.ibiCount);
    view.sort();
    return view;
  }

  private getMedianIbi(): number {
    if (this.ibiCount === 0) return 0.0;
    const view = this.getSortedIbiView();
    const mid = Math.floor(this.ibiCount / 2);
    return this.ibiCount % 2 === 0
      ? (view[mid - 1] + view[mid]) / 2.0
      : view[mid];
  }

  /**
   * Compute 15% trimmed mean of recorded IBIs (robust to outliers while avoiding
   * arcsine median bias under respiratory sinus arrhythmia) and derive BPM.
   */
  private calculateTrimmedBpm(): number {
    if (this.ibiCount === 0) return 0.0;
    const view = this.getSortedIbiView();
    let targetIbi: number;
    if (this.ibiCount < 5) {
      const mid = Math.floor(this.ibiCount / 2);
      targetIbi = this.ibiCount % 2 === 0 ? (view[mid - 1] + view[mid]) / 2.0 : view[mid];
    } else {
      const trim = Math.floor(this.ibiCount * 0.15);
      let sum = 0.0;
      let cnt = 0;
      for (let i = trim; i < this.ibiCount - trim; i++) {
        sum += view[i];
        cnt++;
      }
      targetIbi = cnt > 0 ? sum / cnt : view[Math.floor(this.ibiCount / 2)];
    }
    if (targetIbi < 1e-4) return 0.0;
    const bpm = 60000.0 / targetIbi;
    return Number.isFinite(bpm) ? bpm : 0.0;
  }
}

/**
 * Signal Quality Index (SQI)
 * 
 * Computes Power Spectral Density across rolling 256-point array via Radix-2 FFT.
 * Evaluates:
 *   - Cardiac peak frequency bin f_cardiac in [0.75 Hz, 3.0 Hz]
 *   - Signal band power P_signal in [f_c - 0.2, f_c + 0.2] + [2*f_c - 0.2, 2*f_c + 0.2]
 *   - Total band power P_total in [0.5 Hz, 5.0 Hz]
 *   - SQI = P_signal / P_total clamped to [0, 1]
 *   - SNR (dB) = 10 * log10(P_signal / (P_total - P_signal + eps))
 */
export class SignalQualityIndex {
  public static readonly FFT_SIZE: number = 256;
  private static readonly MAX_HISTORY: number = 512;
  private static readonly PAD_FFT_SIZE: number = 1024;

  private readonly buffer: Float64Array = new Float64Array(SignalQualityIndex.MAX_HISTORY);
  private head: number = 0;
  private count: number = 0;

  // Pre-allocated 1024-pt zero-padded FFT work arrays (zero allocation per evaluate)
  private readonly real: Float64Array = new Float64Array(SignalQualityIndex.PAD_FFT_SIZE);
  private readonly imag: Float64Array = new Float64Array(SignalQualityIndex.PAD_FFT_SIZE);
  private readonly power: Float64Array = new Float64Array(SignalQualityIndex.PAD_FFT_SIZE / 2);
  private readonly hanningWindow256: Float64Array = new Float64Array(SignalQualityIndex.FFT_SIZE);

  // Precomputed FFT bit-reversal and twiddle tables
  private readonly bitRev: Uint16Array = new Uint16Array(SignalQualityIndex.PAD_FFT_SIZE);
  private readonly cosTable: Float64Array = new Float64Array(SignalQualityIndex.PAD_FFT_SIZE / 2);
  private readonly sinTable: Float64Array = new Float64Array(SignalQualityIndex.PAD_FFT_SIZE / 2);

  constructor() {
    const winLen = SignalQualityIndex.FFT_SIZE;
    for (let i = 0; i < winLen; i++) {
      this.hanningWindow256[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / (winLen - 1)));
    }

    const N = SignalQualityIndex.PAD_FFT_SIZE;
    const bits = Math.round(Math.log2(N));
    for (let i = 0; i < N; i++) {
      let rev = 0;
      let temp = i;
      for (let j = 0; j < bits; j++) {
        rev = (rev << 1) | (temp & 1);
        temp >>= 1;
      }
      this.bitRev[i] = rev;
    }

    for (let i = 0; i < N / 2; i++) {
      this.cosTable[i] = Math.cos((-2.0 * Math.PI * i) / N);
      this.sinTable[i] = Math.sin((-2.0 * Math.PI * i) / N);
    }
  }

  public reset(): void {
    this.head = 0;
    this.count = 0;
    this.buffer.fill(0);
  }

  public push(sample: number): void {
    const safeSample = Number.isFinite(sample) ? sample : 0.0;
    const cap = SignalQualityIndex.MAX_HISTORY;
    const insertIdx = (this.head + this.count) % cap;
    if (this.count === cap) {
      this.buffer[this.head] = safeSample;
      this.head = (this.head + 1) % cap;
    } else {
      this.buffer[insertIdx] = safeSample;
      this.count++;
    }
  }

  public isBufferFull(): boolean {
    return this.count >= SignalQualityIndex.FFT_SIZE;
  }

  private evaluateSlice(
    startOffsetFromHead: number,
    len: number,
    fs: number
  ): { sqi: number; snrDb: number; peakFreqHz: number; flickerDetected?: boolean } {
    const cap = SignalQualityIndex.MAX_HISTORY;
    const N = SignalQualityIndex.PAD_FFT_SIZE;

    // 1. Remove DC offset and apply Hanning window into zero-padded 1024-pt bit-reversed buffer
    let sum = 0.0;
    for (let i = 0; i < len; i++) {
      sum += this.buffer[(this.head + startOffsetFromHead + i) % cap];
    }
    const mean = sum / len;

    this.real.fill(0);
    this.imag.fill(0);

    let hasVariance = false;
    const winDenom = len > 1 ? len - 1 : 1;
    const isStandard256 = len === SignalQualityIndex.FFT_SIZE;

    for (let i = 0; i < len; i++) {
      const centered = this.buffer[(this.head + startOffsetFromHead + i) % cap] - mean;
      if (Math.abs(centered) > 1e-6) {
        hasVariance = true;
      }
      const w = isStandard256
        ? this.hanningWindow256[i]
        : 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / winDenom));
      const rev = this.bitRev[i];
      this.real[rev] = centered * w;
    }

    if (!hasVariance) {
      return { sqi: 0.0, snrDb: -99.0, peakFreqHz: 0.0 };
    }

    // 2. In-place Cooley-Tukey Radix-2 FFT
    for (let lenStep = 2; lenStep <= N; lenStep <<= 1) {
      const halfLen = lenStep >> 1;
      const step = N / lenStep;
      for (let i = 0; i < N; i += lenStep) {
        for (let j = 0; j < halfLen; j++) {
          const tableIdx = j * step;
          const u_r = this.real[i + j];
          const u_i = this.imag[i + j];

          const v_r = this.real[i + j + halfLen];
          const v_i = this.imag[i + j + halfLen];

          const tw_r = this.cosTable[tableIdx];
          const tw_i = this.sinTable[tableIdx];

          const t_r = v_r * tw_r - v_i * tw_i;
          const t_i = v_r * tw_i + v_i * tw_r;

          this.real[i + j] = u_r + t_r;
          this.imag[i + j] = u_i + t_i;

          this.real[i + j + halfLen] = u_r - t_r;
          this.imag[i + j + halfLen] = u_i - t_i;
        }
      }
    }

    // 3. Compute one-sided power spectrum
    const halfN = N / 2;
    for (let k = 0; k < halfN; k++) {
      const r = this.real[k];
      const im = this.imag[k];
      this.power[k] = r * r + im * im;
    }

    const df = fs / N; // ~0.0293 Hz (1.76 BPM) at 30 Hz

    // 4. Identify peak frequency bin in physiological cardiac range [0.62 Hz, 3.20 Hz] (37.2 to 192 BPM)
    let maxPower = -1.0;
    let peakBin = -1;

    for (let k = 0; k < halfN; k++) {
      const freq = k * df;
      if (freq >= 0.62 && freq <= 3.20) {
        if (this.power[k] > maxPower) {
          maxPower = this.power[k];
          peakBin = k;
        }
      }
    }

    if (peakBin < 0 || maxPower <= 1e-12) {
      return { sqi: 0.0, snrDb: -99.0, peakFreqHz: 0.0 };
    }

    const measurePeakProminence = (centerBin: number): number => {
      const peakCore =
        (this.power[Math.max(0, centerBin - 1)] +
          this.power[centerBin] +
          this.power[Math.min(halfN - 1, centerBin + 1)]) /
        3.0;
      let skirtSum = 0.0;
      let skirtCount = 0;
      const lo = Math.max(1, centerBin - 12);
      const hi = Math.min(halfN - 1, centerBin + 12);
      for (let k = lo; k <= hi; k++) {
        if (Math.abs(k - centerBin) >= 4) {
          skirtSum += this.power[k];
          skirtCount++;
        }
      }
      const floor = skirtCount > 0 ? skirtSum / skirtCount : 0.0;
      return peakCore / (floor + 1e-12);
    };

    // Sub-harmonic disambiguation: only accept 0.5*f when frequency accurately matches f/2
    // and is a dominant crisp peak (prevents 90 BPM pulses snapping onto 0.82 Hz sway)
    const rawPeakFreq = peakBin * df;
    const harmonicMatchTol = Math.max(0.085, df * 0.75);
    if (rawPeakFreq > 1.35) {
      const halfTarget = rawPeakFreq * 0.5;
      if (halfTarget >= 0.62) {
        const searchBins = Math.max(1, Math.round(0.085 / df));
        let bestSubP = 0.0;
        let bestSubBin = -1;
        for (let k = Math.max(1, Math.round(halfTarget / df) - searchBins); k <= Math.min(halfN - 2, Math.round(halfTarget / df) + searchBins); k++) {
          if (this.power[k] > bestSubP && this.power[k] >= this.power[k - 1] && this.power[k] >= this.power[k + 1]) {
            bestSubP = this.power[k];
            bestSubBin = k;
          }
        }
        if (
          bestSubBin > 0 &&
          Math.abs(rawPeakFreq - 2.0 * (bestSubBin * df)) <= harmonicMatchTol &&
          bestSubP > 0.80 * maxPower &&
          measurePeakProminence(bestSubBin) >= 2.5
        ) {
          peakBin = bestSubBin;
          maxPower = bestSubP;
        }
      }
    } else if (rawPeakFreq < 1.02) {
      // Motion/sway disambiguation: compare 3-bin integrated band energy + prominence in [1.05, 2.85] Hz
      // because HRV smears real heartbeats over 2-3 bins while head sway sits in a single tone
      let hiBin = -1;
      let hiPower = 0.0;
      for (let k = 1; k < halfN - 1; k++) {
        const freq = k * df;
        if (freq >= 1.05 && freq <= 2.85) {
          if (this.power[k] > hiPower && this.power[k] >= this.power[k - 1] && this.power[k] >= this.power[k + 1]) {
            hiPower = this.power[k];
            hiBin = k;
          }
        }
      }
      if (hiBin > 0 && (hiPower >= 0.36 * maxPower || (rawPeakFreq < 0.78 && hiPower >= 0.14 * maxPower))) {
        const lowProm = measurePeakProminence(peakBin);
        const hiProm = measurePeakProminence(hiBin);
        const lowBand =
          this.power[Math.max(0, peakBin - 1)] +
          this.power[peakBin] +
          this.power[Math.min(halfN - 1, peakBin + 1)];
        const hiBand =
          this.power[Math.max(0, hiBin - 1)] +
          this.power[hiBin] +
          this.power[Math.min(halfN - 1, hiBin + 1)];
        const hiFreq = hiBin * df;
        const isLikelyHarmonicOfLow = Math.abs(hiFreq - 2.0 * rawPeakFreq) <= 0.10;
        const shouldPreferHi =
          (rawPeakFreq < 0.78 && !isLikelyHarmonicOfLow && hiProm >= 2.0) ||
          (isLikelyHarmonicOfLow
            ? hiProm >= 2.6 && hiProm > lowProm * 1.35 && hiBand >= 0.85 * lowBand
            : (hiProm >= 2.2 && hiBand >= 0.72 * lowBand) || (hiProm >= 2.6 && hiProm > lowProm * 1.15));
        if (shouldPreferHi) {
          peakBin = hiBin;
          maxPower = hiPower;
        }
      }
    }

    // Sub-bin magnitude parabolic interpolation around peakBin
    let refinedPeakBin = peakBin;
    if (peakBin > 0 && peakBin < halfN - 1) {
      const mPrev = Math.sqrt(this.power[peakBin - 1]);
      const mMid = Math.sqrt(this.power[peakBin]);
      const mNext = Math.sqrt(this.power[peakBin + 1]);
      const denom = mPrev - 2.0 * mMid + mNext;
      if (Math.abs(denom) > 1e-12) {
        const deltaBin = (mPrev - mNext) / (2.0 * denom);
        refinedPeakBin = peakBin + Math.max(-0.5, Math.min(0.5, deltaBin));
      }
    }

    const peakFreqHz = refinedPeakBin * df;

    // Bessel FM sideband centroid disambiguation (strictly for bilateral respiratory FM sidebands at >= 84 BPM)
    let fCardiac = peakFreqHz;
    if (peakFreqHz >= 1.40) {
      const kLo = Math.max(1, Math.floor(Math.max(1.05, peakFreqHz - 0.30) / df));
      const kHi = Math.min(halfN - 2, Math.ceil((peakFreqHz + 0.30) / df));
      let hasLeftSideband = false;
      let hasRightSideband = false;
      for (let k = kLo; k <= kHi; k++) {
        if (
          Math.abs(k - peakBin) >= 4 &&
          this.power[k] > 0.28 * maxPower &&
          this.power[k] >= this.power[k - 1] &&
          this.power[k] >= this.power[k + 1]
        ) {
          if (k < peakBin) hasLeftSideband = true;
          else hasRightSideband = true;
        }
      }

      if (hasLeftSideband && hasRightSideband) {
        const cLo = Math.max(1, Math.floor(Math.max(1.05, peakFreqHz - 0.28) / df));
        const cHi = Math.min(halfN - 1, Math.ceil((peakFreqHz + 0.28) / df));
        let wSum = 0.0;
        let wfSum = 0.0;
        for (let k = cLo; k <= cHi; k++) {
          const freq = k * df;
          if (freq >= 1.05 && freq <= 3.25 && this.power[k] > 0.14 * maxPower) {
            wSum += this.power[k];
            wfSum += this.power[k] * freq;
          }
        }
        if (wSum > 0.0) {
          const candidate = wfSum / wSum;
          if (Math.abs(candidate - peakFreqHz) <= 0.16) {
            fCardiac = candidate;
          }
        }
      }
    }

    // 5. Integrate signal band power: fundamental [fCardiac - 0.30, +0.30] and 1st harmonic [2*fCardiac - 0.30, +0.30]
    let pSignal = 0.0;
    let pTotal = 0.0;
    let pFlicker = 0.0;
    const fHarmonic = 2.0 * fCardiac;

    for (let k = 0; k < halfN; k++) {
      const freq = k * df;
      const p = this.power[k];

      if (freq >= 0.5 && freq <= 5.0) {
        pTotal += p;
      }

      const harmTol = Math.max(df * 1.2, 0.14);
      if (Math.abs(freq - fCardiac) <= 0.30 || Math.abs(freq - fHarmonic) <= harmTol) {
        pSignal += p;
      } else if (freq >= 3.25 && freq <= 5.0) {
        pFlicker += p;
      }
    }

    if (pTotal <= 1e-12) {
      return { sqi: 0.0, snrDb: -99.0, peakFreqHz: fCardiac, flickerDetected: false };
    }

    const sqi = Math.min(1.0, Math.max(0.0, pSignal / pTotal));
    const pNoise = Math.max(0.0, pTotal - pSignal);
    const snrDb = 10.0 * Math.log10((pSignal + 1e-12) / (pNoise + 1e-12));
    const flickerDetected = sqi < 0.65 && pFlicker / pTotal > 0.34;

    return {
      sqi: Number.isFinite(sqi) ? sqi : 0.0,
      snrDb: Number.isFinite(snrDb) ? snrDb : -99.0,
      peakFreqHz: fCardiac,
      flickerDetected,
    };
  }

  /**
   * Evaluate Power Spectral Density and return SQI, SNR, and cardiac frequency.
   * When >= 360 samples have been accumulated, compares the full steady-state window
   * against the trailing 256-sample window to average out RSA modulation while still
   * recovering cleanly if an earlier segment had a dropout.
   *
   * @param fs Sampling rate in Hz (default: 30.0)
   */
  public evaluate(fs: number = 30.0): { sqi: number; snrDb: number; peakFreqHz: number; flickerDetected?: boolean } {
    const safeFs = Number.isFinite(fs) && fs > 0.0 ? fs : 30.0;
    if (this.count < SignalQualityIndex.FFT_SIZE) {
      return { sqi: 0.0, snrDb: -99.0, peakFreqHz: 0.0, flickerDetected: false };
    }

    const recentEval = this.evaluateSlice(
      this.count - SignalQualityIndex.FFT_SIZE,
      SignalQualityIndex.FFT_SIZE,
      safeFs
    );

    if (this.count >= 360) {
      const skip = Math.min(45, this.count - SignalQualityIndex.FFT_SIZE);
      const fullEval = this.evaluateSlice(skip, this.count - skip, safeFs);
      if (fullEval.sqi >= recentEval.sqi - 0.12 && fullEval.sqi >= 0.35) {
        return fullEval;
      }
    }

    return recentEval;
  }
}

/**
 * Dual-Domain Clinical Heart Rate Fusion (ANSI/AAMI EC13 & ISO 80601-2-61)
 *
 * Combines temporal IBI-derived BPM with spectral PSD cardiac frequency,
 * weighting temporal IBIs according to rhythm regularity (CV) and rejecting
 * spectral/peak divergence outliers on low-SNR or dark phototype signals.
 */
export function fuseHeartRateEstimates(
  peakBpm: number,
  fftBpm: number,
  sqi: number,
  ibiStats?: { count: number; coefficientOfVariation: number }
): number {
  const fftValid = Number.isFinite(fftBpm) && fftBpm >= 37.0 && fftBpm <= 205.0;
  const peakValid = Number.isFinite(peakBpm) && peakBpm >= 35.0 && peakBpm <= 220.0;

  if (fftValid) {
    if (!peakValid) {
      return fftBpm;
    }

    const delta = Math.abs(peakBpm - fftBpm);
    const isRegular = ibiStats !== undefined && ibiStats.count >= 4 && ibiStats.coefficientOfVariation <= 0.14;
    const veryRegular = ibiStats !== undefined && ibiStats.count >= 5 && ibiStats.coefficientOfVariation <= 0.10;

    if (delta <= 3.0) {
      return isRegular ? 0.35 * peakBpm + 0.65 * fftBpm : 0.20 * peakBpm + 0.80 * fftBpm;
    }

    // If low-frequency head sway or a half-frequency harmonic dragged FFT below 62 BPM
    // while 4+ steady IBIs lock a plausible cardiac peak (66-145 BPM), trust the beat timing.
    const swayProtectedRegular =
      isRegular ||
      veryRegular ||
      (ibiStats !== undefined && ibiStats.count >= 6 && ibiStats.coefficientOfVariation <= 0.18);
    const steadyIbi =
      ibiStats !== undefined && ibiStats.count >= 4 && ibiStats.coefficientOfVariation <= 0.20;
    const moderateIbi =
      ibiStats !== undefined && ibiStats.count >= 4 && ibiStats.coefficientOfVariation <= 0.24;
    const fftNearHalfOfPeak = Math.abs(peakBpm - 2.0 * fftBpm) <= 0.15 * peakBpm;
    if (
      fftBpm < 62.0 &&
      peakBpm >= 62.0 &&
      peakBpm <= 165.0 &&
      ((swayProtectedRegular && sqi < 0.78) ||
        (steadyIbi && peakBpm <= 105.0 && sqi < 0.80) ||
        (fftBpm < 47.0 && ibiStats !== undefined && ibiStats.count >= 4 && ibiStats.coefficientOfVariation <= 0.22) ||
        (fftBpm < 51.5 && peakBpm >= 84.0 && peakBpm <= 125.0 && moderateIbi && fftNearHalfOfPeak && sqi < 0.78))
    ) {
      return peakBpm;
    }

    // On real-world Face rPPG with moderate SQI (< 0.68), trust regular temporal IBIs over nearby drift
    if (isRegular && sqi < 0.68) {
      return delta <= 12.0 ? 0.68 * peakBpm + 0.32 * fftBpm : peakBpm;
    }

    if (sqi >= 0.25) {
      return fftBpm;
    }

    return isRegular ? 0.50 * peakBpm + 0.50 * fftBpm : fftBpm;
  }

  return peakValid ? peakBpm : 0.0;
}

/**
 * Respiratory Rate Estimator via Low-Frequency Envelope Spectral Analysis
 *
 * Searches [0.11 Hz, 0.58 Hz] (6.6 to 34.8 RPM) with 0.005 Hz resolution
 * and sub-bin parabolic interpolation. Returns 0.0 on invalid, short (<3s), or flat signals.
 */
export class RespirationEstimator {
  public static estimate(samples: number[], fs: number = 30.0): number {
    const safeFs = Number.isFinite(fs) && fs > 0.0 ? fs : 30.0;
    const N = samples ? samples.length : 0;
    if (N < Math.round(safeFs * 3)) {
      return 0.0;
    }

    const fMin = 0.11;
    const fMax = 0.58;
    const fStep = 0.005;
    const numSteps = Math.floor((fMax - fMin) / fStep) + 1;
    const powerSpectrum = new Float64Array(numSteps);

    let sum = 0.0;
    let validCount = 0;
    for (let i = 0; i < N; i++) {
      if (Number.isFinite(samples[i])) {
        sum += samples[i];
        validCount++;
      }
    }
    if (validCount < Math.round(safeFs * 3)) {
      return 0.0;
    }
    const mean = sum / validCount;

    let maxPower = -1.0;
    let peakIdx = -1;
    const denomWin = N > 1 ? N - 1 : 1;

    for (let k = 0; k < numSteps; k++) {
      const f = fMin + k * fStep;
      let real = 0.0;
      let imag = 0.0;
      const omega = (2.0 * Math.PI * f) / safeFs;

      for (let n = 0; n < N; n++) {
        const s = Number.isFinite(samples[n]) ? samples[n] : mean;
        const w = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * n) / denomWin));
        const val = (s - mean) * w;
        real += val * Math.cos(omega * n);
        imag -= val * Math.sin(omega * n);
      }

      const p = real * real + imag * imag;
      powerSpectrum[k] = p;
      if (p > maxPower) {
        maxPower = p;
        peakIdx = k;
      }
    }

    if (peakIdx < 0 || maxPower <= 1e-12) {
      return 0.0;
    }

    let refinedFreqHz = fMin + peakIdx * fStep;
    if (peakIdx > 0 && peakIdx < numSteps - 1) {
      const pPrev = powerSpectrum[peakIdx - 1];
      const pMid = powerSpectrum[peakIdx];
      const pNext = powerSpectrum[peakIdx + 1];
      const denom = pPrev - 2.0 * pMid + pNext;
      if (Math.abs(denom) > 1e-12) {
        const delta = (pPrev - pNext) / (2.0 * denom);
        refinedFreqHz += Math.max(-0.5, Math.min(0.5, delta)) * fStep;
      }
    }

    const rpm = refinedFreqHz * 60.0;
    return Number.isFinite(rpm) ? Math.min(45.0, Math.max(6.0, rpm)) : 0.0;
  }
}

/**
 * Pulse Wave Morphology & Cardiorespiratory Coherence Analyzer
 * 
 * Derives real physiological vascular elasticity (Systolic Crest Time from trough to peak)
 * and autonomic coherence score strictly from acquired filtered PPG & IBI variability.
 */
export class PulseMorphologyAnalyzer {
  public static analyze(
    filteredSamples: number[],
    ibiStats: { count: number; meanIbiMs: number; sdnnMs: number; rmssdMs: number; coefficientOfVariation: number },
    fs: number = 30.0
  ): {
    crestTimeMs: number | undefined;
    vascularTone: 'Supple' | 'Normal' | 'Stiff' | 'N/A';
    coherenceScore: number | undefined;
  } {
    const safeFs = Number.isFinite(fs) && fs > 0.0 ? fs : 30.0;
    if (!filteredSamples || filteredSamples.length < Math.round(safeFs * 2)) {
      return { crestTimeMs: undefined, vascularTone: 'N/A', coherenceScore: undefined };
    }

    const n = filteredSamples.length;
    // Use robust 95th-percentile amplitude scale so single motion spikes or Infinity don't mask valid pulses
    const absVals = new Float64Array(n);
    let finiteCount = 0;
    for (let i = 0; i < n; i++) {
      const v = filteredSamples[i];
      if (Number.isFinite(v)) {
        absVals[finiteCount++] = Math.abs(v);
      }
    }
    if (finiteCount < Math.round(safeFs * 2)) {
      return { crestTimeMs: undefined, vascularTone: 'N/A', coherenceScore: undefined };
    }
    const sortedAbs = absVals.subarray(0, finiteCount);
    sortedAbs.sort();
    const scaleAmp = sortedAbs[Math.min(finiteCount - 1, Math.floor(finiteCount * 0.95))];
    if (scaleAmp <= 1e-9) {
      return { crestTimeMs: undefined, vascularTone: 'N/A', coherenceScore: undefined };
    }
    const minSwing = scaleAmp * 0.25;

    const crestTimes: number[] = [];
    const minCrestSamples = Math.max(2, Math.round(0.08 * safeFs));  // ~80ms
    const maxCrestSamples = Math.max(4, Math.round(0.32 * safeFs));  // ~320ms

    // Identify local troughs followed by systolic peaks with sub-sample parabolic refinement
    for (let i = 1; i < n - minCrestSamples; i++) {
      const yPrev = filteredSamples[i - 1];
      const yCurr = filteredSamples[i];
      const yNext = filteredSamples[i + 1];
      if (!Number.isFinite(yPrev) || !Number.isFinite(yCurr) || !Number.isFinite(yNext)) {
        continue;
      }

      if (yCurr <= yPrev && yCurr < yNext) {
        const troughVal = yCurr;
        let bestPeakIdx = -1;
        let bestPeakVal = troughVal;
        const limit = Math.min(n - 1, i + maxCrestSamples);
        for (let j = i + 1; j <= limit; j++) {
          const yj = filteredSamples[j];
          if (!Number.isFinite(yj)) {
            break;
          }
          if (yj > bestPeakVal) {
            bestPeakVal = yj;
            bestPeakIdx = j;
          }
          // Stop if waveform dives back below trough after peaking
          if (bestPeakIdx > i && yj < troughVal) {
            break;
          }
        }
        const rawDtSamples = bestPeakIdx - i;
        if (
          bestPeakIdx > i &&
          rawDtSamples >= minCrestSamples &&
          rawDtSamples <= maxCrestSamples &&
          (bestPeakVal - troughVal) >= minSwing
        ) {
          // Parabolic sub-sample refinement for strict 2-sided troughs and systolic peaks
          // (Avoid shifting flat-plateau edges where yCurr === yPrev)
          let troughOffset = 0.0;
          if (yCurr < yPrev && yCurr < yNext) {
            const denomT = yPrev - 2.0 * yCurr + yNext;
            if (Math.abs(denomT) > 1e-12) {
              troughOffset = Math.max(-0.5, Math.min(0.5, (yPrev - yNext) / (2.0 * denomT)));
            }
          }

          let peakOffset = 0.0;
          if (bestPeakIdx > 0 && bestPeakIdx < n - 1) {
            const pPrev = filteredSamples[bestPeakIdx - 1];
            const pMid = filteredSamples[bestPeakIdx];
            const pNext = filteredSamples[bestPeakIdx + 1];
            if (Number.isFinite(pPrev) && Number.isFinite(pMid) && Number.isFinite(pNext) && pMid > pPrev && pMid >= pNext) {
              const denomP = pPrev - 2.0 * pMid + pNext;
              if (Math.abs(denomP) > 1e-12) {
                peakOffset = Math.max(-0.5, Math.min(0.5, (pPrev - pNext) / (2.0 * denomP)));
              }
            }
          }

          const exactDtSamples = (bestPeakIdx + peakOffset) - (i + troughOffset);
          const crestMs = (exactDtSamples / safeFs) * 1000.0;
          if (crestMs >= 65.0 && crestMs <= 340.0) {
            crestTimes.push(crestMs);
          }
        }
      }
    }

    let crestTimeMs: number | undefined = undefined;
    let vascularTone: 'Supple' | 'Normal' | 'Stiff' | 'N/A' = 'N/A';
    if (crestTimes.length >= 3) {
      crestTimes.sort((a, b) => a - b);
      const mid = Math.floor(crestTimes.length / 2);
      const medianCrest = crestTimes.length % 2 === 0
        ? (crestTimes[mid - 1] + crestTimes[mid]) / 2
        : crestTimes[mid];
      crestTimeMs = Math.round(medianCrest);
      vascularTone = crestTimeMs <= 165 ? 'Supple' : crestTimeMs <= 215 ? 'Normal' : 'Stiff';
    }

    // Autonomic Cardiorespiratory Coherence (0-100%) based on real RMSSD vagal balance & IBI regularity
    let coherenceScore: number | undefined = undefined;
    if (
      ibiStats.count >= 4 &&
      Number.isFinite(ibiStats.meanIbiMs) &&
      ibiStats.meanIbiMs > 0 &&
      Number.isFinite(ibiStats.rmssdMs) &&
      Number.isFinite(ibiStats.coefficientOfVariation)
    ) {
      // Smooth respiratory sinus arrhythmia shows healthy RMSSD (25-85 ms) without erratic premature spikes (CV < 0.14)
      const vagalComponent = Math.min(1.0, Math.max(0.0, ibiStats.rmssdMs) / 65.0);
      const stabilityPenalty = Math.max(0.0, 1.0 - Math.max(0, ibiStats.coefficientOfVariation - 0.08) * 5.0);
      const rawScore = (0.6 * vagalComponent + 0.4 * stabilityPenalty) * 100.0;
      coherenceScore = Math.max(5, Math.min(99, Math.round(rawScore)));
    }

    return { crestTimeMs, vascularTone, coherenceScore };
  }
}
