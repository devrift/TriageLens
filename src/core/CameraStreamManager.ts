/**
 * TriageLens CameraStreamManager
 * 
 * Hardware video stream lifecycle, mobile camera constraints, and torch control.
 * Strictly typed error handling for permissions and device availability.
 * Race-safe async stream acquisition and mode switching.
 */

import { CameraStreamError } from '../types/triage';

export interface CameraDiagnostics {
  active: boolean;
  facingMode: 'user' | 'environment' | null;
  width: number;
  height: number;
  frameRate: number;
  torchSupported: boolean;
  torchOn: boolean;
}

export class CameraStreamManager {
  private currentStream: MediaStream | null = null;
  private attachedVideoEl: HTMLVideoElement | null = null;
  private isTorchActive: boolean = false;
  private torchSupported: boolean = false;
  private activeRequestId: number = 0;
  private inFlightAcquire: Promise<MediaStream> | null = null;
  private inFlightMeta: {
    facingMode: 'user' | 'environment';
    width: number;
    height: number;
    videoEl: HTMLVideoElement;
    requestId: number;
  } | null = null;
  private activeFacingMode: 'user' | 'environment' | null = null;
  private activeResolution: { width: number; height: number } | null = null;

  /**
   * Start front-facing camera stream optimized for facial rPPG telemetry.
   */
  public async startFaceStream(
    videoEl: HTMLVideoElement,
    resolution: { width: number; height: number } = { width: 640, height: 480 }
  ): Promise<MediaStream> {
    const existingTrack = this.currentStream?.getVideoTracks()[0];
    if (
      this.currentStream &&
      this.currentStream.active &&
      existingTrack &&
      existingTrack.readyState !== 'ended' &&
      this.activeFacingMode === 'user' &&
      this.attachedVideoEl === videoEl &&
      this.activeResolution?.width === resolution.width &&
      this.activeResolution?.height === resolution.height
    ) {
      return this.currentStream;
    }

    const constraints: MediaStreamConstraints = {
      audio: false,
      video: {
        facingMode: 'user',
        width: { ideal: resolution.width },
        height: { ideal: resolution.height },
        frameRate: { ideal: 30 },
      },
    };

    return this.acquireStream(videoEl, constraints, false, 'user', resolution);
  }

  /**
   * Start rear-facing camera stream optimized for finger-contact PPG transillumination.
   */
  public async startFingerStream(
    videoEl: HTMLVideoElement,
    resolution: { width: number; height: number } = { width: 320, height: 240 }
  ): Promise<MediaStream> {
    const existingTrack = this.currentStream?.getVideoTracks()[0];
    if (
      this.currentStream &&
      this.currentStream.active &&
      existingTrack &&
      existingTrack.readyState !== 'ended' &&
      this.activeFacingMode === 'environment' &&
      this.attachedVideoEl === videoEl &&
      this.activeResolution?.width === resolution.width &&
      this.activeResolution?.height === resolution.height
    ) {
      return this.currentStream;
    }

    const constraints: MediaStreamConstraints = {
      audio: false,
      video: {
        facingMode: 'environment',
        width: { ideal: resolution.width },
        height: { ideal: resolution.height },
        frameRate: { ideal: 30 },
      },
    };

    return this.acquireStream(videoEl, constraints, true, 'environment', resolution);
  }

  /**
   * Acquire stream via getUserMedia and attach to video element in a race-safe manner.
   */
  private async acquireStream(
    videoEl: HTMLVideoElement,
    constraints: MediaStreamConstraints,
    attemptTorch: boolean,
    facingMode: 'user' | 'environment',
    resolution: { width: number; height: number }
  ): Promise<MediaStream> {
    // Coalesce only when an identical active request is already in flight
    if (
      this.inFlightAcquire &&
      this.inFlightMeta &&
      this.inFlightMeta.requestId === this.activeRequestId &&
      this.inFlightMeta.facingMode === facingMode &&
      this.inFlightMeta.width === resolution.width &&
      this.inFlightMeta.height === resolution.height &&
      this.inFlightMeta.videoEl === videoEl
    ) {
      return this.inFlightAcquire;
    }

    const requestId = ++this.activeRequestId;
    const meta = {
      facingMode,
      width: resolution.width,
      height: resolution.height,
      videoEl,
      requestId,
    };
    this.inFlightMeta = meta;

    const acquirePromise: Promise<MediaStream> = (async (): Promise<MediaStream> => {
      // Release previous stream WITHOUT bumping activeRequestId so we don't invalidate ourselves
      this.releaseActiveStream(videoEl);

      if (typeof navigator === 'undefined' || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new CameraStreamError('CAMERA_NOT_FOUND', 'MediaDevices API is not supported in this runtime environment.');
      }

      let stream: MediaStream;
      try {
        stream = await this.getUserMediaWithFallback(constraints, facingMode, resolution, requestId);
      } catch (err: any) {
        // If superseded by a newer stream request, hand off cleanly without throwing a race crash
        if (requestId !== this.activeRequestId) {
          if (this.inFlightAcquire && this.inFlightMeta && this.inFlightMeta.requestId !== requestId) {
            return this.inFlightAcquire;
          }
          if (this.currentStream && this.currentStream.active) {
            return this.currentStream;
          }
        }
        if (err instanceof CameraStreamError) {
          throw err;
        }
        if (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError' || err?.name === 'SecurityError') {
          throw new CameraStreamError('CAMERA_PERMISSION_DENIED', 'Camera access was denied by the user or security policy.');
        } else if (err?.name === 'NotFoundError' || err?.name === 'DevicesNotFoundError') {
          throw new CameraStreamError('CAMERA_NOT_FOUND', 'Requested camera device was not found on this hardware.');
        }
        throw new CameraStreamError('CAMERA_ERROR', err?.message || 'Failed to acquire camera stream.');
      }

      // Race condition check: if a newer request or stopStream() superseded us,
      // dispose this obsolete stream cleanly without throwing or mutating state.
      if (requestId !== this.activeRequestId) {
        this.disposeStreamTracks(stream);
        if (this.inFlightAcquire && this.inFlightMeta && this.inFlightMeta.requestId !== requestId) {
          return this.inFlightAcquire;
        }
        if (this.currentStream && this.currentStream.active) {
          return this.currentStream;
        }
        return stream;
      }

      let videoTrack = stream.getVideoTracks()[0];
      if (!videoTrack) {
        this.disposeStreamTracks(stream);
        throw new CameraStreamError('CAMERA_NOT_FOUND', 'MediaStream contains no video tracks.');
      }

      let caps = typeof videoTrack.getCapabilities === 'function'
        ? (videoTrack.getCapabilities() as any)
        : null;
      this.torchSupported = Boolean(caps && caps.torch);

      // Multi-camera rear lens guard: if finger mode landed on a rear macro/ultrawide lens
      // without torch while another rear camera exists, probe the main rear camera once.
      if (attemptTorch && !this.torchSupported && requestId === this.activeRequestId) {
        const betterRear = await this.tryUpgradeToMainRearWithTorch(stream, videoTrack, resolution, requestId);
        if (requestId !== this.activeRequestId) {
          this.disposeStreamTracks(betterRear ?? stream);
          if (this.inFlightAcquire && this.inFlightMeta && this.inFlightMeta.requestId !== requestId) {
            return this.inFlightAcquire;
          }
          if (this.currentStream && this.currentStream.active) {
            return this.currentStream;
          }
          return betterRear ?? stream;
        }
        if (betterRear) {
          stream = betterRear;
          videoTrack = stream.getVideoTracks()[0];
          caps = videoTrack && typeof videoTrack.getCapabilities === 'function'
            ? (videoTrack.getCapabilities() as any)
            : null;
          this.torchSupported = Boolean(caps && caps.torch);
        }
      }

      if (!videoTrack || videoTrack.readyState === 'ended') {
        this.disposeStreamTracks(stream);
        throw new CameraStreamError('CAMERA_ERROR', 'Camera track ended before stream startup completed.');
      }

      if (attemptTorch) {
        await this.applyTorchSafely(videoTrack);
        await this.applyFingerExposureControl(videoTrack, 0.38);
      }

      // Re-check superseding after async torch/exposure constraint calls
      if (requestId !== this.activeRequestId) {
        this.disposeStreamTracks(stream);
        if (this.inFlightAcquire && this.inFlightMeta && this.inFlightMeta.requestId !== requestId) {
          return this.inFlightAcquire;
        }
        if (this.currentStream && this.currentStream.active) {
          return this.currentStream;
        }
        return stream;
      }

      this.currentStream = stream;
      this.attachedVideoEl = videoEl;
      this.activeFacingMode = facingMode;
      this.activeResolution = resolution;

      videoEl.srcObject = stream;
      videoEl.playsInline = true;
      videoEl.muted = true;
      videoEl.autoplay = true;
      if (typeof videoEl.setAttribute === 'function') {
        videoEl.setAttribute('playsinline', '');
        videoEl.setAttribute('muted', '');
        videoEl.setAttribute('autoplay', '');
      }

      try {
        if (typeof videoEl.play === 'function') {
          await Promise.race([
            videoEl.play().catch(() => {}),
            new Promise<void>((resolve) => setTimeout(resolve, 1500)),
          ]);
        }
      } catch {
        // Autoplay can be subject to user gesture policies in some browsers
      }

      // Final check in case stopStream/switch occurred while waiting for videoEl.play()
      if (requestId !== this.activeRequestId) {
        if (this.currentStream === stream) {
          this.releaseActiveStream(videoEl);
        } else {
          this.disposeStreamTracks(stream);
        }
        if (this.inFlightAcquire && this.inFlightMeta && this.inFlightMeta.requestId !== requestId) {
          return this.inFlightAcquire;
        }
        if (this.currentStream && this.currentStream.active) {
          return this.currentStream;
        }
        return stream;
      }

      return stream;
    })();

    this.inFlightAcquire = acquirePromise;
    try {
      return await acquirePromise;
    } finally {
      if (this.inFlightAcquire === acquirePromise) {
        this.inFlightAcquire = null;
        this.inFlightMeta = null;
      }
    }
  }

  private disposeStreamTracks(stream: MediaStream | null | undefined): void {
    if (!stream || typeof stream.getTracks !== 'function') return;
    const tracks = stream.getTracks();
    for (let i = 0; i < tracks.length; i++) {
      const track = tracks[i];
      if (typeof track.applyConstraints === 'function') {
        try {
          track.applyConstraints({ advanced: [{ torch: false } as any] }).catch(() => {});
        } catch {}
      }
      try {
        track.stop();
      } catch {}
    }
  }

  private isPermissionError(err: any): boolean {
    const name = err?.name;
    return name === 'NotAllowedError' || name === 'PermissionDeniedError' || name === 'SecurityError';
  }

  private async getUserMediaWithTimeout(
    constraints: MediaStreamConstraints,
    timeoutMs: number
  ): Promise<MediaStream> {
    let timerId: ReturnType<typeof setTimeout> | null = null;
    let timedOut = false;

    const gumPromise = navigator.mediaDevices.getUserMedia(constraints).then(
      (stream) => {
        if (timedOut) {
          // Prevent background hardware leak if getUserMedia resolved after timeout
          this.disposeStreamTracks(stream);
        }
        return stream;
      }
    );
    // Avoid unhandled rejection if timeout fires first and gumPromise rejects later
    gumPromise.catch(() => {});

    try {
      return await Promise.race([
        gumPromise,
        new Promise<never>((_, reject) => {
          timerId = setTimeout(() => {
            timedOut = true;
            reject(new CameraStreamError('CAMERA_ERROR', 'Camera startup timed out. Check permissions or close other camera apps.'));
          }, timeoutMs);
        }),
      ]);
    } finally {
      if (timerId !== null) {
        clearTimeout(timerId);
      }
    }
  }

  private async enumerateRankedVideoDevices(facingMode: 'user' | 'environment'): Promise<MediaDeviceInfo[]> {
    if (typeof navigator === 'undefined' || !navigator.mediaDevices || typeof navigator.mediaDevices.enumerateDevices !== 'function') {
      return [];
    }
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = devices.filter((d) => d.kind === 'videoinput' && Boolean(d.deviceId));
      if (videoInputs.length === 0) return [];

      const scoreDevice = (d: MediaDeviceInfo): number => {
        const label = (d.label || '').toLowerCase();
        const caps = typeof (d as any).getCapabilities === 'function' ? (d as any).getCapabilities() : null;
        const capFacing = Array.isArray(caps?.facingMode) ? caps.facingMode : [];

        let score = 0;
        if (facingMode === 'environment') {
          if (capFacing.includes('environment')) score += 12;
          if (capFacing.includes('user')) score -= 12;
          if (/back|rear|environment|camera2 0|main/.test(label)) score += 10;
          if (/front|user|face|selfie/.test(label)) score -= 12;
          if (/ultra.?wide|wide.?angle|macro|tele|depth|tof|\bir\b|infrared|virtual|obs/.test(label)) score -= 8;
        } else {
          if (capFacing.includes('user')) score += 12;
          if (capFacing.includes('environment')) score -= 12;
          if (/front|user|face|selfie|webcam|integrated|facetime|hd camera/.test(label)) score += 10;
          if (/back|rear|environment/.test(label)) score -= 12;
          if (/\bir\b|infrared|depth|tof|virtual|obs/.test(label)) score -= 8;
        }
        return score;
      };

      return [...videoInputs].sort((a, b) => scoreDevice(b) - scoreDevice(a));
    } catch {
      return [];
    }
  }

  private async tryUpgradeToMainRearWithTorch(
    currentStream: MediaStream,
    currentTrack: MediaStreamTrack,
    resolution: { width: number; height: number },
    requestId: number
  ): Promise<MediaStream | null> {
    const devices = await this.enumerateRankedVideoDevices('environment');
    if (requestId !== this.activeRequestId || devices.length < 2) {
      return null;
    }

    const currentSettings = typeof currentTrack.getSettings === 'function' ? currentTrack.getSettings() : null;
    const currentDeviceId = currentSettings?.deviceId;
    const rearCandidates = devices.filter((d) => {
      const label = (d.label || '').toLowerCase();
      const isRear = /back|rear|environment|camera2/.test(label);
      const isAux = /ultra.?wide|wide.?angle|macro|tele|depth|tof|\bir\b|infrared/.test(label);
      return isRear && !isAux && d.deviceId !== currentDeviceId;
    });

    if (rearCandidates.length === 0) {
      return null;
    }

    // Stop current rear track before opening alternate rear camera to avoid Android single-ISP conflicts
    this.disposeStreamTracks(currentStream);
    for (let i = 0; i < Math.min(2, rearCandidates.length); i++) {
      if (requestId !== this.activeRequestId) return null;
      try {
        const candidateStream = await this.getUserMediaWithTimeout(
          {
            audio: false,
            video: {
              deviceId: { exact: rearCandidates[i].deviceId },
              width: { ideal: resolution.width },
              height: { ideal: resolution.height },
              frameRate: { ideal: 30 },
            },
          },
          5000
        );
        const candidateTrack = candidateStream.getVideoTracks()[0];
        const caps = candidateTrack && typeof candidateTrack.getCapabilities === 'function'
          ? (candidateTrack.getCapabilities() as any)
          : null;
        if (caps && caps.torch) {
          return candidateStream;
        }
        this.disposeStreamTracks(candidateStream);
      } catch {
        // Continue to next rear candidate
      }
    }

    // Restore original/default rear stream if alternate candidates lacked torch
    if (requestId === this.activeRequestId) {
      if (currentDeviceId) {
        try {
          return await this.getUserMediaWithTimeout(
            {
              audio: false,
              video: {
                deviceId: { exact: currentDeviceId },
                width: { ideal: resolution.width },
                height: { ideal: resolution.height },
              },
            },
            5000
          );
        } catch {}
      }
      try {
        return await this.getUserMediaWithTimeout({ audio: false, video: { facingMode: 'environment' } }, 5000);
      } catch {
        try {
          return await this.getUserMediaWithTimeout({ audio: false, video: true }, 5000);
        } catch {
          return null;
        }
      }
    }
    return null;
  }

  private async getUserMediaWithFallback(
    primaryConstraints: MediaStreamConstraints,
    facingMode: 'user' | 'environment',
    resolution: { width: number; height: number },
    requestId: number
  ): Promise<MediaStream> {
    try {
      return await this.getUserMediaWithTimeout(primaryConstraints, 9000);
    } catch (err: any) {
      if (this.isPermissionError(err) || requestId !== this.activeRequestId) {
        throw err;
      }
      // Retry with relaxed facingMode constraints for compatibility on older Android WebViews
      try {
        return await this.getUserMediaWithTimeout(
          { audio: false, video: { facingMode } },
          6000
        );
      } catch (err2: any) {
        if (this.isPermissionError(err2) || requestId !== this.activeRequestId) {
          throw err2;
        }

        // Camera enumeration fallback for laptops / multi-camera phones when facingMode fails
        const rankedDevices = await this.enumerateRankedVideoDevices(facingMode);
        for (let i = 0; i < Math.min(3, rankedDevices.length); i++) {
          if (requestId !== this.activeRequestId) {
            throw err2;
          }
          const dev = rankedDevices[i];
          try {
            return await this.getUserMediaWithTimeout(
              {
                audio: false,
                video: {
                  deviceId: { exact: dev.deviceId },
                  width: { ideal: resolution.width },
                  height: { ideal: resolution.height },
                },
              },
              5000
            );
          } catch (devErr: any) {
            if (this.isPermissionError(devErr)) throw devErr;
            try {
              return await this.getUserMediaWithTimeout(
                { audio: false, video: { deviceId: { exact: dev.deviceId } } },
                5000
              );
            } catch (devErr2: any) {
              if (this.isPermissionError(devErr2)) throw devErr2;
            }
          }
        }

        if (requestId !== this.activeRequestId) {
          throw err2;
        }
        return await this.getUserMediaWithTimeout({ audio: false, video: true }, 6000);
      }
    }
  }

  /**
   * Inspect track capabilities and engage torch if supported, gracefully handling errors.
   */
  public async applyTorchSafely(videoTrack: MediaStreamTrack, enable: boolean = true): Promise<boolean> {
    if (!videoTrack || videoTrack.readyState === 'ended' || typeof videoTrack.applyConstraints !== 'function') {
      this.torchSupported = false;
      this.isTorchActive = false;
      return false;
    }

    const capabilities = typeof videoTrack.getCapabilities === 'function'
      ? (videoTrack.getCapabilities() as any)
      : null;

    this.torchSupported = Boolean(capabilities && capabilities.torch);
    if (!this.torchSupported) {
      this.isTorchActive = false;
      return false;
    }

    try {
      await videoTrack.applyConstraints({
        advanced: [{ torch: enable } as any],
      });
      this.isTorchActive = enable;
      return true;
    } catch {
      this.isTorchActive = false;
      return false;
    }
  }

  public async setTorch(enable: boolean): Promise<boolean> {
    if (!this.currentStream) return false;
    const track = this.currentStream.getVideoTracks()[0];
    if (!track || track.readyState === 'ended') return false;
    return this.applyTorchSafely(track, enable);
  }

  private snapExposureCompensation(caps: any, desiredEv: number): number | null {
    const exp = caps?.exposureCompensation;
    if (!exp || typeof exp.min !== 'number' || !Number.isFinite(exp.min)) {
      return null;
    }
    const min = exp.min;
    const max = typeof exp.max === 'number' && Number.isFinite(exp.max) ? exp.max : 0;
    if (max < min) return null;

    let clamped = Math.max(min, Math.min(max, desiredEv));
    const step = typeof exp.step === 'number' && Number.isFinite(exp.step) && exp.step > 0 ? exp.step : 0;
    if (step > 0) {
      clamped = min + Math.round((clamped - min) / step) * step;
      clamped = Math.max(min, Math.min(max, Number(clamped.toFixed(4))));
    }
    return clamped;
  }

  /**
   * Lower camera exposure compensation in Finger PPG mode so the rear LED flash
   * does not overexpose tissue into pure clipped white (255, 255, 255).
   */
  public async applyFingerExposureControl(videoTrack: MediaStreamTrack, evNormalized: number = 0.2): Promise<boolean> {
    if (
      !videoTrack ||
      videoTrack.readyState === 'ended' ||
      typeof videoTrack.getCapabilities !== 'function' ||
      typeof videoTrack.applyConstraints !== 'function'
    ) {
      return false;
    }

    try {
      const caps = videoTrack.getCapabilities() as any;
      if (caps && caps.exposureCompensation && typeof caps.exposureCompensation.min === 'number') {
        const min = caps.exposureCompensation.min;
        const max = typeof caps.exposureCompensation.max === 'number' ? caps.exposureCompensation.max : 0;
        const targetEv = min + (max - min) * Math.max(0, Math.min(0.45, evNormalized));
        const clampedEv = this.snapExposureCompensation(caps, Math.min(0, targetEv));
        if (clampedEv === null) return false;
        await videoTrack.applyConstraints({
          advanced: [{ exposureCompensation: clampedEv } as any],
        });
        return true;
      }
      return false;
    } catch {
      return false;
    }
  }

  public async reduceExposureForWhiteout(): Promise<boolean> {
    if (!this.currentStream) return false;
    const track = this.currentStream.getVideoTracks()[0];
    if (!track || track.readyState === 'ended') return false;
    return this.applyFingerExposureControl(track, 0.22);
  }

  public async restoreNeutralExposure(): Promise<boolean> {
    if (!this.currentStream) return false;
    const track = this.currentStream.getVideoTracks()[0];
    if (
      !track ||
      track.readyState === 'ended' ||
      typeof track.getCapabilities !== 'function' ||
      typeof track.applyConstraints !== 'function'
    ) {
      return false;
    }
    try {
      const caps = track.getCapabilities() as any;
      const neutralEv = this.snapExposureCompensation(caps, 0);
      if (neutralEv !== null) {
        await track.applyConstraints({
          advanced: [{ exposureCompensation: neutralEv } as any],
        });
        return true;
      }
      return false;
    } catch {
      return false;
    }
  }

  /**
   * Automatically raise hardware camera exposure compensation in dim lighting when supported.
   * Silently no-ops if hardware or browser does not expose exposureCompensation.
   */
  public async applyLowLightExposureBoost(boostFraction: number = 0.65): Promise<boolean> {
    if (!this.currentStream) return false;
    const track = this.currentStream.getVideoTracks()[0];
    if (
      !track ||
      track.readyState === 'ended' ||
      typeof track.getCapabilities !== 'function' ||
      typeof track.applyConstraints !== 'function'
    ) {
      return false;
    }

    try {
      const caps = track.getCapabilities() as any;
      if (caps && caps.exposureCompensation && typeof caps.exposureCompensation.max === 'number') {
        const max = caps.exposureCompensation.max;
        if (max > 0) {
          const clampedFrac = Math.max(0.1, Math.min(1.0, boostFraction));
          const targetComp = this.snapExposureCompensation(caps, max * clampedFrac);
          if (targetComp === null) return false;
          await track.applyConstraints({
            advanced: [{ exposureCompensation: targetComp } as any],
          });
          return true;
        }
      }
      return false;
    } catch {
      return false;
    }
  }

  /**
   * Closed-loop hardware exposure adjustment for Face rPPG:
   * raises EV incrementally in dim rooms and pulls down overexposed highlights.
   */
  public async adjustAdaptiveExposure(rawLuma: number): Promise<boolean> {
    if (!this.currentStream) return false;
    const track = this.currentStream.getVideoTracks()[0];
    if (
      !track ||
      track.readyState === 'ended' ||
      typeof track.getCapabilities !== 'function' ||
      typeof track.applyConstraints !== 'function'
    ) {
      return false;
    }
    try {
      const caps = track.getCapabilities() as any;
      if (!caps || !caps.exposureCompensation || typeof caps.exposureCompensation.max !== 'number') {
        return false;
      }
      const settings = typeof track.getSettings === 'function' ? (track.getSettings() as any) : {};
      const currentEv = typeof settings?.exposureCompensation === 'number' ? settings.exposureCompensation : 0;
      const maxEv = caps.exposureCompensation.max;
      const minEv = typeof caps.exposureCompensation.min === 'number' ? caps.exposureCompensation.min : 0;

      let desiredEv = currentEv;
      if (rawLuma < 55 && maxEv > 0) {
        desiredEv = Math.min(maxEv, Math.max(currentEv + maxEv * 0.35, maxEv * 0.75));
      } else if (rawLuma < 90 && maxEv > 0) {
        desiredEv = Math.min(maxEv, Math.max(currentEv + maxEv * 0.20, maxEv * 0.45));
      } else if (rawLuma > 225 && minEv < 0) {
        desiredEv = Math.max(minEv, currentEv - Math.abs(minEv) * 0.30);
      } else {
        return false;
      }

      const snapped = this.snapExposureCompensation(caps, desiredEv);
      if (snapped === null || Math.abs(snapped - currentEv) < 0.05) return false;
      await track.applyConstraints({
        advanced: [{ exposureCompensation: snapped } as any],
      });
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Attempt to lock camera auto-exposure & white-balance after calibration settles,
   * preventing continuous AE/AWB hunting from injecting ~0.5-1.2 Hz brightness waves.
   */
  public async stabilizeCameraExposureAndWb(): Promise<boolean> {
    if (!this.currentStream) return false;
    const track = this.currentStream.getVideoTracks()[0];
    if (
      !track ||
      track.readyState === 'ended' ||
      typeof track.getCapabilities !== 'function' ||
      typeof track.applyConstraints !== 'function'
    ) {
      return false;
    }
    try {
      const caps = track.getCapabilities() as any;
      const advanced: Record<string, unknown>[] = [];
      if (Array.isArray(caps?.exposureMode) && caps.exposureMode.includes('manual')) {
        advanced.push({ exposureMode: 'manual' });
      }
      if (Array.isArray(caps?.whiteBalanceMode) && caps.whiteBalanceMode.includes('manual')) {
        advanced.push({ whiteBalanceMode: 'manual' });
      }
      if (advanced.length === 0) return false;
      await track.applyConstraints({ advanced: advanced as any });
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Stop active camera stream, invalidate pending acquisitions, release tracks, and detach video element.
   */
  public stopStream(videoEl?: HTMLVideoElement): void {
    this.activeRequestId++;
    this.releaseActiveStream(videoEl);
  }

  private releaseActiveStream(videoEl?: HTMLVideoElement): void {
    if (this.currentStream) {
      this.disposeStreamTracks(this.currentStream);
      this.currentStream = null;
    }

    if (videoEl) {
      if (typeof videoEl.pause === 'function') {
        try { videoEl.pause(); } catch {}
      }
      videoEl.srcObject = null;
    }

    if (this.attachedVideoEl) {
      if (typeof this.attachedVideoEl.pause === 'function') {
        try { this.attachedVideoEl.pause(); } catch {}
      }
      this.attachedVideoEl.srcObject = null;
      this.attachedVideoEl = null;
    }

    this.isTorchActive = false;
    this.torchSupported = false;
    this.activeFacingMode = null;
    this.activeResolution = null;
  }

  public getDiagnostics(): CameraDiagnostics {
    const track = this.currentStream?.getVideoTracks()[0];
    const settings = track && typeof track.getSettings === 'function' ? track.getSettings() : null;
    const isLive = Boolean(this.currentStream && this.currentStream.active && (!track || track.readyState !== 'ended'));
    return {
      active: isLive,
      facingMode: this.activeFacingMode,
      width: settings?.width ?? this.activeResolution?.width ?? 0,
      height: settings?.height ?? this.activeResolution?.height ?? 0,
      frameRate: Math.round(settings?.frameRate ?? 0),
      torchSupported: this.torchSupported,
      torchOn: this.isTorchActive,
    };
  }

  public getStream(): MediaStream | null {
    return this.currentStream;
  }

  public isTorchOn(): boolean {
    return this.isTorchActive;
  }

  public isTorchSupported(): boolean {
    return this.torchSupported;
  }
}
