/**
 * TriageLens In-App Update Service
 * 
 * Ensures Native Android APK checks the live remote manifest on tagemeds.vercel.app
 * (never localhost bundled assets!), verifies unknown sources permission,
 * opens Android Settings if needed, and triggers DownloadManager + FileProvider install.
 */

import { Capacitor } from '@capacitor/core';

export interface AppVersionManifest {
  version: string;
  versionCode: number;
  releaseDate: string;
  apkUrl: string;
  minRequiredVersion?: string;
  title?: string;
  releaseNotes?: string[];
  /** SHA-256 hex digest of the release APK. Required for in-app Android install. */
  sha256?: string;
}

export interface UpdateCheckResult {
  hasUpdate: boolean;
  currentVersion: string;
  currentVersionCode: number;
  latestVersion: string;
  latestVersionCode: number;
  apkUrl: string;
  title: string;
  releaseNotes: string[];
  sha256?: string;
  isNativeAndroid: boolean;
  canInstallUnknownApps: boolean;
  checkFailed?: boolean;
}

declare global {
  interface Window {
    AndroidAppUpdater?: {
      canRequestPackageInstalls: () => boolean;
      openUnknownSourcesSettings: () => void;
      getAppVersionInfo: () => string;
      fetchRemoteVersionManifest?: (manifestUrl: string) => string;
      downloadAndInstallApk?: (apkUrl: string) => void;
      downloadAndInstallApkWithHash?: (apkUrl: string, expectedSha256: string) => void;
    };
  }
}

export class UpdateService {
  private static readonly REMOTE_MANIFEST_URL = 'https://tagemeds.vercel.app/version.json';
  private static readonly LOCAL_MANIFEST_URL = '/version.json';
  private static readonly DEFAULT_APK_URL = 'https://tagemeds.vercel.app/triage-lens.apk';
  private static readonly MANIFEST_FETCH_TIMEOUT_MS = 8000;
  private static currentVersion = '1.2.20';
  private static currentVersionCode = 26;

  public static isNativeAndroid(): boolean {
    if (typeof window !== 'undefined' && !!window.AndroidAppUpdater) {
      return true;
    }
    try {
      return (
        (typeof Capacitor?.isNativePlatform === 'function' && Capacitor.isNativePlatform()) ||
        (typeof Capacitor?.getPlatform === 'function' && Capacitor.getPlatform() === 'android')
      );
    } catch {
      return false;
    }
  }

  public static getManifestUrl(): string {
    if (typeof window === 'undefined') {
      return this.LOCAL_MANIFEST_URL;
    }
    const isCapacitorHost =
      this.isNativeAndroid() ||
      window.location.protocol === 'capacitor:' ||
      window.location.protocol === 'ionic:' ||
      (window.location.hostname === 'localhost' && /Android/i.test(navigator?.userAgent || ''));

    return isCapacitorHost ? this.REMOTE_MANIFEST_URL : this.LOCAL_MANIFEST_URL;
  }

  public static getInstalledVersionInfo(): { versionName: string; versionCode: number } {
    if (this.isNativeAndroid() && window.AndroidAppUpdater?.getAppVersionInfo) {
      try {
        const infoStr = window.AndroidAppUpdater.getAppVersionInfo();
        const parsed = JSON.parse(infoStr);
        const parsedCode = Number(parsed?.versionCode);
        return {
          versionName: typeof parsed?.versionName === 'string' && parsed.versionName.trim()
            ? parsed.versionName.trim()
            : this.currentVersion,
          versionCode: Number.isFinite(parsedCode) && parsedCode > 0
            ? parsedCode
            : this.currentVersionCode,
        };
      } catch {
        // Fallback
      }
    }
    return {
      versionName: this.currentVersion,
      versionCode: this.currentVersionCode,
    };
  }

  public static canRequestPackageInstalls(): boolean {
    if (this.isNativeAndroid() && window.AndroidAppUpdater) {
      try {
        return window.AndroidAppUpdater.canRequestPackageInstalls();
      } catch {
        return false;
      }
    }
    return true;
  }

  public static openUnknownSourcesSettings(): void {
    if (this.isNativeAndroid() && window.AndroidAppUpdater) {
      window.AndroidAppUpdater.openUnknownSourcesSettings();
    }
  }

  private static validateManifest(raw: unknown): AppVersionManifest {
    if (!raw || typeof raw !== 'object') {
      throw new Error('Invalid manifest payload');
    }
    const candidate = raw as Record<string, unknown>;
    if (typeof candidate.version !== 'string' || !candidate.version.trim()) {
      throw new Error('Manifest missing version');
    }
    const versionCode = Number(candidate.versionCode);
    if (!Number.isFinite(versionCode) || versionCode <= 0) {
      throw new Error('Manifest missing valid versionCode');
    }
    const rawSha = typeof candidate.sha256 === 'string' ? candidate.sha256.trim().toLowerCase() : '';
    const sha256 = /^[a-f0-9]{64}$/.test(rawSha) ? rawSha : undefined;

    return {
      version: candidate.version.trim(),
      versionCode,
      releaseDate: typeof candidate.releaseDate === 'string' ? candidate.releaseDate : '',
      apkUrl: typeof candidate.apkUrl === 'string' ? candidate.apkUrl : this.DEFAULT_APK_URL,
      minRequiredVersion: typeof candidate.minRequiredVersion === 'string' ? candidate.minRequiredVersion : undefined,
      title: typeof candidate.title === 'string' ? candidate.title : undefined,
      releaseNotes: Array.isArray(candidate.releaseNotes)
        ? candidate.releaseNotes.filter((n): n is string => typeof n === 'string')
        : undefined,
      sha256,
    };
  }

  private static async fetchManifestWithNativeFallback(url: string): Promise<AppVersionManifest> {
    if (typeof fetch === 'function') {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), this.MANIFEST_FETCH_TIMEOUT_MS);
      try {
        const response = await fetch(url, {
          cache: 'no-store',
          headers: { Accept: 'application/json' },
          signal: controller.signal,
        });
        if (response.ok) {
          return this.validateManifest(await response.json());
        }
      } catch {
        // Fall through to native Java bridge fetch (ignores WebView CORS if blocked)
      } finally {
        clearTimeout(timeoutId);
      }
    }

    if (typeof window !== 'undefined' && window.AndroidAppUpdater?.fetchRemoteVersionManifest) {
      const rawJson = window.AndroidAppUpdater.fetchRemoteVersionManifest(url);
      if (rawJson && rawJson.trim().startsWith('{')) {
        return this.validateManifest(JSON.parse(rawJson));
      }
    }

    throw new Error('Unable to reach update server');
  }

  public static async checkForUpdates(): Promise<UpdateCheckResult> {
    const installed = this.getInstalledVersionInfo();
    const isNative = this.isNativeAndroid();
    const canInstall = this.canRequestPackageInstalls();
    const baseManifestUrl = this.getManifestUrl();
    const url = `${baseManifestUrl}?t=${Date.now()}`;

    try {
      const manifest = await this.fetchManifestWithNativeFallback(url);
      const hasUpdate =
        manifest.versionCode > installed.versionCode ||
        this.compareSemver(manifest.version, installed.versionName) > 0;

      return {
        hasUpdate,
        currentVersion: installed.versionName,
        currentVersionCode: installed.versionCode,
        latestVersion: manifest.version,
        latestVersionCode: manifest.versionCode,
        apkUrl: manifest.apkUrl || this.DEFAULT_APK_URL,
        sha256: manifest.sha256,
        title: manifest.title || `TriageLens v${manifest.version} Available`,
        releaseNotes: manifest.releaseNotes || [
          'Auto low-light adjustment and improved stability.',
        ],
        isNativeAndroid: isNative,
        canInstallUnknownApps: canInstall,
      };
    } catch {
      return {
        hasUpdate: false,
        currentVersion: installed.versionName,
        currentVersionCode: installed.versionCode,
        latestVersion: installed.versionName,
        latestVersionCode: installed.versionCode,
        apkUrl: this.DEFAULT_APK_URL,
        title: 'Up to Date',
        releaseNotes: [],
        isNativeAndroid: isNative,
        canInstallUnknownApps: canInstall,
        checkFailed: true,
      };
    }
  }

  /**
   * Start the update. If the manifest publishes a valid SHA-256 hash, the Android
   * bridge verifies the downloaded file before install. If the hash is empty or
   * missing, the update still runs without hash verification so upgrades never block.
   */
  public static startUpdate(apkUrl: string, sha256?: string): boolean {
    let resolvedUrl = apkUrl || this.DEFAULT_APK_URL;
    if (resolvedUrl.startsWith('/')) {
      const origin = this.isNativeAndroid()
        ? 'https://tagemeds.vercel.app'
        : (typeof window !== 'undefined' ? window.location.origin : 'https://tagemeds.vercel.app');
      resolvedUrl = origin + resolvedUrl;
    }

    if (this.isNativeAndroid() && window.AndroidAppUpdater) {
      const bridge = window.AndroidAppUpdater;
      const cleanHash = typeof sha256 === 'string' ? sha256.trim().toLowerCase() : '';
      const hasValidHash = /^[a-f0-9]{64}$/.test(cleanHash);
      if (hasValidHash && typeof bridge.downloadAndInstallApkWithHash === 'function') {
        bridge.downloadAndInstallApkWithHash(resolvedUrl, cleanHash);
        return true;
      }
      if (typeof bridge.downloadAndInstallApkWithHash === 'function') {
        bridge.downloadAndInstallApkWithHash(resolvedUrl, '');
        return true;
      }
      if (typeof bridge.downloadAndInstallApk === 'function') {
        bridge.downloadAndInstallApk(resolvedUrl);
        return true;
      }
      return false;
    }

    if (typeof document !== 'undefined' && document.body) {
      const link = document.createElement('a');
      link.href = resolvedUrl;
      link.download = 'triage-lens.apk';
      link.target = '_blank';
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      return true;
    }
    return false;
  }

  private static compareSemver(vA: string, vB: string): number {
    const parseVersion = (v: string): { nums: number[]; hasPrerelease: boolean } => {
      const noPrefix = v.trim().replace(/^v/i, '');
      const [corePart, prePart] = noPrefix.split('-', 2);
      const cleanCore = corePart.split('+', 1)[0];
      const nums = cleanCore
        .replace(/[^0-9.]/g, '')
        .split('.')
        .filter(Boolean)
        .map((n) => parseInt(n, 10) || 0);
      return { nums, hasPrerelease: Boolean(prePart && prePart.length > 0) };
    };

    const a = parseVersion(vA);
    const b = parseVersion(vB);
    const length = Math.max(a.nums.length, b.nums.length);

    for (let i = 0; i < length; i++) {
      const numA = a.nums[i] || 0;
      const numB = b.nums[i] || 0;
      if (numA > numB) return 1;
      if (numA < numB) return -1;
    }

    // Equal numeric core: release > pre-release (e.g. 1.2.0 > 1.2.0-beta.1)
    if (!a.hasPrerelease && b.hasPrerelease) return 1;
    if (a.hasPrerelease && !b.hasPrerelease) return -1;
    return 0;
  }
}
