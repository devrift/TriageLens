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
  isNativeAndroid: boolean;
  canInstallUnknownApps: boolean;
}

declare global {
  interface Window {
    AndroidAppUpdater?: {
      canRequestPackageInstalls: () => boolean;
      openUnknownSourcesSettings: () => void;
      getAppVersionInfo: () => string;
      fetchRemoteVersionManifest?: (manifestUrl: string) => string;
      downloadAndInstallApk: (apkUrl: string) => void;
    };
  }
}

export class UpdateService {
  private static readonly REMOTE_MANIFEST_URL = 'https://tagemeds.vercel.app/version.json';
  private static readonly LOCAL_MANIFEST_URL = '/version.json';
  private static readonly DEFAULT_APK_URL = 'https://tagemeds.vercel.app/triage-lens.apk';
  private static currentVersion = '1.1.2';
  private static currentVersionCode = 5;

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
        return {
          versionName: parsed.versionName || this.currentVersion,
          versionCode: parsed.versionCode || this.currentVersionCode,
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

  private static async fetchManifestWithNativeFallback(url: string): Promise<AppVersionManifest> {
    try {
      const response = await fetch(url, {
        cache: 'no-store',
        headers: { Accept: 'application/json' },
      });
      if (response.ok) {
        return (await response.json()) as AppVersionManifest;
      }
    } catch {
      // Fall through to native Java bridge fetch (ignores WebView CORS if blocked)
    }

    if (typeof window !== 'undefined' && window.AndroidAppUpdater?.fetchRemoteVersionManifest) {
      const rawJson = window.AndroidAppUpdater.fetchRemoteVersionManifest(url);
      if (rawJson && rawJson.trim().startsWith('{')) {
        return JSON.parse(rawJson) as AppVersionManifest;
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
      };
    }
  }

  public static startUpdate(apkUrl: string): void {
    let resolvedUrl = apkUrl || this.DEFAULT_APK_URL;
    if (resolvedUrl.startsWith('/')) {
      const origin = this.isNativeAndroid()
        ? 'https://tagemeds.vercel.app'
        : (typeof window !== 'undefined' ? window.location.origin : 'https://tagemeds.vercel.app');
      resolvedUrl = origin + resolvedUrl;
    }

    if (this.isNativeAndroid() && window.AndroidAppUpdater) {
      window.AndroidAppUpdater.downloadAndInstallApk(resolvedUrl);
    } else {
      const link = document.createElement('a');
      link.href = resolvedUrl;
      link.download = 'triage-lens.apk';
      link.target = '_blank';
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    }
  }

  private static compareSemver(vA: string, vB: string): number {
    const cleanA = vA.replace(/[^0-9.]/g, '').split('.').map(n => parseInt(n, 10) || 0);
    const cleanB = vB.replace(/[^0-9.]/g, '').split('.').map(n => parseInt(n, 10) || 0);

    const length = Math.max(cleanA.length, cleanB.length);
    for (let i = 0; i < length; i++) {
      const a = cleanA[i] || 0;
      const b = cleanB[i] || 0;
      if (a > b) return 1;
      if (a < b) return -1;
    }
    return 0;
  }
}
