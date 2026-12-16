import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { UpdateService, AppVersionManifest } from '../updateService';

describe('UpdateService: In-App Update Engine', () => {
  const originalWindow = globalThis.window;

  beforeEach(() => {
    vi.restoreAllMocks();
    delete (globalThis as any).window;
  });

  afterEach(() => {
    if (originalWindow !== undefined) {
      (globalThis as any).window = originalWindow;
    } else {
      delete (globalThis as any).window;
    }
  });

  it('correctly reports installed version fallback when native bridge is absent', () => {
    const info = UpdateService.getInstalledVersionInfo();
    expect(info.versionName).toBe('1.2.14');
    expect(info.versionCode).toBe(20);
  });

  it('canRequestPackageInstalls defaults to true on web/browser environments', () => {
    const canInstall = UpdateService.canRequestPackageInstalls();
    expect(canInstall).toBe(true);
  });

  it('reads native bridge version info, manifest URL, and permissions when AndroidAppUpdater is present', () => {
    (globalThis as any).window = {
      location: { protocol: 'http:', hostname: 'localhost', origin: 'http://localhost' },
      AndroidAppUpdater: {
        canRequestPackageInstalls: vi.fn(() => false),
        openUnknownSourcesSettings: vi.fn(),
        getAppVersionInfo: vi.fn(() => JSON.stringify({ versionName: '1.0.0', versionCode: 1 })),
        downloadAndInstallApkWithHash: vi.fn(),
      },
    };

    expect(UpdateService.canRequestPackageInstalls()).toBe(false);
    expect(UpdateService.getManifestUrl()).toBe('https://tagemeds.vercel.app/version.json');
    expect(UpdateService.getInstalledVersionInfo()).toEqual({
      versionName: '1.0.0',
      versionCode: 1,
    });

    UpdateService.openUnknownSourcesSettings();
    expect((window as any).AndroidAppUpdater.openUnknownSourcesSettings).toHaveBeenCalledTimes(1);

    // Empty hash must NOT block the in-app native install (unverified path)
    const startedWithoutHash = UpdateService.startUpdate('/triage-lens.apk');
    expect(startedWithoutHash).toBe(true);
    expect((window as any).AndroidAppUpdater.downloadAndInstallApkWithHash).toHaveBeenCalledWith(
      'https://tagemeds.vercel.app/triage-lens.apk',
      ''
    );

    // Valid hash starts the verified download
    const hash = 'a'.repeat(64);
    const started = UpdateService.startUpdate('/triage-lens.apk', hash);
    expect(started).toBe(true);
    expect((window as any).AndroidAppUpdater.downloadAndInstallApkWithHash).toHaveBeenCalledWith(
      'https://tagemeds.vercel.app/triage-lens.apk',
      hash
    );
  });

  it('falls back to legacy bridge method when only downloadAndInstallApk exists', () => {
    (globalThis as any).window = {
      location: { protocol: 'http:', hostname: 'localhost', origin: 'http://localhost' },
      AndroidAppUpdater: {
        canRequestPackageInstalls: vi.fn(() => true),
        openUnknownSourcesSettings: vi.fn(),
        getAppVersionInfo: vi.fn(() => JSON.stringify({ versionName: '1.0.0', versionCode: 1 })),
        downloadAndInstallApk: vi.fn(),
      },
    };

    const started = UpdateService.startUpdate('/triage-lens.apk');
    expect(started).toBe(true);
    expect((window as any).AndroidAppUpdater.downloadAndInstallApk).toHaveBeenCalledWith(
      'https://tagemeds.vercel.app/triage-lens.apk'
    );
  });

  it('checkForUpdates detects newer version from remote manifest', async () => {
    const mockManifest: AppVersionManifest = {
      version: '1.3.0',
      versionCode: 9,
      releaseDate: '2026-12-15',
      apkUrl: 'https://tagemeds.vercel.app/triage-lens.apk',
      title: 'TriageLens v1.3.0 Available',
      releaseNotes: ['Unknown sources permission update handler', 'Auto low-light boost'],
    };

    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => mockManifest,
    });

    const result = await UpdateService.checkForUpdates();
    expect(result.hasUpdate).toBe(true);
    expect(result.latestVersion).toBe('1.3.0');
    expect(result.latestVersionCode).toBe(9);
    expect(result.releaseNotes.length).toBe(2);
  });

  it('falls back to native AndroidAppUpdater.fetchRemoteVersionManifest when WebView fetch fails', async () => {
    const mockManifest: AppVersionManifest = {
      version: '1.1.0',
      versionCode: 3,
      releaseDate: '2026-12-13',
      apkUrl: 'https://tagemeds.vercel.app/triage-lens.apk',
      title: 'TriageLens v1.1.0 Available',
      releaseNotes: ['Auto low-light compensation'],
    };

    (globalThis as any).window = {
      location: { protocol: 'http:', hostname: 'localhost', origin: 'http://localhost' },
      AndroidAppUpdater: {
        canRequestPackageInstalls: vi.fn(() => true),
        openUnknownSourcesSettings: vi.fn(),
        getAppVersionInfo: vi.fn(() => JSON.stringify({ versionName: '1.0.0', versionCode: 1 })),
        fetchRemoteVersionManifest: vi.fn(() => JSON.stringify(mockManifest)),
        downloadAndInstallApk: vi.fn(),
      },
    };

    globalThis.fetch = vi.fn().mockRejectedValue(new Error('CORS blocked'));

    const result = await UpdateService.checkForUpdates();
    expect(result.hasUpdate).toBe(true);
    expect(result.latestVersion).toBe('1.1.0');
    expect((window as any).AndroidAppUpdater.fetchRemoteVersionManifest).toHaveBeenCalledTimes(1);
  });

  it('checkForUpdates reports hasUpdate: false when client is at or ahead of remote manifest', async () => {
    const mockManifest: AppVersionManifest = {
      version: '1.1.0',
      versionCode: 3,
      releaseDate: '2026-12-13',
      apkUrl: 'https://tagemeds.vercel.app/triage-lens.apk',
      title: 'TriageLens Up to Date',
      releaseNotes: [],
    };

    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => mockManifest,
    });

    const result = await UpdateService.checkForUpdates();
    expect(result.hasUpdate).toBe(false);
  });

  it('handles pre-release semver comparison accurately (1.2.0 > 1.2.0-beta.1)', async () => {
    (globalThis as any).window = {
      location: { protocol: 'http:', hostname: 'localhost', origin: 'http://localhost' },
      AndroidAppUpdater: {
        canRequestPackageInstalls: vi.fn(() => true),
        openUnknownSourcesSettings: vi.fn(),
        getAppVersionInfo: vi.fn(() => JSON.stringify({ versionName: '1.2.0-beta.1', versionCode: 6 })),
        downloadAndInstallApk: vi.fn(),
      },
    };

    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({
        version: '1.2.0',
        versionCode: 6,
        releaseDate: '2026-12-15',
        apkUrl: 'https://tagemeds.vercel.app/triage-lens.apk',
      }),
    });

    const releaseCheck = await UpdateService.checkForUpdates();
    expect(releaseCheck.hasUpdate).toBe(true);

    // Reverse: installed 1.2.0, remote 1.2.0-beta.1 -> should NOT prompt downgrade
    (window as any).AndroidAppUpdater.getAppVersionInfo = vi.fn(() =>
      JSON.stringify({ versionName: '1.2.0', versionCode: 6 })
    );
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({
        version: '1.2.0-beta.1',
        versionCode: 6,
        releaseDate: '2026-12-15',
        apkUrl: 'https://tagemeds.vercel.app/triage-lens.apk',
      }),
    });

    const prereleaseCheck = await UpdateService.checkForUpdates();
    expect(prereleaseCheck.hasUpdate).toBe(false);
  });

  it('marks checkFailed and returns safe defaults when manifest is malformed or unreachable', async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => ({ invalid: true }),
    });

    const result = await UpdateService.checkForUpdates();
    expect(result.hasUpdate).toBe(false);
    expect(result.checkFailed).toBe(true);
    expect(() => UpdateService.startUpdate('/triage-lens.apk')).not.toThrow();
  });
});
