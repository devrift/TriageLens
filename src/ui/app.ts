/**
 * TriageLens Native & `/app` Mobile Scanner Controller
 * 
 * Strict Zero-Mock Implementation:
 *   - All telemetry cards display `N/A` until real optical signal acquisition converges.
 *   - Waveform renders a flat zero baseline with a subtle idle sweep line when unscanned.
 *   - Enforces route & environment isolation (`Capacitor.isNativePlatform()` or `/app`).
 *   - Coordinates 4 functional navigation tabs: Scanner, Mode, History, Settings & Diagnostics.
 */

import { Capacitor } from '@capacitor/core';
import {
  LiveTelemetrySnapshot,
  QualityDiagnostic,
  ScanMode,
  TriageState,
  VitalsBaselineDelta,
  VitalsTelemetry,
} from '../types/triage';
import { TriageCoordinator } from '../core/TriageCoordinator';
import {
  listSessions,
  saveSession,
  compareWithBaseline,
  clearSessions,
  getLatestSession,
} from '../services/triageStore';
import {
  getTriageGuidance,
  speakGuidance,
  stopSpeaking,
} from '../services/triageCompanion';
import { UpdateService, UpdateCheckResult } from '../services/updateService';

type AppTab = 'scanner' | 'mode' | 'history' | 'settings';

class TriageAppUI {
  private coordinator: TriageCoordinator;
  private currentMode: ScanMode = 'face';
  private isStartingScan: boolean = false;
  private isVoiceEnabled: boolean = true;
  private isAutoLightEnabled: boolean = true;

  // Live telemetry freeze & 1.5s quality-drop reset state
  private isCalculationFrozen: boolean = false;
  private qualityDropTimer: ReturnType<typeof setTimeout> | null = null;
  private hasActiveSignalSamples: boolean = false;

  // Top Bar DOM
  private qualityPillEl!: HTMLElement;
  private qualityTextEl!: HTMLElement;
  private statusDotEl!: HTMLElement;

  // Tab Views & Navbar Buttons
  private tabViews!: Record<AppTab, HTMLElement>;
  private navTabBtns!: Record<AppTab, HTMLButtonElement>;

  // Scanner Tab DOM
  private cameraPillFrame!: HTMLElement;
  private videoEl!: HTMLVideoElement;
  private faceTargetBox!: HTMLElement;
  private fingerTargetBox!: HTMLElement;
  private cameraStatusText!: HTMLElement;
  private progressBar!: HTMLElement;
  private waveformModeLabel!: HTMLElement;
  private waveformCanvas!: HTMLCanvasElement;
  private waveformCtx!: CanvasRenderingContext2D;

  // 6 Metric Cards DOM
  private hrEl!: HTMLElement;
  private hrUnitEl!: HTMLElement;
  private rrEl!: HTMLElement;
  private rrUnitEl!: HTMLElement;
  private sqiEl!: HTMLElement;
  private sqiUnitEl!: HTMLElement;
  private asymmetryEl!: HTMLElement;
  private asymmetrySubEl!: HTMLElement;
  private rhythmEl!: HTMLElement;
  private rhythmSubEl!: HTMLElement;
  private stressEl!: HTMLElement;
  private stressSubEl!: HTMLElement;
  private pulseIconEl!: SVGElement | null;

  // Scanner Actions
  private btnPrimaryScan!: HTMLButtonElement;
  private btnOpenInsights!: HTMLButtonElement;

  // Mode Tab DOM
  private modeCardFace!: HTMLButtonElement;
  private modeCardFinger!: HTMLButtonElement;
  private badgeModeFace!: HTMLElement;
  private badgeModeFinger!: HTMLElement;
  private btnModeGoScan!: HTMLButtonElement;

  // History Tab DOM
  private historyListEl!: HTMLElement;
  private btnExportHistory!: HTMLButtonElement;
  private btnClearHistory!: HTMLButtonElement;

  // Settings Tab DOM
  private diagOfflineModelsEl!: HTMLElement;
  private diagPermissionEl!: HTMLElement;
  private btnToggleAutoLight!: HTMLButtonElement;
  private btnToggleVoice!: HTMLButtonElement;
  private btnTogglePacer!: HTMLButtonElement;
  private isPacerEnabled: boolean = false;
  private breathPacerOverlay!: HTMLElement;
  private breathPacerLabel!: HTMLElement;
  private pacerIntervalId: ReturnType<typeof setInterval> | null = null;

  // In-App Update DOM
  private updateCurrentVersionEl!: HTMLElement;
  private updatePermissionStatusEl!: HTMLElement;
  private btnCheckUpdates!: HTMLButtonElement;
  private btnOpenSourceSettings!: HTMLButtonElement;
  private updateStatusMsgEl!: HTMLElement;
  private updateModalBackdrop!: HTMLElement;
  private modalUpdateTitle!: HTMLElement;
  private modalUpdateVersionTag!: HTMLElement;
  private modalUpdateDesc!: HTMLElement;
  private modalUpdateCloseBtn!: HTMLButtonElement;
  private modalUnknownSourceWarning!: HTMLElement;
  private modalBtnOpenSettings!: HTMLButtonElement;
  private modalNotesList!: HTMLElement;
  private modalDownloadProgressContainer!: HTMLElement;
  private modalDownloadStatusLabel!: HTMLElement;
  private modalBtnDismiss!: HTMLButtonElement;
  private modalBtnInstall!: HTMLButtonElement;
  private activePendingUpdate: UpdateCheckResult | null = null;

  // Clinical Interpretation Drawer DOM
  private companionDrawer!: HTMLElement;
  private severityPill!: HTMLElement;
  private companionSummaryEl!: HTMLElement;
  private companionAdviceList!: HTMLElement;
  private btnSpeakGuidance!: HTMLButtonElement;
  private btnShareReport!: HTMLButtonElement;
  private closeDrawerBtn!: HTMLButtonElement;
  private drawerVascularVal!: HTMLElement;
  private drawerCoherenceVal!: HTMLElement;
  private drawerBaselineVal!: HTMLElement;
  private contextChips!: NodeListOf<HTMLButtonElement>;
  private selectedPatientContext: string = 'resting';
  private latestCompletedTelemetry: VitalsTelemetry | null = null;
  private latestBaselineDelta: VitalsBaselineDelta | undefined = undefined;
  private latestGuidanceSpeechText: string = '';

  // Waveform rolling buffer (only populated with real filtered samples)
  private readonly waveformPoints: number[] = [];
  private waveformAnimId: number | null = null;
  private scanStartPerfTime: number = 0;
  private isSpeaking: boolean = false;

  constructor() {
    this.coordinator = new TriageCoordinator({
      scanDurationMs: 15000,
      calibrationDurationMs: 2000,
      sampleRateHz: 30,
      sqiThreshold: 0.65,
      asymmetryAlertThreshold: 0.12,
      minLumaThreshold: 80,
    });

    const isAppContext = this.isAppShellActive();
    if (!isAppContext) {
      // Landing page only: do not start camera, do not attach canvas loop
      return;
    }

    // Strip landing markup completely inside Native APK or `/app`
    document.documentElement.classList.add('is-native-app');
    document.getElementById('landing-view')?.remove();

    this.initDom();
    this.initCoordinatorCallbacks();
    this.setIdleStateDisplay();
    this.refreshHistory();
    this.refreshDiagnostics();
    this.startWaveformLoop();
    this.refreshUpdateStatus();
    this.checkForUpdatesSilently();
  }

  private isAppShellActive(): boolean {
    let capNative = false;
    try {
      capNative = typeof Capacitor?.isNativePlatform === 'function' && Capacitor.isNativePlatform();
    } catch {}

    const isProtoNative =
      window.location.protocol === 'capacitor:' || window.location.protocol === 'ionic:';
    const isAndroidWebView =
      /Android/i.test(navigator.userAgent) &&
      (/; wv\)/i.test(navigator.userAgent) || window.location.hostname === 'localhost');
    const isAppRoute =
      window.location.pathname === '/app' ||
      window.location.pathname.startsWith('/app/') ||
      window.location.search.includes('app=true') ||
      window.location.hash === '#app';

    return (
      capNative ||
      isProtoNative ||
      isAndroidWebView ||
      isAppRoute ||
      document.documentElement.classList.contains('is-native-app')
    );
  }

  private initDom(): void {
    // Top bar
    this.qualityPillEl = document.getElementById('quality-pill') as HTMLElement;
    this.qualityTextEl = document.getElementById('quality-text') as HTMLElement;
    this.statusDotEl = this.qualityPillEl.querySelector('.status-dot') as HTMLElement;

    // Tab views & nav buttons
    this.tabViews = {
      scanner: document.getElementById('view-scanner') as HTMLElement,
      mode: document.getElementById('view-mode') as HTMLElement,
      history: document.getElementById('view-history') as HTMLElement,
      settings: document.getElementById('view-settings') as HTMLElement,
    };

    this.navTabBtns = {
      scanner: document.getElementById('nav-tab-scanner') as HTMLButtonElement,
      mode: document.getElementById('nav-tab-mode') as HTMLButtonElement,
      history: document.getElementById('nav-tab-history') as HTMLButtonElement,
      settings: document.getElementById('nav-tab-settings') as HTMLButtonElement,
    };

    (Object.keys(this.navTabBtns) as AppTab[]).forEach((tab) => {
      this.navTabBtns[tab].addEventListener('click', () => this.switchTab(tab));
    });

    // Scanner tab elements
    this.cameraPillFrame = document.querySelector('.camera-pill-frame') as HTMLElement;
    this.videoEl = document.getElementById('camera-preview') as HTMLVideoElement;
    this.faceTargetBox = document.getElementById('face-target-box') as HTMLElement;
    this.fingerTargetBox = document.getElementById('finger-target-box') as HTMLElement;
    this.cameraStatusText = document.getElementById('camera-status-text') as HTMLElement;
    this.progressBar = document.getElementById('scan-progress-bar') as HTMLElement;
    this.waveformModeLabel = document.getElementById('waveform-mode-label') as HTMLElement;
    this.waveformCanvas = document.getElementById('waveform-canvas') as HTMLCanvasElement;
    this.waveformCtx = this.waveformCanvas.getContext('2d')!;

    // 6 Metric cards
    this.hrEl = document.getElementById('val-heart-rate') as HTMLElement;
    this.hrUnitEl = document.getElementById('unit-heart-rate') as HTMLElement;
    this.rrEl = document.getElementById('val-respiration') as HTMLElement;
    this.rrUnitEl = document.getElementById('unit-respiration') as HTMLElement;
    this.sqiEl = document.getElementById('val-sqi') as HTMLElement;
    this.sqiUnitEl = document.getElementById('unit-sqi') as HTMLElement;
    this.asymmetryEl = document.getElementById('val-asymmetry') as HTMLElement;
    this.asymmetrySubEl = document.getElementById('status-asymmetry') as HTMLElement;
    this.rhythmEl = document.getElementById('val-rhythm') as HTMLElement;
    this.rhythmSubEl = document.getElementById('status-rhythm') as HTMLElement;
    this.stressEl = document.getElementById('val-stress') as HTMLElement;
    this.stressSubEl = document.getElementById('status-stress') as HTMLElement;
    this.pulseIconEl = document.querySelector('#card-pulse .card-icon');

    this.btnPrimaryScan = document.getElementById('btn-primary-scan') as HTMLButtonElement;
    this.btnOpenInsights = document.getElementById('btn-open-insights') as HTMLButtonElement;

    this.btnPrimaryScan.addEventListener('click', () => {
      if (this.coordinator.isScanRunning() || this.isStartingScan) {
        this.stopScan();
      } else {
        this.startScan();
      }
    });

    this.btnOpenInsights.addEventListener('click', () => {
      this.companionDrawer.style.display = 'block';
    });

    // Mode tab elements
    this.modeCardFace = document.getElementById('mode-card-face') as HTMLButtonElement;
    this.modeCardFinger = document.getElementById('mode-card-finger') as HTMLButtonElement;
    this.badgeModeFace = document.getElementById('badge-mode-face') as HTMLElement;
    this.badgeModeFinger = document.getElementById('badge-mode-finger') as HTMLElement;
    this.btnModeGoScan = document.getElementById('btn-mode-go-scan') as HTMLButtonElement;

    this.modeCardFace.addEventListener('click', () => this.selectMode('face', false));
    this.modeCardFinger.addEventListener('click', () => this.selectMode('finger', false));
    this.btnModeGoScan.addEventListener('click', () => {
      this.switchTab('scanner');
      this.startScan();
    });

    // History tab elements
    this.historyListEl = document.getElementById('history-list') as HTMLElement;
    this.btnExportHistory = document.getElementById('btn-export-history') as HTMLButtonElement;
    this.btnClearHistory = document.getElementById('btn-clear-history') as HTMLButtonElement;

    this.btnClearHistory.addEventListener('click', () => {
      clearSessions();
      this.refreshHistory();
    });

    this.btnExportHistory.addEventListener('click', () => this.exportHistoryJson());

    // Settings tab elements
    this.diagOfflineModelsEl = document.getElementById('diag-offline-models') as HTMLElement;
    this.diagPermissionEl = document.getElementById('diag-permission') as HTMLElement;
    this.btnToggleAutoLight = document.getElementById('btn-toggle-autolight') as HTMLButtonElement;
    this.btnToggleVoice = document.getElementById('btn-toggle-voice') as HTMLButtonElement;
    this.btnTogglePacer = document.getElementById('btn-toggle-pacer') as HTMLButtonElement;
    this.breathPacerOverlay = document.getElementById('breath-pacer-overlay') as HTMLElement;
    this.breathPacerLabel = document.getElementById('breath-pacer-label') as HTMLElement;

    this.btnToggleAutoLight?.addEventListener('click', () => {
      this.isAutoLightEnabled = !this.isAutoLightEnabled;
      this.coordinator.setAutoLowLightBoost(this.isAutoLightEnabled);
      this.btnToggleAutoLight.classList.toggle('active', this.isAutoLightEnabled);
      this.btnToggleAutoLight.textContent = this.isAutoLightEnabled ? 'On' : 'Off';
      if (!this.isAutoLightEnabled) {
        this.cameraPillFrame.classList.remove('low-light-fill');
        document.getElementById('app-shell')?.classList.remove('low-light-screen-assist');
      }
    });

    this.btnToggleVoice?.addEventListener('click', () => {
      this.isVoiceEnabled = !this.isVoiceEnabled;
      this.btnToggleVoice.classList.toggle('active', this.isVoiceEnabled);
      this.btnToggleVoice.textContent = this.isVoiceEnabled ? 'On' : 'Muted';
      if (!this.isVoiceEnabled) {
        stopSpeaking();
      }
    });

    this.btnTogglePacer?.addEventListener('click', () => {
      this.isPacerEnabled = !this.isPacerEnabled;
      this.btnTogglePacer.classList.toggle('active', this.isPacerEnabled);
      this.btnTogglePacer.textContent = this.isPacerEnabled ? 'On' : 'Off';
      if (!this.isPacerEnabled) {
        this.stopBreathPacer();
      } else if (this.coordinator.isScanRunning()) {
        this.startBreathPacer();
      }
    });

    // In-App Update DOM elements
    this.updateCurrentVersionEl = document.getElementById('update-current-version') as HTMLElement;
    this.updatePermissionStatusEl = document.getElementById('update-permission-status') as HTMLElement;
    this.btnCheckUpdates = document.getElementById('btn-check-updates') as HTMLButtonElement;
    this.btnOpenSourceSettings = document.getElementById('btn-open-source-settings') as HTMLButtonElement;
    this.updateStatusMsgEl = document.getElementById('update-status-msg') as HTMLElement;

    // In-App Update Modal elements
    this.updateModalBackdrop = document.getElementById('update-modal-backdrop') as HTMLElement;
    this.modalUpdateTitle = document.getElementById('modal-update-title') as HTMLElement;
    this.modalUpdateVersionTag = document.getElementById('modal-update-version-tag') as HTMLElement;
    this.modalUpdateDesc = document.getElementById('modal-update-desc') as HTMLElement;
    this.modalUpdateCloseBtn = document.getElementById('modal-update-close') as HTMLButtonElement;
    this.modalUnknownSourceWarning = document.getElementById('modal-unknown-source-warning') as HTMLElement;
    this.modalBtnOpenSettings = document.getElementById('modal-btn-open-settings') as HTMLButtonElement;
    this.modalNotesList = document.getElementById('modal-notes-list') as HTMLElement;
    this.modalDownloadProgressContainer = document.getElementById('modal-download-progress-container') as HTMLElement;
    this.modalDownloadStatusLabel = document.getElementById('modal-download-status-label') as HTMLElement;
    this.modalBtnDismiss = document.getElementById('modal-btn-dismiss') as HTMLButtonElement;
    this.modalBtnInstall = document.getElementById('modal-btn-install') as HTMLButtonElement;

    this.initUpdateListeners();

    // Clinical Drawer elements
    this.companionDrawer = document.getElementById('companion-drawer') as HTMLElement;
    this.severityPill = document.getElementById('severity-pill') as HTMLElement;
    this.companionSummaryEl = document.getElementById('companion-summary') as HTMLElement;
    this.companionAdviceList = document.getElementById('companion-advice-list') as HTMLElement;
    this.btnSpeakGuidance = document.getElementById('btn-speak-guidance') as HTMLButtonElement;
    this.btnShareReport = document.getElementById('btn-share-report') as HTMLButtonElement;
    this.closeDrawerBtn = document.getElementById('close-drawer') as HTMLButtonElement;
    this.drawerVascularVal = document.getElementById('drawer-vascular-val') as HTMLElement;
    this.drawerCoherenceVal = document.getElementById('drawer-coherence-val') as HTMLElement;
    this.drawerBaselineVal = document.getElementById('drawer-baseline-val') as HTMLElement;
    this.contextChips = document.querySelectorAll('#drawer-context-chips .ctx-chip');

    this.contextChips.forEach((chip) => {
      chip.addEventListener('click', async () => {
        const ctx = chip.getAttribute('data-ctx') || 'resting';
        this.selectedPatientContext = ctx;
        this.contextChips.forEach((c) => c.classList.toggle('active', c === chip));
        if (this.latestCompletedTelemetry) {
          await this.renderClinicalGuidance(this.latestCompletedTelemetry, this.latestBaselineDelta, false);
        }
      });
    });

    this.btnShareReport?.addEventListener('click', () => this.shareClinicalReport());

    this.closeDrawerBtn.addEventListener('click', () => {
      this.companionDrawer.style.display = 'none';
      stopSpeaking();
      this.isSpeaking = false;
    });

    this.btnSpeakGuidance.addEventListener('click', () => {
      if (this.isSpeaking) {
        stopSpeaking();
        this.isSpeaking = false;
        this.btnSpeakGuidance.style.opacity = '1';
      } else if (this.latestGuidanceSpeechText) {
        this.isSpeaking = true;
        this.btnSpeakGuidance.style.opacity = '0.6';
        speakGuidance(this.latestGuidanceSpeechText).finally(() => {
          this.isSpeaking = false;
          this.btnSpeakGuidance.style.opacity = '1';
        });
      }
    });

    // Canvas resize listener
    this.resizeCanvas();
    window.addEventListener('resize', () => this.resizeCanvas());
    window.addEventListener('beforeunload', () => {
      if (this.waveformAnimId !== null) {
        cancelAnimationFrame(this.waveformAnimId);
      }
      this.coordinator.stopProcessing();
      stopSpeaking();
    });
  }

  private resizeCanvas(): void {
    if (!this.waveformCanvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = this.waveformCanvas.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      this.waveformCanvas.width = rect.width * dpr;
      this.waveformCanvas.height = rect.height * dpr;
    }
  }

  public switchTab(tab: AppTab): void {
    (Object.keys(this.tabViews) as AppTab[]).forEach((t) => {
      this.tabViews[t].classList.toggle('active', t === tab);
      this.navTabBtns[t].classList.toggle('active', t === tab);
    });

    if (tab === 'scanner') {
      requestAnimationFrame(() => this.resizeCanvas());
    } else if (tab === 'history') {
      this.refreshHistory();
    } else if (tab === 'settings') {
      this.refreshDiagnostics();
    }
  }

  private selectMode(mode: ScanMode, autoRestart: boolean = false): void {
    const wasRunning = this.coordinator.isScanRunning();
    if (wasRunning) {
      this.stopScan();
    }

    this.currentMode = mode;
    this.setIdleStateDisplay();

    const isFace = mode === 'face';
    this.videoEl.classList.toggle('finger-mode', !isFace);
    this.faceTargetBox.style.display = isFace ? 'block' : 'none';
    this.fingerTargetBox.style.display = isFace ? 'none' : 'flex';
    this.waveformModeLabel.textContent = isFace ? 'Face rPPG' : 'Finger Capillary';

    this.modeCardFace.classList.toggle('active', isFace);
    this.modeCardFinger.classList.toggle('active', !isFace);
    this.badgeModeFace.textContent = isFace ? 'Active' : 'Standby';
    this.badgeModeFinger.textContent = isFace ? 'Standby' : 'Active';

    this.cameraStatusText.textContent = isFace
      ? 'Face Mode — Tap Initiate Scan'
      : 'Finger Mode — Tap Initiate Scan';

    if (autoRestart || wasRunning) {
      this.switchTab('scanner');
      setTimeout(() => this.startScan(), 150);
    }
  }

  private initCoordinatorCallbacks(): void {
    this.coordinator.setCallbacks({
      onStateChange: (state: TriageState) => this.handleStateChange(state),
      onWaveformSample: (sample: number) => this.handleWaveformSample(sample),
      onQualityDiagnostic: (diag: QualityDiagnostic) => this.handleQualityDiagnostic(diag),
      onLiveTelemetry: (snap: LiveTelemetrySnapshot) => this.handleLiveTelemetry(snap),
      onScanComplete: (telemetry: VitalsTelemetry) => this.handleScanComplete(telemetry),
      onError: (err: Error) => this.handleError(err),
    });
  }

  private async startScan(): Promise<void> {
    if (this.isStartingScan || this.coordinator.isScanRunning()) {
      return;
    }

    this.isStartingScan = true;
    this.clearQualityDropTimer();
    this.isCalculationFrozen = false;
    this.hasActiveSignalSamples = false;
    this.waveformPoints.length = 0;
    this.btnOpenInsights.style.display = 'none';
    this.companionDrawer.style.display = 'none';
    this.progressBar.style.width = '0%';

    this.btnPrimaryScan.textContent = 'Stop Scan';
    this.btnPrimaryScan.classList.add('scanning');
    this.cameraPillFrame.classList.add('scanning');
    this.cameraPillFrame.classList.remove('low-light-fill');
    if (this.isPacerEnabled) {
      this.startBreathPacer();
    }
    this.scanStartPerfTime = performance.now();

    try {
      await this.coordinator.startScan(this.currentMode, this.videoEl);
      this.refreshDiagnostics();
    } catch (err: any) {
      this.handleError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      this.isStartingScan = false;
    }
  }

  private stopScan(): void {
    this.clearQualityDropTimer();
    this.coordinator.stopProcessing();
    this.hasActiveSignalSamples = false;
    this.isCalculationFrozen = false;
    this.waveformPoints.length = 0;
    this.setIdleStateDisplay();
  }

  private clearQualityDropTimer(): void {
    if (this.qualityDropTimer !== null) {
      clearTimeout(this.qualityDropTimer);
      this.qualityDropTimer = null;
    }
  }

  /**
   * Strict Zero-Mock Default State:
   * Every card returns to N/A and waveform flattens to baseline.
   */
  private setIdleStateDisplay(): void {
    this.hrEl.textContent = 'N/A';
    this.hrUnitEl.textContent = '';
    this.rrEl.textContent = 'N/A';
    this.rrUnitEl.textContent = '';
    this.sqiEl.textContent = 'N/A';
    this.sqiUnitEl.textContent = '';
    this.asymmetryEl.textContent = 'N/A';
    this.asymmetryEl.style.color = '';
    this.asymmetrySubEl.textContent = 'Awaiting scan';
    this.rhythmEl.textContent = 'N/A';
    this.rhythmSubEl.textContent = 'IBI regularity';
    this.stressEl.textContent = 'N/A';
    this.stressSubEl.textContent = 'HRV RMSSD';
    this.pulseIconEl?.classList.remove('heart-pulse');

    this.qualityTextEl.textContent = 'Signal: Idle';
    this.statusDotEl.className = 'status-dot idle';
    this.cameraStatusText.textContent = 'Idle — Tap Initiate Scan';
    this.progressBar.style.width = '0%';
    this.btnPrimaryScan.textContent = 'Initiate Scan';
    this.btnPrimaryScan.classList.remove('scanning');
    this.cameraPillFrame.classList.remove('scanning', 'low-light-fill');
    document.getElementById('app-shell')?.classList.remove('low-light-screen-assist');
    this.stopBreathPacer();
  }

  private setCalibratingDisplay(): void {
    this.hrEl.textContent = 'Calibrating...';
    this.hrEl.className = 'card-status-text';
    this.hrUnitEl.textContent = '';

    this.rrEl.textContent = 'Calibrating...';
    this.rrEl.className = 'card-status-text';
    this.rrUnitEl.textContent = '';

    this.sqiEl.textContent = 'Calibrating...';
    this.sqiEl.className = 'card-status-text';
    this.sqiUnitEl.textContent = '';

    this.asymmetryEl.textContent = 'Calibrating...';
    this.asymmetryEl.style.color = '';
    this.asymmetrySubEl.textContent = this.currentMode === 'face' ? 'Detecting face landmarks' : 'Face mode only';

    this.rhythmEl.textContent = 'Calibrating...';
    this.rhythmSubEl.textContent = 'Sampling peaks';

    this.stressEl.textContent = 'Calibrating...';
    this.stressSubEl.textContent = 'Measuring HRV';
  }

  private resetMetricsOnlyToNA(): void {
    this.hrEl.textContent = 'N/A';
    this.hrEl.className = 'card-big-num';
    this.hrUnitEl.textContent = '';

    this.rrEl.textContent = 'N/A';
    this.rrEl.className = 'card-big-num';
    this.rrUnitEl.textContent = '';

    this.sqiEl.textContent = 'N/A';
    this.sqiEl.className = 'card-big-num';
    this.sqiUnitEl.textContent = '';

    this.asymmetryEl.textContent = 'N/A';
    this.asymmetryEl.style.color = '';
    this.asymmetrySubEl.textContent = 'Signal lost';

    this.rhythmEl.textContent = 'N/A';
    this.rhythmSubEl.textContent = 'Signal lost';

    this.stressEl.textContent = 'N/A';
    this.stressSubEl.textContent = 'Signal lost';
    this.pulseIconEl?.classList.remove('heart-pulse');
  }

  private handleStateChange(state: TriageState): void {
    switch (state) {
      case 'IDLE':
        this.setIdleStateDisplay();
        break;
      case 'STARTING':
        this.qualityTextEl.textContent = 'Signal: Starting Camera';
        this.statusDotEl.className = 'status-dot warning';
        this.cameraStatusText.textContent = 'Starting Camera...';
        this.setCalibratingDisplay();
        break;
      case 'CALIBRATING':
        this.qualityTextEl.textContent = 'Signal: Calibrating';
        this.statusDotEl.className = 'status-dot warning';
        this.cameraStatusText.textContent = 'Calibrating Optical Baseline...';
        this.setCalibratingDisplay();
        break;
      case 'ACQUIRING':
        this.qualityTextEl.textContent = 'Signal: Acquiring';
        this.statusDotEl.className = 'status-dot';
        this.scanStartPerfTime = performance.now();
        this.pulseIconEl?.classList.add('heart-pulse');
        break;
      case 'ANALYZING':
        this.qualityTextEl.textContent = 'Signal: Finalizing';
        this.cameraStatusText.textContent = 'Computing Final Telemetry...';
        this.progressBar.style.width = '100%';
        break;
      case 'COMPLETE':
        this.qualityTextEl.textContent = 'Signal Quality: Verified';
        this.statusDotEl.className = 'status-dot';
        this.cameraStatusText.textContent = 'Scan Complete';
        this.btnPrimaryScan.textContent = 'Initiate Scan';
        this.btnPrimaryScan.classList.remove('scanning');
        this.cameraPillFrame.classList.remove('scanning', 'low-light-fill');
        document.getElementById('app-shell')?.classList.remove('low-light-screen-assist');
        this.stopBreathPacer();
        this.pulseIconEl?.classList.remove('heart-pulse');
        this.hasActiveSignalSamples = false;
        break;
      case 'FAILED':
        this.qualityTextEl.textContent = 'Poor Signal / Adjust Position';
        this.statusDotEl.className = 'status-dot critical';
        this.cameraStatusText.textContent = 'Scan Interrupted — Tap Initiate Scan';
        this.btnPrimaryScan.textContent = 'Initiate Scan';
        this.btnPrimaryScan.classList.remove('scanning');
        this.cameraPillFrame.classList.remove('scanning', 'low-light-fill');
        document.getElementById('app-shell')?.classList.remove('low-light-screen-assist');
        this.stopBreathPacer();
        this.resetMetricsOnlyToNA();
        this.hasActiveSignalSamples = false;
        this.waveformPoints.length = 0;
        break;
    }
  }

  private handleWaveformSample(sample: number): void {
    this.hasActiveSignalSamples = true;
    this.waveformPoints.push(sample);
    if (this.waveformPoints.length > 180) {
      this.waveformPoints.shift();
    }

    const now = performance.now();
    if (this.coordinator.getState() === 'ACQUIRING') {
      const elapsed = now - this.scanStartPerfTime;
      const remainingSec = Math.max(1, Math.ceil((15000 - elapsed) / 1000));
      if (!this.isCalculationFrozen) {
        this.cameraStatusText.textContent = `Hold Steady · ${remainingSec}s remaining`;
      }
      const pct = Math.min(100, Math.max(0, (elapsed / 15000) * 100));
      this.progressBar.style.width = `${pct}%`;
    }
  }

  private handleQualityDiagnostic(diag: QualityDiagnostic): void {
    const state = this.coordinator.getState();

    // Auto low-light screen fill aura when room lighting is dim in Face mode
    const shouldGlowFill =
      this.isAutoLightEnabled &&
      this.currentMode === 'face' &&
      this.coordinator.isScanRunning() &&
      (Boolean(diag.lowLightBoostActive) ||
        (diag.rawLuma !== undefined && diag.rawLuma >= 12 && diag.rawLuma < 65));
    this.cameraPillFrame.classList.toggle('low-light-fill', shouldGlowFill);
    document.getElementById('app-shell')?.classList.toggle('low-light-screen-assist', shouldGlowFill);

    if (diag.isAcceptable) {
      this.clearQualityDropTimer();
      this.isCalculationFrozen = false;
      this.statusDotEl.className = 'status-dot';
      if (state === 'CALIBRATING') {
        this.qualityTextEl.textContent = diag.lowLightBoostActive
          ? 'Low-Light Boost Active'
          : 'Signal: Calibrating';
      } else if (state === 'ACQUIRING') {
        this.qualityTextEl.textContent = diag.lowLightBoostActive
          ? 'Auto-Light Active'
          : 'Signal: Acceptable';
      }
      return;
    }

    // Signal drop or invalid condition -> freeze active calculation immediately
    this.isCalculationFrozen = true;
    this.statusDotEl.className = 'status-dot warning';
    this.qualityTextEl.textContent = 'Poor Signal / Adjust Position';

    if (diag.fingerContactLost) {
      this.cameraStatusText.textContent = 'Place Finger Firmly Over Rear Lens';
    } else if (diag.reason === 'LOW_LIGHT' || (diag.insufficientLuminance && !diag.motionArtifactDetected)) {
      this.cameraStatusText.textContent = 'Low Light — Move to Brighter Area';
    } else if (diag.motionArtifactDetected) {
      this.cameraStatusText.textContent = 'Center Face & Hold Still';
    } else {
      this.cameraStatusText.textContent = 'Poor Signal — Hold Steady';
    }

    // After 1.5s continuous poor quality, return active metrics to N/A
    if (this.qualityDropTimer === null && (state === 'ACQUIRING' || state === 'CALIBRATING')) {
      this.qualityDropTimer = setTimeout(() => {
        if (this.isCalculationFrozen) {
          this.resetMetricsOnlyToNA();
          this.hasActiveSignalSamples = false;
          this.waveformPoints.length = 0;
        }
        this.qualityDropTimer = null;
      }, 1500);
    }
  }

  private handleLiveTelemetry(snap: LiveTelemetrySnapshot): void {
    if (this.isCalculationFrozen || !snap.isQualityAcceptable) {
      return;
    }

    if (snap.sqiScore !== null) {
      const sqiPct = Math.round(snap.sqiScore * 100);
      this.qualityTextEl.textContent = `Signal Quality: ${sqiPct}%`;
      this.sqiEl.className = 'card-big-num';
      this.sqiEl.textContent = `${sqiPct}%`;
      this.sqiUnitEl.textContent = 'SQI';
    } else {
      this.sqiEl.className = 'card-status-text';
      this.sqiEl.textContent = 'Gathering...';
      this.sqiUnitEl.textContent = '';
    }

    if (snap.heartRateBpm !== null && snap.heartRateBpm > 0) {
      this.hrEl.className = 'card-big-num';
      this.hrEl.textContent = Math.round(snap.heartRateBpm).toString();
      this.hrUnitEl.textContent = 'BPM';
    } else {
      this.hrEl.className = 'card-status-text';
      this.hrEl.textContent = 'Gathering...';
      this.hrUnitEl.textContent = '';
    }

    if (snap.respirationRateRpm !== null && snap.respirationRateRpm > 0) {
      this.rrEl.className = 'card-big-num';
      this.rrEl.textContent = Math.round(snap.respirationRateRpm).toString();
      this.rrUnitEl.textContent = 'RPM';
    } else {
      this.rrEl.className = 'card-status-text';
      this.rrEl.textContent = 'Gathering...';
      this.rrUnitEl.textContent = '';
    }

    if (this.currentMode === 'finger') {
      this.asymmetryEl.textContent = 'N/A';
      this.asymmetryEl.style.color = '';
      this.asymmetrySubEl.textContent = 'Face mode only';
    } else if (snap.strokeAsymmetryDelta !== null) {
      const isAsym = snap.strokeAsymmetryDelta >= 0.12;
      this.asymmetryEl.textContent = isAsym ? 'Asymmetric' : 'Normal';
      this.asymmetryEl.style.color = isAsym ? '#ff453a' : '#34c759';
      this.asymmetrySubEl.textContent = `Delta ${snap.strokeAsymmetryDelta.toFixed(3)}`;
    } else {
      this.asymmetryEl.textContent = 'Tracking...';
      this.asymmetryEl.style.color = '';
      this.asymmetrySubEl.textContent = 'Aligning landmarks';
    }

    if (snap.pulseRhythm) {
      this.rhythmEl.textContent = snap.pulseRhythm;
      this.rhythmSubEl.textContent = 'Computed from IBI';
    } else {
      this.rhythmEl.textContent = 'Gathering...';
      this.rhythmSubEl.textContent = 'Need 3+ beats';
    }

    if (snap.stressLevel) {
      this.stressEl.textContent = snap.stressLevel;
      this.stressSubEl.textContent = snap.hrvRmssdMs !== null ? `RMSSD ${snap.hrvRmssdMs} ms` : 'HRV active';
    } else {
      this.stressEl.textContent = 'Gathering...';
      this.stressSubEl.textContent = 'Need 3+ beats';
    }
  }

  private async handleScanComplete(telemetry: VitalsTelemetry): Promise<void> {
    this.clearQualityDropTimer();
    this.isCalculationFrozen = false;

    const hrValid = telemetry.heartRateBpm > 0;
    this.hrEl.className = 'card-big-num';
    this.hrEl.textContent = hrValid ? Math.round(telemetry.heartRateBpm).toString() : 'N/A';
    this.hrUnitEl.textContent = hrValid ? 'BPM' : '';

    this.rrEl.className = 'card-big-num';
    this.rrEl.textContent =
      telemetry.respirationRateRpm > 0 ? Math.round(telemetry.respirationRateRpm).toString() : 'N/A';
    this.rrUnitEl.textContent = telemetry.respirationRateRpm > 0 ? 'RPM' : '';

    const sqiPct = Math.round(telemetry.sqiScore * 100);
    this.sqiEl.className = 'card-big-num';
    this.sqiEl.textContent = `${sqiPct}%`;
    this.sqiUnitEl.textContent = 'SQI';
    this.qualityTextEl.textContent = `Signal Quality: ${sqiPct}%`;

    if (this.currentMode === 'finger' || !telemetry.hasFacialLandmarks) {
      this.asymmetryEl.textContent = this.currentMode === 'finger' ? 'N/A' : 'Optical Only';
      this.asymmetryEl.style.color = '';
      this.asymmetrySubEl.textContent =
        this.currentMode === 'finger' ? 'Face mode only' : 'No 3D landmarks';
    } else {
      const isAsymmetric = telemetry.strokeAsymmetryDelta >= 0.12;
      this.asymmetryEl.textContent = isAsymmetric ? 'Asymmetric' : 'Normal';
      this.asymmetryEl.style.color = isAsymmetric ? '#ff453a' : '#34c759';
      this.asymmetrySubEl.textContent = `Delta ${telemetry.strokeAsymmetryDelta.toFixed(3)}`;
    }

    this.rhythmEl.textContent = telemetry.pulseRhythm ?? 'N/A';
    this.rhythmSubEl.textContent = telemetry.pulseRhythm && telemetry.pulseRhythm !== 'N/A'
      ? 'Median IBI variance'
      : 'Insufficient peaks';

    this.stressEl.textContent = telemetry.stressLevel ?? 'N/A';
    this.stressSubEl.textContent = telemetry.hrvRmssdMs !== undefined
      ? `RMSSD ${telemetry.hrvRmssdMs} ms`
      : 'Insufficient IBI';

    // Save to local store and inspect baseline
    const previous = getLatestSession();
    saveSession({ mode: this.currentMode, telemetry });
    this.refreshHistory();
    this.refreshDiagnostics();

    const baseline = previous ? compareWithBaseline(telemetry, previous) : undefined;
    this.latestCompletedTelemetry = telemetry;
    this.latestBaselineDelta = baseline;

    if (this.drawerVascularVal) {
      this.drawerVascularVal.textContent =
        telemetry.vascularTone && telemetry.vascularTone !== 'N/A' && telemetry.crestTimeMs !== undefined
          ? `${telemetry.vascularTone} (${telemetry.crestTimeMs}ms)`
          : 'N/A';
    }
    if (this.drawerCoherenceVal) {
      this.drawerCoherenceVal.textContent =
        telemetry.coherenceScore !== undefined ? `${telemetry.coherenceScore}%` : 'N/A';
    }
    if (this.drawerBaselineVal) {
      if (baseline && baseline.timeSinceBaselineMs > 0) {
        const sign = baseline.deltaHeartRateBpm > 0 ? '+' : '';
        this.drawerBaselineVal.textContent = `${sign}${Math.round(baseline.deltaHeartRateBpm)} BPM`;
      } else {
        this.drawerBaselineVal.textContent = 'Baseline Set';
      }
    }

    await this.renderClinicalGuidance(telemetry, baseline, this.isVoiceEnabled);
  }

  private async renderClinicalGuidance(
    telemetry: VitalsTelemetry,
    baseline: VitalsBaselineDelta | undefined,
    speakNow: boolean
  ): Promise<void> {
    const guidance = await getTriageGuidance({
      telemetry,
      mode: this.currentMode,
      baselineDelta: baseline,
      patientContext: this.selectedPatientContext,
    });

    this.severityPill.textContent = guidance.severityLevel;
    this.severityPill.className = `severity-pill ${guidance.severityLevel}`;
    this.companionSummaryEl.textContent = `${guidance.summaryText} ${guidance.guidanceText}`;

    this.companionAdviceList.innerHTML = '';
    guidance.actionableAdvice.forEach((adv) => {
      const li = document.createElement('li');
      li.textContent = adv;
      this.companionAdviceList.appendChild(li);
    });

    this.latestGuidanceSpeechText = `${guidance.summaryText}. ${guidance.guidanceText}`;
    this.btnOpenInsights.style.display = 'inline-flex';
    this.companionDrawer.style.display = 'block';

    if (speakNow) {
      speakGuidance(this.latestGuidanceSpeechText);
    }
  }

  private async shareClinicalReport(): Promise<void> {
    if (!this.latestCompletedTelemetry) return;
    const t = this.latestCompletedTelemetry;
    const lines = [
      'TriageLens Optical Vital Snapshot',
      `Date: ${new Date().toLocaleString()}`,
      `Mode: ${this.currentMode === 'face' ? 'Face rPPG' : 'Finger Capillary'}`,
      `Heart Rate: ${t.heartRateBpm} BPM (${t.pulseRhythm ?? 'N/A'})`,
      `Breathing: ${t.respirationRateRpm} RPM`,
      `HRV RMSSD: ${t.hrvRmssdMs ?? 'N/A'} ms · Coherence: ${t.coherenceScore ?? 'N/A'}%`,
      `Vascular Tone: ${t.vascularTone ?? 'N/A'} (${t.crestTimeMs ?? '--'} ms)`,
      `Stroke Symmetry Δ: ${t.strokeAsymmetryDelta}`,
      `Signal Quality: ${Math.round(t.sqiScore * 100)}%`,
      `Context: ${this.selectedPatientContext}`,
    ];
    const text = lines.join('\n');

    try {
      if (typeof navigator !== 'undefined' && typeof navigator.share === 'function') {
        await navigator.share({ title: 'TriageLens Vital Report', text });
      } else if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(text);
        if (this.btnShareReport) {
          this.btnShareReport.textContent = 'Copied!';
          setTimeout(() => {
            if (this.btnShareReport) this.btnShareReport.textContent = 'Share';
          }, 1800);
        }
      }
    } catch {
      // User dismissed share sheet cleanly
    }
  }

  private startBreathPacer(): void {
    this.stopBreathPacer();
    if (!this.breathPacerOverlay || !this.breathPacerLabel) return;
    this.breathPacerOverlay.style.display = 'block';
    const startMs = performance.now();
    const updateLabel = () => {
      const cyclePos = ((performance.now() - startMs) % 10000) / 1000;
      if (cyclePos < 4.0) {
        this.breathPacerLabel.textContent = `Inhale · ${Math.ceil(4.0 - cyclePos)}s`;
      } else {
        this.breathPacerLabel.textContent = `Exhale · ${Math.ceil(10.0 - cyclePos)}s`;
      }
    };
    updateLabel();
    this.pacerIntervalId = setInterval(updateLabel, 250);
  }

  private stopBreathPacer(): void {
    if (this.pacerIntervalId !== null) {
      clearInterval(this.pacerIntervalId);
      this.pacerIntervalId = null;
    }
    if (this.breathPacerOverlay) {
      this.breathPacerOverlay.style.display = 'none';
    }
  }

  private handleError(err: Error): void {
    this.clearQualityDropTimer();
    this.isCalculationFrozen = true;
    this.hasActiveSignalSamples = false;
    this.waveformPoints.length = 0;

    this.cameraStatusText.textContent = err.message || 'Sensor Error';
    this.qualityTextEl.textContent = 'Poor Signal / Error';
    this.statusDotEl.className = 'status-dot critical';
    this.btnPrimaryScan.textContent = 'Initiate Scan';
    this.btnPrimaryScan.classList.remove('scanning');
    this.cameraPillFrame.classList.remove('scanning');
    this.resetMetricsOnlyToNA();
  }

  private refreshHistory(): void {
    if (!this.historyListEl) return;
    const sessions = listSessions(50);
    this.historyListEl.innerHTML = '';

    if (sessions.length === 0) {
      this.historyListEl.innerHTML = `
        <div class="liquid-glass-card history-item" style="text-align:center; color:var(--text-tertiary); padding:24px;">
          No recorded sessions yet. Complete a 15-second scan to log real baseline telemetry.
        </div>
      `;
      return;
    }

    const validHrs = sessions.filter((s) => s.telemetry.heartRateBpm > 0).map((s) => s.telemetry.heartRateBpm);
    if (validHrs.length > 0) {
      const avgHr = Math.round(validHrs.reduce((a, b) => a + b, 0) / validHrs.length);
      const avgRr = Math.round(
        sessions.reduce((a, s) => a + (s.telemetry.respirationRateRpm || 0), 0) / sessions.length
      );
      const banner = document.createElement('div');
      banner.className = 'liquid-glass-card baseline-summary-banner';
      banner.innerHTML = `
        <div class="history-item-top">
          <span class="history-item-title">Your Resting Baseline (${sessions.length} scans)</span>
          <span class="history-item-sqi">${avgHr} BPM</span>
        </div>
        <div class="history-item-meta">Average Breathing: ${avgRr} RPM · Longitudinal on-device tracking active</div>
      `;
      this.historyListEl.appendChild(banner);
    }

    sessions.forEach((s) => {
      const card = document.createElement('div');
      card.className = 'liquid-glass-card history-item';
      const dateStr = new Date(s.timestamp).toLocaleDateString([], { month: 'short', day: 'numeric' });
      const timeStr = new Date(s.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      const modeLabel = s.mode === 'face' ? 'Face rPPG' : 'Finger Capillary';
      const hrStr = s.telemetry.heartRateBpm > 0 ? `${Math.round(s.telemetry.heartRateBpm)} BPM` : 'N/A';
      const rrStr = s.telemetry.respirationRateRpm > 0 ? `${Math.round(s.telemetry.respirationRateRpm)} RPM` : 'N/A';
      const sqiStr = `${Math.round(s.telemetry.sqiScore * 100)}% SQI`;
      const toneStr = s.telemetry.vascularTone && s.telemetry.vascularTone !== 'N/A'
        ? ` · Vascular: ${s.telemetry.vascularTone}`
        : '';
      const cohStr = s.telemetry.coherenceScore !== undefined ? ` · Coherence: ${s.telemetry.coherenceScore}%` : '';

      card.innerHTML = `
        <div class="history-item-top">
          <span class="history-item-title">${modeLabel} · ${hrStr}</span>
          <span class="history-item-sqi">${sqiStr}</span>
        </div>
        <div class="history-item-meta">
          ${dateStr} at ${timeStr} · Breathing: ${rrStr}${toneStr}${cohStr}
        </div>
      `;
      this.historyListEl.appendChild(card);
    });
  }

  private exportHistoryJson(): void {
    const sessions = listSessions();
    const blob = new Blob([JSON.stringify(sessions, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `triagelens-history-${Date.now()}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  private async refreshDiagnostics(): Promise<void> {
    if (this.diagOfflineModelsEl) {
      const faceStatus = this.coordinator.getFaceEngineStatus();
      this.diagOfflineModelsEl.textContent = faceStatus.mediaPipeActive
        ? '100% On-Device (468-pt Mesh)'
        : '100% On-Device';
    }

    if (!this.diagPermissionEl) return;
    try {
      if (navigator.permissions && navigator.permissions.query) {
        const res = await navigator.permissions.query({ name: 'camera' as PermissionName });
        this.diagPermissionEl.textContent = res.state.charAt(0).toUpperCase() + res.state.slice(1);
      } else {
        this.diagPermissionEl.textContent = 'Ready';
      }
    } catch {
      this.diagPermissionEl.textContent = 'Ready';
    }
  }

  /**
   * Waveform Renderer (Zero Mock Data):
   *   - Idle / No Valid Stream: Flat zero baseline + subtle idle sweep indicator.
   *   - Active Valid Signal: Plots genuine filteredWaveformSample buffer with AGC.
   */
  private startWaveformLoop(): void {
    let sweepProgress = 0;
    let rollingMaxAmp = 0.02;

    const draw = () => {
      if (this.waveformCtx && this.waveformCanvas) {
        const w = this.waveformCanvas.width;
        const h = this.waveformCanvas.height;

        if (w > 0 && h > 0) {
          const dpr = window.devicePixelRatio || 1;
          this.waveformCtx.clearRect(0, 0, w, h);

          // Subtle oscilloscope grid
          this.waveformCtx.strokeStyle = 'rgba(255, 255, 255, 0.045)';
          this.waveformCtx.lineWidth = 1 * dpr;
          const gridSpacing = 20 * dpr;
          this.waveformCtx.beginPath();
          for (let gx = 0; gx <= w; gx += gridSpacing) {
            this.waveformCtx.moveTo(gx, 0);
            this.waveformCtx.lineTo(gx, h);
          }
          for (let gy = 0; gy <= h; gy += gridSpacing) {
            this.waveformCtx.moveTo(0, gy);
            this.waveformCtx.lineTo(w, gy);
          }
          this.waveformCtx.stroke();

          const centerY = h / 2;
          const isScanning = this.coordinator.isScanRunning();
          const points = this.waveformPoints;

          if (isScanning && this.hasActiveSignalSamples && !this.isCalculationFrozen && points.length >= 10) {
            // Plot REAL filtered capillary PPG samples strictly from DSP
            let localMax = 0.001;
            const tailStart = Math.max(0, points.length - 60);
            for (let k = tailStart; k < points.length; k++) {
              const absVal = Math.abs(points[k]);
              if (absVal > localMax) localMax = absVal;
            }
            rollingMaxAmp = rollingMaxAmp * 0.94 + localMax * 0.06;
            const maxH = h * 0.38;
            const normScale = maxH / Math.max(0.006, rollingMaxAmp);

            const displayCount = Math.min(points.length, 90);
            const startIndex = points.length - displayCount;
            const stepX = w / (displayCount - 1);

            this.waveformCtx.strokeStyle = '#ffffff';
            this.waveformCtx.lineWidth = 2.0 * dpr;
            this.waveformCtx.shadowColor = 'rgba(255, 255, 255, 0.7)';
            this.waveformCtx.shadowBlur = 5 * dpr;
            this.waveformCtx.lineCap = 'round';
            this.waveformCtx.lineJoin = 'round';
            this.waveformCtx.beginPath();

            let prevX = 0;
            let prevY = centerY - Math.max(-maxH, Math.min(maxH, points[startIndex] * normScale));
            this.waveformCtx.moveTo(prevX, prevY);

            for (let idx = 1; idx < displayCount; idx++) {
              const currX = idx * stepX;
              const val = points[startIndex + idx] || 0;
              const currY = centerY - Math.max(-maxH, Math.min(maxH, val * normScale));
              const midX = (prevX + currX) / 2;
              const midY = (prevY + currY) / 2;
              this.waveformCtx.quadraticCurveTo(prevX, prevY, midX, midY);
              prevX = currX;
              prevY = currY;
            }
            this.waveformCtx.lineTo(prevX, prevY);
            this.waveformCtx.stroke();
            this.waveformCtx.shadowBlur = 0;
          } else {
            // Flat zero baseline with a subtle idle sweep line (NO fake heartbeat!)
            this.waveformCtx.strokeStyle = 'rgba(255, 255, 255, 0.25)';
            this.waveformCtx.lineWidth = 1.4 * dpr;
            this.waveformCtx.beginPath();
            this.waveformCtx.moveTo(0, centerY);
            this.waveformCtx.lineTo(w, centerY);
            this.waveformCtx.stroke();

            // Subtle sweeping cursor along the zero baseline
            sweepProgress = (sweepProgress + 0.006) % 1;
            const sweepX = sweepProgress * w;
            const grad = this.waveformCtx.createLinearGradient(
              Math.max(0, sweepX - 48 * dpr),
              centerY,
              sweepX,
              centerY
            );
            grad.addColorStop(0, 'rgba(255, 255, 255, 0)');
            grad.addColorStop(1, 'rgba(255, 255, 255, 0.75)');

            this.waveformCtx.strokeStyle = grad;
            this.waveformCtx.lineWidth = 2.0 * dpr;
            this.waveformCtx.beginPath();
            this.waveformCtx.moveTo(Math.max(0, sweepX - 48 * dpr), centerY);
            this.waveformCtx.lineTo(sweepX, centerY);
            this.waveformCtx.stroke();
          }
        }
      }

      this.waveformAnimId = requestAnimationFrame(draw);
    };

    draw();
  }

  private initUpdateListeners(): void {
    if (this.btnCheckUpdates) {
      this.btnCheckUpdates.addEventListener('click', () => this.handleManualCheckUpdates());
    }

    if (this.btnOpenSourceSettings) {
      this.btnOpenSourceSettings.addEventListener('click', () => {
        UpdateService.openUnknownSourcesSettings();
      });
    }

    if (this.modalBtnOpenSettings) {
      this.modalBtnOpenSettings.addEventListener('click', () => {
        UpdateService.openUnknownSourcesSettings();
        setTimeout(() => {
          this.refreshUpdateStatus();
        }, 1000);
      });
    }

    if (this.modalUpdateCloseBtn) {
      this.modalUpdateCloseBtn.addEventListener('click', () => this.closeUpdateModal());
    }

    if (this.modalBtnDismiss) {
      this.modalBtnDismiss.addEventListener('click', () => this.closeUpdateModal());
    }

    if (this.modalBtnInstall) {
      this.modalBtnInstall.addEventListener('click', () => this.executePendingUpdate());
    }

    // Native bridge custom event listeners
    window.addEventListener('onUpdateDownloadStarted', () => {
      if (this.modalDownloadProgressContainer) {
        this.modalDownloadProgressContainer.style.display = 'flex';
      }
      if (this.modalDownloadStatusLabel) {
        this.modalDownloadStatusLabel.textContent = 'Downloading APK update via Android Manager...';
      }
      if (this.modalBtnInstall) {
        this.modalBtnInstall.disabled = true;
        this.modalBtnInstall.textContent = 'Downloading...';
      }
    });

    window.addEventListener('onUpdateDownloadComplete', () => {
      if (this.modalDownloadStatusLabel) {
        this.modalDownloadStatusLabel.textContent = 'Download complete! Opening package installer...';
      }
      if (this.modalBtnInstall) {
        this.modalBtnInstall.disabled = false;
        this.modalBtnInstall.textContent = 'Install';
      }
    });

    window.addEventListener('onUpdateInstallerLaunched', () => {
      this.closeUpdateModal();
    });

    window.addEventListener('onUpdateError', (e: any) => {
      const msg = e?.detail || 'An error occurred during update';
      if (this.modalDownloadStatusLabel) {
        this.modalDownloadStatusLabel.textContent = `Update Error: ${msg}`;
      }
      if (this.modalBtnInstall) {
        this.modalBtnInstall.disabled = false;
        this.modalBtnInstall.textContent = 'Retry Install';
      }
    });

    // Check again when app comes back to foreground
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'visible') {
        this.refreshUpdateStatus();
      }
    });
  }

  private refreshUpdateStatus(): void {
    const info = UpdateService.getInstalledVersionInfo();
    const isNative = UpdateService.isNativeAndroid();
    const canInstall = UpdateService.canRequestPackageInstalls();

    if (this.updateCurrentVersionEl) {
      this.updateCurrentVersionEl.textContent = `v${info.versionName} (Build ${info.versionCode})`;
    }

    if (this.updatePermissionStatusEl) {
      if (isNative) {
        this.updatePermissionStatusEl.textContent = canInstall ? 'Allowed' : 'Not Allowed (Requires Settings)';
        this.updatePermissionStatusEl.style.color = canInstall ? 'var(--accent-green)' : 'var(--accent-amber)';
        if (this.btnOpenSourceSettings) {
          this.btnOpenSourceSettings.style.display = canInstall ? 'none' : 'block';
        }
      } else {
        this.updatePermissionStatusEl.textContent = 'Browser Sideload (PWA)';
        this.updatePermissionStatusEl.style.color = 'var(--text-secondary)';
        if (this.btnOpenSourceSettings) {
          this.btnOpenSourceSettings.style.display = 'none';
        }
      }
    }

    // Sync modal warning box & CTA state if modal is open
    if (this.modalUnknownSourceWarning && this.activePendingUpdate) {
      const requiresPermission = isNative && !canInstall;
      this.modalUnknownSourceWarning.style.display = requiresPermission ? 'flex' : 'none';
      if (this.modalBtnInstall && !this.modalBtnInstall.disabled) {
        this.modalBtnInstall.textContent = requiresPermission ? 'Authorize & Install' : 'Download & Install';
      }
    }
  }

  private async checkForUpdatesSilently(): Promise<void> {
    try {
      const res = await UpdateService.checkForUpdates();
      if (res.hasUpdate) {
        this.activePendingUpdate = res;
        this.showUpdateModal(res);
      }
    } catch {
      // Non-blocking silent background check
    }
  }

  private async handleManualCheckUpdates(): Promise<void> {
    if (!this.btnCheckUpdates) return;
    this.btnCheckUpdates.disabled = true;
    this.btnCheckUpdates.textContent = 'Checking Server...';
    if (this.updateStatusMsgEl) {
      this.updateStatusMsgEl.textContent = 'Querying release version manifest...';
    }

    try {
      const res = await UpdateService.checkForUpdates();
      this.activePendingUpdate = res;
      this.refreshUpdateStatus();

      if (res.hasUpdate) {
        if (this.updateStatusMsgEl) {
          this.updateStatusMsgEl.textContent = `Update available: v${res.latestVersion}. Tap below to install.`;
          this.updateStatusMsgEl.style.color = 'var(--accent-green)';
        }
        this.showUpdateModal(res);
      } else {
        if (this.updateStatusMsgEl) {
          this.updateStatusMsgEl.textContent = `TriageLens is up to date (v${res.currentVersion}).`;
          this.updateStatusMsgEl.style.color = 'var(--text-secondary)';
        }
      }
    } catch (err: any) {
      if (this.updateStatusMsgEl) {
        this.updateStatusMsgEl.textContent = 'Failed to check for updates. Check connection.';
        this.updateStatusMsgEl.style.color = 'var(--accent-red)';
      }
    } finally {
      this.btnCheckUpdates.disabled = false;
      this.btnCheckUpdates.textContent = 'Check for Updates';
    }
  }

  private showUpdateModal(result: UpdateCheckResult): void {
    if (!this.updateModalBackdrop) return;

    this.modalUpdateTitle.textContent = result.title;
    this.modalUpdateVersionTag.textContent = `v${result.latestVersion} (Build ${result.latestVersionCode})`;
    this.modalUpdateDesc.textContent = `A newer release of TriageLens is available for your device (Installed: v${result.currentVersion}).`;

    // Populate release notes
    this.modalNotesList.innerHTML = '';
    result.releaseNotes.forEach((note) => {
      const li = document.createElement('li');
      li.textContent = note;
      this.modalNotesList.appendChild(li);
    });

    const isNative = UpdateService.isNativeAndroid();
    const canInstall = UpdateService.canRequestPackageInstalls();
    const requiresPermission = isNative && !canInstall;

    if (this.modalUnknownSourceWarning) {
      this.modalUnknownSourceWarning.style.display = requiresPermission ? 'flex' : 'none';
    }

    if (this.modalDownloadProgressContainer) {
      this.modalDownloadProgressContainer.style.display = 'none';
    }

    if (this.modalBtnInstall) {
      this.modalBtnInstall.disabled = false;
      this.modalBtnInstall.textContent = requiresPermission ? 'Authorize & Install' : 'Download & Install';
    }

    this.updateModalBackdrop.style.display = 'flex';
  }

  private closeUpdateModal(): void {
    if (this.updateModalBackdrop) {
      this.updateModalBackdrop.style.display = 'none';
    }
  }

  private executePendingUpdate(): void {
    if (!this.activePendingUpdate) return;

    const isNative = UpdateService.isNativeAndroid();
    const canInstall = UpdateService.canRequestPackageInstalls();

    if (isNative && !canInstall) {
      // Permission not yet granted, launch settings directly
      UpdateService.openUnknownSourcesSettings();
      if (this.modalDownloadStatusLabel) {
        this.modalDownloadStatusLabel.textContent = 'Please enable "Allow from this source" in Android Settings and return.';
      }
      if (this.modalDownloadProgressContainer) {
        this.modalDownloadProgressContainer.style.display = 'flex';
      }
      return;
    }

    if (this.modalDownloadProgressContainer) {
      this.modalDownloadProgressContainer.style.display = 'flex';
    }
    if (this.modalDownloadStatusLabel) {
      this.modalDownloadStatusLabel.textContent = 'Starting download...';
    }
    if (this.modalBtnInstall) {
      this.modalBtnInstall.disabled = true;
      this.modalBtnInstall.textContent = 'Downloading...';
    }

    UpdateService.startUpdate(this.activePendingUpdate.apkUrl);
  }
}

document.addEventListener('DOMContentLoaded', () => {
  new TriageAppUI();
});
