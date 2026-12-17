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
  NerveZoneOverlay,
  QualityDiagnostic,
  ScanMode,
  TriageState,
  VitalsBaselineDelta,
  VitalsTelemetry,
} from '../types/triage';
import { TriageCoordinator } from '../core/TriageCoordinator';
import { FaceMeshEngine } from '../core/FaceMeshEngine';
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
  EMERGENCY_ADVICE,
  MEDICAL_DISCLAIMER,
} from '../services/triageCompanion';
import { UpdateService, UpdateCheckResult } from '../services/updateService';
import {
  isProfileComplete,
  loadUserProfile,
  saveUserProfile,
  sanitizeProfileAge,
  sanitizeProfileName,
  sanitizeProfileSex,
  type ProfileSex,
} from '../services/userProfile';

type AppTab = 'scanner' | 'mode' | 'history' | 'settings';

const SETTINGS_STORAGE_KEY = 'triagelens_settings_v1';

// Face feature contours (eyes, brows, lips, nose) mapped to positions in the overlay landmark subset.
const OVERLAY_FEATURE_STROKES = FaceMeshEngine.OVERLAY_FEATURE_PATHS.map((path) => ({
  closed: path.closed,
  positions: path.indices.map((idx) => FaceMeshEngine.OVERLAY_LANDMARK_INDICES.indexOf(idx)),
}));

interface PersistedSettings {
  autoLowLightBoost: boolean;
  voiceGuidance: boolean;
  breathCoach: boolean;
  vitalLensEnabled?: boolean;
  vitalLensApiKey?: string;
}

class TriageAppUI {
  private coordinator: TriageCoordinator;
  private currentMode: ScanMode = 'face';
  private isStartingScan: boolean = false;
  private scanRequestSeq: number = 0;
  private guidanceRequestSeq: number = 0;
  private isVoiceEnabled: boolean = true;
  private isAutoLightEnabled: boolean = true;
  private isVitalLensEnabled: boolean = false;
  private vitalLensApiKey: string = '';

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
  private faceOverlayCanvas!: HTMLCanvasElement;
  private faceOverlayCtx: CanvasRenderingContext2D | null = null;
  private faceTargetBox!: HTMLElement;
  private fingerTargetBox!: HTMLElement;
  private cameraStatusText!: HTMLElement;
  private progressBar!: HTMLElement;
  private waveformModeLabel!: HTMLElement;
  private waveformCanvas!: HTMLCanvasElement;
  private waveformCtx!: CanvasRenderingContext2D;
  private btnTorchToggle!: HTMLButtonElement;
  private torchStatusLabel!: HTMLElement;
  private lowLightBadge!: HTMLElement;
  private waveformResizeObserver: ResizeObserver | null = null;

  // 6 Metric Cards DOM
  private hrEl!: HTMLElement;
  private hrUnitEl!: HTMLElement;
  private rrEl!: HTMLElement;
  private rrUnitEl!: HTMLElement;
  private sqiEl!: HTMLElement;
  private sqiUnitEl!: HTMLElement;
  private asymmetryEl!: HTMLElement;
  private asymmetrySubEl!: HTMLElement;
  private nerveZoneStrip: HTMLElement | null = null;
  private nerveZoneSignature = '';
  private nerveStripHideTimer: number | null = null;
  private smoothedOverlayLandmarks: Array<{ x: number; y: number }> | null = null;
  private lastOverlayValidAt: number = 0;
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
  private clearConfirmTimer: ReturnType<typeof setTimeout> | null = null;
  private isConfirmingClear: boolean = false;
  private exportConfirmTimer: ReturnType<typeof setTimeout> | null = null;
  private isConfirmingExport: boolean = false;

  // Emergency banner shown in the clinical report for CRITICAL results
  private emergencyBanner: HTMLElement | null = null;

  // Settings Tab DOM
  private diagOfflineModelsEl!: HTMLElement;
  private diagPermissionEl!: HTMLElement;
  private btnToggleAutoLight!: HTMLButtonElement;
  private btnToggleVoice!: HTMLButtonElement;
  private btnTogglePacer!: HTMLButtonElement;
  private isPacerEnabled: boolean = false;
  private btnToggleVitalLens!: HTMLButtonElement;
  private inputVitalLensKey!: HTMLInputElement;
  private vitalLensStatusNote!: HTMLElement;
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
  private modalReleaseNotesBox!: HTMLElement;
  private modalNotesList!: HTMLElement;
  private modalDownloadProgressContainer!: HTMLElement;
  private modalDownloadProgressTrack!: HTMLElement;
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

  // Waveform & BPM Trend rolling buffers (only populated with real filtered samples)
  private readonly waveformPoints: number[] = [];
  private readonly bpmHistoryPoints: Array<{ tSec: number; bpm: number }> = [];
  private chartViewMode: 'wave' | 'bpm' = 'wave';
  private btnChartWave: HTMLButtonElement | null = null;
  private btnChartBpm: HTMLButtonElement | null = null;
  private waveformAnimId: number | null = null;
  private scanStartPerfTime: number = 0;
  private isSpeaking: boolean = false;
  private isScreenFillLatched: boolean = false;

  constructor() {
    this.coordinator = new TriageCoordinator({
      scanDurationMs: 15000,
      calibrationDurationMs: 2500,
      sampleRateHz: 30,
      sqiThreshold: 0.65,
      asymmetryAlertThreshold: 0.12,
      minLumaThreshold: 42,
      qualityFailureTimeoutMs: 4000,
    });

    const isAppContext = this.isAppShellActive();
    if (!isAppContext) {
      // Landing page only: run lightweight 3D scroll/lighting effects, never start camera
      this.initLandingEffects();
      return;
    }

    // Strip landing markup completely inside Native APK or `/app`
    document.documentElement.classList.add('is-native-app');
    document.getElementById('landing-view')?.remove();

    this.loadPersistedSettings();
    this.initDom();
    this.initCoordinatorCallbacks();
    this.setIdleStateDisplay();
    this.refreshHistory();
    this.refreshDiagnostics();
    this.startWaveformLoop();
    this.refreshUpdateStatus();
    this.checkForUpdatesSilently();
    this.initOnboarding();
  }

  private haptic(pattern: number | number[]): void {
    try {
      if (typeof navigator !== 'undefined' && typeof navigator.vibrate === 'function') {
        navigator.vibrate(pattern);
      }
    } catch {
      // Ignore devices without vibration support
    }
  }

  private initOnboarding(): void {
    const overlay = document.getElementById('onboarding-overlay');
    if (!overlay) return;

    const steps: Record<number, HTMLElement> = {
      1: document.getElementById('onboarding-step-1') as HTMLElement,
      2: document.getElementById('onboarding-step-2') as HTMLElement,
      3: document.getElementById('onboarding-step-3') as HTMLElement,
      4: document.getElementById('onboarding-step-4') as HTMLElement,
      5: document.getElementById('onboarding-step-5') as HTMLElement,
    };
    const stepLabel = document.getElementById('onboarding-step-label');
    const progressFill = document.getElementById('onboarding-progress-fill');
    const nameInput = document.getElementById('ob-name') as HTMLInputElement | null;
    const nameInitialEl = document.getElementById('ob-name-initial');
    const namePreviewEl = document.getElementById('ob-name-preview');
    const ageInput = document.getElementById('ob-age') as HTMLInputElement | null;
    const ageDialEl = document.getElementById('ob-age-dial');
    const agePreviewEl = document.getElementById('ob-age-preview');
    const ageBracketEl = document.getElementById('ob-age-bracket');
    const ageQuickChips = Array.from(overlay.querySelectorAll<HTMLButtonElement>('.ob-quick-chip'));
    const sexSelect = document.getElementById('ob-sex') as HTMLSelectElement | null;
    const sexTiles = Array.from(overlay.querySelectorAll<HTMLButtonElement>('.ob-sex-tile'));
    const errorNameEl = document.getElementById('ob-error-name');
    const errorAgeEl = document.getElementById('ob-error-age');
    const errorSexEl = document.getElementById('ob-error-sex');
    const genderNextBtn = document.getElementById('ob-gender-next');
    const summaryName = document.getElementById('profile-summary-name');
    const summaryAge = document.getElementById('profile-summary-age');
    const summarySex = document.getElementById('profile-summary-sex');
    const profileLine = document.getElementById('drawer-profile-line');
    const slides = Array.from(overlay.querySelectorAll<HTMLElement>('.ob-slide'));
    const dots = Array.from(overlay.querySelectorAll<HTMLElement>('.ob-dot'));
    const tutPrev = document.getElementById('ob-tutorial-back');
    const tutNext = document.getElementById('ob-tut-next');
    const finishBtn = document.getElementById('ob-finish');
    const totalSlides = slides.length > 0 ? slides.length : 1;

    const sexLabels: Record<ProfileSex, string> = {
      '': 'Not set',
      female: 'Female',
      male: 'Male',
      other: 'Other',
      prefer_not: 'Prefer not to say',
    };

    const stepLabels: Record<number, string> = {
      1: 'Welcome',
      2: '1 / 3 · Name',
      3: '2 / 3 · Age',
      4: '3 / 3 · Gender',
      5: 'Guide',
    };

    let profile = loadUserProfile();
    let fromSettings = false;
    let currentStep = 1;
    let tutorialSlide = 1;

    const renderSummary = () => {
      if (summaryName) summaryName.textContent = profile.name || 'Not set';
      if (summaryAge) summaryAge.textContent = profile.age !== null ? `${profile.age} years` : 'Not set';
      if (summarySex) summarySex.textContent = sexLabels[profile.sex] ?? 'Not set';
      if (profileLine) profileLine.textContent = profile.name ? `Prepared for ${profile.name}` : '';
    };

    const syncNameVisuals = () => {
      const clean = sanitizeProfileName(nameInput?.value ?? '');
      if (nameInitialEl) nameInitialEl.textContent = clean ? clean.charAt(0).toUpperCase() : 'T';
      if (namePreviewEl) namePreviewEl.textContent = clean ? `Prepared for ${clean}` : 'Prepared for you';
    };

    const syncAgeVisuals = () => {
      const parsed = sanitizeProfileAge(ageInput?.value.trim() ?? '');
      if (agePreviewEl) agePreviewEl.textContent = parsed !== null ? String(parsed) : '--';
      if (ageBracketEl) {
        if (parsed === null) ageBracketEl.textContent = 'Tap a preset or enter age';
        else if (parsed < 18) ageBracketEl.textContent = 'Youth baseline (under 18)';
        else if (parsed < 40) ageBracketEl.textContent = `Adult · ${parsed} years`;
        else if (parsed < 65) ageBracketEl.textContent = `Mature adult · ${parsed} years`;
        else ageBracketEl.textContent = `Senior · ${parsed} years`;
      }
      if (ageDialEl) {
        const deg = parsed !== null ? Math.round((parsed / 100) * 320) : 0;
        ageDialEl.style.setProperty('--age-deg', `${deg}deg`);
      }
      ageQuickChips.forEach((chip) => {
        const val = Number(chip.getAttribute('data-age'));
        chip.classList.toggle('active', parsed !== null && val === parsed);
      });
    };

    const syncSexVisuals = (val: ProfileSex) => {
      if (sexSelect) sexSelect.value = val;
      sexTiles.forEach((tile) => {
        const selected = tile.getAttribute('data-sex') === val;
        tile.classList.toggle('active', selected);
        tile.setAttribute('aria-checked', String(selected));
      });
    };

    const prefillInputs = () => {
      if (nameInput) nameInput.value = profile.name;
      if (ageInput) ageInput.value = profile.age !== null ? String(profile.age) : '';
      syncNameVisuals();
      syncAgeVisuals();
      syncSexVisuals(profile.sex);
    };

    const clearAllErrors = () => {
      if (errorNameEl) errorNameEl.hidden = true;
      if (errorAgeEl) errorAgeEl.hidden = true;
      if (errorSexEl) errorSexEl.hidden = true;
    };

    const showFieldError = (el: HTMLElement | null, message: string) => {
      if (!el) return;
      el.textContent = message;
      el.hidden = false;
      this.haptic([12, 40, 12]);
    };

    const showTutorialSlide = (index: number, dir: 'forward' | 'back' = 'forward') => {
      tutorialSlide = Math.min(totalSlides, Math.max(1, index));
      slides.forEach((slide, i) => {
        slide.hidden = i + 1 !== tutorialSlide;
      });
      dots.forEach((dot, i) => {
        dot.classList.toggle('active', i + 1 === tutorialSlide);
        dot.classList.toggle('done', i + 1 < tutorialSlide);
      });
      if (tutPrev) {
        tutPrev.textContent = tutorialSlide === 1 ? (fromSettings ? 'Close' : 'Back') : 'Previous';
      }
      if (tutNext) tutNext.hidden = tutorialSlide === totalSlides;
      if (finishBtn) finishBtn.hidden = tutorialSlide !== totalSlides;
      const activeSlide = slides[tutorialSlide - 1];
      if (activeSlide) {
        activeSlide.classList.remove('ob-slide-forward', 'ob-slide-back');
        void activeSlide.offsetWidth;
        activeSlide.classList.add(dir === 'back' ? 'ob-slide-back' : 'ob-slide-forward');
      }
    };

    const showStep = (step: number, dir: 'forward' | 'back' = 'forward') => {
      currentStep = step;
      for (const key of [1, 2, 3, 4, 5]) {
        const el = steps[key];
        if (!el) continue;
        el.hidden = key !== step;
        if (key === step) {
          el.classList.remove('ob-step-forward', 'ob-step-back');
          void el.offsetWidth;
          el.classList.add(dir === 'back' ? 'ob-step-back' : 'ob-step-forward');
        }
      }
      if (stepLabel) {
        stepLabel.textContent = stepLabels[step] ?? 'Setup';
      }
      if (progressFill) {
        progressFill.style.width = `${Math.round((step / 5) * 100)}%`;
      }
      if (genderNextBtn) {
        genderNextBtn.textContent = fromSettings ? 'Save' : 'Continue';
      }
      clearAllErrors();
      if (step === 2) setTimeout(() => nameInput?.focus(), 90);
      if (step === 3) setTimeout(() => ageInput?.focus(), 90);
      if (step === 5) {
        showTutorialSlide(1, 'forward');
        setTimeout(() => tutNext?.focus(), 90);
      }
      overlay.scrollTop = 0;
      this.haptic(10);
    };

    const openOverlay = (step: number, openedFromSettings: boolean) => {
      fromSettings = openedFromSettings;
      profile = loadUserProfile();
      prefillInputs();
      overlay.hidden = false;
      document.body.style.overflow = 'hidden';
      showStep(step, 'forward');
    };

    const closeOverlay = () => {
      overlay.hidden = true;
      document.body.style.overflow = '';
      renderSummary();
    };

    const validateName = (): string | null => {
      const name = sanitizeProfileName(nameInput?.value ?? '');
      if (!name) {
        showFieldError(errorNameEl, 'Enter your first name to continue.');
        nameInput?.focus();
        return null;
      }
      return name;
    };

    const validateAge = (): number | null => {
      const rawAge = ageInput?.value.trim() ?? '';
      const parsedAge = sanitizeProfileAge(rawAge);
      if (rawAge === '' || parsedAge === null) {
        showFieldError(errorAgeEl, 'Enter an age between 1 and 120.');
        ageInput?.focus();
        return null;
      }
      return parsedAge;
    };

    const validateSex = (): ProfileSex => {
      const sex = sanitizeProfileSex(sexSelect?.value ?? '');
      if (!sex) {
        showFieldError(errorSexEl, 'Choose one option to continue.');
        return '';
      }
      return sex;
    };

    const readAllProfileFields = (): { ok: boolean; name: string; age: number | null; sex: ProfileSex } => {
      const name = validateName();
      if (!name) {
        showStep(2, 'back');
        showFieldError(errorNameEl, 'Enter your first name to continue.');
        return { ok: false, name: '', age: null, sex: '' };
      }
      const age = validateAge();
      if (age === null) {
        showStep(3, 'back');
        showFieldError(errorAgeEl, 'Enter an age between 1 and 120.');
        return { ok: false, name: '', age: null, sex: '' };
      }
      const sex = validateSex();
      if (!sex) {
        showStep(4, 'back');
        showFieldError(errorSexEl, 'Choose one option to continue.');
        return { ok: false, name: '', age: null, sex: '' };
      }
      return { ok: true, name, age, sex };
    };

    nameInput?.addEventListener('input', () => {
      clearAllErrors();
      syncNameVisuals();
    });

    ageInput?.addEventListener('input', () => {
      clearAllErrors();
      syncAgeVisuals();
    });

    ageQuickChips.forEach((chip) => {
      chip.addEventListener('click', () => {
        const val = chip.getAttribute('data-age');
        if (val && ageInput) {
          ageInput.value = val;
          clearAllErrors();
          syncAgeVisuals();
          this.haptic(8);
        }
      });
    });

    sexTiles.forEach((tile) => {
      tile.addEventListener('click', () => {
        const val = sanitizeProfileSex(tile.getAttribute('data-sex'));
        if (!val) return;
        clearAllErrors();
        syncSexVisuals(val);
        this.haptic(10);
      });
    });

    document.getElementById('ob-start')?.addEventListener('click', () => showStep(2, 'forward'));

    document.getElementById('ob-name-back')?.addEventListener('click', () => {
      if (fromSettings) closeOverlay();
      else showStep(1, 'back');
    });

    document.getElementById('ob-name-next')?.addEventListener('click', () => {
      if (!validateName()) return;
      showStep(3, 'forward');
    });

    document.getElementById('ob-age-back')?.addEventListener('click', () => showStep(2, 'back'));

    document.getElementById('ob-age-next')?.addEventListener('click', () => {
      if (validateAge() === null) return;
      showStep(4, 'forward');
    });

    document.getElementById('ob-gender-back')?.addEventListener('click', () => showStep(3, 'back'));

    genderNextBtn?.addEventListener('click', () => {
      const inputs = readAllProfileFields();
      if (!inputs.ok) return;
      profile = saveUserProfile({
        name: inputs.name,
        age: inputs.age,
        sex: inputs.sex,
        onboarded: fromSettings ? profile.onboarded : false,
      });
      renderSummary();
      if (fromSettings) closeOverlay();
      else showStep(5, 'forward');
    });

    tutPrev?.addEventListener('click', () => {
      if (tutorialSlide > 1) showTutorialSlide(tutorialSlide - 1, 'back');
      else if (fromSettings) closeOverlay();
      else showStep(4, 'back');
    });

    tutNext?.addEventListener('click', () => {
      if (tutorialSlide < totalSlides) showTutorialSlide(tutorialSlide + 1, 'forward');
    });

    finishBtn?.addEventListener('click', () => {
      const inputs = readAllProfileFields();
      if (!inputs.ok) return;
      profile = saveUserProfile({
        name: inputs.name,
        age: inputs.age,
        sex: inputs.sex,
        onboarded: true,
      });
      this.haptic([16, 30, 16]);
      closeOverlay();
    });

    nameInput?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        document.getElementById('ob-name-next')?.click();
      }
    });

    ageInput?.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        document.getElementById('ob-age-next')?.click();
      }
    });

    document.getElementById('btn-edit-profile')?.addEventListener('click', () => openOverlay(2, true));
    document.getElementById('btn-replay-tutorial')?.addEventListener('click', () => openOverlay(5, true));

    overlay.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && fromSettings) closeOverlay();
    });

    renderSummary();

    if (!profile.onboarded) {
      openOverlay(1, false);
    } else if (!isProfileComplete(profile)) {
      if (!sanitizeProfileName(profile.name)) openOverlay(2, false);
      else if (sanitizeProfileAge(profile.age) === null) openOverlay(3, false);
      else openOverlay(4, false);
    }
    void currentStep;
  }

  private loadPersistedSettings(): void {
    try {
      const raw = window.localStorage?.getItem(SETTINGS_STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<PersistedSettings>;
        if (typeof parsed.autoLowLightBoost === 'boolean') {
          this.isAutoLightEnabled = parsed.autoLowLightBoost;
        }
        if (typeof parsed.voiceGuidance === 'boolean') {
          this.isVoiceEnabled = parsed.voiceGuidance;
        }
        if (typeof parsed.breathCoach === 'boolean') {
          this.isPacerEnabled = parsed.breathCoach;
        }
        if (typeof parsed.vitalLensEnabled === 'boolean') {
          this.isVitalLensEnabled = parsed.vitalLensEnabled;
        }
        if (typeof parsed.vitalLensApiKey === 'string') {
          this.vitalLensApiKey = parsed.vitalLensApiKey.trim();
        }
      }
    } catch {
      // Safe fallback to defaults when storage is unavailable
    }
    this.coordinator.setAutoLowLightBoost(this.isAutoLightEnabled);
    this.coordinator.setVitalLensCloud(this.isVitalLensEnabled, this.vitalLensApiKey);
  }

  private savePersistedSettings(): void {
    try {
      const payload: PersistedSettings = {
        autoLowLightBoost: this.isAutoLightEnabled,
        voiceGuidance: this.isVoiceEnabled,
        breathCoach: this.isPacerEnabled,
        vitalLensEnabled: this.isVitalLensEnabled,
        vitalLensApiKey: this.vitalLensApiKey,
      };
      window.localStorage?.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Ignore quota/private-mode storage errors
    }
  }

  private isAppShellActive(): boolean {
    let capNative = false;
    try {
      capNative = typeof Capacitor?.isNativePlatform === 'function' && Capacitor.isNativePlatform();
    } catch {}

    const isProtoNative =
      window.location.protocol === 'capacitor:' || window.location.protocol === 'ionic:';
    const isLocalSecureHost =
      window.location.hostname === 'localhost' &&
      (window.location.protocol === 'https:' || window.location.protocol === 'capacitor:' || window.location.protocol === 'ionic:');
    const isAndroidWebView =
      /Android/i.test(navigator.userAgent) &&
      (/; wv\)/i.test(navigator.userAgent) || isLocalSecureHost);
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
    this.faceOverlayCanvas = document.getElementById('face-overlay-canvas') as HTMLCanvasElement;
    this.faceOverlayCtx = this.faceOverlayCanvas?.getContext('2d') ?? null;
    this.faceTargetBox = document.getElementById('face-target-box') as HTMLElement;
    this.fingerTargetBox = document.getElementById('finger-target-box') as HTMLElement;
    this.cameraStatusText = document.getElementById('camera-status-text') as HTMLElement;
    this.progressBar = document.getElementById('scan-progress-bar') as HTMLElement;
    this.waveformModeLabel = document.getElementById('waveform-mode-label') as HTMLElement;
    this.waveformCanvas = document.getElementById('waveform-canvas') as HTMLCanvasElement;
    this.waveformCtx = this.waveformCanvas.getContext('2d')!;
    this.btnTorchToggle = document.getElementById('btn-torch-toggle') as HTMLButtonElement;
    this.torchStatusLabel = document.getElementById('torch-status-label') as HTMLElement;
    this.lowLightBadge = document.getElementById('low-light-badge') as HTMLElement;
    this.nerveZoneStrip = document.getElementById('nerve-zone-strip');

    const markVideoReady = () => {
      if (this.videoEl.srcObject && this.videoEl.readyState >= 2 && (this.coordinator.isScanRunning() || this.isStartingScan)) {
        this.cameraPillFrame.classList.add('has-video-frame');
      }
    };
    this.videoEl.addEventListener('loadeddata', markVideoReady);
    this.videoEl.addEventListener('playing', markVideoReady);
    this.videoEl.addEventListener('emptied', () => {
      this.cameraPillFrame.classList.remove('has-video-frame');
    });

    this.btnTorchToggle?.addEventListener('click', async () => {
      const cam = this.coordinator.getCameraManager();
      if (!this.coordinator.isScanRunning() || !cam.isTorchSupported()) return;
      const next = !cam.isTorchOn();
      await cam.setTorch(next);
      this.syncTorchToggleUi();
    });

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
    this.btnChartWave = document.getElementById('btn-chart-wave') as HTMLButtonElement | null;
    this.btnChartBpm = document.getElementById('btn-chart-bpm') as HTMLButtonElement | null;

    const setChartView = (mode: 'wave' | 'bpm') => {
      this.chartViewMode = mode;
      this.btnChartWave?.classList.toggle('active', mode === 'wave');
      this.btnChartBpm?.classList.toggle('active', mode === 'bpm');
      this.btnChartWave?.setAttribute('aria-selected', String(mode === 'wave'));
      this.btnChartBpm?.setAttribute('aria-selected', String(mode === 'bpm'));
    };
    this.btnChartWave?.addEventListener('click', () => setChartView('wave'));
    this.btnChartBpm?.addEventListener('click', () => setChartView('bpm'));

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
      const sessions = listSessions(1);
      if (sessions.length === 0) return;

      if (!this.isConfirmingClear) {
        this.isConfirmingClear = true;
        this.btnClearHistory.textContent = 'Confirm?';
        this.btnClearHistory.classList.add('confirming');
        if (this.clearConfirmTimer !== null) clearTimeout(this.clearConfirmTimer);
        this.clearConfirmTimer = setTimeout(() => {
          this.resetClearConfirmState();
        }, 3000);
        return;
      }

      this.resetClearConfirmState();
      clearSessions();
      this.refreshHistory();
    });

    this.btnExportHistory.addEventListener('click', () => {
      const sessions = listSessions(1);
      if (sessions.length === 0) return;

      // Two-step confirm so health data is only exported after a deliberate second tap.
      if (!this.isConfirmingExport) {
        this.isConfirmingExport = true;
        this.btnExportHistory.textContent = 'Confirm?';
        this.btnExportHistory.classList.add('confirming');
        if (this.exportConfirmTimer !== null) clearTimeout(this.exportConfirmTimer);
        this.exportConfirmTimer = setTimeout(() => {
          this.resetExportConfirmState();
        }, 3000);
        return;
      }

      this.resetExportConfirmState();
      this.exportHistoryJson();
    });

    // Settings tab elements
    this.diagOfflineModelsEl = document.getElementById('diag-offline-models') as HTMLElement;
    this.diagPermissionEl = document.getElementById('diag-permission') as HTMLElement;
    this.btnToggleAutoLight = document.getElementById('btn-toggle-autolight') as HTMLButtonElement;
    this.btnToggleVoice = document.getElementById('btn-toggle-voice') as HTMLButtonElement;
    this.btnTogglePacer = document.getElementById('btn-toggle-pacer') as HTMLButtonElement;
    this.btnToggleVitalLens = document.getElementById('btn-toggle-vitallens') as HTMLButtonElement;
    this.inputVitalLensKey = document.getElementById('input-vitallens-key') as HTMLInputElement;
    this.vitalLensStatusNote = document.getElementById('vitallens-status-note') as HTMLElement;
    this.breathPacerOverlay = document.getElementById('breath-pacer-overlay') as HTMLElement;
    this.breathPacerLabel = document.getElementById('breath-pacer-label') as HTMLElement;

    this.syncSettingsToggleButtons();

    this.btnToggleAutoLight?.addEventListener('click', () => {
      this.isAutoLightEnabled = !this.isAutoLightEnabled;
      this.coordinator.setAutoLowLightBoost(this.isAutoLightEnabled);
      this.syncSettingsToggleButtons();
      this.savePersistedSettings();
      if (!this.isAutoLightEnabled) {
        this.clearLowLightVisuals();
      }
    });

    this.btnToggleVoice?.addEventListener('click', () => {
      this.isVoiceEnabled = !this.isVoiceEnabled;
      this.syncSettingsToggleButtons();
      this.savePersistedSettings();
      if (!this.isVoiceEnabled) {
        this.stopGuidanceSpeech();
      }
    });

    this.btnTogglePacer?.addEventListener('click', () => {
      this.isPacerEnabled = !this.isPacerEnabled;
      this.syncSettingsToggleButtons();
      this.savePersistedSettings();
      const state = this.coordinator.getState();
      if (!this.isPacerEnabled) {
        this.stopBreathPacer();
      } else if (this.coordinator.isScanRunning() && (state === 'CALIBRATING' || state === 'ACQUIRING')) {
        this.startBreathPacer();
      }
    });

    if (this.inputVitalLensKey) {
      this.inputVitalLensKey.value = this.vitalLensApiKey;
    }
    this.updateVitalLensNote();

    this.btnToggleVitalLens?.addEventListener('click', () => {
      this.isVitalLensEnabled = !this.isVitalLensEnabled;
      this.coordinator.setVitalLensCloud(this.isVitalLensEnabled, this.vitalLensApiKey);
      this.syncSettingsToggleButtons();
      this.savePersistedSettings();
    });

    this.inputVitalLensKey?.addEventListener('input', () => {
      this.vitalLensApiKey = this.inputVitalLensKey.value.trim();
      this.coordinator.setVitalLensCloud(this.isVitalLensEnabled, this.vitalLensApiKey);
      this.savePersistedSettings();
      this.updateVitalLensNote();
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
    this.modalReleaseNotesBox = document.getElementById('modal-release-notes-box') as HTMLElement;
    this.modalNotesList = document.getElementById('modal-notes-list') as HTMLElement;
    this.modalDownloadProgressContainer = document.getElementById('modal-download-progress-container') as HTMLElement;
    this.modalDownloadProgressTrack = document.getElementById('modal-download-progress-track') as HTMLElement;
    this.modalDownloadStatusLabel = document.getElementById('modal-download-status-label') as HTMLElement;
    this.modalBtnDismiss = document.getElementById('modal-btn-dismiss') as HTMLButtonElement;
    this.modalBtnInstall = document.getElementById('modal-btn-install') as HTMLButtonElement;

    this.initUpdateListeners();

    this.emergencyBanner = document.getElementById('emergency-banner');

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
        if (ctx === this.selectedPatientContext) return;
        this.selectedPatientContext = ctx;
        this.contextChips.forEach((c) => c.classList.toggle('active', c === chip));
        this.stopGuidanceSpeech();
        if (this.latestCompletedTelemetry) {
          await this.renderClinicalGuidance(this.latestCompletedTelemetry, this.latestBaselineDelta, false);
        }
      });
    });

    this.btnShareReport?.addEventListener('click', () => this.shareClinicalReport());

    this.closeDrawerBtn.addEventListener('click', () => {
      this.companionDrawer.style.display = 'none';
      this.stopGuidanceSpeech();
    });

    this.btnSpeakGuidance.addEventListener('click', () => {
      if (this.isSpeaking) {
        this.stopGuidanceSpeech();
      } else if (this.latestGuidanceSpeechText) {
        this.startGuidanceSpeech(this.latestGuidanceSpeechText);
      }
    });

    // Canvas DPR + ResizeObserver listener
    this.resizeCanvas();
    window.addEventListener('resize', () => this.resizeCanvas());
    if (typeof ResizeObserver !== 'undefined') {
      this.waveformResizeObserver = new ResizeObserver(() => this.resizeCanvas());
      if (this.waveformCanvas) {
        this.waveformResizeObserver.observe(this.waveformCanvas);
      }
      if (this.cameraPillFrame) {
        this.waveformResizeObserver.observe(this.cameraPillFrame);
      }
    }

    const teardownOnExit = () => {
      if (this.waveformAnimId !== null) {
        cancelAnimationFrame(this.waveformAnimId);
        this.waveformAnimId = null;
      }
      this.waveformResizeObserver?.disconnect();
      this.stopScan();
      this.stopGuidanceSpeech();
    };
    window.addEventListener('beforeunload', teardownOnExit);
    window.addEventListener('pagehide', teardownOnExit);
  }

  private syncSettingsToggleButtons(): void {
    if (this.btnToggleAutoLight) {
      this.btnToggleAutoLight.classList.toggle('active', this.isAutoLightEnabled);
      this.btnToggleAutoLight.setAttribute('aria-pressed', String(this.isAutoLightEnabled));
      this.btnToggleAutoLight.textContent = this.isAutoLightEnabled ? 'On' : 'Off';
    }
    if (this.btnToggleVoice) {
      this.btnToggleVoice.classList.toggle('active', this.isVoiceEnabled);
      this.btnToggleVoice.setAttribute('aria-pressed', String(this.isVoiceEnabled));
      this.btnToggleVoice.textContent = this.isVoiceEnabled ? 'On' : 'Muted';
    }
    if (this.btnTogglePacer) {
      this.btnTogglePacer.classList.toggle('active', this.isPacerEnabled);
      this.btnTogglePacer.setAttribute('aria-pressed', String(this.isPacerEnabled));
      this.btnTogglePacer.textContent = this.isPacerEnabled ? 'On' : 'Off';
    }
    if (this.btnToggleVitalLens) {
      this.btnToggleVitalLens.classList.toggle('active', this.isVitalLensEnabled);
      this.btnToggleVitalLens.setAttribute('aria-pressed', String(this.isVitalLensEnabled));
      this.btnToggleVitalLens.textContent = this.isVitalLensEnabled ? 'On' : 'Off';
    }
    this.updateVitalLensNote();
  }

  private updateVitalLensNote(): void {
    if (!this.vitalLensStatusNote) return;
    if (!this.isVitalLensEnabled) {
      this.vitalLensStatusNote.textContent =
        'Off. Face scans use local on-device rPPG. Get a free key at rouast.com/api.';
    } else if (!this.vitalLensApiKey) {
      this.vitalLensStatusNote.textContent = 'On, but no API key yet. Paste your key above.';
    } else {
      this.vitalLensStatusNote.textContent =
        'On. Face scans upload 40x40 pixelated frames to Rouast Labs for VitalLens analysis.';
    }
  }

  private resetClearConfirmState(): void {
    this.isConfirmingClear = false;
    if (this.clearConfirmTimer !== null) {
      clearTimeout(this.clearConfirmTimer);
      this.clearConfirmTimer = null;
    }
    if (this.btnClearHistory) {
      this.btnClearHistory.textContent = 'Clear';
      this.btnClearHistory.classList.remove('confirming');
    }
  }

  private resetExportConfirmState(): void {
    this.isConfirmingExport = false;
    if (this.exportConfirmTimer !== null) {
      clearTimeout(this.exportConfirmTimer);
      this.exportConfirmTimer = null;
    }
    if (this.btnExportHistory && this.btnExportHistory.textContent === 'Confirm?') {
      this.btnExportHistory.textContent = 'Export';
      this.btnExportHistory.classList.remove('confirming');
    }
  }

  private clearLowLightVisuals(): void {
    this.cameraPillFrame?.classList.remove('low-light-fill');
    document.getElementById('app-shell')?.classList.remove('low-light-screen-assist');
    if (this.lowLightBadge) {
      this.lowLightBadge.style.display = 'none';
    }
  }

  private syncTorchToggleUi(): void {
    if (!this.btnTorchToggle || !this.torchStatusLabel) return;
    const cam = this.coordinator.getCameraManager();
    const isRunning = this.coordinator.isScanRunning();
    const supported = cam.isTorchSupported();

    if (!isRunning || !supported) {
      this.btnTorchToggle.style.display = 'none';
      this.btnTorchToggle.setAttribute('aria-pressed', 'false');
      this.btnTorchToggle.classList.remove('active');
      return;
    }

    const isOn = cam.isTorchOn();
    this.btnTorchToggle.style.display = 'inline-flex';
    this.btnTorchToggle.classList.toggle('active', isOn);
    this.btnTorchToggle.setAttribute('aria-pressed', String(isOn));
    this.torchStatusLabel.textContent = isOn ? 'Flash On' : 'Flash Off';
  }

  private startGuidanceSpeech(text: string): void {
    if (!text) return;
    this.isSpeaking = true;
    this.btnSpeakGuidance?.classList.add('speaking');
    const label = this.btnSpeakGuidance?.querySelector('.btn-icon-label');
    if (label) label.textContent = 'Stop';
    speakGuidance(text).finally(() => {
      this.isSpeaking = false;
      this.btnSpeakGuidance?.classList.remove('speaking');
      if (label) label.textContent = 'Voice';
    });
  }

  private stopGuidanceSpeech(): void {
    stopSpeaking();
    this.isSpeaking = false;
    this.btnSpeakGuidance?.classList.remove('speaking');
    const label = this.btnSpeakGuidance?.querySelector('.btn-icon-label');
    if (label) label.textContent = 'Voice';
  }

  private resizeCanvas(): void {
    const dpr = window.devicePixelRatio || 1;
    if (this.waveformCanvas) {
      const rect = this.waveformCanvas.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const targetW = Math.round(rect.width * dpr);
        const targetH = Math.round(rect.height * dpr);
        if (this.waveformCanvas.width !== targetW || this.waveformCanvas.height !== targetH) {
          this.waveformCanvas.width = targetW;
          this.waveformCanvas.height = targetH;
        }
      }
    }
    if (this.faceOverlayCanvas && this.cameraPillFrame) {
      const pillRect = this.cameraPillFrame.getBoundingClientRect();
      if (pillRect.width > 0 && pillRect.height > 0) {
        const targetW = Math.round(pillRect.width * dpr);
        const targetH = Math.round(pillRect.height * dpr);
        if (this.faceOverlayCanvas.width !== targetW || this.faceOverlayCanvas.height !== targetH) {
          this.faceOverlayCanvas.width = targetW;
          this.faceOverlayCanvas.height = targetH;
        }
      }
    }
  }

  private clearFaceOverlay(immediate: boolean = true): void {
    this.cameraPillFrame?.classList.remove('has-face-mesh');
    if (this.nerveStripHideTimer !== null) {
      window.clearTimeout(this.nerveStripHideTimer);
      this.nerveStripHideTimer = null;
    }
    if (immediate) {
      this.nerveZoneStrip?.classList.remove('visible');
      this.nerveZoneSignature = '';
      this.smoothedOverlayLandmarks = null;
      this.lastOverlayValidAt = 0;
    } else {
      this.scheduleNerveStripHide();
    }
    if (this.faceOverlayCtx && this.faceOverlayCanvas) {
      this.faceOverlayCtx.clearRect(0, 0, this.faceOverlayCanvas.width, this.faceOverlayCanvas.height);
    }
  }

  private scheduleNerveStripHide(): void {
    if (!this.nerveZoneStrip) return;
    if (this.nerveStripHideTimer !== null) {
      window.clearTimeout(this.nerveStripHideTimer);
    }
    // Short grace period hides only real loss of tracking, not single-frame MediaPipe misses.
    this.nerveStripHideTimer = window.setTimeout(() => {
      this.nerveStripHideTimer = null;
      this.nerveZoneStrip?.classList.remove('visible');
      this.nerveZoneSignature = '';
    }, 700);
  }

  private renderFaceOverlay(
    landmarks: Array<{ x: number; y: number }> | null,
    _nerveOverlay: NerveZoneOverlay[] | null = null
  ): void {
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
    if (
      !this.faceOverlayCtx ||
      !this.faceOverlayCanvas ||
      this.currentMode !== 'face' ||
      !this.coordinator.isScanRunning()
    ) {
      this.clearFaceOverlay(true);
      return;
    }

    if (!landmarks || landmarks.length < 42) {
      // Hold last smoothed tracer briefly across transient frame drops to prevent flicker
      if (this.smoothedOverlayLandmarks && now - this.lastOverlayValidAt <= 380) {
        landmarks = this.smoothedOverlayLandmarks;
      } else {
        this.clearFaceOverlay(false);
        return;
      }
    } else {
      this.lastOverlayValidAt = now;
      if (!this.smoothedOverlayLandmarks || this.smoothedOverlayLandmarks.length !== landmarks.length) {
        this.smoothedOverlayLandmarks = landmarks.map((p) => ({ x: p.x, y: p.y }));
      } else {
        const alpha = 0.42;
        for (let i = 0; i < landmarks.length; i++) {
          this.smoothedOverlayLandmarks[i].x += (landmarks[i].x - this.smoothedOverlayLandmarks[i].x) * alpha;
          this.smoothedOverlayLandmarks[i].y += (landmarks[i].y - this.smoothedOverlayLandmarks[i].y) * alpha;
        }
      }
      landmarks = this.smoothedOverlayLandmarks;
    }

    const cw = this.faceOverlayCanvas.width;
    const ch = this.faceOverlayCanvas.height;
    if (cw <= 0 || ch <= 0) return;

    const ctx = this.faceOverlayCtx;
    ctx.clearRect(0, 0, cw, ch);

    const rect = this.cameraPillFrame.getBoundingClientRect();
    const viewW = Math.max(1, rect.width);
    const viewH = Math.max(1, rect.height);
    const dpr = cw / viewW;

    const vidW = this.videoEl?.videoWidth > 0 ? this.videoEl.videoWidth : 640;
    const vidH = this.videoEl?.videoHeight > 0 ? this.videoEl.videoHeight : 480;
    const coverScale = Math.max(viewW / vidW, viewH / vidH);
    const renderedW = vidW * coverScale;
    const renderedH = vidH * coverScale;
    const offsetX = (renderedW - viewW) * 0.5;
    const offsetY = (renderedH - viewH) * 0.5;

    // The preview video is mirrored for selfie view. Mirror x here too, and keep the canvas
    // itself un-mirrored (CSS), so numbers and labels read the right way round.
    const toX = (nx: number) => (viewW - (nx * renderedW - offsetX)) * dpr;
    const toY = (ny: number) => (ny * renderedH - offsetY) * dpr;
    const px = (idx: number) => toX(landmarks[idx].x);
    const py = (idx: number) => toY(landmarks[idx].y);

    this.cameraPillFrame.classList.add('has-face-mesh');

    const traceSmooth = (points: Array<{ x: number; y: number }>, closed: boolean) => {
      if (points.length < 2) return;
      ctx.beginPath();
      if (closed) {
        const last = points[points.length - 1];
        const first = points[0];
        ctx.moveTo((last.x + first.x) / 2, (last.y + first.y) / 2);
        for (let i = 0; i < points.length; i++) {
          const cur = points[i];
          const next = points[(i + 1) % points.length];
          ctx.quadraticCurveTo(cur.x, cur.y, (cur.x + next.x) / 2, (cur.y + next.y) / 2);
        }
        ctx.closePath();
      } else {
        ctx.moveTo(points[0].x, points[0].y);
        for (let i = 1; i < points.length - 1; i++) {
          const cur = points[i];
          const next = points[i + 1];
          ctx.quadraticCurveTo(cur.x, cur.y, (cur.x + next.x) / 2, (cur.y + next.y) / 2);
        }
        const last = points[points.length - 1];
        ctx.lineTo(last.x, last.y);
      }
    };

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    // 1. Smooth face oval contour (indices 0..35)
    const ovalPoints: Array<{ x: number; y: number }> = [];
    for (let i = 0; i <= 35; i++) ovalPoints.push({ x: px(i), y: py(i) });
    traceSmooth(ovalPoints, true);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.30)';
    ctx.lineWidth = Math.max(1, 1.1 * dpr);
    ctx.stroke();

    // 2. Eyes, brows, lips and nose contours
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
    ctx.lineWidth = Math.max(0.8, 0.9 * dpr);
    for (const stroke of OVERLAY_FEATURE_STROKES) {
      const pts = stroke.positions.map((pos) => ({ x: px(pos), y: py(pos) }));
      traceSmooth(pts, stroke.closed);
      ctx.stroke();
    }

    // 3. Forehead & bilateral malar cheek rPPG ROIs (subtle monochrome clinical outlines)
    const fhIdx = [0, 1, 2, 34, 35, 36];
    let minFx = Infinity;
    let maxFx = -Infinity;
    let minFy = Infinity;
    let maxFy = -Infinity;
    for (const idx of fhIdx) {
      const fx = px(idx);
      const fy = py(idx);
      if (fx < minFx) minFx = fx;
      if (fx > maxFx) maxFx = fx;
      if (fy < minFy) minFy = fy;
      if (fy > maxFy) maxFy = fy;
    }
    const fhW = Math.max(8 * dpr, maxFx - minFx);
    const fhH = Math.max(6 * dpr, (maxFy - minFy) * 0.86);
    const padX = fhW * 0.14;
    const boxX = minFx + padX;
    const boxY = minFy + (maxFy - minFy) * 0.08;
    const boxW = Math.max(8 * dpr, fhW - padX * 2);
    const boxH = fhH;

    const roiAccent = this.isCalculationFrozen
      ? 'rgba(255, 159, 10, 0.72)'
      : 'rgba(130, 225, 255, 0.65)';

    ctx.fillStyle = this.isCalculationFrozen
      ? 'rgba(255, 159, 10, 0.08)'
      : 'rgba(130, 225, 255, 0.05)';
    ctx.fillRect(boxX, boxY, boxW, boxH);
    ctx.strokeStyle = roiAccent;
    ctx.lineWidth = Math.max(1, 0.95 * dpr);
    ctx.setLineDash([4 * dpr, 3 * dpr]);
    ctx.strokeRect(boxX, boxY, boxW, boxH);
    ctx.setLineDash([]);

    // 4. Minimal biometric tracer: crisp '+' crosshairs at primary anchors + clean dots
    const plusIndices = [36, 37, 38, 39, 40, 41, 42, 18];
    const arm = Math.max(4.0, 4.5 * dpr);
    ctx.beginPath();
    for (const idx of plusIndices) {
      if (!landmarks[idx]) continue;
      const cx = px(idx);
      const cy = py(idx);
      ctx.moveTo(cx - arm, cy);
      ctx.lineTo(cx + arm, cy);
      ctx.moveTo(cx, cy - arm);
      ctx.lineTo(cx, cy + arm);
    }
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.45)';
    ctx.lineWidth = Math.max(2.2, 2.4 * dpr);
    ctx.stroke();
    ctx.strokeStyle = this.isCalculationFrozen
      ? 'rgba(255, 159, 10, 0.95)'
      : 'rgba(255, 255, 255, 0.95)';
    ctx.lineWidth = Math.max(1.1, 1.2 * dpr);
    ctx.stroke();

    // Subtle cheek rPPG capillary sampling diamonds
    const drawCheekDiamond = (eyeIdx: number, edgeIdx: number, mouthIdx: number, noseIdx: number) => {
      if (!landmarks[eyeIdx] || !landmarks[edgeIdx] || !landmarks[mouthIdx] || !landmarks[noseIdx]) return;
      ctx.beginPath();
      ctx.moveTo((px(eyeIdx) + px(noseIdx)) * 0.5, (py(eyeIdx) + py(noseIdx)) * 0.55);
      ctx.lineTo((px(eyeIdx) + px(edgeIdx)) * 0.5, (py(eyeIdx) + py(edgeIdx)) * 0.5);
      ctx.lineTo((px(mouthIdx) + px(edgeIdx)) * 0.5, (py(mouthIdx) + py(edgeIdx)) * 0.48);
      ctx.lineTo((px(mouthIdx) + px(noseIdx)) * 0.5, (py(mouthIdx) + py(noseIdx)) * 0.5);
      ctx.closePath();
      ctx.fillStyle = this.isCalculationFrozen
        ? 'rgba(255, 159, 10, 0.06)'
        : 'rgba(130, 225, 255, 0.04)';
      ctx.fill();
      ctx.strokeStyle = roiAccent;
      ctx.lineWidth = Math.max(0.8, 0.8 * dpr);
      ctx.stroke();
    };
    drawCheekDiamond(38, 28, 40, 42);
    drawCheekDiamond(39, 8, 41, 42);

    // 5. Crisp perimeter & inner tracer dots
    const dotPoints = [0, 2, 8, 11, 15, 21, 25, 28, 34, 43, 44];
    ctx.fillStyle = this.isCalculationFrozen
      ? 'rgba(255, 159, 10, 0.90)'
      : 'rgba(130, 225, 255, 0.90)';
    for (const idx of dotPoints) {
      if (!landmarks[idx]) continue;
      ctx.beginPath();
      ctx.arc(px(idx), py(idx), 1.65 * dpr, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
    this.updateNerveZoneStrip(null);
  }

  private updateNerveZoneStrip(nerveOverlay: NerveZoneOverlay[] | null): void {
    const strip = this.nerveZoneStrip;
    if (!strip) return;
    if (this.nerveStripHideTimer !== null) {
      window.clearTimeout(this.nerveStripHideTimer);
      this.nerveStripHideTimer = null;
    }
    if (!nerveOverlay || nerveOverlay.length === 0) {
      if (strip.classList.contains('visible') || this.nerveZoneSignature !== '') {
        this.scheduleNerveStripHide();
      }
      return;
    }
    const signature = nerveOverlay.map((z) => `${z.id}:${z.visible ? 1 : 0}`).join('|');
    if (signature === this.nerveZoneSignature) return;
    this.nerveZoneSignature = signature;
    const visibleCount = nerveOverlay.filter((z) => z.visible).length;
    const chips = nerveOverlay
      .map(
        (z, i) =>
          `<span class="nerve-chip${z.visible ? '' : ' off'}"><span class="nerve-chip-index">${i + 1}</span>${z.label}${z.visible ? '' : ' · adjust'}</span>`
      )
      .join('');
    const hint =
      visibleCount === nerveOverlay.length
        ? 'Facial nerve guide · all zones traced'
        : 'Facial nerve guide · adjust your face until every zone turns green';
    strip.innerHTML =
      `<div class="nerve-strip-head"><span class="nerve-strip-title">Facial Nerve Map</span>` +
      `<span class="nerve-strip-count">${visibleCount}/${nerveOverlay.length}</span></div>` +
      `<div class="nerve-chips">${chips}</div><div class="nerve-strip-hint">${hint}</div>`;
    strip.classList.add('visible');
  }

  private initLandingEffects(): void {
    const landing = document.getElementById('landing-view');
    if (!landing) return;

    const stage = document.getElementById('hero-3d-stage');
    const reveals = Array.from(document.querySelectorAll<HTMLElement>('.reveal-3d'));

    if (typeof IntersectionObserver !== 'undefined') {
      const observer = new IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            if (entry.isIntersecting) {
              entry.target.classList.add('is-revealed');
            }
          }
        },
        { threshold: 0.12, rootMargin: '0px 0px -8% 0px' }
      );
      reveals.forEach((el) => observer.observe(el));
    } else {
      reveals.forEach((el) => el.classList.add('is-revealed'));
    }

    let targetTiltX = 0;
    let targetTiltY = 0;
    let curTiltX = 0;
    let curTiltY = 0;
    let scrollRAF: number | null = null;

    const updateScrollVars = () => {
      scrollRAF = null;
      const maxHeroScroll = Math.max(480, window.innerHeight * 0.9);
      const sp = Math.min(1.4, Math.max(0, window.scrollY / maxHeroScroll));
      landing.style.setProperty('--scroll-p', sp.toFixed(4));
      if (stage) {
        curTiltX += (targetTiltX - curTiltX) * 0.14;
        curTiltY += (targetTiltY - curTiltY) * 0.14;
        stage.style.setProperty('--tilt-x', curTiltX.toFixed(4));
        stage.style.setProperty('--tilt-y', curTiltY.toFixed(4));
        if (Math.abs(targetTiltX - curTiltX) > 0.002 || Math.abs(targetTiltY - curTiltY) > 0.002) {
          scrollRAF = requestAnimationFrame(updateScrollVars);
        }
      }
    };

    const scheduleFrame = () => {
      if (scrollRAF === null) {
        scrollRAF = requestAnimationFrame(updateScrollVars);
      }
    };

    window.addEventListener('scroll', scheduleFrame, { passive: true });
    stage?.addEventListener('pointermove', (e) => {
      const rect = stage.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      targetTiltX = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
      targetTiltY = ((e.clientY - rect.top) / rect.height - 0.5) * -2;
      scheduleFrame();
    }, { passive: true });
    stage?.addEventListener('pointerleave', () => {
      targetTiltX = 0;
      targetTiltY = 0;
      scheduleFrame();
    }, { passive: true });

    updateScrollVars();
  }

  public switchTab(tab: AppTab): void {
    // Cleanly tear down active scan or drawer audio if user navigates away from Scanner
    if (tab !== 'scanner' && (this.coordinator.isScanRunning() || this.isStartingScan)) {
      this.stopScan();
    }
    if (tab !== 'scanner' && this.companionDrawer?.style.display !== 'none') {
      this.companionDrawer.style.display = 'none';
      this.stopGuidanceSpeech();
    }
    if (tab !== 'history') {
      this.resetClearConfirmState();
      this.resetExportConfirmState();
    }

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
      this.refreshUpdateStatus();
    }
  }

  private selectMode(mode: ScanMode, autoRestart: boolean = false): void {
    const wasRunning = this.coordinator.isScanRunning() || this.isStartingScan;
    if (wasRunning) {
      this.stopScan();
    }

    this.currentMode = mode;
    this.setIdleStateDisplay();

    const isFace = mode === 'face';
    this.videoEl.classList.toggle('finger-mode', !isFace);
    this.cameraPillFrame?.classList.toggle('finger-mode-frame', !isFace);
    this.clearFaceOverlay();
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
      onFaceLandmarks: (landmarks, nerveOverlay) => this.renderFaceOverlay(landmarks, nerveOverlay ?? null),
      onScanComplete: (telemetry: VitalsTelemetry) => this.handleScanComplete(telemetry),
      onError: (err: Error) => this.handleError(err),
    });
  }

  private async startScan(): Promise<void> {
    if (this.isStartingScan || this.coordinator.isScanRunning()) {
      return;
    }

    const reqId = ++this.scanRequestSeq;
    this.isStartingScan = true;
    this.clearQualityDropTimer();
    this.stopGuidanceSpeech();
    this.isCalculationFrozen = false;
    this.hasActiveSignalSamples = false;
    this.waveformPoints.length = 0;
    this.bpmHistoryPoints.length = 0;
    this.btnOpenInsights.style.display = 'none';
    this.companionDrawer.style.display = 'none';
    this.progressBar.style.width = '0%';

    this.btnPrimaryScan.textContent = 'Stop Scan';
    this.btnPrimaryScan.classList.add('scanning');
    this.cameraPillFrame.classList.add('scanning');
    this.cameraPillFrame.classList.remove('has-video-frame', 'low-light-fill');
    this.clearLowLightVisuals();
    this.scanStartPerfTime = performance.now();

    try {
      await this.coordinator.startScan(this.currentMode, this.videoEl);
      if (reqId !== this.scanRequestSeq) {
        // Scan was cancelled while camera was starting up
        this.coordinator.stopProcessing();
        this.setIdleStateDisplay();
        return;
      }
      if (this.videoEl.srcObject && this.videoEl.readyState >= 2) {
        this.cameraPillFrame.classList.add('has-video-frame');
      }
      this.syncTorchToggleUi();
      this.refreshDiagnostics();
      this.haptic(12);
    } catch (err: any) {
      if (reqId !== this.scanRequestSeq) {
        this.coordinator.stopProcessing();
        this.setIdleStateDisplay();
        return;
      }
      this.handleError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      if (reqId === this.scanRequestSeq) {
        this.isStartingScan = false;
      }
    }
  }

  private stopScan(): void {
    this.scanRequestSeq++;
    this.isStartingScan = false;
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
    this.hrEl.className = 'card-big-num';
    this.hrEl.textContent = 'N/A';
    this.hrUnitEl.textContent = '';
    this.rrEl.className = 'card-big-num';
    this.rrEl.textContent = 'N/A';
    this.rrUnitEl.textContent = '';
    this.sqiEl.className = 'card-big-num';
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
    this.cameraPillFrame.classList.remove('scanning', 'has-video-frame', 'low-light-fill', 'has-face-mesh');
    document.getElementById('app-shell')?.classList.remove('is-scanning-active');
    this.clearFaceOverlay();
    this.clearLowLightVisuals();
    this.syncTorchToggleUi();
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
        this.isScreenFillLatched = false;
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
        document.getElementById('app-shell')?.classList.add('is-scanning-active');
        this.setCalibratingDisplay();
        if (this.isPacerEnabled) {
          this.startBreathPacer();
        }
        break;
      case 'ACQUIRING':
        this.qualityTextEl.textContent = 'Signal: Acquiring';
        this.statusDotEl.className = 'status-dot';
        document.getElementById('app-shell')?.classList.add('is-scanning-active');
        this.scanStartPerfTime = performance.now();
        this.pulseIconEl?.classList.add('heart-pulse');
        if (this.isPacerEnabled && this.pacerIntervalId === null) {
          this.startBreathPacer();
        }
        break;
      case 'ANALYZING':
        this.qualityTextEl.textContent = 'Signal: Finalizing';
        this.cameraStatusText.textContent = 'Computing Final Telemetry...';
        this.progressBar.style.width = '100%';
        break;
      case 'COMPLETE':
        this.qualityTextEl.textContent = 'Scan Complete';
        this.statusDotEl.className = 'status-dot';
        this.cameraStatusText.textContent = 'Scan Complete';
        this.btnPrimaryScan.textContent = 'Initiate Scan';
        this.btnPrimaryScan.classList.remove('scanning');
        this.cameraPillFrame.classList.remove('scanning', 'has-video-frame', 'low-light-fill', 'has-face-mesh');
        document.getElementById('app-shell')?.classList.remove('is-scanning-active');
        this.clearFaceOverlay();
        this.clearLowLightVisuals();
        this.syncTorchToggleUi();
        this.stopBreathPacer();
        this.pulseIconEl?.classList.remove('heart-pulse');
        this.hasActiveSignalSamples = false;
        this.isScreenFillLatched = false;
        break;
      case 'FAILED':
        this.qualityTextEl.textContent = 'Poor Signal / Adjust Position';
        this.statusDotEl.className = 'status-dot critical';
        this.cameraStatusText.textContent = 'Scan Interrupted — Tap Initiate Scan';
        this.progressBar.style.width = '0%';
        this.btnPrimaryScan.textContent = 'Initiate Scan';
        this.btnPrimaryScan.classList.remove('scanning');
        this.cameraPillFrame.classList.remove('scanning', 'has-video-frame', 'low-light-fill', 'has-face-mesh');
        document.getElementById('app-shell')?.classList.remove('is-scanning-active');
        this.clearFaceOverlay();
        this.clearLowLightVisuals();
        this.syncTorchToggleUi();
        this.stopBreathPacer();
        this.resetMetricsOnlyToNA();
        this.hasActiveSignalSamples = false;
        this.isScreenFillLatched = false;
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

    // Auto low-light screen fill aura with hysteresis latch (prevents brightness oscillation on the face)
    const rawLum = diag.rawLuma ?? diag.luma;
    const isActiveFaceScan =
      this.isAutoLightEnabled &&
      this.currentMode === 'face' &&
      this.coordinator.isScanRunning();
    if (!isActiveFaceScan) {
      this.isScreenFillLatched = false;
    } else if (!this.isScreenFillLatched) {
      if (Boolean(diag.lowLightBoostActive) || (rawLum >= 12 && rawLum < 72)) {
        this.isScreenFillLatched = true;
      }
    } else if (rawLum > 135 && !diag.lowLightBoostActive) {
      this.isScreenFillLatched = false;
    }

    const shouldGlowFill = this.isScreenFillLatched;
    this.cameraPillFrame.classList.toggle('low-light-fill', shouldGlowFill);
    document.getElementById('app-shell')?.classList.toggle('low-light-screen-assist', shouldGlowFill);
    // Keep camera frame clutter-free (top status pill already displays Low-Light Boost)
    if (this.lowLightBadge) {
      this.lowLightBadge.style.display = 'none';
    }
    this.syncTorchToggleUi();

    if (diag.isAcceptable) {
      this.clearQualityDropTimer();
      this.isCalculationFrozen = false;
      this.statusDotEl.className =
        diag.lightingCondition && diag.lightingCondition !== 'OPTIMAL' && diag.lightingCondition !== 'DIM'
          ? 'status-dot warning'
          : 'status-dot';
      if (state === 'CALIBRATING') {
        this.cameraStatusText.textContent = 'Hold still — calibrating baseline...';
        if (diag.lightingCondition && diag.lightingCondition !== 'OPTIMAL' && diag.lightingHint) {
          this.qualityTextEl.textContent = diag.lightingHint;
        } else {
          this.qualityTextEl.textContent = diag.lowLightBoostActive
            ? 'Low-Light Boost Active'
            : 'Signal: Calibrating';
        }
      } else if (state === 'ACQUIRING') {
        if (diag.lightingCondition === 'BACKLIT' || diag.lightingCondition === 'UNEVEN_SHADOW' || diag.lightingCondition === 'OVEREXPOSED' || diag.lightingCondition === 'FLICKER_OR_NOISE') {
          this.qualityTextEl.textContent = diag.lightingHint ?? 'Adjust Lighting for Best Accuracy';
        } else {
          this.qualityTextEl.textContent = diag.lowLightBoostActive
            ? 'Auto-Light Active'
            : 'Signal: Acceptable';
        }
      }
      return;
    }

    // Signal drop or invalid condition -> calmly guide the user where to adjust without panicky alarms
    this.isCalculationFrozen = true;
    this.statusDotEl.className = 'status-dot warning';

    if (diag.fingerContactLost) {
      this.qualityTextEl.textContent = 'Adjust Finger';
      this.cameraStatusText.textContent = 'Gently cover rear camera and flash with fingertip';
    } else if (diag.reason === 'LOW_LIGHT' || (diag.insufficientLuminance && !diag.motionArtifactDetected)) {
      this.qualityTextEl.textContent = 'Need More Light';
      this.cameraStatusText.textContent = diag.lightingHint ?? 'Face a soft light or window gently';
    } else if (diag.motionArtifactDetected) {
      const calmHint = diag.trackingHint ?? 'Center your face gently inside the oval';
      this.qualityTextEl.textContent = 'Aligning Face...';
      this.cameraStatusText.textContent = calmHint;
    } else {
      this.qualityTextEl.textContent = 'Stabilizing Signal...';
      this.cameraStatusText.textContent = diag.lightingHint ?? 'Hold still — breathe calmly';
    }

    // Face or finger lost: never leave an old pulse number on screen while asking to adjust.
    if (diag.motionArtifactDetected || diag.fingerContactLost) {
      this.hrEl.className = 'card-status-text';
      this.hrEl.textContent = 'Gathering...';
      this.hrUnitEl.textContent = '';
      this.rrEl.className = 'card-status-text';
      this.rrEl.textContent = 'Gathering...';
      this.rrUnitEl.textContent = '';
      this.sqiEl.className = 'card-status-text';
      this.sqiEl.textContent = 'Gathering...';
      this.sqiUnitEl.textContent = '';
      this.rhythmEl.textContent = 'Gathering...';
      this.rhythmSubEl.textContent = 'Need 3+ beats';
      this.stressEl.textContent = 'Gathering...';
      this.stressSubEl.textContent = 'Need 3+ beats';
    }

    // After 3.5s continuous poor quality, return active metrics to N/A
    if (this.qualityDropTimer === null && (state === 'ACQUIRING' || state === 'CALIBRATING')) {
      this.qualityDropTimer = setTimeout(() => {
        if (this.isCalculationFrozen) {
          this.resetMetricsOnlyToNA();
          this.hasActiveSignalSamples = false;
          this.waveformPoints.length = 0;
        }
        this.qualityDropTimer = null;
      }, 3500);
    }
  }

  private setNumericCardValue(el: HTMLElement, unitEl: HTMLElement, valueText: string, unitText: string): void {
    const changed = el.textContent !== valueText;
    el.className = 'card-big-num';
    el.textContent = valueText;
    unitEl.textContent = unitText;
    if (changed) {
      el.classList.remove('value-pop');
      void el.offsetWidth;
      el.classList.add('value-pop');
    }
  }

  private handleLiveTelemetry(snap: LiveTelemetrySnapshot): void {
    if (this.isCalculationFrozen || !snap.isQualityAcceptable) {
      return;
    }

    if (snap.sqiScore !== null) {
      const sqiPct = Math.round(snap.sqiScore * 100);
      this.qualityTextEl.textContent = `Signal Quality: ${sqiPct}%`;
      this.setNumericCardValue(this.sqiEl, this.sqiUnitEl, `${sqiPct}%`, 'SQI');
    } else {
      this.sqiEl.className = 'card-status-text';
      this.sqiEl.textContent = 'Gathering...';
      this.sqiUnitEl.textContent = '';
    }

    if (snap.heartRateBpm !== null && snap.heartRateBpm > 0) {
      const bpmVal = Math.round(snap.heartRateBpm * 10) / 10;
      this.setNumericCardValue(this.hrEl, this.hrUnitEl, Math.round(bpmVal).toString(), 'BPM');
      const tSec = Math.max(0, (performance.now() - this.scanStartPerfTime) / 1000);
      this.bpmHistoryPoints.push({ tSec, bpm: bpmVal });
      if (this.bpmHistoryPoints.length > 60) {
        this.bpmHistoryPoints.shift();
      }
    } else {
      this.hrEl.className = 'card-status-text';
      this.hrEl.textContent = 'Gathering...';
      this.hrUnitEl.textContent = '';
    }

    if (snap.respirationRateRpm !== null && snap.respirationRateRpm > 0) {
      this.setNumericCardValue(this.rrEl, this.rrUnitEl, Math.round(snap.respirationRateRpm).toString(), 'RPM');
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

  private async handleScanComplete(rawTelemetry: VitalsTelemetry): Promise<void> {
    this.clearQualityDropTimer();
    this.isCalculationFrozen = false;
    this.haptic([14, 40, 14]);

    // Normalize monotonic timestamps (< 1e12 ms) to real Unix epoch ms for accurate History & Baseline deltas
    const telemetry: VitalsTelemetry =
      !Number.isFinite(rawTelemetry.timestamp) || rawTelemetry.timestamp < 1_000_000_000_000
        ? { ...rawTelemetry, timestamp: Date.now() }
        : rawTelemetry;

    const hrValid = Number.isFinite(telemetry.heartRateBpm) && telemetry.heartRateBpm > 0;
    this.hrEl.className = 'card-big-num';
    this.hrEl.textContent = hrValid ? Math.round(telemetry.heartRateBpm).toString() : 'N/A';
    this.hrUnitEl.textContent = hrValid ? 'BPM' : '';
    if (hrValid) {
      const tSec = Math.max(0, (performance.now() - this.scanStartPerfTime) / 1000);
      this.bpmHistoryPoints.push({ tSec, bpm: Math.round(telemetry.heartRateBpm * 10) / 10 });
    }

    const rrValid = Number.isFinite(telemetry.respirationRateRpm) && telemetry.respirationRateRpm > 0;
    this.rrEl.className = 'card-big-num';
    this.rrEl.textContent = rrValid ? Math.round(telemetry.respirationRateRpm).toString() : 'N/A';
    this.rrUnitEl.textContent = rrValid ? 'RPM' : '';

    const sqiValid = Number.isFinite(telemetry.sqiScore) && telemetry.sqiScore >= 0;
    const sqiPct = sqiValid ? Math.round(telemetry.sqiScore * 100) : 0;
    this.sqiEl.className = 'card-big-num';
    this.sqiEl.textContent = sqiValid ? `${sqiPct}%` : 'N/A';
    this.sqiUnitEl.textContent = sqiValid ? 'SQI' : '';
    const sourceTag =
      telemetry.analysisSource === 'vitallens'
        ? ' · VitalLens'
        : telemetry.cloudNote
          ? ' · local (cloud skipped)'
          : '';
    this.qualityTextEl.textContent = sqiValid ? `Signal Quality: ${sqiPct}%${sourceTag}` : 'Signal Quality: N/A';

    if (this.currentMode === 'finger' || !telemetry.hasFacialLandmarks) {
      this.asymmetryEl.textContent = 'Not checked';
      this.asymmetryEl.style.color = '';
      this.asymmetrySubEl.textContent =
        this.currentMode === 'finger' ? 'Face mode only' : 'No face landmarks detected';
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
      if (previous && previous.telemetry.heartRateBpm > 0 && hrValid && baseline) {
        const roundedDelta = Math.round(baseline.deltaHeartRateBpm);
        const sign = roundedDelta > 0 ? '+' : '';
        this.drawerBaselineVal.textContent = `${sign}${roundedDelta} BPM`;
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
    const seq = ++this.guidanceRequestSeq;
    const profile = loadUserProfile();
    const guidance = await getTriageGuidance({
      telemetry,
      mode: this.currentMode,
      baselineDelta: baseline,
      patientContext: this.selectedPatientContext,
      age: profile.age ?? undefined,
      sex: profile.sex || undefined,
    });

    if (seq !== this.guidanceRequestSeq) {
      return;
    }

    const isCritical = guidance.severityLevel === 'CRITICAL';

    this.severityPill.textContent = guidance.severityLevel;
    this.severityPill.className = `severity-pill ${guidance.severityLevel}`;
    this.companionSummaryEl.textContent = `${guidance.summaryText} ${guidance.guidanceText}`;

    if (this.emergencyBanner) {
      if (isCritical) {
        this.emergencyBanner.textContent = EMERGENCY_ADVICE;
        this.emergencyBanner.style.display = 'block';
      } else {
        this.emergencyBanner.textContent = '';
        this.emergencyBanner.style.display = 'none';
      }
    }

    const adviceItems = [...guidance.actionableAdvice];
    if (isCritical && !adviceItems.includes(EMERGENCY_ADVICE)) {
      adviceItems.unshift(EMERGENCY_ADVICE);
    }

    this.companionAdviceList.innerHTML = '';
    adviceItems.forEach((adv) => {
      const li = document.createElement('li');
      li.textContent = adv;
      this.companionAdviceList.appendChild(li);
    });

    this.latestGuidanceSpeechText = isCritical
      ? `${EMERGENCY_ADVICE} ${guidance.summaryText}. ${guidance.guidanceText}`
      : `${guidance.summaryText}. ${guidance.guidanceText}`;
    this.btnOpenInsights.style.display = 'inline-flex';
    this.companionDrawer.style.display = 'block';

    if (speakNow) {
      this.startGuidanceSpeech(this.latestGuidanceSpeechText);
    }
  }

  private setShareButtonFeedback(labelText: string): void {
    const labelEl = this.btnShareReport?.querySelector('.btn-icon-label');
    if (!labelEl) return;
    labelEl.textContent = labelText;
    setTimeout(() => {
      if (labelEl) labelEl.textContent = 'Share';
    }, 1800);
  }

  private async copyTextFallback(text: string): Promise<boolean> {
    if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch {
        // Fall through to execCommand fallback
      }
    }
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      const copied = document.execCommand('copy');
      ta.remove();
      return copied;
    } catch {
      return false;
    }
  }

  private async shareClinicalReport(): Promise<void> {
    if (!this.latestCompletedTelemetry) return;
    const t = this.latestCompletedTelemetry;
    const asymLine =
      this.currentMode === 'finger' || !t.hasFacialLandmarks
        ? 'N/A (Finger/Optical mode)'
        : `${t.strokeAsymmetryDelta.toFixed(3)}`;

    const lines = [
      'TriageLens Optical Vital Snapshot',
      `Date: ${new Date().toLocaleString()}`,
      `Mode: ${this.currentMode === 'face' ? 'Face rPPG' : 'Finger Capillary'}`,
      `Heart Rate: ${t.heartRateBpm > 0 ? `${t.heartRateBpm} BPM` : 'N/A'} (${t.pulseRhythm ?? 'N/A'})`,
      ...(t.analysisSource === 'vitallens'
        ? [`Analysis Source: VitalLens cloud (${t.cloudModel ?? 'vitallens'})`]
        : []),
      ...(t.cloudNote ? [`Cloud Note: ${t.cloudNote}`] : []),
      `Breathing: ${t.respirationRateRpm > 0 ? `${t.respirationRateRpm} RPM` : 'N/A'}`,
      `HRV RMSSD: ${t.hrvRmssdMs ?? 'N/A'} ms · Coherence: ${t.coherenceScore ?? 'N/A'}%`,
      `Vascular Tone: ${t.vascularTone ?? 'N/A'} (${t.crestTimeMs ?? '--'} ms)`,
      `Stroke Symmetry Δ: ${asymLine}`,
      `Signal Quality: ${Math.round(t.sqiScore * 100)}%`,
      `Context: ${this.selectedPatientContext}`,
      '',
      MEDICAL_DISCLAIMER,
    ];
    const text = lines.join('\n');

    if (typeof navigator !== 'undefined' && typeof navigator.share === 'function') {
      try {
        await navigator.share({ title: 'TriageLens Vital Report', text });
        return;
      } catch (err: any) {
        // User explicitly cancelled share sheet -> do not overwrite clipboard
        if (err?.name === 'AbortError') return;
      }
    }

    const copied = await this.copyTextFallback(text);
    if (copied) {
      this.setShareButtonFeedback('Copied!');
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

    const msg = err?.message || '';
    if (msg.includes('MOTION_ARTIFACT')) {
      this.qualityTextEl.textContent = 'Face Alignment Lost';
      this.cameraStatusText.textContent = 'Center your face calmly inside the oval and tap Initiate Scan';
    } else if (msg.includes('LOW_LIGHT')) {
      this.qualityTextEl.textContent = 'Need More Light';
      this.cameraStatusText.textContent = 'Face a gentle lamp or window and tap Initiate Scan';
    } else if (msg.includes('FINGER_OFF')) {
      this.qualityTextEl.textContent = 'Finger Moved';
      this.cameraStatusText.textContent = 'Cover rear lens and flash lightly, then tap Initiate Scan';
    } else if (msg.includes('POOR_SNR')) {
      this.qualityTextEl.textContent = 'Signal Unsteady';
      this.cameraStatusText.textContent = 'Rest still in steady lighting and tap Initiate Scan';
    } else {
      this.qualityTextEl.textContent = 'Scan Paused';
      this.cameraStatusText.textContent = msg || 'Please hold steady and try again';
    }
    this.statusDotEl.className = 'status-dot critical';
    this.progressBar.style.width = '0%';
    this.btnPrimaryScan.textContent = 'Initiate Scan';
    this.btnPrimaryScan.classList.remove('scanning');
    this.cameraPillFrame.classList.remove('scanning', 'has-video-frame', 'low-light-fill', 'has-face-mesh');
    document.getElementById('app-shell')?.classList.remove('is-scanning-active');
    this.clearFaceOverlay();
    this.clearLowLightVisuals();
    this.syncTorchToggleUi();
    this.stopBreathPacer();
    this.resetMetricsOnlyToNA();
  }

  private refreshHistory(): void {
    if (!this.historyListEl) return;
    const sessions = listSessions(50);
    this.historyListEl.innerHTML = '';

    const hasSessions = sessions.length > 0;
    if (this.btnExportHistory) this.btnExportHistory.disabled = !hasSessions;
    if (this.btnClearHistory) this.btnClearHistory.disabled = !hasSessions;
    if (!hasSessions) {
      this.resetClearConfirmState();
      this.resetExportConfirmState();
      const emptyCard = document.createElement('div');
      emptyCard.className = 'liquid-glass-card history-item history-empty-state';
      emptyCard.textContent = 'No recorded sessions yet. Complete a 15-second scan to log real baseline telemetry.';
      this.historyListEl.appendChild(emptyCard);
      return;
    }

    const validHrs = sessions
      .filter((s) => Number.isFinite(s.telemetry.heartRateBpm) && s.telemetry.heartRateBpm > 0)
      .map((s) => s.telemetry.heartRateBpm);
    const validRrs = sessions
      .filter((s) => Number.isFinite(s.telemetry.respirationRateRpm) && s.telemetry.respirationRateRpm > 0)
      .map((s) => s.telemetry.respirationRateRpm);

    if (validHrs.length > 0) {
      const avgHr = Math.round(validHrs.reduce((a, b) => a + b, 0) / validHrs.length);
      const avgRrText =
        validRrs.length > 0
          ? `${Math.round(validRrs.reduce((a, b) => a + b, 0) / validRrs.length)} RPM`
          : 'N/A';

      const banner = document.createElement('div');
      banner.className = 'liquid-glass-card baseline-summary-banner';

      const topRow = document.createElement('div');
      topRow.className = 'history-item-top';
      const titleSpan = document.createElement('span');
      titleSpan.className = 'history-item-title';
      titleSpan.textContent = `Your Resting Baseline (${sessions.length} ${sessions.length === 1 ? 'scan' : 'scans'})`;
      const hrSpan = document.createElement('span');
      hrSpan.className = 'history-item-sqi';
      hrSpan.textContent = `${avgHr} BPM`;
      topRow.append(titleSpan, hrSpan);

      const metaDiv = document.createElement('div');
      metaDiv.className = 'history-item-meta';
      metaDiv.textContent = `Average Breathing: ${avgRrText} · Longitudinal on-device tracking active`;

      banner.append(topRow, metaDiv);
      this.historyListEl.appendChild(banner);
    }

    sessions.forEach((s) => {
      const card = document.createElement('div');
      card.className = 'liquid-glass-card history-item';

      const tsValid = Number.isFinite(s.timestamp) && s.timestamp >= 1_000_000_000_000;
      const dateObj = tsValid ? new Date(s.timestamp) : null;
      const dateStr = dateObj ? dateObj.toLocaleDateString([], { month: 'short', day: 'numeric' }) : 'Recent';
      const timeStr = dateObj ? dateObj.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '';

      const modeLabel = s.mode === 'face' ? 'Face rPPG' : 'Finger Capillary';
      const hrStr = Number.isFinite(s.telemetry.heartRateBpm) && s.telemetry.heartRateBpm > 0
        ? `${Math.round(s.telemetry.heartRateBpm)} BPM`
        : 'N/A';
      const rrStr = Number.isFinite(s.telemetry.respirationRateRpm) && s.telemetry.respirationRateRpm > 0
        ? `${Math.round(s.telemetry.respirationRateRpm)} RPM`
        : 'N/A';
      const sqiStr = Number.isFinite(s.telemetry.sqiScore)
        ? `${Math.round(s.telemetry.sqiScore * 100)}% SQI`
        : 'N/A';
      const toneStr = s.telemetry.vascularTone && s.telemetry.vascularTone !== 'N/A'
        ? ` · Vascular: ${String(s.telemetry.vascularTone)}`
        : '';
      const cohStr = Number.isFinite(s.telemetry.coherenceScore)
        ? ` · Coherence: ${s.telemetry.coherenceScore}%`
        : '';

      const topRow = document.createElement('div');
      topRow.className = 'history-item-top';
      const titleSpan = document.createElement('span');
      titleSpan.className = 'history-item-title';
      titleSpan.textContent = `${modeLabel} · ${hrStr}`;
      const sqiSpan = document.createElement('span');
      sqiSpan.className = 'history-item-sqi';
      sqiSpan.textContent = sqiStr;
      topRow.append(titleSpan, sqiSpan);

      const metaDiv = document.createElement('div');
      metaDiv.className = 'history-item-meta';
      const when = timeStr ? `${dateStr} at ${timeStr}` : dateStr;
      metaDiv.textContent = `${when} · Breathing: ${rrStr}${toneStr}${cohStr}`;

      card.append(topRow, metaDiv);
      this.historyListEl.appendChild(card);
    });
  }

  private exportHistoryJson(): void {
    const sessions = listSessions();
    if (sessions.length === 0) return;

    const payload = JSON.stringify(sessions, null, 2);
    const blob = new Blob([payload], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `triagelens-history-${Date.now()}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);

    if (this.btnExportHistory) {
      this.btnExportHistory.textContent = 'Exported';
      setTimeout(() => {
        if (this.btnExportHistory && !this.isConfirmingExport) this.btnExportHistory.textContent = 'Export';
      }, 1500);
    }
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

          if (this.chartViewMode === 'bpm') {
            const bpmPts = this.bpmHistoryPoints;
            if (bpmPts.length === 0) {
              this.waveformCtx.strokeStyle = 'rgba(255, 255, 255, 0.20)';
              this.waveformCtx.lineWidth = 1.2 * dpr;
              this.waveformCtx.beginPath();
              this.waveformCtx.moveTo(0, centerY);
              this.waveformCtx.lineTo(w, centerY);
              this.waveformCtx.stroke();
              this.waveformCtx.fillStyle = 'rgba(255, 255, 255, 0.48)';
              this.waveformCtx.font = `500 ${Math.round(10 * dpr)}px Inter, system-ui, sans-serif`;
              this.waveformCtx.textAlign = 'center';
              this.waveformCtx.textBaseline = 'middle';
              this.waveformCtx.fillText(isScanning ? 'Locking BPM trend…' : 'BPM Graph · Start scan to plot', w / 2, centerY - 12 * dpr);
            } else {
              let minB = Infinity;
              let maxB = -Infinity;
              for (const p of bpmPts) {
                if (p.bpm < minB) minB = p.bpm;
                if (p.bpm > maxB) maxB = p.bpm;
              }
              const pad = Math.max(8, (maxB - minB) * 0.25);
              const loBpm = Math.max(35, Math.floor(minB - pad));
              const hiBpm = Math.min(200, Math.ceil(maxB + pad));
              const span = Math.max(10, hiBpm - loBpm);
              const padX = 28 * dpr;
              const padY = 12 * dpr;
              const plotW = Math.max(10, w - padX - 10 * dpr);
              const plotH = Math.max(10, h - padY * 2);
              const mapY = (b: number) => padY + plotH - ((b - loBpm) / span) * plotH;
              const mapX = (idx: number) =>
                bpmPts.length === 1 ? padX + plotW * 0.5 : padX + (idx / (bpmPts.length - 1)) * plotW;

              this.waveformCtx.fillStyle = 'rgba(255, 255, 255, 0.46)';
              this.waveformCtx.font = `500 ${Math.round(9 * dpr)}px Inter, system-ui, sans-serif`;
              this.waveformCtx.textAlign = 'left';
              this.waveformCtx.textBaseline = 'middle';
              this.waveformCtx.fillText(`${hiBpm}`, 4 * dpr, padY);
              this.waveformCtx.fillText(`${loBpm}`, 4 * dpr, h - padY);

              this.waveformCtx.strokeStyle = 'rgba(130, 225, 255, 0.92)';
              this.waveformCtx.lineWidth = 2.0 * dpr;
              this.waveformCtx.lineCap = 'round';
              this.waveformCtx.lineJoin = 'round';
              this.waveformCtx.beginPath();
              bpmPts.forEach((p, idx) => {
                const x = mapX(idx);
                const y = mapY(p.bpm);
                if (idx === 0) this.waveformCtx.moveTo(x, y);
                else this.waveformCtx.lineTo(x, y);
              });
              this.waveformCtx.stroke();

              this.waveformCtx.fillStyle = '#ffffff';
              bpmPts.forEach((p, idx) => {
                this.waveformCtx.beginPath();
                this.waveformCtx.arc(mapX(idx), mapY(p.bpm), 2.1 * dpr, 0, Math.PI * 2);
                this.waveformCtx.fill();
              });

              const lastBpm = bpmPts[bpmPts.length - 1].bpm;
              this.waveformCtx.fillStyle = 'rgba(255, 255, 255, 0.88)';
              this.waveformCtx.textAlign = 'right';
              this.waveformCtx.fillText(`${Math.round(lastBpm)} BPM`, w - 8 * dpr, padY + 2 * dpr);
            }
          } else if (isScanning && this.hasActiveSignalSamples && !this.isCalculationFrozen && points.length >= 10) {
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

    if (this.updateModalBackdrop) {
      this.updateModalBackdrop.addEventListener('click', (e) => {
        if (e.target === this.updateModalBackdrop) {
          this.closeUpdateModal();
        }
      });
    }

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        if (this.updateModalBackdrop?.style.display === 'flex') {
          this.closeUpdateModal();
        } else if (this.companionDrawer?.style.display === 'block') {
          this.companionDrawer.style.display = 'none';
          this.stopGuidanceSpeech();
        }
      }
    });

    // Native bridge custom event listeners
    window.addEventListener('onUpdateDownloadStarted', () => {
      if (this.modalDownloadProgressContainer) {
        this.modalDownloadProgressContainer.style.display = 'flex';
      }
      if (this.modalDownloadProgressTrack) {
        this.modalDownloadProgressTrack.style.display = 'block';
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
      if (this.modalDownloadProgressTrack) {
        this.modalDownloadProgressTrack.style.display = 'none';
      }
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
      if (this.modalDownloadProgressContainer) {
        this.modalDownloadProgressContainer.style.display = 'flex';
      }
      if (this.modalDownloadProgressTrack) {
        this.modalDownloadProgressTrack.style.display = 'none';
      }
      if (this.modalDownloadStatusLabel) {
        this.modalDownloadStatusLabel.textContent = `Update Error: ${msg}`;
      }
      if (this.modalBtnInstall) {
        this.modalBtnInstall.disabled = false;
        this.modalBtnInstall.textContent = 'Retry Install';
      }
    });

    // Cleanly pause/stop active scan & speech when backgrounded; refresh update permission on resume
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'hidden') {
        if (this.coordinator.isScanRunning() || this.isStartingScan) {
          this.stopScan();
        }
        this.stopGuidanceSpeech();
      } else if (document.visibilityState === 'visible') {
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

      if (res.checkFailed) {
        if (this.updateStatusMsgEl) {
          this.updateStatusMsgEl.textContent = 'Failed to check for updates. Check connection.';
          this.updateStatusMsgEl.style.color = 'var(--accent-red)';
        }
      } else if (res.hasUpdate) {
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
    const notes = Array.isArray(result.releaseNotes) ? result.releaseNotes : [];
    if (this.modalReleaseNotesBox) {
      this.modalReleaseNotesBox.style.display = notes.length > 0 ? 'block' : 'none';
    }
    notes.forEach((note) => {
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
    if (this.modalDownloadProgressTrack) {
      this.modalDownloadProgressTrack.style.display = 'block';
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
      if (this.modalDownloadProgressTrack) {
        this.modalDownloadProgressTrack.style.display = 'none';
      }
      return;
    }

    if (this.modalDownloadProgressContainer) {
      this.modalDownloadProgressContainer.style.display = 'flex';
    }
    if (this.modalDownloadProgressTrack) {
      this.modalDownloadProgressTrack.style.display = 'block';
    }
    if (this.modalDownloadStatusLabel) {
      this.modalDownloadStatusLabel.textContent = 'Starting download...';
    }
    if (this.modalBtnInstall) {
      this.modalBtnInstall.disabled = true;
      this.modalBtnInstall.textContent = 'Downloading...';
    }

    const started = UpdateService.startUpdate(this.activePendingUpdate.apkUrl, this.activePendingUpdate.sha256);
    if (!started) {
      if (this.modalDownloadProgressContainer) {
        this.modalDownloadProgressContainer.style.display = 'flex';
      }
      if (this.modalDownloadProgressTrack) {
        this.modalDownloadProgressTrack.style.display = 'none';
      }
      if (this.modalDownloadStatusLabel) {
        this.modalDownloadStatusLabel.textContent =
          'In-app update is blocked because the release manifest has no security hash. Download the update from the official website instead.';
      }
      if (this.modalBtnInstall) {
        this.modalBtnInstall.disabled = false;
        this.modalBtnInstall.textContent = 'Close';
      }
    }
  }
}

document.addEventListener('DOMContentLoaded', () => {
  new TriageAppUI();

  // Register offline Service Worker in web/PWA contexts only (never inside Capacitor native WebView)
  if (
    typeof navigator !== 'undefined' &&
    'serviceWorker' in navigator &&
    !UpdateService.isNativeAndroid() &&
    (window.location.protocol === 'https:' || window.location.hostname === 'localhost')
  ) {
    navigator.serviceWorker.register('/sw.js').catch(() => {});
  }
});
