/**
 * Local-only user profile for the first-launch onboarding flow.
 * Stored on the device only and never sent to any server or AI model.
 */

export const USER_PROFILE_STORAGE_KEY = 'triagelens_profile_v1';

export type ProfileSex = '' | 'female' | 'male' | 'other' | 'prefer_not';

export interface UserProfile {
  name: string;
  age: number | null;
  sex: ProfileSex;
  onboarded: boolean;
}

export const EMPTY_USER_PROFILE: UserProfile = {
  name: '',
  age: null,
  sex: '',
  onboarded: false,
};

function storageAvailable(): Storage | null {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      window.localStorage.getItem(USER_PROFILE_STORAGE_KEY);
      return window.localStorage;
    }
  } catch {
    // Restricted or unavailable storage
  }
  return null;
}

export function sanitizeProfileName(input: unknown): string {
  if (typeof input !== 'string') return '';
  // Keep letters, numbers, spaces and common name punctuation only.
  return input
    .replace(/[^\p{L}\p{N}\s'.-]/gu, '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 40);
}

export function sanitizeProfileAge(input: unknown): number | null {
  if (input === null || input === undefined || input === '') return null;
  const n = typeof input === 'number' ? input : Number(String(input).trim());
  if (!Number.isFinite(n)) return null;
  const rounded = Math.round(n);
  if (rounded < 1 || rounded > 120) return null;
  return rounded;
}

export function sanitizeProfileSex(input: unknown): ProfileSex {
  return input === 'female' || input === 'male' || input === 'other' || input === 'prefer_not'
    ? input
    : '';
}

/**
 * A profile is complete only when every onboarding field has a valid value.
 * "Prefer not to say" is a valid, explicit choice for sex.
 */
export function isProfileComplete(profile: UserProfile): boolean {
  return (
    sanitizeProfileName(profile.name).length > 0 &&
    sanitizeProfileAge(profile.age) !== null &&
    sanitizeProfileSex(profile.sex) !== ''
  );
}

export function loadUserProfile(): UserProfile {
  const storage = storageAvailable();
  if (!storage) return { ...EMPTY_USER_PROFILE };
  try {
    const raw = storage.getItem(USER_PROFILE_STORAGE_KEY);
    if (!raw) return { ...EMPTY_USER_PROFILE };
    const parsed = JSON.parse(raw) as Partial<UserProfile>;
    return {
      name: sanitizeProfileName(parsed.name),
      age: sanitizeProfileAge(parsed.age),
      sex: sanitizeProfileSex(parsed.sex),
      onboarded: parsed.onboarded === true,
    };
  } catch {
    return { ...EMPTY_USER_PROFILE };
  }
}

export function saveUserProfile(profile: UserProfile): UserProfile {
  const clean: UserProfile = {
    name: sanitizeProfileName(profile.name),
    age: sanitizeProfileAge(profile.age),
    sex: sanitizeProfileSex(profile.sex),
    onboarded: profile.onboarded === true,
  };
  const storage = storageAvailable();
  if (storage) {
    try {
      storage.setItem(USER_PROFILE_STORAGE_KEY, JSON.stringify(clean));
    } catch {
      // Storage full or blocked: keep the in-memory value for this session.
    }
  }
  return clean;
}
