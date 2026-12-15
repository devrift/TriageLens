import { describe, it, expect, beforeEach, afterAll } from 'vitest';
import {
  EMPTY_USER_PROFILE,
  USER_PROFILE_STORAGE_KEY,
  isProfileComplete,
  loadUserProfile,
  sanitizeProfileAge,
  sanitizeProfileName,
  sanitizeProfileSex,
  saveUserProfile,
} from '../userProfile';

class FakeStorage {
  private map = new Map<string, string>();
  getItem(k: string): string | null { return this.map.get(k) ?? null; }
  setItem(k: string, v: string): void { this.map.set(k, v); }
  removeItem(k: string): void { this.map.delete(k); }
  clear(): void { this.map.clear(); }
}

describe('userProfile onboarding storage', () => {
  const storage = new FakeStorage();
  const originalWindow = (globalThis as any).window;
  (globalThis as any).window = { localStorage: storage };
  afterAll(() => { (globalThis as any).window = originalWindow; });
  beforeEach(() => {
    storage.clear();
  });

  it('returns an empty, not-onboarded profile when nothing is stored', () => {
    expect(loadUserProfile()).toEqual(EMPTY_USER_PROFILE);
  });

  it('saves and reloads a clean profile', () => {
    const saved = saveUserProfile({ name: '  Ana  ', age: 34, sex: 'female', onboarded: true });
    expect(saved).toEqual({ name: 'Ana', age: 34, sex: 'female', onboarded: true });
    expect(loadUserProfile()).toEqual(saved);
    const raw = storage.getItem(USER_PROFILE_STORAGE_KEY);
    expect(raw).toContain('"onboarded":true');
  });

  it('sanitizes unsafe names and keeps accents', () => {
    expect(sanitizeProfileName('  <script>Zoë  O\'Neil  ')).toBe('scriptZoë O\'Neil');
    expect(sanitizeProfileName('x'.repeat(80)).length).toBe(40);
    expect(sanitizeProfileName(null)).toBe('');
  });

  it('accepts only a realistic age or null', () => {
    expect(sanitizeProfileAge('34')).toBe(34);
    expect(sanitizeProfileAge(34.6)).toBe(35);
    expect(sanitizeProfileAge(0)).toBeNull();
    expect(sanitizeProfileAge('121')).toBeNull();
    expect(sanitizeProfileAge('abc')).toBeNull();
    expect(sanitizeProfileAge('')).toBeNull();
    expect(sanitizeProfileAge(null)).toBeNull();
  });

  it('accepts only known sex values', () => {
    expect(sanitizeProfileSex('female')).toBe('female');
    expect(sanitizeProfileSex('male')).toBe('male');
    expect(sanitizeProfileSex('other')).toBe('other');
    expect(sanitizeProfileSex('prefer_not')).toBe('prefer_not');
    expect(sanitizeProfileSex('anything')).toBe('');
  });

  it('requires name, age, and a sex choice (prefer not to say counts as a choice)', () => {
    expect(isProfileComplete({ name: 'Alex', age: 34, sex: 'male', onboarded: true })).toBe(true);
    expect(isProfileComplete({ name: 'Alex', age: 34, sex: 'prefer_not', onboarded: true })).toBe(true);
    expect(isProfileComplete({ name: '', age: 34, sex: 'male', onboarded: true })).toBe(false);
    expect(isProfileComplete({ name: 'Alex', age: null, sex: 'male', onboarded: true })).toBe(false);
    expect(isProfileComplete({ name: 'Alex', age: 34, sex: '', onboarded: true })).toBe(false);
    expect(isProfileComplete({ name: '   ', age: 34, sex: 'female', onboarded: false })).toBe(false);
  });

  it('ignores corrupt storage data', () => {
    storage.setItem(USER_PROFILE_STORAGE_KEY, '{bad json');
    expect(loadUserProfile()).toEqual(EMPTY_USER_PROFILE);
    storage.setItem(USER_PROFILE_STORAGE_KEY, JSON.stringify({ age: 500, onboarded: 'yes' }));
    expect(loadUserProfile()).toEqual({ ...EMPTY_USER_PROFILE, age: null, onboarded: false });
  });
});
