import type { Release } from './api'

export const DISMISSED_KEY = 'tfs-release-dismissed'

export function showRelease(release: Release | null | undefined, dismissed: string | null): boolean {
  return !!release && !!release.latest && release.latest !== dismissed
}

export function readDismissed(): string | null {
  try { return localStorage.getItem(DISMISSED_KEY) } catch { return null }
}

export function keepDismissed(tag: string): void {
  try { localStorage.setItem(DISMISSED_KEY, tag) } catch { }
}
