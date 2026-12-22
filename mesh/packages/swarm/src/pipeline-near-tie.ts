import type { LogitEntry } from '@tensorfold/core';
import type { HopResult } from './transport.js';

export const MAX_NEAR_TIE_LOSS_PEERS = 1024;
export const NEAR_TIE_WINDOW_SIZE = 10;
export const NEAR_TIE_MIN_SAMPLES = 5;
export const NEAR_TIE_ESCALATION_RATE = 0.8;

export interface NearTieOutcomeResult {
  readonly losses: number;
  readonly total: number;
  readonly lossRate: number;
  readonly shouldExcludeForCircuit: boolean;
  readonly shouldEscalate: boolean;
}

export interface Top2NearTieSummary {
  readonly top1Ids: ReadonlySet<number>;
  readonly top2Ids: ReadonlySet<number>;
}

export function isValidUint32TokenId(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= 0xffffffff;
}

export function hasValidOptionalEmittedTokenIds(
  emittedTokens: readonly string[] | undefined,
  emittedTokenIds: readonly number[] | undefined,
): boolean {
  if (emittedTokenIds === undefined) return true;
  if (emittedTokens === undefined) return false;
  if (!Array.isArray(emittedTokenIds) || emittedTokenIds.length !== emittedTokens.length) return false;
  for (let i = 0; i < emittedTokenIds.length; i++) {
    if (!isValidUint32TokenId(emittedTokenIds[i])) return false;
  }
  return true;
}

export function extractTop2NearTie(
  entries: readonly LogitEntry[] | undefined,
  maxAbsDiff: number,
): Top2NearTieSummary | null {
  if (!entries || entries.length < 2) return null;
  const seen = new Set<number>();
  const items: Array<{ tokenId: number; logit: number }> = [];
  for (const e of entries) {
    if (!isValidUint32TokenId(e.tokenId) || seen.has(e.tokenId)) return null;
    const v = Math.fround(e.logit);
    if (!Number.isFinite(v)) return null;
    seen.add(e.tokenId);
    items.push({ tokenId: e.tokenId, logit: v === 0 ? 0 : v });
  }
  if (items.length < 2) return null;
  items.sort((x, y) => (y.logit !== x.logit ? y.logit - x.logit : x.tokenId - y.tokenId));
  const top1Logit = items[0]!.logit;
  const top2Logit = items[1]!.logit;
  if (top1Logit - top2Logit > 2 * maxAbsDiff) return null;
  const top1Ids = new Set<number>();
  const top2Ids = new Set<number>();
  for (const it of items) {
    if (it.logit === top1Logit) top1Ids.add(it.tokenId);
    if (it.logit >= top2Logit) top2Ids.add(it.tokenId);
  }
  return { top1Ids, top2Ids };
}

/**
 * Verifies that a primary/shadow emitted-token divergence is strictly a last-position
 * top-2 near-tie backed by cryptographic `emittedTokenIds` and validated `topkLogits`.
 * Assumes activations and `topkLogits` already passed comparison within `maxAbsDiff`.
 */
export function isVerifiedLastPositionNearTie(
  primaryResult: HopResult,
  shadowResult: HopResult,
  maxAbsDiff: number,
): boolean {
  const a = primaryResult.emittedTokens;
  const b = shadowResult.emittedTokens;
  const aIds = primaryResult.emittedTokenIds;
  const bIds = shadowResult.emittedTokenIds;
  if (!a || !b || a.length < 1 || a.length !== b.length) return false;
  if (!aIds || !bIds || aIds.length !== a.length || bIds.length !== b.length) return false;
  if (!hasValidOptionalEmittedTokenIds(a, aIds) || !hasValidOptionalEmittedTokenIds(b, bIds)) return false;

  const last = a.length - 1;
  for (let i = 0; i < last; i++) {
    if (a[i] !== b[i] || aIds[i] !== bIds[i]) return false;
  }

  const primaryLastId = aIds[last]!;
  const shadowLastId = bIds[last]!;
  if (primaryLastId === shadowLastId) return false;

  const pTop = extractTop2NearTie(primaryResult.topkLogits, maxAbsDiff);
  const sTop = extractTop2NearTie(shadowResult.topkLogits, maxAbsDiff);
  if (!pTop || !sTop) return false;
  if (!pTop.top1Ids.has(primaryLastId) || !sTop.top1Ids.has(shadowLastId)) return false;
  if (!pTop.top2Ids.has(primaryLastId) || !pTop.top2Ids.has(shadowLastId)) return false;
  if (!sTop.top2Ids.has(primaryLastId) || !sTop.top2Ids.has(shadowLastId)) return false;
  return true;
}

export function recordNearTieOutcome(
  history: Map<string, boolean[]>,
  peerId: string,
  lost: boolean,
  maxNearTieLosses: number,
  maxTrackedPeers = MAX_NEAR_TIE_LOSS_PEERS,
): NearTieOutcomeResult {
  const windowCap = Math.max(NEAR_TIE_WINDOW_SIZE, maxNearTieLosses);
  const existing = history.get(peerId) ?? [];
  existing.push(lost);
  if (existing.length > windowCap) {
    existing.splice(0, existing.length - windowCap);
  }
  history.delete(peerId);
  if (history.size >= maxTrackedPeers) {
    const oldest = history.keys().next().value;
    if (oldest !== undefined) history.delete(oldest);
  }
  history.set(peerId, existing);
  let losses = 0;
  for (const isLoss of existing) {
    if (isLoss) losses += 1;
  }
  const total = existing.length;
  const lossRate = total > 0 ? losses / total : 0;
  const minSamples = Math.max(NEAR_TIE_MIN_SAMPLES, maxNearTieLosses);
  const shouldEscalate = lost && losses >= maxNearTieLosses && total >= minSamples && lossRate >= NEAR_TIE_ESCALATION_RATE;
  const shouldExcludeForCircuit = lost && losses >= maxNearTieLosses;
  return { losses, total, lossRate, shouldExcludeForCircuit, shouldEscalate };
}
