import { computeManifestHash, validateSwarmManifest, type SwarmManifest } from './manifest.js';
import type { SwarmPeerDescriptor } from './placement.js';
import {
  DEFAULT_PROBE_RATE, SwarmRouterError, resolveSwarmRouterOptions, selectHopDtype,
  validatePeerDescriptor, validatePeerStatePatch,
  type HopOutcomeInput, type MutablePeerRecord, type PeerScoreState, type PeerStatePatch,
  type RouteStageHop, type SelectRouteOptions, type SwarmRoute, type SwarmRouterOptions,
} from './router-types.js';
import { PeerPenaltyStore } from './router-penalties.js';
import { buildRankedRouteHops, rankStageRecords } from './router-score.js';

export {
  DEFAULT_EWMA_ALPHA, DEFAULT_MAX_CONSECUTIVE_FAILURES, DEFAULT_MAX_PEERS, DEFAULT_MAX_PENALTY_ENTRIES,
  DEFAULT_PROBE_RATE, NEWCOMER_SAMPLE_THRESHOLD, SwarmRouterError, WAN_RTT_THRESHOLD_MS, selectHopDtype,
  type HopOutcomeInput, type PeerScoreState, type PeerStatePatch, type RouteStageHop,
  type SelectRouteOptions, type SwarmRoute, type SwarmRouterErrorCode, type SwarmRouterOptions,
} from './router-types.js';

export class SwarmRouter {
  private readonly alpha: number;
  private readonly maxPeers: number;
  private readonly maxConsecutiveFailures: number;
  private readonly regionRttMs?: (fromRegion: string, toRegion: string) => number;
  private readonly records = new Map<string, MutablePeerRecord>();
  private readonly penalties: PeerPenaltyStore;

  constructor(options: SwarmRouterOptions = {}) {
    const resolved = resolveSwarmRouterOptions(options);
    this.alpha = resolved.alpha;
    this.maxPeers = resolved.maxPeers;
    this.maxConsecutiveFailures = resolved.maxConsecutiveFailures;
    this.regionRttMs = resolved.regionRttMs;
    this.penalties = new PeerPenaltyStore(resolved.maxPenaltyEntries);
  }

  registerPeer(peer: SwarmPeerDescriptor): void {
    validatePeerDescriptor(peer);
    const existing = this.records.get(peer.peerId);
    if (existing) {
      // Preserve measured EWMA, choked, strikes, failures; block stale draining->active flips.
      const keepDrainingOrPaused =
        existing.score.stageState !== 'active' &&
        peer.stageState === 'active' &&
        peer.lastSeenMs <= Math.max(existing.peer.lastSeenMs, existing.score.lastUpdatedMs);
      const nextStageState = keepDrainingOrPaused ? existing.score.stageState : peer.stageState;
      const nextLastSeenMs = Math.max(existing.peer.lastSeenMs, peer.lastSeenMs);
      existing.peer = {
        ...peer, stageState: nextStageState, rttMs: existing.score.ewmaRttMs,
        tokensPerSec: existing.score.tokensPerSec, lastSeenMs: nextLastSeenMs,
      };
      existing.score.stageState = nextStageState;
      existing.score.lastUpdatedMs = Math.max(existing.score.lastUpdatedMs, nextLastSeenMs);
      this.penalties.applyToScore(existing.peer, existing.score);
      return;
    }
    if (this.records.size >= this.maxPeers) {
      throw new SwarmRouterError('CapacityExceeded', `Peer registry limit (${this.maxPeers}) reached`);
    }
    const rec: MutablePeerRecord = {
      peer: { ...peer },
      score: {
        ewmaRttMs: peer.rttMs, ewmaHopMs: Math.max(1, peer.rttMs), tokensPerSec: peer.tokensPerSec,
        successes: 0, failures: 0, consecutiveFailures: 0, witnessStrikes: 0, shadowStrikes: 0,
        choked: false, stageState: peer.stageState, lastUpdatedMs: peer.lastSeenMs,
      },
    };
    this.penalties.applyToScore(rec.peer, rec.score);
    this.records.set(peer.peerId, rec);
  }

  unregisterPeer(peerId: string): boolean {
    const rec = this.records.get(peerId);
    if (!rec) return false;
    this.penalties.recordPeerScore(rec.peer, rec.score);
    return this.records.delete(peerId);
  }

  pruneStalePeers(nowMs: number, maxAgeMs: number): number {
    if (!Number.isFinite(nowMs) || nowMs < 0 || !Number.isFinite(maxAgeMs) || maxAgeMs < 0) {
      throw new SwarmRouterError('InvalidPeer', 'nowMs and maxAgeMs must be finite non-negative numbers');
    }
    let pruned = 0;
    for (const [peerId, rec] of this.records) {
      if (!Number.isFinite(rec.peer.lastSeenMs) || nowMs - rec.peer.lastSeenMs > maxAgeMs) {
        this.penalties.recordPeerScore(rec.peer, rec.score);
        this.records.delete(peerId);
        pruned += 1;
      }
    }
    return pruned;
  }

  updatePeerState(peerId: string, patch: PeerStatePatch): void {
    const rec = this.records.get(peerId);
    if (!rec) throw new SwarmRouterError('PeerNotFound', `Unknown peer: ${peerId}`);
    validatePeerStatePatch(patch);
    rec.peer = { ...rec.peer, ...patch };
    if (patch.stageState !== undefined) rec.score.stageState = patch.stageState;
    if (patch.rttMs !== undefined) {
      rec.score.ewmaRttMs = this.alpha * patch.rttMs + (1 - this.alpha) * rec.score.ewmaRttMs;
    }
    if (patch.tokensPerSec !== undefined) rec.score.tokensPerSec = patch.tokensPerSec;
    if (patch.lastSeenMs !== undefined) rec.score.lastUpdatedMs = patch.lastSeenMs;
  }

  recordHopOutcome(peerId: string, outcome: HopOutcomeInput): void {
    const rec = this.records.get(peerId);
    if (!rec) return;
    const now = outcome.nowMs ?? Date.now();
    const succeeded = outcome.ok && outcome.witnessValid !== false;
    rec.score.lastUpdatedMs = now;
    if (succeeded) rec.peer = { ...rec.peer, lastSeenMs: now };
    if (Number.isFinite(outcome.hopMs) && outcome.hopMs >= 0) {
      rec.score.ewmaHopMs = this.alpha * outcome.hopMs + (1 - this.alpha) * rec.score.ewmaHopMs;
    }
    if (outcome.rttMs !== undefined && Number.isFinite(outcome.rttMs) && outcome.rttMs >= 0) {
      rec.score.ewmaRttMs = this.alpha * outcome.rttMs + (1 - this.alpha) * rec.score.ewmaRttMs;
      rec.peer = { ...rec.peer, rttMs: rec.score.ewmaRttMs };
    }
    if (outcome.tokensPerSec !== undefined && Number.isFinite(outcome.tokensPerSec) && outcome.tokensPerSec >= 0) {
      rec.score.tokensPerSec = this.alpha * outcome.tokensPerSec + (1 - this.alpha) * rec.score.tokensPerSec;
      rec.peer = { ...rec.peer, tokensPerSec: rec.score.tokensPerSec };
    }
    if (outcome.paused) {
      rec.score.stageState = 'paused'; rec.peer = { ...rec.peer, stageState: 'paused' };
    } else if (outcome.draining) {
      rec.score.stageState = 'draining'; rec.peer = { ...rec.peer, stageState: 'draining' };
    }
    if (outcome.witnessValid === false) {
      rec.score.witnessStrikes += 1; rec.score.choked = true; rec.score.chokeReason = 'invalid_witness_receipt';
    }
    if (succeeded) {
      rec.score.successes += 1; rec.score.consecutiveFailures = 0;
    } else {
      rec.score.failures += 1; rec.score.consecutiveFailures += 1;
      if (rec.score.consecutiveFailures >= this.maxConsecutiveFailures && !rec.score.choked) {
        rec.score.choked = true; rec.score.chokeReason = 'max_consecutive_failures';
      }
    }
    this.penalties.recordPeerScore(rec.peer, rec.score);
  }

  recordShadowVerdict(peerId: string, passed: boolean, reason?: string): void {
    if (passed) return;
    const chokeReason = reason ?? 'shadow_verification_mismatch';
    const rec = this.records.get(peerId);
    if (!rec) {
      this.penalties.recordByPeerId(peerId, (p) => ({
        ...p, shadowStrikes: p.shadowStrikes + 1, choked: true, chokeReason,
      }));
      return;
    }
    rec.score.shadowStrikes += 1;
    rec.score.choked = true;
    rec.score.chokeReason = chokeReason;
    this.penalties.recordPeerScore(rec.peer, rec.score);
  }

  recordShadowViolation(peerId: string, reason?: string): void {
    this.recordShadowVerdict(peerId, false, reason);
  }

  chokePeer(peerId: string, reason: string): void {
    const rec = this.records.get(peerId);
    if (!rec) {
      this.penalties.recordByPeerId(peerId, (p) => ({ ...p, choked: true, chokeReason: reason }));
      return;
    }
    rec.score.choked = true;
    rec.score.chokeReason = reason;
    this.penalties.recordPeerScore(rec.peer, rec.score);
  }

  getPeer(peerId: string): SwarmPeerDescriptor | undefined {
    const rec = this.records.get(peerId);
    return rec ? { ...rec.peer } : undefined;
  }

  getPeerScore(peerId: string): PeerScoreState | undefined {
    const rec = this.records.get(peerId);
    return rec ? { peerId, ...rec.score } : undefined;
  }

  listPeers(): readonly SwarmPeerDescriptor[] {
    return Array.from(this.records.values(), (r) => ({ ...r.peer }));
  }

  private eligibleForStage(
    stageIndex: number,
    options: Pick<SelectRouteOptions, 'excludePeers' | 'nowMs' | 'maxPeerStalenessMs'>,
  ): MutablePeerRecord[] {
    const out: MutablePeerRecord[] = [];
    for (const rec of this.records.values()) {
      if (rec.peer.stageIndex !== stageIndex || rec.score.choked) continue;
      if (rec.score.stageState !== 'active' || rec.peer.stageState !== 'active' || !rec.peer.witnessVerified) continue;
      if (options.excludePeers?.has(rec.peer.peerId)) continue;
      if (options.nowMs !== undefined && options.maxPeerStalenessMs !== undefined) {
        if (options.nowMs - rec.peer.lastSeenMs > options.maxPeerStalenessMs) continue;
      }
      out.push(rec);
    }
    return out;
  }

  selectReplacementPeer(
    manifest: SwarmManifest,
    stageIndex: number,
    excludePeers: ReadonlySet<string>,
    prevPeer: SwarmPeerDescriptor | null = null,
    options: Pick<SelectRouteOptions, 'nowMs' | 'maxPeerStalenessMs'> = {},
  ): RouteStageHop | null {
    validateSwarmManifest(manifest);
    if (!Number.isSafeInteger(stageIndex) || stageIndex < 0 || stageIndex >= manifest.stages.length) return null;
    const eligible = this.eligibleForStage(stageIndex, { ...options, excludePeers });
    if (eligible.length === 0) return null;
    const prevRec = prevPeer ? (this.records.get(prevPeer.peerId) ?? null) : null;
    const top = rankStageRecords(prevRec, eligible, this.regionRttMs)[0]!;
    return {
      stageIndex, peer: { ...top.rec.peer }, dtype: selectHopDtype(top.hopRtt),
      estimatedHopRttMs: top.hopRtt, optimisticProbe: false, score: top.score,
    };
  }

  selectRoute(manifest: SwarmManifest, options: SelectRouteOptions = {}): SwarmRoute {
    const manifestHash = computeManifestHash(manifest);
    const probeRate = options.probeRate ?? DEFAULT_PROBE_RATE;
    if (!Number.isFinite(probeRate) || probeRate < 0 || probeRate > 1) {
      throw new SwarmRouterError('InvalidProbeRate', 'probeRate must be in [0, 1]');
    }
    const rng = options.rng ?? Math.random;
    const eligibleByStage = manifest.stages.map((_, s) => {
      const list = this.eligibleForStage(s, options);
      if (list.length === 0) throw new SwarmRouterError('NoEligiblePeer', `No eligible verified active peer for stage ${s}`);
      return list;
    });
    const built = buildRankedRouteHops(eligibleByStage, probeRate, rng, this.regionRttMs);
    return { manifestHash, ...built };
  }
}
