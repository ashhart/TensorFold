import type { ActivationRing } from './activation-ring.js';
import type { SwarmManifest } from './manifest.js';
import type { SwarmPeerDescriptor } from './placement.js';
import type { RouteStageHop, SwarmRouter } from './router.js';
import { executeSyncedHop, type HopRunnerContext } from './pipeline-hop.js';
import { recordNearTieOutcome } from './pipeline-near-tie.js';
import {
  SwarmPipelineError, type HopOutputComparisonResult, type ShadowDisputeVerdict,
  type SwarmPipelineEvent, type SwarmShadowViolation, type VerifiedHopExecution,
} from './pipeline-types.js';
import { compareHopOutputs } from './pipeline-verify.js';

export { AsyncShadowTracker } from './pipeline-async-shadow.js';

export interface ShadowResolutionContext {
  readonly manifest: SwarmManifest;
  readonly router: SwarmRouter;
  readonly hopCtx: HopRunnerContext;
  readonly ring: ActivationRing;
  readonly peerSyncedWave: Map<string, number>;
  readonly excludedPeers: Set<string>;
  readonly inFlightShadowPeers: Set<string>;
  readonly nearTieLosses: Map<string, boolean[]>;
  readonly maxNearTieLosses: number;
  readonly shadowViolations: SwarmShadowViolation[];
  readonly shadowMinCosine: number;
  readonly shadowMaxAbsDiff: number;
  readonly abortOnShadowViolation: boolean;
  readonly allowUnverifiedTwoPartyFailover: boolean;
  readonly onEvent?: (event: SwarmPipelineEvent) => void;
  readonly onCheckPassed: () => void;
  readonly onWitnessVerified: () => void;
}

export interface ShadowResolutionInput {
  readonly waveIndex: number;
  readonly stageIndex: number;
  readonly primaryHop: RouteStageHop;
  readonly primaryExec: VerifiedHopExecution;
  readonly shadowHop: RouteStageHop;
  readonly shadowExec: VerifiedHopExecution;
  readonly inboundFrame: Uint8Array;
  readonly prevPeer: SwarmPeerDescriptor | null;
  readonly expected: { circuitId: Uint8Array; stageIndex: number; posOffset: number; seqLen: number };
  readonly promptTokens: number;
  readonly signal?: AbortSignal;
}

export type ShadowResolutionOutcome =
  | { readonly action: 'keep_primary' }
  | { readonly action: 'promote_shadow'; readonly promotedHop: RouteStageHop; readonly promotedExec: VerifiedHopExecution };

const MAX_TIEBREAKER_ATTEMPTS = 2;

async function tryRunTieBreaker(
  ctx: ShadowResolutionContext,
  input: ShadowResolutionInput,
): Promise<{ hop: RouteStageHop; exec: VerifiedHopExecution } | null> {
  const tbExclude = new Set<string>([input.primaryHop.peer.peerId, input.shadowHop.peer.peerId]);

  for (let attempt = 0; attempt < MAX_TIEBREAKER_ATTEMPTS; attempt++) {
    if (input.signal?.aborted) throw new SwarmPipelineError('Aborted', 'Pipeline aborted');
    for (const id of ctx.excludedPeers) tbExclude.add(id);
    for (const id of ctx.inFlightShadowPeers) tbExclude.add(id);
    for (const [id, syncedWave] of ctx.peerSyncedWave) {
      if (syncedWave >= input.waveIndex) tbExclude.add(id);
    }
    const candidate = ctx.router.selectReplacementPeer(ctx.manifest, input.stageIndex, tbExclude, input.prevPeer);
    if (!candidate) return null;
    tbExclude.add(candidate.peer.peerId);
    ctx.inFlightShadowPeers.add(candidate.peer.peerId);
    try {
      const { exec } = await executeSyncedHop({
        ctx: ctx.hopCtx, targetHop: candidate, inboundFrame: input.inboundFrame, ring: ctx.ring,
        peerSyncedWave: ctx.peerSyncedWave, expected: input.expected, waveIndex: input.waveIndex,
        promptTokens: input.promptTokens, signal: input.signal,
      });
      if (exec.witnessVerified) ctx.onWitnessVerified();
      return { hop: candidate, exec };
    } catch (err) {
      if (input.signal?.aborted) throw new SwarmPipelineError('Aborted', 'Pipeline aborted');
      if (err instanceof SwarmPipelineError && err.code === 'ReplayHistoryUnavailable') return null;
    } finally {
      ctx.inFlightShadowPeers.delete(candidate.peer.peerId);
    }
  }
  return null;
}

function compareExecs(
  ctx: ShadowResolutionContext,
  a: VerifiedHopExecution,
  b: VerifiedHopExecution,
) {
  return compareHopOutputs(a.decoded, a.result, b.decoded, b.result, ctx.shadowMinCosine, ctx.shadowMaxAbsDiff);
}

function emitViolation(
  ctx: ShadowResolutionContext,
  input: ShadowResolutionInput,
  cmp: HopOutputComparisonResult,
  peerId: string,
  verdict: ShadowDisputeVerdict,
  reason: string,
  tieBreakerPeerId?: string,
): SwarmShadowViolation {
  const violation: SwarmShadowViolation = {
    waveIndex: input.waveIndex, stageIndex: input.stageIndex, peerId,
    primaryPeerId: input.primaryHop.peer.peerId, shadowPeerId: input.shadowHop.peer.peerId,
    ...(tieBreakerPeerId !== undefined ? { tieBreakerPeerId } : {}),
    verdict, cosineSimilarity: cmp.cosineSimilarity, maxAbsDiff: cmp.maxAbsDiff, reason,
  };
  ctx.shadowViolations.push(violation);
  ctx.onEvent?.({ type: 'shadow_violation', detail: violation });
  return violation;
}

function recordNearTieLoss(
  ctx: ShadowResolutionContext,
  input: ShadowResolutionInput,
  cmp: HopOutputComparisonResult,
  loserPeerId: string,
  winnerPeerId: string,
  verdict: 'primary_faulty' | 'shadow_faulty',
  tbId: string,
): void {
  recordNearTieOutcome(ctx.nearTieLosses, winnerPeerId, false, ctx.maxNearTieLosses);
  const outcome = recordNearTieOutcome(ctx.nearTieLosses, loserPeerId, true, ctx.maxNearTieLosses);
  if (outcome.shouldEscalate) {
    const reason = `repeated_near_tie_losses (${outcome.losses}/${outcome.total})`;
    ctx.router.recordShadowViolation(loserPeerId, reason);
    ctx.excludedPeers.add(loserPeerId);
    emitViolation(ctx, input, cmp, loserPeerId, verdict, reason, tbId);
    return;
  }
  if (outcome.shouldExcludeForCircuit) {
    ctx.excludedPeers.add(loserPeerId);
  }
}

async function resolveNearTie(
  ctx: ShadowResolutionContext,
  input: ShadowResolutionInput,
  cmp: HopOutputComparisonResult,
): Promise<ShadowResolutionOutcome> {
  const primaryId = input.primaryHop.peer.peerId;
  const shadowId = input.shadowHop.peer.peerId;
  const tieBreaker = await tryRunTieBreaker(ctx, input);
  if (tieBreaker) {
    const tbId = tieBreaker.hop.peer.peerId;
    const cmpPrimary = compareExecs(ctx, input.primaryExec, tieBreaker.exec);
    const cmpShadow = compareExecs(ctx, input.shadowExec, tieBreaker.exec);
    if (cmpPrimary.passed && !cmpShadow.passed) {
      recordNearTieLoss(ctx, input, cmp, shadowId, primaryId, 'shadow_faulty', tbId);
      ctx.router.recordShadowVerdict(primaryId, true);
      ctx.onCheckPassed();
      return { action: 'keep_primary' };
    }
    if (cmpShadow.passed && !cmpPrimary.passed) {
      recordNearTieLoss(ctx, input, cmp, primaryId, shadowId, 'primary_faulty', tbId);
      ctx.router.recordShadowVerdict(shadowId, true);
      ctx.onCheckPassed();
      return { action: 'promote_shadow', promotedHop: input.shadowHop, promotedExec: input.shadowExec };
    }
    const msg = 'Near-tie token divergence could not be resolved by tie-breaker';
    throw new SwarmPipelineError('ShadowVerificationFailed', msg, emitViolation(ctx, input, cmp, primaryId, 'three_way_divergence', msg, tbId));
  }
  const msg = 'Near-tie token divergence could not be resolved by tie-breaker';
  throw new SwarmPipelineError('ShadowVerificationFailed', msg, emitViolation(ctx, input, cmp, primaryId, 'two_party_standoff', msg));
}

export async function resolveShadowComparison(
  ctx: ShadowResolutionContext,
  input: ShadowResolutionInput,
): Promise<ShadowResolutionOutcome> {
  const cmp = compareExecs(ctx, input.primaryExec, input.shadowExec);
  const primaryId = input.primaryHop.peer.peerId;
  const shadowId = input.shadowHop.peer.peerId;
  if (cmp.passed) {
    recordNearTieOutcome(ctx.nearTieLosses, primaryId, false, ctx.maxNearTieLosses);
    recordNearTieOutcome(ctx.nearTieLosses, shadowId, false, ctx.maxNearTieLosses);
    ctx.router.recordShadowVerdict(primaryId, true);
    ctx.onCheckPassed();
    return { action: 'keep_primary' };
  }
  if (input.signal?.aborted) throw new SwarmPipelineError('Aborted', 'Pipeline aborted');
  if (cmp.nearTie) return resolveNearTie(ctx, input, cmp);
  const reason = cmp.reason ?? 'shadow_mismatch';
  const tieBreaker = await tryRunTieBreaker(ctx, input);
  if (tieBreaker) {
    const tbId = tieBreaker.hop.peer.peerId;
    const cmpPrimary = compareExecs(ctx, input.primaryExec, tieBreaker.exec);
    const cmpShadow = compareExecs(ctx, input.shadowExec, tieBreaker.exec);
    const primaryAgreesTb = cmpPrimary.passed || cmpPrimary.nearTie === true;
    const shadowAgreesTb = cmpShadow.passed || cmpShadow.nearTie === true;
    if (shadowAgreesTb && !primaryAgreesTb) {
      ctx.router.recordShadowViolation(primaryId, reason);
      ctx.excludedPeers.add(primaryId);
      const violation = emitViolation(ctx, input, cmp, primaryId, 'primary_faulty', reason, tbId);
      if (ctx.abortOnShadowViolation) {
        throw new SwarmPipelineError('ShadowViolation', `Shadow verification failed for peer ${primaryId}: ${reason}`, violation);
      }
      return { action: 'promote_shadow', promotedHop: input.shadowHop, promotedExec: input.shadowExec };
    }
    if (primaryAgreesTb && !shadowAgreesTb) {
      ctx.router.recordShadowViolation(shadowId, reason);
      ctx.excludedPeers.add(shadowId);
      ctx.router.recordShadowVerdict(primaryId, true);
      ctx.onCheckPassed();
      emitViolation(ctx, input, cmp, shadowId, 'shadow_faulty', `malicious_shadow: ${reason}`, tbId);
      return { action: 'keep_primary' };
    }
    const violation = emitViolation(ctx, input, cmp, primaryId, 'three_way_divergence', `three_way_divergence: ${reason}`, tbId);
    throw new SwarmPipelineError('ShadowVerificationFailed', `Three-way shadow divergence on stage ${input.stageIndex}`, violation);
  }

  // 2-party standoff without a 3rd tie-breaker: fail closed without choking honest primary unless opted in.
  const violation = emitViolation(ctx, input, cmp, primaryId, 'two_party_standoff', `two_party_standoff: ${reason}`);
  if (!ctx.abortOnShadowViolation && ctx.allowUnverifiedTwoPartyFailover) {
    ctx.router.recordShadowViolation(primaryId, reason);
    ctx.excludedPeers.add(primaryId);
    return { action: 'promote_shadow', promotedHop: input.shadowHop, promotedExec: input.shadowExec };
  }
  throw new SwarmPipelineError('ShadowVerificationFailed', `Unresolved two-party shadow divergence on stage ${input.stageIndex}`, violation);
}
