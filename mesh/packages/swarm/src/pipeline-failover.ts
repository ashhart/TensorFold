import {
  TF_ACT_DTYPE,
  decodeActivationFrame,
  dequantizeFramePayload,
  encodeActivationFrame,
  encodeBf16,
  quantizeInt8Blk64,
  type ActivationFrame,
  type TfActDtype,
} from '@tensorfold/core';
import { timingSafeEqual } from 'node:crypto';
import type { ActivationRing } from './activation-ring.js';
import type { SwarmManifest } from './manifest.js';
import type { SwarmPeerDescriptor } from './placement.js';
import type { RouteStageHop, SwarmRouter } from './router.js';
import {
  executeSyncedHop,
  settleShadowAbort,
  type HopRunnerContext,
  type ShadowHopHandle,
} from './pipeline-hop.js';
import {
  SwarmPipelineError,
  type SwarmFailoverRecord,
  type SwarmPipelineEvent,
  type VerifiedHopExecution,
} from './pipeline-types.js';

export interface ExpectedHopFrameMeta {
  readonly circuitId: Uint8Array;
  readonly stageIndex: number;
  readonly posOffset: number;
  readonly seqLen: number;
  readonly dModel: number;
}

export function encodeTensorToFrame(params: {
  readonly circuitId: Uint8Array;
  readonly stageFrom: number;
  readonly stageTo: number;
  readonly posOffset: number;
  readonly seqLen: number;
  readonly dModel: number;
  readonly dtype: TfActDtype;
  readonly activations: Float32Array;
  readonly treeMask?: Uint8Array;
}): Uint8Array {
  const payload =
    params.dtype === TF_ACT_DTYPE.INT8_BLK64
      ? quantizeInt8Blk64(params.activations)
      : encodeBf16(params.activations);
  return encodeActivationFrame({
    circuitId: params.circuitId, stageFrom: params.stageFrom, stageTo: params.stageTo,
    posOffset: params.posOffset, seqLen: params.seqLen, dModel: params.dModel,
    dtype: params.dtype, treeMask: params.treeMask, payload,
  });
}

export function reencodeFrameForDtype(encodedFrame: Uint8Array, targetDtype: TfActDtype): Uint8Array {
  const decoded = decodeActivationFrame(encodedFrame);
  if (decoded.dtype === targetDtype) return encodedFrame;
  const activations = dequantizeFramePayload(decoded);
  return encodeTensorToFrame({
    circuitId: decoded.circuitId, stageFrom: decoded.stageFrom, stageTo: decoded.stageTo,
    posOffset: decoded.posOffset, seqLen: decoded.seqLen, dModel: decoded.dModel,
    dtype: targetDtype, activations, treeMask: decoded.treeMask,
  });
}

export function decodeAndValidateHopFrame(raw: Uint8Array, expected: ExpectedHopFrameMeta): ActivationFrame {
  const frame = decodeActivationFrame(raw);
  if (frame.circuitId.byteLength !== expected.circuitId.byteLength || !timingSafeEqual(frame.circuitId, expected.circuitId)) {
    throw new Error('Hop frame circuitId mismatch');
  }
  if (frame.stageFrom !== expected.stageIndex || frame.stageTo !== expected.stageIndex + 1) {
    throw new Error(`Hop frame stage mismatch: expected ${expected.stageIndex}->${expected.stageIndex + 1}, got ${frame.stageFrom}->${frame.stageTo}`);
  }
  if (frame.posOffset !== expected.posOffset || frame.seqLen !== expected.seqLen || frame.dModel !== expected.dModel) {
    throw new Error('Hop frame shape or posOffset mismatch');
  }
  return frame;
}

export interface StageFailoverParams {
  readonly manifest: SwarmManifest;
  readonly router: SwarmRouter;
  readonly hopCtx: HopRunnerContext;
  readonly ring: ActivationRing;
  readonly peerSyncedWave: Map<string, number>;
  readonly excludedPeers: Set<string>;
  readonly inFlightShadowPeers: ReadonlySet<string>;
  readonly shadow: ShadowHopHandle | null;
  readonly failedHop: RouteStageHop;
  readonly prevPeer: SwarmPeerDescriptor | null;
  readonly inboundFrame: Uint8Array;
  readonly expected: { circuitId: Uint8Array; stageIndex: number; posOffset: number; seqLen: number };
  readonly waveIndex: number;
  readonly promptTokens: number;
  readonly primaryErr: unknown;
  readonly maxFailovers: number;
  readonly failoverCounter: { count: number };
  readonly nowMs: () => number;
  readonly signal?: AbortSignal;
  readonly onEvent?: (event: SwarmPipelineEvent) => void;
}

export async function recoverStageWithFailover(
  params: StageFailoverParams,
): Promise<{ hop: RouteStageHop; exec: VerifiedHopExecution; record: SwarmFailoverRecord }> {
  const attemptExclude = new Set(params.excludedPeers);
  for (const id of params.inFlightShadowPeers) attemptExclude.add(id);
  if (params.shadow) {
    attemptExclude.add(params.shadow.hop.peer.peerId);
    await settleShadowAbort(params.shadow, Math.min(params.hopCtx.hopTimeoutMs, 50));
  }
  if (params.signal?.aborted) throw new SwarmPipelineError('Aborted', 'Pipeline aborted');

  const failStart = params.nowMs();
  const initialFailedPeerId = params.failedHop.peer.peerId;
  params.excludedPeers.add(initialFailedPeerId);
  attemptExclude.add(initialFailedPeerId);

  let sawReplayUnavailable = params.primaryErr instanceof SwarmPipelineError && params.primaryErr.code === 'ReplayHistoryUnavailable';

  for (;;) {
    if (params.signal?.aborted) throw new SwarmPipelineError('Aborted', 'Pipeline aborted');
    if (params.failoverCounter.count >= params.maxFailovers) {
      throw new SwarmPipelineError('FailoverBudgetExhausted', `Failover budget (${params.maxFailovers}) exceeded`);
    }
    const replacement = params.router.selectReplacementPeer(
      params.manifest, params.expected.stageIndex, attemptExclude, params.prevPeer,
    );
    if (!replacement) {
      if (sawReplayUnavailable) {
        throw new SwarmPipelineError(
          'ReplayHistoryUnavailable',
          `ActivationRing history unavailable for stage ${params.expected.stageIndex} failover on wave ${params.waveIndex}`,
        );
      }
      throw new SwarmPipelineError('NoReplacementPeer', `No replacement peer for stage ${params.expected.stageIndex}`);
    }
    params.failoverCounter.count += 1;
    try {
      const { exec, replayedFrames } = await executeSyncedHop({
        ctx: params.hopCtx, targetHop: replacement, inboundFrame: params.inboundFrame,
        ring: params.ring, peerSyncedWave: params.peerSyncedWave, expected: params.expected,
        waveIndex: params.waveIndex, promptTokens: params.promptTokens, signal: params.signal,
      });
      const record: SwarmFailoverRecord = {
        waveIndex: params.waveIndex,
        stageIndex: params.expected.stageIndex,
        failedPeerId: initialFailedPeerId,
        replacementPeerId: replacement.peer.peerId,
        replayedFrames,
        recoveryMs: Math.max(0, params.nowMs() - failStart),
        reason: params.primaryErr instanceof Error ? params.primaryErr.message : 'stage_hop_failed',
      };
      params.onEvent?.({ type: 'failover', detail: record });
      return { hop: replacement, exec, record };
    } catch (repErr) {
      if (params.signal?.aborted) throw new SwarmPipelineError('Aborted', 'Pipeline aborted');
      if (repErr instanceof SwarmPipelineError && repErr.code === 'ReplayHistoryUnavailable') {
        sawReplayUnavailable = true;
        params.failoverCounter.count -= 1;
        attemptExclude.add(replacement.peer.peerId);
        continue;
      }
      params.excludedPeers.add(replacement.peer.peerId);
      attemptExclude.add(replacement.peer.peerId);
    }
  }
}
