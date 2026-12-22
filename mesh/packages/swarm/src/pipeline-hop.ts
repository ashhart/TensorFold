import type { ActivationRing } from './activation-ring.js';
import type { SwarmPeerDescriptor } from './placement.js';
import type { RouteStageHop, SwarmRouter } from './router.js';
import { SwarmPipelineError, type VerifiedHopExecution } from './pipeline-types.js';
import { decodeAndValidateHopFrame, reencodeFrameForDtype, verifyHopWitness } from './pipeline-verify.js';
import { StageHopError, type StageTransport } from './transport.js';

export interface HopRunnerContext {
  readonly router: SwarmRouter;
  readonly transport: StageTransport;
  readonly dModel: number;
  readonly hopTimeoutMs: number;
  readonly requireWitnessReceipts: boolean;
  readonly nowMs: () => number;
}

export interface ShadowHopHandle {
  readonly hop: RouteStageHop;
  readonly abort: () => void;
  readonly promise: Promise<VerifiedHopExecution | null>;
}

export async function runTimedHop(
  ctx: HopRunnerContext,
  peer: SwarmPeerDescriptor,
  frame: Uint8Array,
  expected: { circuitId: Uint8Array; stageIndex: number; posOffset: number; seqLen: number },
  promptTokens: number,
  signal?: AbortSignal,
): Promise<VerifiedHopExecution> {
  if (signal?.aborted) throw new SwarmPipelineError('Aborted', 'Pipeline aborted');
  const started = ctx.nowMs();
  const ac = new AbortController();
  const onParentAbort = (): void => ac.abort();
  if (signal) signal.addEventListener('abort', onParentAbort, { once: true });
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const timeoutPromise = new Promise<never>((_, reject) => {
      timer = setTimeout(() => {
        ac.abort();
        reject(new StageHopError('Timeout', `Hop to ${peer.peerId} exceeded ${ctx.hopTimeoutMs}ms`));
      }, ctx.hopTimeoutMs);
    });
    const result = await Promise.race([
      ctx.transport.executeHop(peer, frame, ctx.hopTimeoutMs, ac.signal, { promptTokens }),
      timeoutPromise,
    ]);
    const hopMs = Math.max(0, ctx.nowMs() - started);
    const decoded = decodeAndValidateHopFrame(result.frame, { ...expected, dModel: ctx.dModel });
    const witness = verifyHopWitness(peer, decoded, result, promptTokens, ctx.requireWitnessReceipts);
    if (!witness.valid) {
      const isWitnessViolation =
        witness.witnessViolation ??
        (result.witnessReceiptHex !== undefined ||
          ctx.requireWitnessReceipts ||
          peer.expectedWitnessDigestHex !== undefined ||
          peer.witnessPublicKeyPem !== undefined);
      ctx.router.recordHopOutcome(peer.peerId, {
        ok: false,
        hopMs,
        ...(isWitnessViolation ? { witnessValid: false } : {}),
        nowMs: ctx.nowMs(),
      });
      throw new SwarmPipelineError('HopFailed', witness.reason ?? 'Witness verification failed');
    }
    ctx.router.recordHopOutcome(peer.peerId, {
      ok: true,
      hopMs,
      witnessValid: witness.checked ? true : undefined,
      draining: result.stageDraining,
      paused: result.stageState === 'paused',
      nowMs: ctx.nowMs(),
    });
    return { result, decoded, witnessVerified: witness.checked, hopMs };
  } catch (err) {
    if (signal?.aborted) throw new SwarmPipelineError('Aborted', 'Pipeline aborted');
    const hopMs = Math.max(0, ctx.nowMs() - started);
    const isDraining = err instanceof StageHopError && err.code === 'StageDraining';
    const isPaused = err instanceof StageHopError && err.code === 'StagePaused';
    const isEvicted = err instanceof StageHopError && err.code === 'CircuitStateEvicted';
    if (!isEvicted && !(err instanceof SwarmPipelineError && err.code === 'HopFailed')) {
      ctx.router.recordHopOutcome(peer.peerId, {
        ok: false,
        hopMs,
        draining: isDraining,
        paused: isPaused,
        nowMs: ctx.nowMs(),
      });
    }
    throw err;
  } finally {
    if (timer !== undefined) clearTimeout(timer);
    if (signal) signal.removeEventListener('abort', onParentAbort);
  }
}

export async function replayMissingHistory(
  ctx: HopRunnerContext,
  targetHop: RouteStageHop,
  ring: ActivationRing,
  peerSyncedWave: Map<string, number>,
  circuitId: Uint8Array,
  currentWaveIndex: number,
  currentPosOffset: number,
  promptTokens: number,
  signal?: AbortSignal,
): Promise<number> {
  const lastSynced = peerSyncedWave.get(targetHop.peer.peerId) ?? -1;
  const missing = ring.getReplayFrames(targetHop.stageIndex, lastSynced, currentWaveIndex, currentPosOffset);
  if (missing === null) {
    throw new SwarmPipelineError(
      'ReplayHistoryUnavailable',
      `ActivationRing history unavailable for stage ${targetHop.stageIndex} replay before wave ${currentWaveIndex}`,
    );
  }
  for (const entry of missing) {
    const frame = reencodeFrameForDtype(entry.frame, targetHop.dtype);
    try {
      await runTimedHop(
        ctx,
        targetHop.peer,
        frame,
        { circuitId, stageIndex: targetHop.stageIndex, posOffset: entry.posOffset, seqLen: entry.seqLen },
        promptTokens,
        signal,
      );
    } catch (err) {
      if (err instanceof StageHopError && err.code === 'CircuitStateEvicted') {
        peerSyncedWave.delete(targetHop.peer.peerId);
      }
      throw err;
    }
    peerSyncedWave.set(targetHop.peer.peerId, Math.max(peerSyncedWave.get(targetHop.peer.peerId) ?? -1, entry.waveIndex));
  }
  return missing.length;
}

export async function executeSyncedHop(params: {
  readonly ctx: HopRunnerContext;
  readonly targetHop: RouteStageHop;
  readonly inboundFrame: Uint8Array;
  readonly ring: ActivationRing;
  readonly peerSyncedWave: Map<string, number>;
  readonly expected: { circuitId: Uint8Array; stageIndex: number; posOffset: number; seqLen: number };
  readonly waveIndex: number;
  readonly promptTokens: number;
  readonly signal?: AbortSignal;
}): Promise<{ readonly exec: VerifiedHopExecution; readonly replayedFrames: number }> {
  const { ctx, targetHop, ring, peerSyncedWave, expected, waveIndex, promptTokens, signal } = params;
  const peerId = targetHop.peer.peerId;
  const frame = reencodeFrameForDtype(params.inboundFrame, targetHop.dtype);

  const runOnce = async (): Promise<{ readonly exec: VerifiedHopExecution; readonly replayedFrames: number }> => {
    let replayedFrames = 0;
    if ((peerSyncedWave.get(peerId) ?? -1) < waveIndex - 1) {
      replayedFrames = await replayMissingHistory(
        ctx, targetHop, ring, peerSyncedWave, expected.circuitId, waveIndex, expected.posOffset, promptTokens, signal,
      );
    }
    const exec = await runTimedHop(ctx, targetHop.peer, frame, expected, promptTokens, signal);
    peerSyncedWave.set(peerId, Math.max(peerSyncedWave.get(peerId) ?? -1, waveIndex));
    return { exec, replayedFrames };
  };

  try {
    return await runOnce();
  } catch (err) {
    if (err instanceof StageHopError && err.code === 'CircuitStateEvicted') {
      peerSyncedWave.delete(peerId);
      if (signal?.aborted) throw new SwarmPipelineError('Aborted', 'Pipeline aborted');
      try {
        return await runOnce();
      } catch (retryErr) {
        if (retryErr instanceof StageHopError && retryErr.code === 'CircuitStateEvicted') {
          peerSyncedWave.delete(peerId);
        }
        throw retryErr;
      }
    }
    throw err;
  }
}

export async function settleShadowAbort(shadow: ShadowHopHandle, maxWaitMs = 50): Promise<void> {
  shadow.abort();
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    await Promise.race([
      shadow.promise.then(() => undefined, () => undefined),
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, Math.max(1, maxWaitMs));
        timer.unref?.();
      }),
    ]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

export function launchShadowHop(params: {
  readonly ctx: HopRunnerContext;
  readonly shadowHop: RouteStageHop;
  readonly inboundFrame: Uint8Array;
  readonly ring: ActivationRing;
  readonly peerSyncedWave: Map<string, number>;
  readonly expected: { circuitId: Uint8Array; stageIndex: number; posOffset: number; seqLen: number };
  readonly waveIndex: number;
  readonly promptTokens: number;
  readonly parentSignal?: AbortSignal;
}): ShadowHopHandle {
  const ac = new AbortController();
  const onParentAbort = (): void => ac.abort();
  params.parentSignal?.addEventListener('abort', onParentAbort, { once: true });
  const promise = (async (): Promise<VerifiedHopExecution | null> => {
    try {
      const { exec } = await executeSyncedHop({
        ctx: params.ctx, targetHop: params.shadowHop, inboundFrame: params.inboundFrame,
        ring: params.ring, peerSyncedWave: params.peerSyncedWave, expected: params.expected,
        waveIndex: params.waveIndex, promptTokens: params.promptTokens, signal: ac.signal,
      });
      return exec;
    } catch {
      return null;
    } finally {
      params.parentSignal?.removeEventListener('abort', onParentAbort);
    }
  })();
  return { hop: params.shadowHop, abort: () => ac.abort(), promise };
}
