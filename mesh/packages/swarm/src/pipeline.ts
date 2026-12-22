import { randomBytes } from 'node:crypto';
import { TF_ACT_CIRCUIT_ID_BYTES, dequantizeFramePayload } from '@tensorfold/core';
import { ActivationRing } from './activation-ring.js';
import { computeManifestHash, type SwarmManifest } from './manifest.js';
import { SwarmRouter, type RouteStageHop } from './router.js';
import { executeSyncedHop, launchShadowHop, type HopRunnerContext, type ShadowHopHandle } from './pipeline-hop.js';
import { encodeTensorToFrame, recoverStageWithFailover, reencodeFrameForDtype } from './pipeline-failover.js';
import { AsyncShadowTracker, resolveShadowComparison, type ShadowResolutionContext } from './pipeline-shadow.js';
import {
  SwarmPipelineError, buildDefaultNextWaveInput, resolvePipelineConfig, validateInferenceRequest,
  type ResolvedPipelineConfig, type SwarmFailoverRecord, type SwarmInferenceRequest, type SwarmPipelineConfig,
  type SwarmPipelineResult, type SwarmShadowViolation, type VerifiedHopExecution,
} from './pipeline-types.js';
import type { StageTransport } from './transport.js';

export * from './pipeline-types.js';
export {
  DEFAULT_SWARM_HOP_PATH, HttpStageTransport, StageHopError, encodeSwarmHopHeaderJson, parseStageStateHeader,
  type HopResult, type HttpStageTransportOptions, type StageHopErrorCode, type StageHopRequest, type StageTransport,
} from './transport.js';
export { buildHopWitnessFields, compareHopOutputs, compareTopkEntries } from './pipeline-verify.js';

export class SwarmPipelineCoordinator {
  private readonly manifest: SwarmManifest;
  private readonly manifestHash: string;
  private readonly router: SwarmRouter;
  private readonly cfg: ResolvedPipelineConfig;
  private readonly hopCtx: HopRunnerContext;
  private readonly nearTieLosses = new Map<string, boolean[]>();

  constructor(manifest: SwarmManifest, router: SwarmRouter, transport: StageTransport, config: SwarmPipelineConfig = {}) {
    this.manifest = manifest;
    this.manifestHash = computeManifestHash(manifest);
    this.router = router;
    this.cfg = resolvePipelineConfig(config);
    this.hopCtx = {
      router, transport, dModel: manifest.dModel, hopTimeoutMs: this.cfg.hopTimeoutMs,
      requireWitnessReceipts: this.cfg.requireWitnessReceipts, nowMs: this.cfg.nowMs,
    };
  }

  get stageCount(): number {
    return this.manifest.stages.length;
  }

  async execute(request: SwarmInferenceRequest): Promise<SwarmPipelineResult> {
    const waveSize = validateInferenceRequest(request, this.manifest.dModel, this.cfg.waveSize, TF_ACT_CIRCUIT_ID_BYTES);
    const circuitId = request.circuitId ?? new Uint8Array(randomBytes(TF_ACT_CIRCUIT_ID_BYTES));
    const execAc = new AbortController();
    const onRequestAbort = (): void => execAc.abort();
    if (request.signal) {
      if (request.signal.aborted) execAc.abort();
      else request.signal.addEventListener('abort', onRequestAbort, { once: true });
    }

    const ring = new ActivationRing({ maxFrames: this.cfg.ringMaxFrames, maxBytes: this.cfg.ringMaxBytes });
    this.cfg.onRingCreated?.(ring);
    const excludedPeers = new Set<string>();
    const peerSyncedWave = new Map<string, number>();
    const failovers: SwarmFailoverRecord[] = [];
    const shadowViolations: SwarmShadowViolation[] = [];
    const tokens: string[] = [];
    const asyncShadows = new AsyncShadowTracker(this.cfg.maxInFlightShadows, () => execAc.abort());
    const failoverCounter = { count: 0 };
    let shadowChecksPassed = 0;
    let witnessReceiptsVerified = 0;
    let wavesExecuted = 0;

    const shadowCtx: ShadowResolutionContext = {
      manifest: this.manifest, router: this.router, hopCtx: this.hopCtx, ring, peerSyncedWave, excludedPeers,
      inFlightShadowPeers: asyncShadows.inFlightPeers, nearTieLosses: this.nearTieLosses,
      maxNearTieLosses: this.cfg.maxNearTieLosses, shadowViolations,
      shadowMinCosine: this.cfg.shadowMinCosine, shadowMaxAbsDiff: this.cfg.shadowMaxAbsDiff,
      abortOnShadowViolation: this.cfg.abortOnShadowViolation,
      allowUnverifiedTwoPartyFailover: this.cfg.allowUnverifiedTwoPartyFailover,
      onEvent: request.onEvent, onCheckPassed: () => { shadowChecksPassed += 1; },
      onWitnessVerified: () => { witnessReceiptsVerified += 1; },
    };

    try {
      const activeHops: RouteStageHop[] = [...this.router.selectRoute(this.manifest, { rng: this.cfg.rng, probeRate: this.cfg.probeRate }).hops];
      let posOffset = 0;
      let lastOutputActivations = request.initialActivations;
      let lastWaveTokens: readonly string[] = [];

      while (tokens.length < request.maxTokens) {
        if (execAc.signal.aborted) throw new SwarmPipelineError('Aborted', 'Pipeline aborted');
        asyncShadows.throwIfFailed();
        const waveIndex = wavesExecuted;
        const seqLen = waveIndex === 0 ? request.promptTokens : Math.min(waveSize, request.maxTokens - tokens.length);
        const waveActivations =
          waveIndex === 0
            ? request.initialActivations
            : request.nextWaveInput
              ? request.nextWaveInput(lastOutputActivations, lastWaveTokens, waveIndex, seqLen, this.manifest.dModel)
              : buildDefaultNextWaveInput(lastOutputActivations, seqLen, this.manifest.dModel);
        const treeMask = request.treeMaskForWave?.(waveIndex, seqLen);

        let stageInputFrame: Uint8Array | null = null;
        let finalHopExec: VerifiedHopExecution | null = null;

        for (let s = 0; s < activeHops.length; s++) {
          asyncShadows.throwIfFailed();
          let hop = activeHops[s]!;
          const prevPeer = s > 0 ? activeHops[s - 1]!.peer : null;
          const inboundFrame =
            s === 0
              ? encodeTensorToFrame({
                  circuitId, stageFrom: 0, stageTo: 0, posOffset, seqLen,
                  dModel: this.manifest.dModel, dtype: hop.dtype, activations: waveActivations, treeMask,
                })
              : reencodeFrameForDtype(stageInputFrame!, hop.dtype);
          const expected = { circuitId, stageIndex: s, posOffset, seqLen };

          let shadow: ShadowHopHandle | null = null;
          let shadowPeerId: string | null = null;
          let shadowHandedOff = false;
          let shadowSettled = false;
          let shadowAborted = false;
          let exec!: VerifiedHopExecution;

          try {
            if (this.cfg.shadowSampleRate > 0 && (!this.cfg.asyncShadowVerification || asyncShadows.canSchedule()) && this.cfg.rng() < this.cfg.shadowSampleRate) {
              const shadowExclude = new Set(excludedPeers);
              for (const id of asyncShadows.inFlightPeers) shadowExclude.add(id);
              shadowExclude.add(hop.peer.peerId);
              const candidate = this.router.selectReplacementPeer(this.manifest, s, shadowExclude, prevPeer);
              if (candidate) {
                shadowPeerId = candidate.peer.peerId;
                asyncShadows.inFlightPeers.add(shadowPeerId);
                shadow = launchShadowHop({
                  ctx: this.hopCtx, shadowHop: candidate, inboundFrame, ring, peerSyncedWave,
                  expected, waveIndex, promptTokens: request.promptTokens, parentSignal: execAc.signal,
                });
                void shadow.promise.finally(() => { shadowSettled = true; });
              }
            }

            try {
              exec = (
                await executeSyncedHop({
                  ctx: this.hopCtx, targetHop: hop, inboundFrame, ring, peerSyncedWave,
                  expected, waveIndex, promptTokens: request.promptTokens, signal: execAc.signal,
                })
              ).exec;
            } catch (primaryErr) {
              const recovered = await recoverStageWithFailover({
                manifest: this.manifest, router: this.router, hopCtx: this.hopCtx, ring, peerSyncedWave,
                excludedPeers, inFlightShadowPeers: asyncShadows.inFlightPeers, shadow, failedHop: hop,
                prevPeer, inboundFrame, expected, waveIndex, promptTokens: request.promptTokens,
                primaryErr, maxFailovers: this.cfg.maxFailovers, failoverCounter, nowMs: this.cfg.nowMs,
                signal: execAc.signal, onEvent: request.onEvent,
              });
              shadowAborted = true;
              activeHops[s] = recovered.hop;
              hop = recovered.hop;
              exec = recovered.exec;
              failovers.push(recovered.record);
            }

            if (shadow && !shadowAborted) {
              if (this.cfg.asyncShadowVerification) {
                const snapHop = hop;
                const snapExec = exec;
                const snapShadow = shadow;
                const snapStage = s;
                shadowHandedOff = true;
                asyncShadows.track(snapShadow, async () => {
                  const shadowExec = await snapShadow.promise;
                  if (!shadowExec) return;
                  const outcome = await resolveShadowComparison(shadowCtx, {
                    waveIndex, stageIndex: snapStage, primaryHop: snapHop, primaryExec: snapExec,
                    shadowHop: snapShadow.hop, shadowExec, inboundFrame, prevPeer, expected,
                    promptTokens: request.promptTokens, signal: execAc.signal,
                  });
                  if (outcome.action === 'promote_shadow' && activeHops[snapStage]?.peer.peerId === snapHop.peer.peerId) {
                    activeHops[snapStage] = outcome.promotedHop;
                  }
                });
              } else {
                const shadowExec = await shadow.promise;
                if (shadowExec) {
                  const outcome = await resolveShadowComparison(shadowCtx, {
                    waveIndex, stageIndex: s, primaryHop: hop, primaryExec: exec,
                    shadowHop: shadow.hop, shadowExec, inboundFrame, prevPeer, expected,
                    promptTokens: request.promptTokens, signal: execAc.signal,
                  });
                  if (outcome.action === 'promote_shadow') {
                    activeHops[s] = outcome.promotedHop;
                    hop = outcome.promotedHop;
                    exec = outcome.promotedExec;
                  }
                }
              }
            }
          } finally {
            if (shadowPeerId && !shadowHandedOff) {
              if (!shadow || shadowSettled) {
                asyncShadows.inFlightPeers.delete(shadowPeerId);
              } else {
                const pid = shadowPeerId;
                shadow.abort();
                void shadow.promise.finally(() => { asyncShadows.inFlightPeers.delete(pid); });
              }
            }
          }

          if (exec.witnessVerified) witnessReceiptsVerified += 1;
          ring.push({ stageIndex: s, waveIndex, posOffset, seqLen }, inboundFrame);
          stageInputFrame = exec.result.frame;
          if (s === activeHops.length - 1) finalHopExec = exec;
        }

        const emitted = finalHopExec!.result.emittedTokens ?? [];
        lastOutputActivations = dequantizeFramePayload(finalHopExec!.decoded);
        lastWaveTokens = emitted;
        for (const tok of emitted) {
          if (tokens.length >= request.maxTokens) break;
          const tokenIndex = tokens.length;
          tokens.push(tok);
          await request.onToken?.(tok, { waveIndex, tokenIndex, stagePeerId: activeHops[activeHops.length - 1]!.peer.peerId });
        }
        wavesExecuted += 1;
        posOffset += seqLen;
        if (emitted.length === 0) break;
      }

      await asyncShadows.drain();
      asyncShadows.throwIfFailed();

      return {
        circuitIdHex: Buffer.from(circuitId).toString('hex'), manifestHash: this.manifestHash, tokens,
        wavesExecuted, failovers, shadowChecksPassed, shadowViolations, witnessReceiptsVerified,
        activePeerIdsByStage: activeHops.map((h) => h.peer.peerId), ringZeroized: true,
      };
    } catch (err) {
      execAc.abort();
      asyncShadows.abortAll();
      await asyncShadows.drain();
      if (!request.signal?.aborted && err instanceof SwarmPipelineError && err.code === 'Aborted') asyncShadows.throwIfFailed();
      throw err;
    } finally {
      execAc.abort();
      await asyncShadows.drain();
      request.signal?.removeEventListener('abort', onRequestAbort);
      ring.zeroize();
    }
  }
}
