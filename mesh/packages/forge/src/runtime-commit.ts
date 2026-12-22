import type { DiLoCoRoundResult } from './aggregator.js';
import type {
  ForgeRoundParticipantOutcome,
  ForgeSubmissionContext,
  ForgeSubmissionOutcome,
} from './coordinator-auth.js';
import { clonePayoutAttestation, type ForgePayoutAttestation } from './eip712.js';
import type { ForgeJobPipelineConfig } from './runtime.js';
import type {
  ForgeAttestedSlotMetadata,
  ForgeNotificationDispatcher,
  PendingNotificationTask,
} from './runtime-notifications.js';
import { buildFinalizedDisaggRoundOutcome } from './runtime-round-commit.js';
import { secureZero } from './types.js';
import type { ForgeVerifier } from './verifier.js';

export interface PendingParticipant {
  readonly meta: ForgeAttestedSlotMetadata;
  readonly attestation: ForgePayoutAttestation;
}

export interface NormalizedPipeline {
  readonly config: ForgeJobPipelineConfig;
  readonly verifiers: readonly ForgeVerifier[];
  readonly minQuorumVerifiers: number;
  readonly requireOnChainQuorum: boolean;
  readonly verifierTimeoutMs: number;
  readonly pendingParticipants: Map<string, PendingParticipant>;
}

export interface RuntimeCommitHost {
  readonly isDestroyed: () => boolean;
  readonly isEntryActive: (jobHash: string, entry: NormalizedPipeline) => boolean;
  readonly getAttestationsList: (jobHash: string) => ForgePayoutAttestation[] | undefined;
  readonly getRoundsList: (jobHash: string) => DiLoCoRoundResult[] | undefined;
  readonly pushAttestation: (list: ForgePayoutAttestation[], att: ForgePayoutAttestation) => void;
  readonly pushRound: (list: DiLoCoRoundResult[], round: DiLoCoRoundResult) => void;
  readonly notifications: ForgeNotificationDispatcher;
}

export interface BuildCommitParams {
  readonly host: RuntimeCommitHost;
  readonly ctx: ForgeSubmissionContext;
  readonly entry: NormalizedPipeline;
  readonly mergedAtt: ForgePayoutAttestation;
  readonly payoutReady: boolean;
  readonly meta: ForgeAttestedSlotMetadata;
  readonly deltaForCommit?: Float32Array;
}

export function buildSubmissionCommitHandler(
  params: BuildCommitParams,
): (shouldCommit?: boolean) => ForgeSubmissionOutcome {
  const { host, ctx, entry, mergedAtt, payoutReady, meta, deltaForCommit } = params;
  const pipeline = entry.config;
  const twoPhase = ctx.deferCommit === true && ctx.twoPhaseCommit === true;
  const finishPrepared = (prepared: ForgeSubmissionOutcome): ForgeSubmissionOutcome => {
    if (twoPhase) return prepared;
    prepared.finalizeCommit?.();
    const { finalizeCommit: _f, rollbackCommit: _r, ...singlePhase } = prepared;
    return singlePhase;
  };

  let commitInvoked = false;
  return (shouldCommit = true): ForgeSubmissionOutcome => {
    if (commitInvoked) return { accepted: false, reason: 'Submission commit already invoked' };
    commitInvoked = true;
    try {
      if (!shouldCommit) return { accepted: false, reason: 'Commit aborted' };
      if (host.isDestroyed() || !host.isEntryActive(ctx.lease.jobHash, entry)) {
        return {
          accepted: false, byzantine: false, infraFailure: true, nonPenalizing: true, payoutReady: false,
          reason: 'Submission pipeline no longer active',
        };
      }
      if (ctx.isLeaseActiveForCommit && !ctx.isLeaseActiveForCommit()) {
        return {
          accepted: false, byzantine: false, nonPenalizing: true, payoutReady: false,
          reason: 'Lease no longer active before commit',
        };
      }
      const attestations = host.getAttestationsList(ctx.lease.jobHash);
      if (!attestations) {
        return {
          accepted: false, byzantine: false, infraFailure: true, nonPenalizing: true, payoutReady: false,
          reason: 'Submission pipeline no longer active',
        };
      }

      if (pipeline.manifest.workloadKind !== 'disagg_train') {
        const tasks: PendingNotificationTask[] = [];
        if (pipeline.onSlotAttested) {
          const onSlotAttested = pipeline.onSlotAttested;
          tasks.push({
            event: {
              kind: 'slot_attested',
              jobHash: meta.jobHash,
              leaseId: meta.leaseId,
              slotIndex: meta.slotIndex,
              roundIndex: meta.roundIndex,
              workerAnonId: meta.workerAnonId,
            },
            run: () => onSlotAttested(clonePayoutAttestation(mergedAtt), meta),
            onError: pipeline.onNotificationError,
          });
        }
        const notifyHandle = host.notifications.buildPostCommitHandle(tasks);
        let phase2Settled = false;
        const finalizeCommit = (): void => {
          if (phase2Settled) return;
          phase2Settled = true;
          if (!host.isDestroyed() && host.isEntryActive(ctx.lease.jobHash, entry)) {
            host.pushAttestation(attestations, mergedAtt);
          } else {
            notifyHandle.discard();
          }
        };
        const rollbackCommit = (): void => {
          if (phase2Settled) return;
          phase2Settled = true;
          notifyHandle.discard();
        };
        return finishPrepared({
          accepted: true,
          attestation: clonePayoutAttestation(mergedAtt),
          payoutReady,
          finalizeCommit,
          rollbackCommit,
          postCommitNotify: notifyHandle.notify,
        });
      }

      const aggregator = pipeline.aggregator!;
      const pendingMap = entry.pendingParticipants;
      const prep = aggregator.prepareVerifiedGradient({
        workerAnonId: ctx.lease.workerAnonId,
        slotIndex: ctx.lease.slotIndex,
        roundIndex: ctx.lease.roundIndex,
        delta: deltaForCommit!,
        attestation: clonePayoutAttestation(mergedAtt),
      });
      try {
        const aggOutcome = prep.outcome;
        if (!aggOutcome.accepted) {
          if (aggOutcome.aborted) {
            const rejected = aggOutcome.rejectedByzantineWorkers ?? [];
            const rejectedSet = new Set(rejected);
            const roundReceipts: ForgeRoundParticipantOutcome[] = [];
            for (const [workerId, participant] of pendingMap) {
              roundReceipts.push({
                leaseId: participant.meta.leaseId,
                workerAnonId: workerId,
                slotIndex: participant.meta.slotIndex,
                roundIndex: participant.meta.roundIndex,
                accepted: false,
                payoutReady: false,
                reason: rejectedSet.has(workerId) ? 'Byzantine outlier rejected during aborted round' : aggOutcome.reason,
              });
            }
            if (!pendingMap.has(ctx.lease.workerAnonId)) {
              roundReceipts.push({
                leaseId: meta.leaseId,
                workerAnonId: meta.workerAnonId,
                slotIndex: meta.slotIndex,
                roundIndex: meta.roundIndex,
                accepted: false,
                payoutReady: false,
                reason: rejectedSet.has(meta.workerAnonId) ? 'Byzantine outlier rejected during aborted round' : aggOutcome.reason,
              });
            }
            const submitterRejected = rejectedSet.has(ctx.lease.workerAnonId);
            let phase2Settled = false;
            const finalizeCommit = (): void => {
              if (phase2Settled) return;
              phase2Settled = true;
              if (!host.isDestroyed() && host.isEntryActive(ctx.lease.jobHash, entry)) {
                prep.commit();
                pendingMap.clear();
              } else {
                prep.abort();
              }
            };
            const rollbackCommit = (): void => {
              if (phase2Settled) return;
              phase2Settled = true;
              prep.abort();
            };
            return finishPrepared({
              accepted: false,
              roundAborted: true,
              payoutReady: false,
              ...(submitterRejected ? { byzantine: true } : {}),
              ...(rejected.length > 0 ? { rejectedByzantineWorkers: rejected } : {}),
              roundReceipts,
              finalizeCommit,
              rollbackCommit,
              reason: aggOutcome.reason,
            });
          }
          prep.abort();
          return { accepted: false, reason: aggOutcome.reason };
        }

        if (!aggOutcome.finalized) {
          let phase2Settled = false;
          const finalizeCommit = (): void => {
            if (phase2Settled) return;
            phase2Settled = true;
            if (!host.isDestroyed() && host.isEntryActive(ctx.lease.jobHash, entry)) {
              prep.commit();
              pendingMap.set(ctx.lease.workerAnonId, { meta, attestation: clonePayoutAttestation(mergedAtt) });
            } else {
              prep.abort();
            }
          };
          const rollbackCommit = (): void => {
            if (phase2Settled) return;
            phase2Settled = true;
            prep.abort();
          };
          return finishPrepared({
            accepted: true,
            roundClosed: false,
            payoutReady: false,
            finalizeCommit,
            rollbackCommit,
          });
        }

        return finishPrepared(
          buildFinalizedDisaggRoundOutcome({
            host, ctx, entry, attestations, prep, round: aggOutcome.result, mergedAtt, payoutReady, meta,
          }),
        );
      } catch (err) {
        prep.abort();
        throw err;
      }
    } finally {
      if (deltaForCommit) secureZero(deltaForCommit);
    }
  };
}
