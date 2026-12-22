import type { DiLoCoRoundResult, PreparedGradientTransition } from './aggregator.js';
import type {
  ForgeRoundCheckpoint,
  ForgeRoundParticipantOutcome,
  ForgeSubmissionContext,
  ForgeSubmissionOutcome,
} from './coordinator-auth.js';
import { clonePayoutAttestation, type ForgePayoutAttestation } from './eip712.js';
import type { DisaggTrainSlotSpec } from './manifest.js';
import type { NormalizedPipeline, RuntimeCommitHost } from './runtime-commit.js';
import type { ForgeAttestedSlotMetadata, PendingNotificationTask } from './runtime-notifications.js';
import { secureZero } from './types.js';

export function buildFinalizedDisaggRoundOutcome(params: {
  readonly host: RuntimeCommitHost;
  readonly ctx: ForgeSubmissionContext;
  readonly entry: NormalizedPipeline;
  readonly attestations: ForgePayoutAttestation[];
  readonly prep: PreparedGradientTransition;
  readonly round: DiLoCoRoundResult;
  readonly mergedAtt: ForgePayoutAttestation;
  readonly payoutReady: boolean;
  readonly meta: ForgeAttestedSlotMetadata;
}): ForgeSubmissionOutcome {
  const { host, ctx, entry, attestations, prep, round, mergedAtt, payoutReady, meta } = params;
  const pipeline = entry.config;
  const pendingMap = entry.pendingParticipants;
  const clonedRoundAtts = round.acceptedAttestations.map((a) => clonePayoutAttestation(a));
  const roundReceipts: ForgeRoundParticipantOutcome[] = [];
  const tasks: PendingNotificationTask[] = [];

  for (let i = 0; i < round.acceptedWorkers.length; i++) {
    const workerId = round.acceptedWorkers[i]!;
    const att = clonedRoundAtts[i]!;
    const participant = workerId === ctx.lease.workerAnonId ? undefined : pendingMap.get(workerId);
    const workerMeta = participant?.meta ?? meta;
    roundReceipts.push({
      leaseId: workerMeta.leaseId,
      workerAnonId: workerId,
      slotIndex: workerMeta.slotIndex,
      roundIndex: round.roundIndex,
      accepted: true,
      payoutReady: workerMeta.payoutReady,
      attestation: clonePayoutAttestation(att),
    });
    if (pipeline.onSlotAttested) {
      const onSlotAttested = pipeline.onSlotAttested;
      tasks.push({
        event: {
          kind: 'slot_attested',
          jobHash: workerMeta.jobHash,
          leaseId: workerMeta.leaseId,
          slotIndex: workerMeta.slotIndex,
          roundIndex: round.roundIndex,
          workerAnonId: workerId,
        },
        run: () => onSlotAttested(clonePayoutAttestation(att), workerMeta),
        onError: pipeline.onNotificationError,
      });
    }
  }

  for (const badWorkerId of round.rejectedByzantineWorkers) {
    const participant = badWorkerId === ctx.lease.workerAnonId ? undefined : pendingMap.get(badWorkerId);
    const badMeta = participant?.meta;
    roundReceipts.push({
      leaseId: badMeta?.leaseId ?? (badWorkerId === ctx.lease.workerAnonId ? ctx.lease.leaseId : ''),
      workerAnonId: badWorkerId,
      slotIndex: badMeta?.slotIndex ?? (badWorkerId === ctx.lease.workerAnonId ? ctx.lease.slotIndex : 0),
      roundIndex: round.roundIndex,
      accepted: false,
      payoutReady: false,
      reason: 'Byzantine outlier rejected by robust aggregation',
    });
  }

  if (pipeline.onRoundCompleted) {
    const onRoundCompleted = pipeline.onRoundCompleted;
    const retainedSnapshot = new Float32Array(round.weightsSnapshot);
    tasks.push({
      event: {
        kind: 'round_completed',
        jobHash: ctx.lease.jobHash,
        roundIndex: round.roundIndex,
        checkpointSha256: round.checkpointSha256,
      },
      run: () => onRoundCompleted({
        ...round,
        acceptedWorkers: [...round.acceptedWorkers],
        acceptedAttestations: clonedRoundAtts.map((a) => clonePayoutAttestation(a)),
        rejectedByzantineWorkers: [...round.rejectedByzantineWorkers],
        weightsSnapshot: new Float32Array(retainedSnapshot),
      }),
      cleanup: () => secureZero(retainedSnapshot),
      onError: pipeline.onNotificationError,
    });
  }

  const maxRounds = (pipeline.manifest.slotSpec as DisaggTrainSlotSpec).maxRounds;
  const isFinalRound = round.roundIndex + 1 >= maxRounds;
  const publishedCheckpoint: ForgeRoundCheckpoint | undefined = isFinalRound
    ? undefined
    : {
        jobHash: ctx.lease.jobHash,
        roundIndex: round.roundIndex + 1,
        checkpointSha256: round.checkpointSha256,
        totalParams: round.weightsSnapshot.length,
        weights: new Float32Array(round.weightsSnapshot),
      };

  const notifyHandle = host.notifications.buildPostCommitHandle(tasks);
  let phase2Settled = false;
  const finalizeCommit = (): void => {
    if (phase2Settled) return;
    phase2Settled = true;
    if (!host.isDestroyed() && host.isEntryActive(ctx.lease.jobHash, entry)) {
      prep.commit();
      host.pushRound(host.getRoundsList(ctx.lease.jobHash)!, {
        ...round,
        acceptedWorkers: [...round.acceptedWorkers],
        acceptedAttestations: clonedRoundAtts,
        rejectedByzantineWorkers: [...round.rejectedByzantineWorkers],
      });
      for (const att of clonedRoundAtts) host.pushAttestation(attestations, att);
      pendingMap.clear();
    } else {
      prep.abort();
      if (publishedCheckpoint) secureZero(publishedCheckpoint.weights);
      notifyHandle.discard();
    }
  };
  const rollbackCommit = (): void => {
    if (phase2Settled) return;
    phase2Settled = true;
    prep.abort();
    if (publishedCheckpoint) secureZero(publishedCheckpoint.weights);
    notifyHandle.discard();
  };

  const submitterRejected = round.rejectedByzantineWorkers.includes(ctx.lease.workerAnonId);
  const submitterAttestation = submitterRejected ? undefined : clonePayoutAttestation(mergedAtt);
  const submitterPayoutReady = submitterRejected ? false : payoutReady;
  return {
    accepted: !submitterRejected,
    ...(submitterRejected ? { byzantine: true, reason: 'Byzantine outlier rejected by robust aggregation' } : {}),
    roundClosed: true,
    ...(isFinalRound ? {} : { nextRound: round.roundIndex + 1 }),
    rejectedByzantineWorkers: round.rejectedByzantineWorkers,
    ...(submitterAttestation ? { attestation: submitterAttestation } : {}),
    payoutReady: submitterPayoutReady,
    roundReceipts,
    ...(publishedCheckpoint ? { publishedCheckpoint } : {}),
    finalizeCommit,
    rollbackCommit,
    postCommitNotify: notifyHandle.notify,
  };
}
