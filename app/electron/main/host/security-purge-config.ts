// Assembles the security purge runtime dependencies from the app's live collaborators.
import type { JobApprovalDecision } from '../../agent/types'
import type { WorkspaceMutationGuard } from './workspace-mutation-guard'
import type { EventSpineHost } from '../../agent/event-spine-host'
import type { PairingRegistry } from '../../agent/pairing-sessions'
import type { SecurityPurgeRuntimeDeps } from './security-purge-runtime'
import { purgeBrowserAutomationSessions } from './browser-automation'
import { quiesceOrchestrationJournal, enableOrchestrationJournal } from '../../agent/orchestration-journal'
import { sendToRenderer } from './renderer-events'
import { durablePairingMutation } from './durable-pairing'

export interface SecurityPurgeConfigDeps {
  quiesceDocumentLibrary?(): Promise<void>
  purgeDocumentLibrary?(): Promise<void>
  resumeDocumentLibrary?(): void
  quiescePhoneControl?(): Promise<void>
  quiesceBotVms?(): Promise<void>
  purgeBotVmData?(): Promise<void>
  resumeBotVms?(): void
  quiesceUserQuestions?(): Promise<void>
  resumeUserQuestions?(): void
  aborters: Map<string, AbortController>
  roomAborters: Map<string, AbortController>
  missionAborters: Map<string, AbortController>
  pendingApprovals: Map<string, (d: JobApprovalDecision) => void>
  pendingApprovalMeta: Map<string, unknown>
  missionApprovalResolvers: Map<string, (d: JobApprovalDecision) => void>
  workspaceMutationGuard: Pick<WorkspaceMutationGuard, 'acquireGlobal'>
  // Late-bound collaborators — the purge happens at runtime, well after boot assigns these.
  automationRuntime(): { abortAll(): void }
  clearThreadCues(): void
  checkpoints(): { recordCount(): number; clearAll(): Promise<void> }
  pairingRegistry: PairingRegistry
  persistPairingSessions(): Promise<void>
  spineHost(): EventSpineHost | null
  providerStatusRuntime(): { status(): { statuses: Record<string, unknown> }; clear(): Promise<void>; quiesce(): Promise<void>; resume(): void }
  loopHost(): { quiesceAndClear(): Promise<void>; resumeAfterPurge(): void }
  engineService(): {
    beginLearningPurge(): Promise<void>
    purgeLearningData(): Promise<{ removedPaths: string[]; files: number }>
    endLearningPurge(): void
  } | null
  purgeGoogleWorkspaceDrafts?(): Promise<void>
}

/**
 * Builds the `SecurityPurgeRuntimeDeps` config consumed by `createSecurityPurgeRuntime`.
 *
 * Pure relocation of the ~39-line inline blob from main-app.ts. The computed entries
 * (record counters, clear closures that wrap collaborators) are assembled here from the same
 * collaborators the inline closures used; the collection references are forwarded verbatim.
 */
export function buildSecurityPurgeConfig(deps: SecurityPurgeConfigDeps): SecurityPurgeRuntimeDeps {
  const {
    aborters,
    roomAborters,
    missionAborters,
    pendingApprovals,
    pendingApprovalMeta,
    missionApprovalResolvers,
    workspaceMutationGuard,
    automationRuntime,
    clearThreadCues,
    checkpoints,
    pairingRegistry,
    persistPairingSessions,
    spineHost,
    providerStatusRuntime,
    loopHost,
    engineService,
  } = deps

  return {
    quiesceDocumentLibrary: deps.quiesceDocumentLibrary,
    purgeDocumentLibrary: deps.purgeDocumentLibrary,
    resumeDocumentLibrary: deps.resumeDocumentLibrary,
    quiescePhoneControl: deps.quiescePhoneControl,
    quiesceBotVms: deps.quiesceBotVms,
    purgeBotVmData: deps.purgeBotVmData,
    resumeBotVms: deps.resumeBotVms,
    quiesceUserQuestions: deps.quiesceUserQuestions,
    resumeUserQuestions: deps.resumeUserQuestions,
    aborters,
    roomAborters,
    missionAborters,
    pendingApprovals,
    pendingApprovalMeta,
    missionApprovalResolvers,
    abortAutomations: () => automationRuntime().abortAll(),
    clearThreadCues,
    checkpointRecordCount: () => checkpoints().recordCount(),
    pairingRecordCount: () => {
      const snapshot = pairingRegistry.snapshot()
      return snapshot.links.length + snapshot.sessions.length
    },
    eventSpineRecordCount: () => spineHost()?.recordCount() ?? 0,
    providerStatusRecordCount: () => Object.keys(providerStatusRuntime().status().statuses).length,
    clearCheckpoints: () => checkpoints().clearAll(),
    clearPairingSessions: async () => {
      await durablePairingMutation(
        pairingRegistry,
        () => pairingRegistry.clearAll(),
        persistPairingSessions,
        { rollbackOnFailure: false },
      )
    },
    clearEventSpine: () => spineHost()?.purge() ?? Promise.resolve(),
    clearProviderStatus: () => providerStatusRuntime().clear(),
    beginLearningPurge: () => engineService()?.beginLearningPurge() ?? Promise.resolve(),
    purgeLearningData: () => {
      const engine = engineService()
      if (!engine) throw new Error('The engine service is unavailable; private learning data could not be removed.')
      return engine.purgeLearningData()
    },
    endLearningPurge: () => engineService()?.endLearningPurge(),
    clearUsageMemory: () => {
      sendToRenderer('usage:cleared')
    },
    purgeBrowserAutomation: () => purgeBrowserAutomationSessions(),
    purgeGoogleWorkspaceDrafts: deps.purgeGoogleWorkspaceDrafts,
    quiesceOrchestrationJournal,
    resumeOrchestrationJournal: () => enableOrchestrationJournal(true),
    quiesceProviderStatus: () => providerStatusRuntime().quiesce(),
    resumeProviderStatus: () => providerStatusRuntime().resume(),
    quiesceLoops: () => loopHost().quiesceAndClear(),
    resumeLoops: () => loopHost().resumeAfterPurge(),
    workspaceMutationGuard,
  }
}
