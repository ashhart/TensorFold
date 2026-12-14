import path from 'node:path'
import { promises as fs } from 'node:fs'
import { randomUUID } from 'node:crypto'
import { store } from './main/state'
import { handle } from './main/host/ipc'
import { registerWorkspaceIpc } from './main/host/workspace-ipc'
import { createThreadRevertApply, createThreadForkFactory } from './main/host/thread-revert-fork'
import { createWorkspaceRuntimeIpc, type WorkspaceRuntimeIpc } from './main/host/workspace-runtime-ipc'
import { buildWorkspaceRuntimeIpcConfig } from './main/host/workspace-runtime-config'
import { createRemoteHostApi } from './main/host/remote-host-api'
import { persistProjects, persistThreads, persistRooms, persistTickets, persistSubAgents, persistSkills, persistProjectMemory, persistProjectMemoryCandidates } from './main/host/persistence'
import { DEFAULT_ROOM_COLLABORATION_MODE, inferSeatLane } from './agent/room-collaboration'
import { buildRoomSupervisorJobMetadata } from './agent/jobs'
import { normalizeTicketCapabilities, normalizeTicketExecution, normalizeStringList, roomFinalGateBlockers, roomTicketConflictBlockers, summarizeRoomLeftToWork, ticketFileRefs, ticketNeedsReviewAfterBuilder } from './agent/tickets'
import { createSubAgentFromLaunch, parentForRoomSeat, startSubAgent } from './agent/subagents'
import { executeTool } from './agent/tools'
import { modelRouter, modelRouteAutoFailoverEnabled, auditScopedModelRoute, runtimeProviderWithFreshModels, modelRouteFailoverText, modelRouteResetPolicy, ticketWorkOptionsWithProjectRoute, resolveProjectProvider, runtimeProvider } from './main/host/provider-runtime'
import { ensureTensorFoldStudioStylePrompt } from './agent/prompt-style'
import { streamChat } from './agent/openai'
import { effectiveContextLimit, parseJsonLoose, roomContextLimit } from './main/host/context-limit'
import { createProjectMemoryCandidate, approveProjectMemoryCandidate, rejectProjectMemoryCandidate, projectMemoryCandidateDiff, rollbackProjectMemoryEntry, forgetProjectMemoryEntry, scopeProjectMemoryEntries, scopeProjectMemoryCandidates } from './agent/project-memory'
import { describeTicketForRoom, mkTicket, assertTicketRelations, ticketEvidenceFromArgs } from './main/host/ticket-helpers'
import { ensureRoomWorktree } from './main/host/room-worktree'
import { runRoom } from './agent/rooms'
import { assertProviderEndpoint, auditPreview } from './agent/security'
import { auditEvent, requireSecurityRole } from './main/host/audit'
import { archiveEntity, isActive } from './main/host/archive'
import { killProjectTerminals } from './main/host/terminal-runtime'
import { registerWebhookIpc } from './main/host/webhook-ipc'
import { confirmSensitiveAction } from './main/host/sensitive-action'
import { sendToRenderer } from './main/host/renderer-events'
import type { MainAppAgent } from './main-app-agent'
import type { MainAppLoopHost } from './main-app-host'
import type { CheckpointService } from './main/host/checkpoint-runtime'
import type { TicketWorkerRuntime } from './main/host/ticket-worker-runtime'
import type { ThreadRuntime } from './main/host/thread-runtime'
import type { ConnectorRuntime } from './main/host/connector-runtime'
import type { RemoteControlServer } from './agent/remote-control'
import type { WebhookServer } from './agent/webhook-server'
import type { SshManager } from './main/host/ssh'
import type { WorkspaceMutationGuard } from './main/host/workspace-mutation-guard'
import type { RemoteWorkspaceScope } from './agent/local-workspace-policy'
import type { Thread, Project, Room, RoomEventItem, Ticket, StartRunPayload, CueRunPayload, CueRunResult, Attachment, TicketRemoteLifecycleCommand, RemoteDirectoryListResult } from './agent/types'
import type { RoomManualMemoryCommand } from './agent/types'

export interface MainAppRemoteHostApi {
  createThreadOnThisHost(input: { cwd?: string; kind?: 'task' | 'chat'; projectId?: string | null }, scope?: RemoteWorkspaceScope): Promise<Thread>
  startRemoteThreadOnThisHost(payload: StartRunPayload, scope?: RemoteWorkspaceScope): Promise<{ runId: string }>
  guideRemoteThreadOnThisHost(payload: CueRunPayload, scope?: RemoteWorkspaceScope): Promise<CueRunResult>
  cancelRemoteThreadOnThisHost(threadId: string): void | Promise<void>
  archiveProjectOnThisHost(id: string): Promise<Project | null>
  restoreProjectOnThisHost(id: string): Promise<Project | null>
  archiveThreadOnThisHost(id: string): Promise<Thread | null>
  restoreThreadOnThisHost(id: string): Promise<Thread | null>
  updateProjectOnThisHost(id: string, patch: Partial<Project>): Promise<Project>
  createProjectOnThisHost(input: Partial<Project> & { name?: string; cwd?: string }, scope?: RemoteWorkspaceScope): Promise<Project>
  createRoomOnThisHost(input: { projectId: string; name?: string }): Promise<Room>
  updateRoomOnThisHost(id: string, patch: Partial<Room>): Promise<Room>
  renameRoomOnThisHost(id: string, name: string): Promise<Room>
  steerRoomOnThisHost(roomId: string, text: string, scope?: RemoteWorkspaceScope): Promise<RoomEventItem>
  mutateRoomMemoryOnThisHost(roomId: string, command: RoomManualMemoryCommand): Promise<Room>
  archiveRoomOnThisHost(id: string): Promise<Room | null>
  restoreRoomOnThisHost(id: string): Promise<Room | null>
  startRemoteRoomOnThisHost(roomId: string, problem: string, attachments?: Attachment[], scope?: RemoteWorkspaceScope): Promise<{ ok: boolean; room?: Room }>
  cancelRemoteRoomOnThisHost(roomId: string): void | Promise<void>
  createTicketOnThisHost(input: Partial<Ticket> & { projectId: string }): Promise<Ticket>
  startRemoteTicketExecutionOnThisHost(id: string, input: { hostId: string; userText: string }, scope?: RemoteWorkspaceScope): Promise<{ ticket: Ticket; thread: Thread; runId: string }>
  updateTicketOnThisHost(id: string, patch: Partial<Ticket>): Promise<Ticket>
  transitionRemoteTicketOnThisHost(id: string, command: TicketRemoteLifecycleCommand): Promise<Ticket>
  archiveTicketOnThisHost(id: string): Promise<Ticket | null>
  restoreTicketOnThisHost(id: string): Promise<Ticket | null>
  listHostDirectories(dir: string, options?: { confineToHome?: boolean }): Promise<RemoteDirectoryListResult>
}

interface MainAppWorkspaceDeps {
  agent: MainAppAgent
  remoteServer: RemoteControlServer
  webhookServer: WebhookServer
  sshManager: SshManager
  connectorRuntime: ConnectorRuntime
  workspaceMutationGuard: WorkspaceMutationGuard
  checkpoints: CheckpointService
  loopHost: MainAppLoopHost
  workspaceApi: Pick<WorkspaceRuntimeIpc, 'ensureProjectInstructionFiles' | 'upgradeGeneratedClaudeGuidance' | 'cancelRoomRun' | 'startRoomRun'>
  ticketWorkerRuntime: TicketWorkerRuntime
  startThreadRun: ThreadRuntime['startThreadRun']
  guideThreadRun: ThreadRuntime['guideThreadRun']
  roomRouteHandoff: ThreadRuntime['roomRouteHandoff']
  cancelThreadRun: ThreadRuntime['cancelThreadRun']
  setWorkspaceRuntimeIpc(runtime: WorkspaceRuntimeIpc): void
  setRemoteHostApi(runtime: MainAppRemoteHostApi): void
}

export function registerMainAppWorkspace(deps: MainAppWorkspaceDeps): void {
const {
  agent, remoteServer, webhookServer, sshManager, connectorRuntime, workspaceMutationGuard,
  checkpoints, loopHost, workspaceApi, ticketWorkerRuntime, startThreadRun, guideThreadRun,
  roomRouteHandoff, cancelThreadRun, setWorkspaceRuntimeIpc, setRemoteHostApi,
} = deps
const {
  aborters, roomAborters, abortAndWaitMissionsForArchive, emitRoom, emitTicket, emitJob,
  roomJobApi, patchJob, runReadOnlySubAgent, startTicketWork, DEFAULT_ROOM_WORKER_BUDGET,
} = agent
const { rememberConnectorEvents } = connectorRuntime
registerWorkspaceIpc({
  resolveBackend: (ws) => sshManager.backendForWorkspace(ws),
  checkpoints,
  confirmSensitiveAction,
  isThreadRunning: (threadId) => aborters.has(threadId),
  isRoomRunning: (roomId) => roomAborters.has(roomId),
  workspaceMutationGuard,
  // Apply a turn-revert's restored conversation to the live thread (VST-036) / fork a thread
  // at a turn (VST-036): both owned here but built in thread-revert-fork.ts. The remoteServer +
  // spineHost deps are late-bound accessors (assigned later in the bootstrap).
  applyThreadRevert: createThreadRevertApply({ persistThreads, remoteServer: () => remoteServer, spineHost: () => agent.getSpineHost() }),
  createForkThread: createThreadForkFactory({ persistThreads, remoteServer: () => remoteServer, spineHost: () => agent.getSpineHost() }),
})

// ---- Projects & multi-agent Rooms ----
setWorkspaceRuntimeIpc(createWorkspaceRuntimeIpc(buildWorkspaceRuntimeIpcConfig({
  fs,
  path,
  randomUUID,
  store,
  handle,
  spineHost: () => agent.getSpineHost(),
  isActive,
  archiveEntity,
  killProjectTerminals,
  abortMissionsForArchive: abortAndWaitMissionsForArchive,
  loopHost,
  workspaceMutationGuard,
  requireSecurityRole,
  auditEvent,
  auditPreview,
  persistProjects,
  persistThreads,
  persistRooms,
  persistTickets,
  persistSubAgents,
  persistSkills,
  persistProjectMemory,
  persistProjectMemoryCandidates,
  aborters,
  roomAborters,
  DEFAULT_ROOM_COLLABORATION_MODE,
  DEFAULT_ROOM_WORKER_BUDGET,
  ensureRoomWorktree,
  emitRoom,
  emitTicket,
  emitJob,
  remoteServer: () => remoteServer,
  activeJob: roomJobApi.activeJob,
  patchRoomSupervisorJob: roomJobApi.patchRoomSupervisorJob,
  finishRoomSupervisorMission: roomJobApi.finishRoomSupervisorMission,
  finishJob: roomJobApi.finishJob,
  parkRoomIfWorkRemains: roomJobApi.parkRoomIfWorkRemains,
  ensureRoomSupervisorMission: roomJobApi.ensureRoomSupervisorMission,
  roomWorkerBudget: roomJobApi.roomWorkerBudget,
  claimJob: roomJobApi.claimJob,
  patchJob,
  buildRoomSupervisorJobMetadata,
  ticketsForRoom: roomJobApi.ticketsForRoom,
  runtimeProvider,
  inferSeatLane,
  appendRoomSupervisorEvent: roomJobApi.appendRoomSupervisorEvent,
  ticketNeedsReviewAfterBuilder,
  roomTicketConflictBlockers,
  summarizeRoomLeftToWork,
  describeTicketForRoom,
  mkTicket,
  assertTicketRelations,
  normalizeTicketCapabilities,
  normalizeStringList,
  ticketEvidenceFromArgs,
  ticketFileRefs,
  startTicketWork,
  createSubAgentFromLaunch,
  parentForRoomSeat,
  startSubAgent,
  runReadOnlySubAgent,
  executeTool,
  modelRouter,
  modelRouteAutoFailoverEnabled,
  effectiveContextLimit,
  roomContextLimit,
  auditScopedModelRoute,
  runtimeProviderWithFreshModels,
  assertProviderEndpoint,
  modelRouteFailoverText,
  roomRouteHandoff,
  modelRouteResetPolicy,
  roomFinalGateBlockers,
  runRoom,
  normalizeTicketExecution,
  ticketWorkOptionsWithProjectRoute,
  ticketWorkerRuntime,
  resolveProjectProvider,
  ensureTensorFoldStudioStylePrompt,
  streamChat,
  parseJsonLoose,
  createProjectMemoryCandidate,
  approveProjectMemoryCandidate,
  rejectProjectMemoryCandidate,
  projectMemoryCandidateDiff,
  rollbackProjectMemoryEntry,
  forgetProjectMemoryEntry,
  scopeProjectMemoryEntries,
  scopeProjectMemoryCandidates,
  registerWebhookIpc,
  webhookServer,
  rememberConnectorEvents,
  confirmSensitiveAction,
})))

// Construct the *OnThisHost REST layer now that every collaborator it closes over is
// initialized (abort maps, emit helpers, abortAndWaitMissionsForArchive, loopHost,
// ticketWorkerRuntime, the thread/room run entry points, remoteServer, …). The late-bound
// deps are passed as accessors so lookups stay lazy, mirroring the original closures.
setRemoteHostApi(createRemoteHostApi({
  sendToRenderer,
  persistProjects,
  persistThreads,
  persistRooms,
  persistTickets,
  defaultRoomCollaborationMode: DEFAULT_ROOM_COLLABORATION_MODE,
  defaultRoomWorkerBudget: DEFAULT_ROOM_WORKER_BUDGET,
  ensureProjectInstructionFiles: workspaceApi.ensureProjectInstructionFiles,
  remoteServer: () => remoteServer,
  aborters: () => aborters,
  roomAborters: () => roomAborters,
  emitTicket,
  emitRoom,
  abortAndWaitMissionsForArchive: () => abortAndWaitMissionsForArchive,
  loopHost: () => loopHost,
  ticketWorkerRuntime: () => ticketWorkerRuntime,
  startThreadRun,
  guideThreadRun,
  cancelThreadRun,
  startRoomRun: workspaceApi.startRoomRun,
  cancelRoomRun: workspaceApi.cancelRoomRun,
}))
}
