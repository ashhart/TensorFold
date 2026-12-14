import type { McpImage } from './mcp-images'
import type { PluginRuntime } from './plugin-runtime'
import type { RunRecoveryTracker } from './run-recovery/tracker'
import type { TurnStatsAccumulator } from './turn-stats'
import type { RunDeps } from './loop-policy'
import type { AgentEvent, ApiMessage, Provider, Thread, ThreadMemoryPolicy, ToolCall } from './types'

export type LoopAgentEvent = AgentEvent extends infer T ? (T extends unknown ? Omit<T, 'runId' | 'threadId'> : never) : never
export type LoopAgentSend = (event: LoopAgentEvent) => void
export type LoopBudgetStop = 'time budget' | 'step budget' | 'repeated action limit' | null

export interface LoopAgentState {
  budgetStop: LoopBudgetStop
  completedNaturally: boolean
  uncertainActionStop: boolean
  repeatedActionStop: boolean
  lastAssistantId: string | null
  textLoopBreaks: number
  spillSeq: number
  todoMutationsSincePlanTouch: number
}
export interface LoopToolSchema {
  function?: { name?: string; parameters?: Record<string, unknown> }
}
export interface LoopAgentContext {
  deps: RunDeps
  thread: Thread
  provider: Provider
  model: string
  cwd: string
  runId: string
  signal: AbortSignal
  persist: () => void
  send: LoopAgentSend
  recovery: RunRecoveryTracker
  turnStats: TurnStatsAccumulator
  assertRequestAllowed: () => void
  messagesForModel: () => ApiMessage[]
  modelToolSchemas: () => LoopToolSchema[]
  builtinToolSchemas: () => LoopToolSchema[]
  callbacksAllowed: () => boolean
  pluginRuntime: PluginRuntime
  recordRunImages: (text: string, images: McpImage[] | undefined) => ApiMessage['content']
  memoryPolicy: Readonly<ThreadMemoryPolicy>
  autoCompact: boolean
  contextLimit: number
  deadlineAt: number
  guardPolicy: RunDeps['guardPolicy']
  textLoopBreakerEnabled: boolean
  localActionGuardEnabled: boolean
  localRepeatLimit: number
  capturedChildBoundary: {
    bot: Thread['bot']
    phoneLocalOnly: Thread['phoneLocalOnly']
    googleLocalOnly: Thread['googleLocalOnly']
  }
  failCounts: Map<string, number>
  repeatCounts: Map<string, number>
  toolAttemptCounts: Map<string, number>
  refreshableActionSignatures: Set<string>
  mutatingActionSignatures: Set<string>
  toolNameCounts: Map<string, number>
  resultHashCounts: Map<string, number>
  emitGuardWarning: (key: string, note: string | null) => void
  state: LoopAgentState
}

export interface LoopToolTurn {
  step: number
  finishReason: string | null
  turnSchemas: LoopToolSchema[]
  turnBuiltinToolNames: Set<string>
  recordToolResult: (call: ToolCall, name: string, content: ApiMessage['content'], prepared?: boolean) => void
}

export interface LoopModelTurnResult {
  action: 'break' | 'continue' | 'next'
  toolCalls: ToolCall[]
  finishReason: string | null
  content: string
}
