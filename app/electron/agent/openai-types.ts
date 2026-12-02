import type { CodexRateLimitSnapshotWire, CodexResumeCursor } from './codex-app-server'
import type { ClaudeResumeCursor } from './claude-cli'
import type { OpenCodeResumeCursor } from './opencode-engine'
import type { PiResumeCursor } from './pi-cli'
import type { CursorResumeCursor } from './cursor-agent-cli'
import type { CortheonReply, EngineReplyTimings } from './turn-stats'
import type { EngineSteeringChannel } from './steering'
import type { EngineModelGenerationSettings, ApiMessage, ApprovalMode, Provider, ToolCall } from './types'

export interface ChatParams {
  /** Host-owned admission; never supplied by model/tool arguments. */
  assertRequestAllowed?: () => void
  provider?: Provider
  baseUrl?: string
  apiKey?: string
  model: string
  /** Bounded host-only override for explicit synthetic probes and helper jobs. */
  maxOutputTokens?: number
  /** Reject transport EOF that has no explicit provider finish or protocol terminator. */
  requireProviderFinish?: boolean
  messages: ApiMessage[]
  tools?: unknown[]
  temperature?: number
  /** Host-owned settings captured by the built-in engine request lease. */
  modelSettings?: EngineModelGenerationSettings
  /** Host-only bounded speed preview with no chat-history effects. */
  modelPreview?: boolean
  /** Unforgeable main-process owner of a bounded sequential comparison. */
  modelComparisonOwner?: symbol
  /** Host engine capability; the route replaces any caller value. */
  greedyOnly?: boolean
  reasoningEffort?: string
  /** A level the server named after refusing `reasoningEffort` (#884), sent as is on chat completions. */
  serverReasoningEffort?: string
  serviceTier?: string
  approvalMode?: ApprovalMode
  cwd?: string | null
  signal?: AbortSignal
  // Stable per-conversation key (the Thread id) for the codex-cli transport's resumable
  // app-server session pool. Absent => the one-shot `codex exec` path is used (no pooling).
  threadId?: string
  // The Thread's persisted codex app-server resume cursor, if any (from a prior turn/app run).
  codexResumeCursor?: CodexResumeCursor | null
  // The Thread's persisted Claude Code session cursor, if any — the claude-cli transport
  // resumes that session (`claude -p --resume`) instead of re-flattening the conversation.
  claudeResumeCursor?: ClaudeResumeCursor | null
  // The Thread's persisted OpenCode session cursor, if any — the opencode transport reuses
  // that server-side session instead of creating a new one each turn.
  openCodeResumeCursor?: OpenCodeResumeCursor | null
  // The Thread's persisted Pi session cursor — pi-cli passes it as --session-id
  // (create-or-resume, so a stale id can never fail with "session not found").
  piResumeCursor?: PiResumeCursor | null
  // The Thread's persisted Cursor Agent chat id — cursor-cli resumes it via --resume.
  cursorResumeCursor?: CursorResumeCursor | null
  // Live mid-turn steering channel (VST-033). Only the transports whose protocols support
  // mid-turn input connect to it (codex app-server `turn/steer`, claude stream-json stdin,
  // pi rpc `steer`); see providerSupportsLiveSteering.
  steering?: EngineSteeringChannel
}

export type StreamChunk =
  | { type: 'reasoning'; text: string }
  | { type: 'content'; text: string }
  | { type: 'tool_calls'; toolCalls: ToolCall[] }
  | { type: 'finish'; reason: string | null }
  // Emitted once a codex app-server turn completes, carrying the cursor to persist onto
  // the Thread so the NEXT turn (or a future app run) can resume the same codex thread
  // instead of starting fresh.
  | { type: 'codex_resume_cursor'; threadId: string }
  // Same idea for the claude-cli transport: the Claude Code session id to persist onto the
  // Thread so the next turn resumes the same server-side session.
  | { type: 'claude_resume_cursor'; sessionId: string }
  // Same idea for the opencode transport: the OpenCode session id to persist.
  | { type: 'opencode_resume_cursor'; sessionId: string }
  // Same idea for the pi-cli transport.
  | { type: 'pi_resume_cursor'; sessionId: string }
  // Same idea for the cursor-cli transport (gemini-cli has no documented resume arg yet).
  | { type: 'cursor_resume_cursor'; sessionId: string }
  // Real account rate-limit snapshot from a codex app-server turn (VST-037), for the host
  // to persist a provider-status snapshot feeding the picker + doctor.
  | { type: 'provider_rate_limits'; snapshot: CodexRateLimitSnapshotWire }
  // Timeline note from the planning guard, e.g. what was withheld from an external model.
  | { type: 'notice'; text: string }
  // Last chunk of a chat-completions stream: token arrival timestamps (epoch ms), server usage,
  // and the engine's own timings, if sent.
  | { type: 'usage'; requestAt: number; firstTokenAt: number | null; lastTokenAt: number | null; completionTokens: number | null; promptTokens: number | null; cachedTokens: number | null; engine: EngineReplyTimings | null; cortheon: CortheonReply | null }
