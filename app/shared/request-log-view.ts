// Renderer and preload contract for the read-only view of the engine request log.

// One request and the last reply recorded for it, joined by the id the server names in both lines.
export interface RequestLogEntry {
  id: string
  model: string | null
  status: number
  stream: boolean
  finishReason: string | null
  error: string | null
  text: string
  reasoning: string | null
  promptTokens: number | null
  cachedTokens: number | null
  completionTokens: number | null
  queueMs: number | null
  ttftMs: number | null
  decodeTps: number | null
  truncated: boolean
}

// One read of the log: the path used, whether it was readable, and the newest entries kept.
export interface RequestLogSnapshot {
  path: string | null
  read: boolean
  reason: string | null
  truncated: boolean
  entries: RequestLogEntry[]
}

// What the renderer may ask for: an explicit path, or the one the main process already knows.
export interface RequestLogReadInput {
  path?: string | null
  limit?: number
}

export interface RequestLogViewApi {
  requestLogViewRead(input?: RequestLogReadInput): Promise<RequestLogSnapshot>
}
