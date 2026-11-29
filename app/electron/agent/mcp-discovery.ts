import { coalesceMcpCatalog } from './mcp-host-utils'
import type { McpServerRuntime } from './types'

export interface McpDiscoveryLimits {
  timeoutMs?: number
  maxBytes?: number
  maxEntries?: number
  maxCharacters?: number
}

export interface McpDiscoveryState {
  generation: number
  runtime: McpServerRuntime
  http: { close(): Promise<void> } | null
}

const DEFAULT_TIMEOUT_MS = 60_000
const MAX_RESPONSE_BYTES = 16 * 1024 * 1024
const MAX_ENTRIES = 2_000
const MAX_ENTRY_CHARACTERS = 4 * 1024 * 1024

export class McpDiscoveryScope {
  private readonly controller = new AbortController()
  private readonly timer: ReturnType<typeof setTimeout>
  private bytes = 0
  private entries = 0
  private characters = 0
  exceeded = false
  error = 'MCP discovery exceeded its refresh deadline.'

  constructor(limits: McpDiscoveryLimits = {}) {
    this.limits = {
      timeoutMs: limits.timeoutMs ?? DEFAULT_TIMEOUT_MS,
      maxBytes: limits.maxBytes ?? MAX_RESPONSE_BYTES,
      maxEntries: limits.maxEntries ?? MAX_ENTRIES,
      maxCharacters: limits.maxCharacters ?? MAX_ENTRY_CHARACTERS,
    }
    this.timer = setTimeout(() => {
      this.exceeded = true
      this.controller.abort()
    }, this.limits.timeoutMs)
  }

  private readonly limits: Required<McpDiscoveryLimits>
  get signal() { return this.controller.signal }

  chargeBytes(count: number) {
    this.bytes += count
    if (this.bytes > this.limits.maxBytes) this.exceed(`MCP discovery exceeded ${this.limits.maxBytes} aggregate response bytes.`)
  }

  retain(value: unknown) {
    this.entries++
    this.characters += (JSON.stringify(value ?? null) ?? '').length
    if (this.entries > this.limits.maxEntries) this.exceed(`MCP discovery exceeded ${this.limits.maxEntries} catalogue entries.`)
    if (this.characters > this.limits.maxCharacters) this.exceed('MCP discovery exceeded its aggregate schema/description size.')
  }

  dispose() { clearTimeout(this.timer) }

  private exceed(message: string): never {
    this.exceeded = true
    this.error = message
    this.controller.abort()
    throw new Error(message)
  }
}

async function failDiscovery(state: McpDiscoveryState, scope: McpDiscoveryScope): Promise<void> {
  const transport = state.http
  state.http = null
  state.runtime = { ...state.runtime, status: 'error', tools: [], resources: [], prompts: [], lastError: scope.error }
  if (transport) await transport.close().catch(() => {})
}

export async function refreshMcpDiscovery(
  state: McpDiscoveryState,
  limits: McpDiscoveryLimits | undefined,
  refresh: (scope: McpDiscoveryScope | undefined) => Promise<void>,
): Promise<void> {
  if (!state.http) return refresh(undefined)
  const scope = new McpDiscoveryScope(limits)
  try {
    await abortable(refresh(scope), scope.signal, () => scope.error)
  } catch (error) {
    if (scope.exceeded) await failDiscovery(state, scope)
    throw error
  } finally {
    scope.dispose()
  }
}

function abortable<T>(work: Promise<T>, signal: AbortSignal, message: () => string): Promise<T> {
  return new Promise((resolve, reject) => {
    const abort = () => reject(new Error(message()))
    signal.addEventListener('abort', abort, { once: true })
    if (signal.aborted) abort()
    work.then(resolve, reject).finally(() => signal.removeEventListener('abort', abort))
  })
}

export function refreshMcpCatalog(
  state: McpDiscoveryState,
  kind: string,
  limits: McpDiscoveryLimits | undefined,
  scope: McpDiscoveryScope | undefined,
  load: (scope: McpDiscoveryScope | undefined) => Promise<void>,
): Promise<void> {
  if (state.http && !scope) return refreshMcpDiscovery(state, limits, (active) => coalesceMcpCatalog(state, kind, () => load(active)))
  return coalesceMcpCatalog(state, kind, () => load(scope))
}
