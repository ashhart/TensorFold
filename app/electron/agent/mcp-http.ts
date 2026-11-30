import { resolveConnectorRequest } from './security'
import { createPinnedFetch, discardResponseBody, type PinnedHostResolver } from './pinned-fetch'
import { isRecord, type McpEnvelope } from './mcp-envelope'
import { mcpHttpHeaders, mcpHttpUrl } from './mcp-http-config'
import { readMcpHttpReply, MAX_MCP_HTTP_BYTES, type McpHttpRequestState } from './mcp-http-reply'
import type { McpServerConfig } from './types'
import type { McpDiscoveryLimits } from './mcp-discovery'

const PROTOCOLS = ['2025-06-18', '2025-03-26']
export interface McpHttpDeps { fetchImpl?: typeof fetch; lookup?: PinnedHostResolver; discovery?: McpDiscoveryLimits }

export class McpHttpTransport {
  private readonly url: string
  private readonly headers: Record<string, string>
  private readonly active = new Set<AbortController>()
  private session: string | null = null
  private protocol: string | null = null
  private nextId = 1
  private closed = false
  private expired = false
  private closePromise: Promise<void> | null = null
  private initialization: Promise<void> | null = null
  private deletePromise: Promise<void> | null = null

  constructor(
    private readonly config: McpServerConfig,
    private readonly receive: (message: McpEnvelope) => void,
    private readonly invalidate: () => void,
    private readonly deps: McpHttpDeps = {},
  ) {
    this.url = mcpHttpUrl(config.url, config.allowPrivateNetwork === true)
    this.headers = mcpHttpHeaders(config.headers)
  }

  async initialize(): Promise<any> {
    const result = await this.request('initialize', {
      protocolVersion: PROTOCOLS[0], capabilities: {}, clientInfo: { name: 'TensorFold', version: '0.1.0' },
    })
    if (!isRecord(result) || !PROTOCOLS.includes(result.protocolVersion) || !isRecord(result.capabilities)
      || !isRecord(result.serverInfo)) throw new Error('MCP server returned an unsupported initialization response.')
    this.protocol = result.protocolVersion
    await this.notify('notifications/initialized')
    return result
  }

  async request(method: string, params?: Record<string, unknown>, timeoutMs = 20_000, signal?: AbortSignal, onBytes?: (count: number) => void): Promise<any> {
    const id = this.nextId++
    const message = { jsonrpc: '2.0', id, method, ...(params === undefined ? {} : { params }) }
    const state: McpHttpRequestState = { transmitted: false, pending: false }
    try {
      return await this.operation(message, timeoutMs, signal, id, method === 'initialize', onBytes, state)
    } catch (error) {
      if (state.transmitted && state.pending && method !== 'initialize' && !this.closed && !this.expired) {
        void this.notify('notifications/cancelled', { requestId: id, reason: 'Client stopped waiting.' }).catch(() => {})
      }
      throw error
    }
  }

  async notify(method: string, params?: Record<string, unknown>): Promise<void> {
    await this.operation({ jsonrpc: '2.0', method, ...(params === undefined ? {} : { params }) }, 5_000)
  }

  private async operation(
    message: Record<string, unknown>, timeoutMs: number, signal?: AbortSignal, id?: number, initialize = false,
    onBytes?: (count: number) => void, requestState?: McpHttpRequestState,
  ): Promise<any> {
    if (this.closed || this.expired) throw new Error('MCP HTTP session is closed; reconnect before another request.')
    signal?.throwIfAborted()
    const body = JSON.stringify(message)
    if (Buffer.byteLength(body) > MAX_MCP_HTTP_BYTES) throw new Error('MCP HTTP request exceeded 8 MiB.')
    const controller = new AbortController()
    const abort = () => controller.abort()
    signal?.addEventListener('abort', abort, { once: true })
    this.active.add(controller)
    const timer = setTimeout(abort, timeoutMs)
    try {
      const response = await this.fetch('POST', body, controller.signal, requestState, initialize)
      if (response.status === 404 && this.session) {
        this.expired = true
        this.session = null
        this.invalidate()
        await discardResponseBody(response)
        throw new Error('MCP session expired; the request was not replayed. Reconnect and review its outcome.')
      }
      if (!response.ok) {
        await discardResponseBody(response)
        throw new Error(`MCP HTTP request failed with HTTP ${response.status}; it was not replayed.`)
      }
      if (id === undefined) {
        await discardResponseBody(response)
        if (response.status !== 202) throw new Error('MCP notification was not accepted with HTTP 202.')
        return
      }
      return await readMcpHttpReply(response, id, async (envelope) => {
        if (envelope.id !== undefined && envelope.method) {
          await this.operation({ jsonrpc: '2.0', id: envelope.id, ...(envelope.method === 'ping'
            ? { result: {} } : { error: { code: -32601, message: 'Client method is not supported.' } }) }, 5_000,
          controller.signal)
        } else this.receive(envelope)
      }, controller.signal, undefined, onBytes, requestState)
    } catch (error) {
      if (controller.signal.aborted) throw new Error('MCP HTTP request cancelled or timed out; it was not replayed.')
      if (error instanceof Error && error.message.startsWith('MCP ')) throw error
      throw new Error('MCP HTTP transport failed; the request was not replayed.')
    } finally {
      clearTimeout(timer)
      signal?.removeEventListener('abort', abort)
      this.active.delete(controller)
    }
  }

  private async fetch(
  method: 'POST' | 'DELETE', body: string | undefined, signal: AbortSignal, requestState?: McpHttpRequestState,
  initialize = false,
  ): Promise<Response> {
    const work = async () => {
    const target = await resolveConnectorRequest(this.url, 'MCP endpoint', {
      allowPrivateNetwork: this.config.allowPrivateNetwork === true, lookup: this.deps.lookup,
    }, this.url)
    signal.throwIfAborted()
    const headers: Record<string, string> = { ...this.headers, accept: 'application/json, text/event-stream' }
    if (body !== undefined) headers['content-type'] = 'application/json'
    if (this.session) headers['mcp-session-id'] = this.session
    if (this.protocol) headers['mcp-protocol-version'] = this.protocol
    if (requestState) { requestState.transmitted = true; requestState.pending = true }
    const response = await createPinnedFetch(target, this.deps.fetchImpl ?? fetch)(this.url, {
      method, headers, body, redirect: 'error', signal,
    })
    if (initialize && response.ok && (!signal.aborted || this.closed)) {
      const session = response.headers.get('mcp-session-id')
      if (session !== null) {
        if (!/^[\x21-\x7e]{1,1024}$/.test(session)) {
          await discardResponseBody(response)
          throw new Error('MCP server returned an invalid session ID.')
        }
        this.session = session
        if (this.closed) void this.cleanupSession()
      }
    }
    if (signal.aborted) { await discardResponseBody(response); signal.throwIfAborted() }
    return response
    }
    const pending = work()
    if (initialize) this.initialization = pending.then(() => {}, () => {})
    return abortable(pending, signal)
  }

  close(): Promise<void> {
    if (this.closePromise) return this.closePromise
    this.closed = true
    for (const active of this.active) active.abort()
    this.closePromise = (async () => {
      await this.initialization
      await this.cleanupSession()
    })()
    return this.closePromise
  }

  private cleanupSession(): Promise<void> {
    if (this.deletePromise) return this.deletePromise
    const session = this.session
    if (!session) return Promise.resolve()
    this.deletePromise = (async () => {
      try { await discardResponseBody(await this.fetch('DELETE', undefined, AbortSignal.timeout(5_000))) } catch {}
      if (this.session === session) this.session = null
    })()
    return this.deletePromise
  }
}

function abortable<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise((resolve, reject) => {
    const abort = () => reject(new Error('MCP HTTP operation cancelled or timed out.'))
    signal.addEventListener('abort', abort, { once: true })
    if (signal.aborted) abort()
    work.then(resolve, reject).finally(() => signal.removeEventListener('abort', abort))
  })
}
