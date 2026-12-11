import { StringDecoder } from 'node:string_decoder'
import { isMcpEnvelope, isRecord } from './mcp-envelope'
import { normalizeTool, normalizeMcpResource, normalizeMcpPrompt, formatToolResult } from './mcp-catalog'
import { normalizeServerConfig, verifyConfiguredManifest, mcpSignatureRequired, mcpSpawnSpec, commandProvenance, mcpSpawnFingerprint } from './mcp-process'
export { normalizeMcpResource, normalizeMcpPrompt } from './mcp-catalog'
export { normalizeServerConfig, createMcpServer, verifyConfiguredManifest, mcpSpawnSpec, canonicalMcpManifest, splitShellArgs, mcpSpawnFingerprint } from './mcp-process'
export type { McpSpawnSpec, McpSpawnSpecOptions } from './mcp-process'
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import { prepareMcpIsolation, disposeMcpIsolation, waitForMcpSandbox } from './mcp-isolation'
import type { McpClientState as ClientState, JsonRpcId, PendingRequest } from './mcp-client-state'
import { detachedProcessGroup, terminateChildProcess } from './child-process-lifecycle'
import { redactSecretValues } from './secret-detection'
import { SECRET_MASK } from './security'
import { connectMcpHttp } from './mcp-http-host'
import { mcpHttpUrl } from './mcp-http-config'
import type { McpHttpDeps } from './mcp-http'
import { assertListPageBudget, redactMcpConfig } from './mcp-host-utils'
import { refreshMcpCatalog, refreshMcpDiscovery, type McpDiscoveryScope } from './mcp-discovery'
export { assertListPageBudget } from './mcp-host-utils'
import type {
  McpPromptDefinition,
  McpResourceDefinition,
  McpServerConfig,
  McpServerRuntime,
  McpSnapshot,
  McpToolCallResult,
  McpToolDefinition,
} from './types'

const MCP_PROTOCOL_VERSION = '2025-06-18'
const REQUEST_TIMEOUT_MS = 20_000
const MAX_LOG_LINES = 80
const MAX_STARTUP_STDERR_BYTES = 64 * 1024
// Bound each complete frame and any unfinished stdout frame before JSON parsing.
const MAX_STDOUT_BUFFER_BYTES = 8 * 1024 * 1024

export class McpHost {
  private configs: McpServerConfig[] = []
  private clients = new Map<string, ClientState>()
  private cleanups = new Set<Promise<void>>()

  constructor(private readonly httpDeps: McpHttpDeps = {}) {}

  setConfigs(configs: McpServerConfig[]) {
    this.configs = configs.map(normalizeServerConfig)
    const nextConfigs = new Map(this.configs.map((config) => [config.id, config]))
    for (const [id, state] of this.clients.entries()) {
      const next = nextConfigs.get(id)
      if (!next || mcpSpawnFingerprint(next) !== mcpSpawnFingerprint(state.config)) {
        this.stopState(state)
        this.clients.delete(id)
      } else {
        state.config = next
      }
    }
  }

  snapshot(): McpSnapshot {
    const servers = this.configs.map((config) => ({
      ...redactMcpConfig(config),
      runtime: this.getRuntime(config),
    }))
    return {
      servers,
      tools: servers.flatMap((server) => server.runtime.tools),
      resources: servers.flatMap((server) => server.runtime.resources),
      prompts: servers.flatMap((server) => server.runtime.prompts),
      updatedAt: Date.now(),
    }
  }

  toolDefinitions(): McpToolDefinition[] {
    return this.snapshot().tools
  }

  async connectEnabled() {
    await Promise.all(this.configs.filter((config) => config.enabled && config.autoConnect).map((config) => this.connect(config.id).catch(() => null)))
  }

  async connect(id: string, expectedFingerprint?: string): Promise<McpServerRuntime> {
    const config = this.getConfig(id)
    const fingerprint = mcpSpawnFingerprint(config)
    if (expectedFingerprint && fingerprint !== expectedFingerprint) throw new Error('MCP server configuration changed before launch.')
    if (!config.enabled) throw new Error(`${config.name} is disabled.`)
    if (config.transport !== 'streamable_http' && !config.command.trim()) throw new Error(`${config.name} needs a command.`)
    if (config.transport === 'streamable_http') mcpHttpUrl(config.url, config.allowPrivateNetwork === true)
    const verified = await verifyConfiguredManifest(config)
    const current = this.assertConfigCurrent(id, fingerprint)
    if ((mcpSignatureRequired(current) || current.manifestPath || current.manifestSignature || current.manifestPublicKey) && !verified.ok) {
      throw new Error(verified.error || `${current.name} requires a valid signed MCP manifest.`)
    }
    if (verified.ok) {
      current.manifestVerifiedAt = Date.now()
      current.manifestDigest = verified.digest
    }
    const state = this.getState(current)
    if (state.runtime.status === 'connected') return state.runtime
    if (state.connectPromise) return state.connectPromise
    const pending = this.connectState(state, fingerprint).finally(() => {
      if (state.connectPromise === pending) state.connectPromise = null
    })
    state.connectPromise = pending
    this.cleanup(pending.then(() => {}))
    return pending
  }

  async refresh(id: string): Promise<McpServerRuntime> {
    const state = this.clients.get(id)
    if (!state || state.runtime.status !== 'connected') return this.connect(id)
    await refreshMcpDiscovery(state, this.httpDeps.discovery, (scope) => this.refreshCatalogs(state, scope))
    return state.runtime
  }

  async disconnect(id: string): Promise<McpServerRuntime> {
    const state = this.clients.get(id)
    if (!state) return this.defaultRuntime(id)
    const closing = state.http?.close()
    this.stopState(state)
    await closing
    state.runtime = {
      ...state.runtime,
      status: 'stopped',
      pid: null,
      tools: [],
      resources: [],
      prompts: [],
      lastError: null,
    }
    return state.runtime
  }

  async callTool(callName: string, args: Record<string, any>, signal?: AbortSignal): Promise<McpToolCallResult> {
    if (signal?.aborted) throw new Error('tools/call cancelled.')
    const tool = this.toolDefinitions().find((candidate) => candidate.callName === callName)
    if (!tool) throw new Error(`MCP tool not found: ${callName}`)
    let state = await this.ensureConnected(tool.serverId)
    if (state.isolation && await state.isolation.hostChanged()) {
      await this.disconnect(tool.serverId)
      state = await this.ensureConnected(tool.serverId)
      if (!state.runtime.tools.some(candidate => candidate.name === tool.name)) throw new Error('MCP tool changed after workspace refresh.')
    }
    const generation = state.generation, fingerprint = mcpSpawnFingerprint(state.config)
    const assertCurrent = () => {
      if (state.generation !== generation || this.clients.get(state.config.id) !== state) throw new Error('MCP configuration changed before publication.')
      this.assertConfigCurrent(state.config.id, fingerprint)
    }
    const call = () => this.request(state, 'tools/call', { name: tool.name, arguments: args ?? {} }, 120_000, signal)
    try {
      const result = state.isolation ? await state.isolation.call(call, assertCurrent) : await call()
      return formatToolResult(tool, result)
    } catch (error: any) {
      if (state.isolation) { this.stopState(state); state.runtime = { ...state.runtime, status: 'error', lastError: error.message, pid: null } }
      throw error
    }
  }

  async shutdown() {
    const closing = [...this.clients.values()].map((state) => state.http?.close())
    for (const state of this.clients.values()) this.stopState(state)
    this.clients.clear()
    await Promise.allSettled([...closing, ...this.cleanups])
  }

  private cleanup(pending: Promise<void>): void {
    const tracked = pending.catch(() => {}).finally(() => this.cleanups.delete(tracked))
    this.cleanups.add(tracked)
  }

  private async ensureConnected(id: string): Promise<ClientState> {
    const state = this.clients.get(id)
    if (state?.runtime.status === 'connected') return state
    await this.connect(id)
    const next = this.clients.get(id)
    if (!next || next.runtime.status !== 'connected') throw new Error('MCP server is not connected.')
    return next
  }

  private getConfig(id: string): McpServerConfig {
    const config = this.configs.find((candidate) => candidate.id === id)
    if (!config) throw new Error('MCP server not found.')
    return config
  }

  private getState(config: McpServerConfig): ClientState {
    const existing = this.clients.get(config.id)
    if (existing) {
      existing.config = config
      return existing
    }
    const state: ClientState = {
      config,
      runtime: this.defaultRuntime(config.id),
      proc: null,
      http: null,
      buffer: '',
      decoder: new StringDecoder('utf8'),
      pending: new Map(),
      nextId: 1,
      generation: 0,
      connectPromise: null,
    }
    this.clients.set(config.id, state)
    return state
  }

  private getRuntime(config: McpServerConfig): McpServerRuntime {
    const state = this.clients.get(config.id)
    return state?.runtime ?? this.defaultRuntime(config.id)
  }

  private defaultRuntime(id: string): McpServerRuntime {
    return {
      id,
      status: 'stopped',
      pid: null,
      provenance: null,
      serverInfo: null,
      capabilities: null,
      tools: [],
      resources: [],
      prompts: [],
      lastConnectedAt: null,
      lastError: null,
      logs: [],
    }
  }

  private assertConfigCurrent(id: string, fingerprint: string): McpServerConfig {
    const current = this.configs.find((config) => config.id === id)
    if (!current || mcpSpawnFingerprint(current) !== fingerprint) throw new Error('MCP server configuration changed before launch.')
    return current
  }

  private assertLaunchCurrent(state: ClientState, fingerprint: string, generation: number) {
    if (this.clients.get(state.config.id) !== state || state.generation !== generation || state.runtime.status !== 'connecting') {
      throw new Error('MCP server launch was cancelled or its configuration changed.')
    }
    this.assertConfigCurrent(state.config.id, fingerprint)
  }

  private async connectState(state: ClientState, fingerprint: string): Promise<McpServerRuntime> {
    this.stopState(state)
    const generation = state.generation
    state.runtime = {
      ...state.runtime,
      status: 'connecting',
      pid: null,
      tools: [],
      resources: [],
      prompts: [],
      lastError: null,
    }

    const config = state.config
    if (config.transport === 'streamable_http') return connectMcpHttp(state, this.httpDeps,
      () => this.assertLaunchCurrent(state, fingerprint, generation),
      () => refreshMcpDiscovery(state, this.httpDeps.discovery, (scope) => this.refreshCatalogs(state, scope)),
      (message) => this.handleMessage(state, JSON.stringify(message)))
    let finishStartupStderr: (() => void) | undefined
    try {
      const provenance = await commandProvenance(config).catch(() => null)
      this.assertLaunchCurrent(state, fingerprint, generation)
      state.runtime = { ...state.runtime, provenance }
      const isolation = await prepareMcpIsolation(config)
      try { this.assertLaunchCurrent(state, fingerprint, generation) } catch (error) { await isolation?.dispose(); throw error }
      state.isolation = isolation
      const spawnSpec = mcpSpawnSpec(config, { isolatedWorkspace: isolation?.workspace, windowsLaunch: isolation?.windowsLaunch, readViews: isolation?.readViews })
      const proc = spawn(spawnSpec.command, spawnSpec.args, {
        cwd: spawnSpec.cwd,
        detached: detachedProcessGroup(),
        env: spawnSpec.env,
        stdio: 'pipe',
      })
      state.proc = proc
      state.runtime.pid = proc.pid ?? null

      proc.stdout.on('data', (chunk: Buffer) => this.handleStdout(state, chunk))
      finishStartupStderr = this.captureStartupStderr(state, proc.stderr)
      proc.stderr.once('end', finishStartupStderr)
      proc.on('error', (error) => {
        this.rejectAll(state, error)
        state.runtime = { ...state.runtime, status: 'error', pid: null, lastError: error.message }
      })
      proc.on('close', (code, signal) => {
        if (state.isolation === isolation) { state.isolation = undefined; this.cleanup(disposeMcpIsolation(isolation)) }
        this.rejectAll(state, new Error(`${config.name} exited${code == null ? '' : ` with code ${code}`}${signal ? ` (${signal})` : ''}.`))
        if (state.runtime.status !== 'error') {
          state.runtime = {
            ...state.runtime,
            status: 'stopped',
            pid: null,
            tools: [],
            resources: [],
            prompts: [],
            lastError: code || signal ? `Exited${code == null ? '' : ` ${code}`}${signal ? ` (${signal})` : ''}` : state.runtime.lastError,
          }
        }
        state.proc = null
      })

      await waitForMcpSandbox(proc, spawnSpec.readyFile)
      this.assertLaunchCurrent(state, fingerprint, generation)
      const initialized = await this.request(state, 'initialize', {
        protocolVersion: MCP_PROTOCOL_VERSION,
        capabilities: {},
        clientInfo: { name: 'TensorFold', version: '0.1.0' },
      })
      state.runtime = {
        ...state.runtime,
        capabilities: isRecord(initialized?.capabilities) ? initialized.capabilities : {},
        serverInfo: isRecord(initialized?.serverInfo) ? initialized.serverInfo as { name?: string; version?: string } : null,
      }
      await this.notify(state, 'notifications/initialized')
      await refreshMcpDiscovery(state, this.httpDeps.discovery, (scope) => this.refreshCatalogs(state, scope))
      this.assertLaunchCurrent(state, fingerprint, generation)
      finishStartupStderr()
      state.runtime = {
        ...state.runtime,
        status: 'connected',
        pid: proc.pid ?? null,
        lastConnectedAt: Date.now(),
        lastError: null,
      }
      return state.runtime
    } catch (error: any) {
      const message = error?.message ? String(error.message) : String(error)
      if (state.generation === generation) {
        finishStartupStderr?.()
        state.runtime = { ...state.runtime, status: 'error', pid: null, tools: [], resources: [], prompts: [], lastError: message }
        this.stopState(state)
      }
      throw new Error(message)
    }
  }

  private async refreshCatalogs(state: ClientState, scope?: McpDiscoveryScope) {
    await this.refreshTools(state, scope)
    await this.refreshResources(state, scope)
    await this.refreshPrompts(state, scope)
  }

  private refreshTools(state: ClientState, scope?: McpDiscoveryScope) { return refreshMcpCatalog(state, 'tools', this.httpDeps.discovery, scope, (active) => this.loadTools(state, active)) }
  private refreshResources(state: ClientState, scope?: McpDiscoveryScope) { return refreshMcpCatalog(state, 'resources', this.httpDeps.discovery, scope, (active) => this.loadResources(state, active)) }
  private refreshPrompts(state: ClientState, scope?: McpDiscoveryScope) { return refreshMcpCatalog(state, 'prompts', this.httpDeps.discovery, scope, (active) => this.loadPrompts(state, active)) }

  private async loadTools(state: ClientState, scope?: McpDiscoveryScope) {
    if (!serverSupports(state, 'tools')) {
      state.runtime = { ...state.runtime, tools: [] }
      return
    }
    const tools: McpToolDefinition[] = []
    const usedCallNames = new Set<string>()
    const seenCursors = new Set<string>()
    let cursor: string | undefined
    let page = 0
    do {
      assertListPageBudget(state.config.name, 'tools/list', ++page, cursor, seenCursors)
      const result = await this.request(state, 'tools/list', cursor ? { cursor } : undefined, REQUEST_TIMEOUT_MS, scope?.signal,
        scope ? (bytes) => scope.chargeBytes(bytes) : undefined)
      for (const tool of Array.isArray(result?.tools) ? result.tools : []) {
        const name = String(tool?.name ?? '').trim()
        if (!name) continue
        const normalized = normalizeTool(state.config, tool, name, tools.length, usedCallNames)
        scope?.retain(normalized)
        tools.push(normalized)
      }
      cursor = typeof result?.nextCursor === 'string' && result.nextCursor ? result.nextCursor : undefined
    } while (cursor)
    state.runtime = { ...state.runtime, tools, lastError: null }
  }

  private async loadResources(state: ClientState, scope?: McpDiscoveryScope) {
    if (!serverSupports(state, 'resources')) {
      state.runtime = { ...state.runtime, resources: [] }
      return
    }
    const resources: McpResourceDefinition[] = []
    const seenCursors = new Set<string>()
    let cursor: string | undefined
    let page = 0
    do {
      assertListPageBudget(state.config.name, 'resources/list', ++page, cursor, seenCursors)
      const result = await this.request(state, 'resources/list', cursor ? { cursor } : undefined, REQUEST_TIMEOUT_MS, scope?.signal,
        scope ? (bytes) => scope.chargeBytes(bytes) : undefined)
      for (const resource of Array.isArray(result?.resources) ? result.resources : []) {
        const normalized = normalizeMcpResource(state.config, resource, resources.length)
        if (normalized) {
          scope?.retain(normalized)
          resources.push(normalized)
        }
      }
      cursor = typeof result?.nextCursor === 'string' && result.nextCursor ? result.nextCursor : undefined
    } while (cursor)
    state.runtime = { ...state.runtime, resources, lastError: null }
  }

  private async loadPrompts(state: ClientState, scope?: McpDiscoveryScope) {
    if (!serverSupports(state, 'prompts')) {
      state.runtime = { ...state.runtime, prompts: [] }
      return
    }
    const prompts: McpPromptDefinition[] = []
    const seenCursors = new Set<string>()
    let cursor: string | undefined
    let page = 0
    do {
      assertListPageBudget(state.config.name, 'prompts/list', ++page, cursor, seenCursors)
      const result = await this.request(state, 'prompts/list', cursor ? { cursor } : undefined, REQUEST_TIMEOUT_MS, scope?.signal,
        scope ? (bytes) => scope.chargeBytes(bytes) : undefined)
      for (const prompt of Array.isArray(result?.prompts) ? result.prompts : []) {
        const normalized = normalizeMcpPrompt(state.config, prompt, prompts.length)
        if (normalized) {
          scope?.retain(normalized)
          prompts.push(normalized)
        }
      }
      cursor = typeof result?.nextCursor === 'string' && result.nextCursor ? result.nextCursor : undefined
    } while (cursor)
    state.runtime = { ...state.runtime, prompts, lastError: null }
  }

  private request(state: ClientState, method: string, params?: Record<string, unknown>, timeoutMs = REQUEST_TIMEOUT_MS, signal?: AbortSignal, onBytes?: (count: number) => void): Promise<any> {
    if (state.http) {
      const generation = state.generation
      return state.http.request(method, params, timeoutMs, signal, onBytes).then((value) => {
        if (state.generation !== generation) throw new Error('MCP configuration changed during the request.')
        return value
      })
    }
    if (signal?.aborted) return Promise.reject(new Error(`${method} cancelled.`))
    if (!state.proc || !state.proc.stdin.writable) return Promise.reject(new Error(`${state.config.name} is not running.`))
    const id = state.nextId++
    const message: Record<string, unknown> = { jsonrpc: '2.0', id, method }
    if (params !== undefined) message.params = params
    return new Promise((resolve, reject) => {
      const abort = () => {
        const pending = this.removePending(state, id); if (!pending) return
        pending.reject(new Error(`${method} cancelled.`))
        this.notify(state, 'notifications/cancelled', { requestId: id, reason: 'Client stopped waiting.' })
      }
      const cleanup = () => signal?.removeEventListener('abort', abort)
      const timer = setTimeout(() => this.removePending(state, id)?.reject(new Error(`${method} timed out after ${Math.round(timeoutMs / 1000)}s.`)), timeoutMs)
      state.pending.set(id, { resolve, reject, timer, cleanup })
      signal?.addEventListener('abort', abort, { once: true })
      state.proc!.stdin.write(`${JSON.stringify(message)}\n`, 'utf8')
    })
  }

  private notify(state: ClientState, method: string, params?: Record<string, unknown>) {
    if (state.http) return state.http.notify(method, params)
    if (!state.proc || !state.proc.stdin.writable) return
    const message: Record<string, unknown> = { jsonrpc: '2.0', method }
    if (params !== undefined) message.params = params
    state.proc.stdin.write(`${JSON.stringify(message)}\n`, 'utf8')
  }

  private handleStdout(state: ClientState, chunk: Buffer) {
    state.buffer += state.decoder.write(chunk)
    let index = state.buffer.indexOf('\n')
    while (index >= 0) {
      const frame = state.buffer.slice(0, index)
      if (Buffer.byteLength(frame, 'utf8') > MAX_STDOUT_BUFFER_BYTES) { this.rejectOversizedFrame(state); return }
      const raw = frame.trim()
      state.buffer = state.buffer.slice(index + 1)
      if (raw) this.handleMessage(state, raw)
      index = state.buffer.indexOf('\n')
    }
    if (Buffer.byteLength(state.buffer, 'utf8') > MAX_STDOUT_BUFFER_BYTES) this.rejectOversizedFrame(state)
  }

  private rejectOversizedFrame(state: ClientState): void {
    const message = 'MCP server sent an oversized stdout frame.'
    this.appendLog(state, `${state.config.name} exceeded the ${MAX_STDOUT_BUFFER_BYTES} byte limit; disconnecting.`)
    state.runtime = { ...state.runtime, status: 'error', pid: null, lastError: message }
    this.rejectAll(state, new Error(message))
    this.stopState(state)
  }

  private handleMessage(state: ClientState, raw: string) {
    let message: unknown
    try {
      message = JSON.parse(raw)
    } catch {
      this.appendLog(state, `Invalid MCP stdout from ${state.config.name}: ${raw.slice(0, 240)}`)
      return
    }

    if (!isMcpEnvelope(message)) {
      this.appendLog(state, `Invalid MCP message envelope from ${state.config.name}.`)
      return
    }

    if (message.id != null && (message.result !== undefined || message.error !== undefined)) {
      const pending = this.removePending(state, message.id)
      if (!pending) return
      if (message.error) pending.reject(new Error(message.error?.message || JSON.stringify(message.error)))
      else pending.resolve(message.result)
      return
    }

    if (message.method === 'notifications/tools/list_changed') {
      const generation = state.generation
      this.refreshTools(state).catch((error) => {
        if (state.generation !== generation) return
        state.runtime = { ...state.runtime, lastError: error?.message ? String(error.message) : String(error) }
      })
      return
    }

    if (message.method === 'notifications/resources/list_changed') {
      const generation = state.generation
      this.refreshResources(state).catch((error) => {
        if (state.generation !== generation) return
        state.runtime = { ...state.runtime, lastError: error?.message ? String(error.message) : String(error) }
      })
      return
    }

    if (message.method === 'notifications/prompts/list_changed') {
      const generation = state.generation
      this.refreshPrompts(state).catch((error) => {
        if (state.generation !== generation) return
        state.runtime = { ...state.runtime, lastError: error?.message ? String(error.message) : String(error) }
      })
      return
    }

    if (message.id != null && message.method) {
      this.sendUnsupportedResponse(state, message.id, message.method)
    }
  }

  private sendUnsupportedResponse(state: ClientState, id: JsonRpcId, method: string) {
    if (!state.proc || !state.proc.stdin.writable) return
    state.proc.stdin.write(`${JSON.stringify({
      jsonrpc: '2.0',
      id,
      error: { code: -32601, message: `TensorFold does not implement client method ${method}.` },
    })}\n`, 'utf8')
  }

  private captureStartupStderr(state: ClientState, stderr: ChildProcessWithoutNullStreams['stderr']): () => void {
    let chunks: Buffer[] = []
    let bytes = 0
    let finished = false
    stderr.on('data', (chunk: Buffer) => {
      if (finished) {
        this.appendLog(state, chunk.toString('utf8'))
      } else if (bytes <= MAX_STARTUP_STDERR_BYTES) {
        bytes += chunk.length
        if (bytes <= MAX_STARTUP_STDERR_BYTES) chunks.push(chunk)
        else chunks = []
      }
    })
    return () => {
      if (finished) return
      finished = true
      const diagnostics = bytes > MAX_STARTUP_STDERR_BYTES
        ? 'MCP startup diagnostics exceeded the log limit.'
        : Buffer.concat(chunks, bytes).toString('utf8')
      chunks = []
      this.appendLog(state, diagnostics)
    }
  }

  private appendLog(state: ClientState, text: string) {
    // Redact subprocess logs before they reach snapshots.
    const redacted = redactSecretValues(text, SECRET_MASK).text
    const lines = redacted.split(/\r?\n/).map((line) => line.trim()).filter(Boolean)
    if (!lines.length) return
    state.runtime = {
      ...state.runtime,
      logs: [...state.runtime.logs, ...lines].slice(-MAX_LOG_LINES),
    }
  }

  private removePending(state: ClientState, id: JsonRpcId): PendingRequest | undefined {
    const pending = state.pending.get(id)
    if (!pending) return
    state.pending.delete(id); clearTimeout(pending.timer); pending.cleanup?.()
    return pending
  }
  private rejectAll(state: ClientState, error: Error) {
    for (const [id, pending] of state.pending) { this.removePending(state, id); pending.reject(error) }
  }

  private stopState(state: ClientState) {
    state.generation++
    void state.http?.close()
    state.http = null
    this.rejectAll(state, new Error(`${state.config.name} stopped.`))
    state.connectPromise = null
    const proc = state.proc, isolation = state.isolation
    state.isolation = undefined
    isolation?.cancel()
    if (proc) {
      proc.removeAllListeners()
      proc.on('error', () => {})
      proc.stdout.removeAllListeners('data')
      proc.stderr.removeAllListeners('data')
      this.cleanup(disposeMcpIsolation(isolation, proc))
      if (isolation?.windowsLaunch) {
        const timer = setTimeout(() => terminateChildProcess(proc, { processGroup: true }), 5000)
        timer.unref?.(); proc.once('close', () => clearTimeout(timer))
      } else terminateChildProcess(proc, { processGroup: true })
    } else if (isolation) {
      this.cleanup(isolation.dispose())
    }
    state.proc = null
    state.buffer = ''
    state.decoder = new StringDecoder('utf8')
  }
}

function serverSupports(state: ClientState, key: 'tools' | 'resources' | 'prompts'): boolean {
  const capabilities = state.runtime.capabilities
  if (!capabilities) return false
  return isRecord(capabilities[key])
}
