import { createHash, verify } from 'node:crypto'
import { promises as fs } from 'node:fs'
import path from 'node:path'
import { mcpHttpHeaders, verifyMcpHttpManifest } from './mcp-http-config'
import { canUseMacSandbox, macSandboxProfile } from './sandbox'
import { existsSync, realpathSync } from 'node:fs'
import { canUseLinuxSandbox, linuxSandboxCommand } from './linux-sandbox'
import { canUseWindowsSandbox, type WindowsSandboxLaunch } from './windows-sandbox'
import { sandboxCommandEnv } from './sandbox-process'
import { resolveCliBinary } from './cli-path'
import { windowsLocalInput } from './windows-local-input'
import type { IsolatedWorkspace } from './isolated-workspace'
export { mcpSpawnFingerprint } from './mcp-launch-identity'
import type { McpDockerGatewayConfig, McpDockerMount, McpDockerNetworkMode, McpServerConfig, McpServerProvenance } from './types'

const TRUSTED_MCP_ENV = 'VONTRA_ALLOW_TRUSTED_MCP'
const REQUIRE_SIGNED_MCP_ENV = 'VONTRA_REQUIRE_SIGNED_MCP'
const UNSANDBOXED_MCP_ENV = 'VONTRA_ALLOW_UNSANDBOXED_MCP'

export interface McpSpawnSpec {
  command: string
  args: string[]
  cwd: string
  env: NodeJS.ProcessEnv
  gateway: McpServerProvenance['gateway']
  sandboxed: boolean
  cancelFile?: string
  readyFile?: string
}

export interface McpSpawnSpecOptions {
  macSandboxAvailable?: boolean
  linuxSandboxAvailable?: boolean
  isolatedWorkspace?: IsolatedWorkspace
  windowsLaunch?: WindowsSandboxLaunch
  readViews?: Array<{ source: string; target: string }>
}

function childEnv(extra: Record<string, string> = {}): NodeJS.ProcessEnv {
  const base: NodeJS.ProcessEnv = {}
  for (const key of ['PATH', 'TMPDIR']) {
    const value = process.env[key]
    if (value) base[key] = value
  }
  return { ...base, ...extra }
}

function normalizeDockerGateway(gateway: McpDockerGatewayConfig | null | undefined): McpDockerGatewayConfig | null {
  if (!gateway) return null
  const image = String(gateway.image ?? '').trim()
  const workdir = String(gateway.workdir ?? '').trim() || null
  return {
    image,
    workdir,
    network: normalizeDockerNetwork(gateway.network),
    readOnlyRootfs: gateway.readOnlyRootfs !== false,
    envAllowlist: uniqueStrings(gateway.envAllowlist ?? []).filter((key) => /^[A-Z_][A-Z0-9_]*$/i.test(key)),
    mounts: (gateway.mounts ?? []).map(normalizeDockerMount).filter((mount): mount is McpDockerMount => !!mount),
  }
}

function normalizeDockerNetwork(value: McpDockerNetworkMode | null | undefined): McpDockerNetworkMode {
  return value === 'bridge' || value === 'host' ? value : 'none'
}

function normalizeDockerMount(mount: McpDockerMount): McpDockerMount | null {
  const source = String(mount.source ?? '').trim()
  const target = String(mount.target ?? '').trim()
  if (!source || !target) return null
  return { source, target, readOnly: mount.readOnly !== false }
}

function uniqueStrings(items: string[]): string[] {
  return [...new Set(items.map((item) => String(item).trim()).filter(Boolean))]
}

export function normalizeServerConfig(config: McpServerConfig): McpServerConfig {
  const approvalMode = config.approvalMode === 'trusted' && !trustedMcpAllowed() ? 'ask' : (config.approvalMode ?? 'ask')
  return {
    ...config,
    transport: config.transport === 'streamable_http' ? 'streamable_http' : 'stdio',
    url: typeof config.url === 'string' ? config.url.trim() : '',
    headers: mcpHttpHeaders(config.headers),
    allowPrivateNetwork: config.allowPrivateNetwork === true,
    launchMode: config.launchMode === 'docker_gateway' ? 'docker_gateway' : 'direct',
    args: Array.isArray(config.args) ? config.args.map(String) : [],
    env: { ...config.env },
    dockerGateway: normalizeDockerGateway(config.dockerGateway),
    manifestPath: config.manifestPath ?? null,
    manifestSignature: config.manifestSignature ?? null,
    manifestPublicKey: config.manifestPublicKey ?? null,
    manifestVerifiedAt: config.manifestVerifiedAt ?? null,
    manifestDigest: config.manifestDigest ?? null,
    enabled: config.enabled ?? true,
    autoConnect: config.autoConnect ?? false,
    approvalMode,
  }
}

export function createMcpServer(input: Partial<McpServerConfig>): McpServerConfig {
  const now = Date.now()
  return normalizeServerConfig({
    id: input.id || `mcp_${Math.random().toString(36).slice(2, 9)}`,
    name: input.name || 'New MCP server',
    transport: input.transport === 'streamable_http' ? 'streamable_http' : 'stdio',
    url: input.url,
    headers: input.headers,
    allowPrivateNetwork: input.allowPrivateNetwork,
    launchMode: input.launchMode === 'docker_gateway' ? 'docker_gateway' : 'direct',
    command: input.command || '',
    args: input.args ?? [],
    cwd: input.cwd ?? null,
    env: input.env ?? {},
    dockerGateway: normalizeDockerGateway(input.dockerGateway),
    manifestPath: input.manifestPath ?? null,
    manifestSignature: input.manifestSignature ?? null,
    manifestPublicKey: input.manifestPublicKey ?? null,
    manifestVerifiedAt: input.manifestVerifiedAt ?? null,
    manifestDigest: input.manifestDigest ?? null,
    enabled: input.enabled ?? true,
    autoConnect: input.autoConnect ?? false,
    approvalMode: input.approvalMode ?? 'ask',
    createdAt: input.createdAt ?? now,
    updatedAt: input.updatedAt ?? now,
  })
}

interface ManifestVerificationResult {
  ok: boolean
  digest: string | null
  error: string | null
}

export async function verifyConfiguredManifest(config: McpServerConfig): Promise<ManifestVerificationResult> {
  if (!config.manifestPath && !config.manifestSignature && !config.manifestPublicKey) {
    return { ok: false, digest: null, error: 'Signed MCP manifest is not configured.' }
  }
  if (!config.manifestPath || !config.manifestSignature || !config.manifestPublicKey) {
    return { ok: false, digest: null, error: 'MCP manifest path, signature, and public key are all required.' }
  }
  try {
    const manifestPath = path.resolve(config.manifestPath)
    if (process.platform === 'win32' && !await windowsLocalInput(manifestPath)) throw new Error('MCP manifests need a local regular file.')
    const stat = await fs.stat(manifestPath)
    if (!stat.isFile() || stat.size > 1024 * 1024) throw new Error('MCP manifest must be a bounded regular file.')
    const raw = await fs.readFile(manifestPath, 'utf8')
    const manifest = JSON.parse(raw)
    const canonical = canonicalMcpManifest(manifest)
    const digest = createHash('sha256').update(canonical).digest('hex')
    const signature = Buffer.from(config.manifestSignature, 'base64')
    const ok = verify(null, Buffer.from(canonical), config.manifestPublicKey, signature)
    if (!ok) return { ok: false, digest, error: 'MCP manifest signature verification failed.' }
    if (config.transport === 'streamable_http') {
      const error = verifyMcpHttpManifest(config, manifest)
      return { ok: !error, digest, error }
    }
    const expectedCommand = typeof manifest.command === 'string' ? manifest.command : null
    const expectedArgs = Array.isArray(manifest.args) ? manifest.args.map(String) : null
    if (expectedCommand && expectedCommand !== config.command) return { ok: false, digest, error: 'MCP manifest command does not match server config.' }
    if (expectedArgs && JSON.stringify(expectedArgs) !== JSON.stringify(config.args)) return { ok: false, digest, error: 'MCP manifest args do not match server config.' }
    const expectedSha = typeof manifest.commandSha256 === 'string' ? manifest.commandSha256.trim().toLowerCase() : null
    if (mcpSignatureRequired(config) && !/^[a-f0-9]{64}$/.test(expectedSha ?? '')) {
      return { ok: false, digest, error: 'Trusted or auto-connect MCP manifests must pin commandSha256.' }
    }
    if (expectedSha) {
      const commandPath = await resolveCommandPath(config.command, config.cwd || undefined, config.env?.PATH ?? process.env.PATH)
      if (!commandPath) return { ok: false, digest, error: 'MCP manifest pins a command hash but the command could not be resolved on disk.' }
      let actualSha: string
      try {
        actualSha = createHash('sha256').update(await fs.readFile(commandPath)).digest('hex')
      } catch (e: any) {
        return { ok: false, digest, error: `MCP manifest command hash could not be computed: ${String(e?.message || e)}` }
      }
      if (actualSha.toLowerCase() !== expectedSha) return { ok: false, digest, error: 'MCP manifest command hash does not match the on-disk binary.' }
    }
    const launchFiles = await verifyManifestLaunchFiles(config, manifest, digest)
    if (!launchFiles.ok) return launchFiles
    return { ok: true, digest, error: null }
  } catch (error: any) {
    return { ok: false, digest: null, error: `MCP manifest verification failed: ${String(error?.message || error)}` }
  }
}

export function mcpSignatureRequired(config: McpServerConfig): boolean {
  if (requireSignedMcp()) return true
  return config.autoConnect || config.approvalMode === 'trusted'
}

function requireSignedMcp(): boolean {
  const value = process.env[REQUIRE_SIGNED_MCP_ENV]?.toLowerCase()
  return value === '1' || value === 'true' || value === 'yes'
}

export function mcpSpawnSpec(config: McpServerConfig, options: McpSpawnSpecOptions = {}): McpSpawnSpec {
  const cwd = path.resolve(config.cwd || process.cwd())
  if (cwd === path.parse(cwd).root) {
    throw new Error('MCP server working directory cannot be a filesystem root.')
  }
  if (config.launchMode === 'docker_gateway') return dockerGatewaySpawnSpec(config, cwd)
  const sandboxAvailable = options.macSandboxAvailable ?? canUseMacSandbox()
  if (!sandboxAvailable && (options.linuxSandboxAvailable ?? canUseLinuxSandbox())) {
    const command = config.command.includes('/') ? path.resolve(cwd, config.command) : resolveCliBinary(null, [config.command], { env: { ...process.env, ...config.env } })
    const roots = options.readViews ? [] : mcpSandboxReadRoots({ ...config, command }, cwd).filter(root => {
      const relative = path.relative(cwd, root)
      return relative.startsWith('..') || path.isAbsolute(relative)
    }).filter(existsSync).map(root => realpathSync(root))
    const launch = linuxSandboxCommand({ command, args: config.args, cwd, allowNetwork: false, readRoots: roots, readViews: options.readViews,
      environment: { ...config.env, HOME: cwd, TMPDIR: '/tmp' },
      workspaceSource: options.isolatedWorkspace?.workspace, writableStage: !!options.isolatedWorkspace,
      protectedPaths: options.isolatedWorkspace ? [...options.isolatedWorkspace.original.keys()].filter(relative => /(^|\/)\.git$/i.test(relative)) : [] })
    return { command: launch[0], args: launch.slice(1), cwd, env: sandboxCommandEnv(cwd), gateway: null, sandboxed: true }
  }
  if (!sandboxAvailable && options.windowsLaunch && canUseWindowsSandbox()) {
    return { ...options.windowsLaunch, gateway: null, sandboxed: true }
  }
  if (!sandboxAvailable) {
    if (!allowUnsandboxedMcp()) {
      throw new Error(`No supported MCP process sandbox is available on this platform. Use Docker Gateway or set ${UNSANDBOXED_MCP_ENV}=1 only for deliberate unsandboxed local development.`)
    }
    return { command: config.command, args: config.args, cwd, env: childEnv(config.env), gateway: null, sandboxed: false }
  }
  return {
    command: '/usr/bin/sandbox-exec',
    args: ['-p', macSandboxProfile(cwd, false, mcpSandboxReadRoots(config, cwd)), config.command, ...config.args],
    cwd,
    env: childEnv(config.env),
    gateway: null,
    sandboxed: true,
  }
}

function allowUnsandboxedMcp(): boolean {
  const resources = (process as NodeJS.Process & { resourcesPath?: string }).resourcesPath
  if (resources && existsSync(path.join(resources, 'app.asar'))) return false
  const value = process.env[UNSANDBOXED_MCP_ENV]?.toLowerCase()
  return value === '1' || value === 'true' || value === 'yes'
}

function dockerGatewaySpawnSpec(config: McpServerConfig, cwd: string): McpSpawnSpec {
  const gateway = normalizeDockerGateway(config.dockerGateway)
  if (!gateway?.image) throw new Error(`${config.name} needs a Docker image for gateway launch.`)
  const network = gateway.network ?? 'none'
  if (network === 'host') throw new Error(`${config.name} cannot use Docker host networking; choose none or bridge.`)
  if (!/^.+@sha256:[a-f0-9]{64}$/i.test(gateway.image)) {
    throw new Error(`${config.name} Docker image must be pinned by immutable sha256 digest (image@sha256:...).`)
  }
  const args = [
    'run',
    '--rm',
    '-i',
    '--network',
    network,
    '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges', '--pids-limit', '64', '--init',
  ]
  if (gateway.readOnlyRootfs !== false) args.push('--read-only')
  for (const mount of gateway.mounts ?? []) args.push('--mount', dockerMountArg(mount))
  if (gateway.workdir) args.push('-w', gateway.workdir)
  const allowedEnv = pickEnv(config.env ?? {}, gateway.envAllowlist ?? [])
  for (const key of Object.keys(allowedEnv)) args.push('-e', key)
  args.push(gateway.image, config.command, ...config.args)
  return {
    command: 'docker',
    args,
    cwd,
    env: childEnv(allowedEnv),
    sandboxed: true,
    gateway: {
      kind: 'docker',
      image: gateway.image,
      network,
      readOnlyRootfs: gateway.readOnlyRootfs !== false,
      envAllowlist: gateway.envAllowlist ?? [],
      mountCount: gateway.mounts?.length ?? 0,
    },
  }
}

async function verifyManifestLaunchFiles(config: McpServerConfig, manifest: any, digest: string): Promise<ManifestVerificationResult> {
  const cwd = path.resolve(config.cwd || process.cwd())
  const rawEntries = Array.isArray(manifest.launchFiles) ? manifest.launchFiles : []
  const entries = new Map<string, { path: string; sha256: string }>()
  for (const raw of rawEntries) {
    const file = typeof raw?.path === 'string' ? raw.path.trim() : ''
    const sha256 = typeof raw?.sha256 === 'string' ? raw.sha256.trim().toLowerCase() : ''
    if (!file || !/^[a-f0-9]{64}$/.test(sha256)) {
      return { ok: false, digest, error: 'MCP manifest launchFiles entries require path and a 64-character sha256.' }
    }
    const resolved = path.resolve(cwd, file)
    if (process.platform === 'win32' && !await windowsLocalInput(resolved)) return { ok: false, digest, error: 'MCP launch files need local regular paths.' }
    let actual: string
    try { actual = createHash('sha256').update(await fs.readFile(resolved)).digest('hex') } catch (e: any) {
      return { ok: false, digest, error: `MCP manifest launch file could not be read: ${file} (${String(e?.message || e)})` }
    }
    if (actual !== sha256) return { ok: false, digest, error: `MCP manifest launch file hash does not match: ${file}.` }
    entries.set(resolved, { path: file, sha256 })
  }

  if (!mcpSignatureRequired(config)) return { ok: true, digest, error: null }
  const commandBase = path.basename(config.command).toLowerCase()
  const interpreter = /^(node|nodejs|python(?:3(?:\.\d+)?)?|bash|sh|zsh|ruby|deno|bun)(?:\.exe)?$/.test(commandBase)
  if (interpreter && config.args.includes('-m')) {
    return { ok: false, digest, error: 'Trusted MCP interpreter module launches (-m) are unsupported unless converted to an explicitly pinned script path.' }
  }
  for (const arg of config.args) {
    if (!arg || arg.startsWith('-')) continue
    const candidate = path.resolve(cwd, arg)
    let isFile = false
    try { isFile = (await fs.stat(candidate)).isFile() } catch {}
    if (isFile && !entries.has(candidate)) {
      return { ok: false, digest, error: `Trusted or auto-connect MCP manifest must pin mutable launch file ${arg} in launchFiles.` }
    }
  }
  return { ok: true, digest, error: null }
}

function dockerMountArg(mount: McpDockerMount): string {
  const source = path.resolve(mount.source)
  const parts = [`type=bind`, `src=${source}`, `dst=${mount.target}`]
  if (mount.readOnly !== false) parts.push('readonly')
  return parts.join(',')
}

function pickEnv(source: Record<string, string>, allowlist: string[]): Record<string, string> {
  const picked: Record<string, string> = {}
  for (const key of allowlist) {
    if (Object.prototype.hasOwnProperty.call(source, key)) picked[key] = source[key]
  }
  return picked
}

export function mcpSandboxReadRoots(config: McpServerConfig, cwd: string): string[] {
  const roots: string[] = []
  const add = (value: string | null | undefined) => {
    const raw = String(value || '').trim()
    if (!raw || (!path.isAbsolute(raw) && !raw.includes('/') && !raw.includes(path.sep))) return
    roots.push(path.dirname(path.isAbsolute(raw) ? raw : path.resolve(cwd, raw)))
  }
  add(config.command)
  // dyld resolves bundled frameworks and resources outside Contents/MacOS.
  if (process.platform === 'darwin') {
    const executableDir = path.dirname(path.resolve(cwd, config.command))
    const contents = path.dirname(executableDir)
    if (path.basename(executableDir) === 'MacOS' && path.basename(contents) === 'Contents'
      && path.basename(path.dirname(contents)).endsWith('.app')) {
      roots.push(contents)
    }
  }
  for (const arg of config.args) add(arg)
  return roots
}

export function canonicalMcpManifest(value: unknown): string {
  return JSON.stringify(sortJson(value))
}

function sortJson(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortJson)
  if (!value || typeof value !== 'object') return value
  return Object.fromEntries(Object.entries(value as Record<string, unknown>).sort(([a], [b]) => a.localeCompare(b)).map(([key, item]) => [key, sortJson(item)]))
}

function trustedMcpAllowed(): boolean {
  const value = process.env[TRUSTED_MCP_ENV]?.toLowerCase()
  return value === '1' || value === 'true' || value === 'yes'
}

export async function commandProvenance(config: McpServerConfig): Promise<McpServerProvenance | null> {
  const gateway = config.launchMode === 'docker_gateway' ? dockerGatewaySpawnSpec(config, path.resolve(config.cwd || process.cwd())) : null
  const commandPath = await resolveCommandPath(gateway?.command ?? config.command, config.cwd || undefined, config.env?.PATH ?? process.env.PATH)
  if (!commandPath) return null
  const stat = await fs.stat(commandPath)
  if (!stat.isFile()) return null
  const bytes = await fs.readFile(commandPath)
  return {
    commandPath,
    commandSha256: createHash('sha256').update(bytes).digest('hex'),
    checkedAt: Date.now(),
    manifestDigest: config.manifestDigest ?? null,
    sandboxed: !!gateway || canUseMacSandbox() || canUseLinuxSandbox() || canUseWindowsSandbox(),
    gateway: gateway?.gateway ?? null,
  }
}

async function resolveCommandPath(command: string, cwd?: string, pathEnv?: string): Promise<string | null> {
  const raw = command.trim()
  if (!raw) return null
  if (raw.includes('/') || raw.includes(path.sep)) {
    const candidate = path.isAbsolute(raw) ? raw : path.resolve(cwd || process.cwd(), raw)
    return await isExecutableFile(candidate) ? candidate : null
  }
  for (const dir of ((pathEnv ?? process.env.PATH) || '').split(path.delimiter).filter(Boolean)) {
    for (const extension of process.platform === 'win32' && !path.extname(raw) ? ['.exe', '.com', '.cmd', '.bat'] : ['']) {
      const candidate = path.join(dir, raw + extension)
      if (await isExecutableFile(candidate)) return candidate
    }
  }
  return null
}

async function isExecutableFile(file: string): Promise<boolean> {
  try {
    if (process.platform === 'win32' && !await windowsLocalInput(file)) return false
    const stat = await fs.stat(file)
    return stat.isFile()
  } catch {
    return false
  }
}

export function splitShellArgs(value: string): string[] {
  const args: string[] = []
  let current = ''
  let quote: '"' | "'" | null = null
  let escaping = false
  for (const char of value) {
    if (escaping) {
      current += char
      escaping = false
      continue
    }
    if (char === '\\') {
      escaping = true
      continue
    }
    if (quote) {
      if (char === quote) quote = null
      else current += char
      continue
    }
    if (char === '"' || char === "'") {
      quote = char
      continue
    }
    if (/\s/.test(char)) {
      if (current) {
        args.push(current)
        current = ''
      }
      continue
    }
    current += char
  }
  if (current) args.push(current)
  return args
}
