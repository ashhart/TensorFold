import { realpathSync } from 'node:fs'
import { spawnSync } from 'node:child_process'
import os from 'node:os'
import path from 'node:path'
import { resolveDeveloperReadRoot } from './mac-developer-directory'
import { isStandalonePackageInstallCommand } from './command-policy'

export type SandboxProfileId =
  | 'read-only'
  | 'build-test'
  | 'package-install'
  | 'browser'
  | 'network-fetch'
  | 'connector-send'
  | 'system-control'
  | 'untrusted-code'

export interface SandboxProfileDefinition {
  id: SandboxProfileId
  label: string
  allowCwdWrite: boolean
  allowNetwork: boolean
  envSecretsAllowed: boolean
  description: string
}

export const SANDBOX_PROFILES: Record<SandboxProfileId, SandboxProfileDefinition> = {
  'read-only': {
    id: 'read-only',
    label: 'Read-only',
    allowCwdWrite: false,
    allowNetwork: false,
    envSecretsAllowed: false,
    description: 'Read workspace files and system tools without workspace writes or network.',
  },
  'build-test': {
    id: 'build-test',
    label: 'Build/test',
    allowCwdWrite: true,
    allowNetwork: false,
    envSecretsAllowed: false,
    description: 'Run local builds, typechecks, tests, and git-local operations in the workspace with network denied.',
  },
  'package-install': {
    id: 'package-install',
    label: 'Package install',
    allowCwdWrite: false,
    allowNetwork: false,
    envSecretsAllowed: false,
    description: 'Evaluate package-install commands away from host project writes; network still requires separate policy.',
  },
  browser: {
    id: 'browser',
    label: 'Browser',
    allowCwdWrite: false,
    allowNetwork: true,
    envSecretsAllowed: false,
    description: 'Browser/preview automation with network allowed and no workspace writes.',
  },
  'network-fetch': {
    id: 'network-fetch',
    label: 'Network fetch',
    allowCwdWrite: false,
    allowNetwork: true,
    envSecretsAllowed: false,
    description: 'Explicit public network fetches without workspace writes.',
  },
  'connector-send': {
    id: 'connector-send',
    label: 'Connector send',
    allowCwdWrite: false,
    allowNetwork: true,
    envSecretsAllowed: false,
    description: 'Approval-gated outbound connector delivery without workspace writes.',
  },
  'system-control': {
    id: 'system-control',
    label: 'System control',
    allowCwdWrite: false,
    allowNetwork: false,
    envSecretsAllowed: false,
    description: 'System-control commands stay isolated and approval-gated; no network or workspace writes.',
  },
  'untrusted-code': {
    id: 'untrusted-code',
    label: 'Untrusted code',
    allowCwdWrite: false,
    allowNetwork: false,
    envSecretsAllowed: false,
    description: 'Untrusted code interpreter profile with no network, no workspace writes, and no inherited secrets.',
  },
}

export function sandboxProfileForCommandClass(classification: string | null | undefined): SandboxProfileId {
  switch (classification) {
    case 'git-read':
    case 'read-only':
    case 'secret-read':
      return 'read-only'
    case 'test':
    case 'build':
    case 'git-mutate':
    case 'destructive-filesystem':
    case 'shell':
    case 'compound-shell':
    case 'empty-command':
      return 'build-test'
    case 'package-install':
      return 'package-install'
    case 'network-fetch':
    case 'network-shell':
      return 'network-fetch'
    case 'system-control':
      return 'system-control'
    default:
      return 'untrusted-code'
  }
}

export function sandboxProfileAllowsNetwork(profile: SandboxProfileId, override?: boolean): boolean {
  return override ?? SANDBOX_PROFILES[profile].allowNetwork
}

// The global network toggle only applies to commands already classified as network-bearing.
export function taskSandboxNetworkOverride(profile: SandboxProfileId, enabled: boolean | undefined, command?: string): boolean | undefined {
  if (profile === 'package-install') {
    // The user's network toggle still decides; it opens network only for a standalone install command.
    return enabled === true && (command === undefined || isStandalonePackageInstallCommand(command))
  }
  if (profile === 'network-fetch') return enabled === true
  return undefined
}

export function macSandboxProfile(cwd: string, profileOrNetwork: SandboxProfileId | boolean = 'build-test', extraReadRoots: Array<string | null | undefined> = [], allowNetworkOverride?: boolean, privateTmp?: string | null): string {
  const profile = typeof profileOrNetwork === 'boolean' ? (profileOrNetwork ? 'network-fetch' : 'build-test') : profileOrNetwork
  const definition = SANDBOX_PROFILES[profile]
  const allowNetwork = allowNetworkOverride ?? definition.allowNetwork
  // With a per-run temp dir, the shared user temp dirs are neither readable nor writable (xcrun's cache excepted).
  const sharedTmp = privateTmp ? [privateTmp] : [os.tmpdir(), process.env.TMPDIR, darwinUserTempDir()]
  const readRoots = uniqueExistingPaths([
    cwd,
    '/bin',
    '/sbin',
    '/usr/bin',
    '/usr/sbin',
    '/usr/lib',
    '/usr/libexec',
    '/usr/share',
    '/System',
    '/Library',
    '/opt/homebrew',
    '/usr/local',
    // /usr/bin/git, make, clang… are xcrun shims that load from the selected developer dir.
    developerDir(),
    ...sharedTmp,
    ...extraReadRoots,
  ])
  const writeRoots = uniqueExistingPaths([
    ...(definition.allowCwdWrite ? [cwd] : []),
    ...sharedTmp,
  ])
  const xcrunCache = privateTmp ? xcrunCacheRules() : ''
  const readRules = readRoots.map((root) => `(subpath ${sbplString(root)})`).join('\n      ')
  const writeRules = writeRoots.map((root) => `(subpath ${sbplString(root)})`).join('\n      ')
  // Deny network-adjacent mach services after the broad lookup allowance, preserving runtime and compiler access.
  const machNetworkDeny = allowNetwork
    ? ''
    : `
(deny mach-lookup
      (global-name "com.apple.mDNSResponder")
      (global-name "com.apple.mDNSResponder.dnsproxy")
      (global-name "com.apple.dnssd.service")
      (global-name "com.apple.SystemConfiguration.DNSConfiguration")
      (global-name "com.apple.SystemConfiguration.PPPController")
      (global-name "com.apple.SystemConfiguration.SCNetworkReachability")
      (global-name "com.apple.SystemConfiguration.configd")
      (global-name "com.apple.network.statistics")
      (global-name "com.apple.networkd")
      (global-name "com.apple.nehelper")
      (global-name "com.apple.nesessionmanager"))`
  return `(version 1)
(deny default)
(allow process*)
(allow sysctl-read)
(allow mach-lookup)
(allow ipc-posix-shm)
(allow file-map-executable)
(allow file-read-metadata)
(allow file-read-data (literal "/"))
(allow file-read*
      ${readRules}
      (literal "/dev/null")
      (literal "/dev/random")
      (literal "/dev/urandom"))
(allow file-write*
      ${writeRules}
      (literal "/dev/null"))${xcrunCache}${definition.allowCwdWrite ? gitControlWriteDeny(cwd) : ''}${machNetworkDeny}
${allowNetwork ? '(allow network*)' : ''}`
}

// Git data a sandboxed commit or checkout writes; nothing here is read back as config, hooks or pointers.
const GIT_DATA_DIRS = ['objects', 'refs', 'logs']
const GIT_DATA_FILES = ['index', 'index.lock', 'HEAD', 'HEAD.lock', 'ORIG_HEAD', 'ORIG_HEAD.lock', 'COMMIT_EDITMSG', 'packed-refs', 'packed-refs.lock']
// Object alternates would point host git at object stores outside the workspace.
const GIT_ALTERNATES = ['objects/info/alternates', 'objects/info/http-alternates']

// Host-side git runs outside the sandbox, so every .git entry is read-only except the data paths above.
export function gitControlWriteDeny(cwd: string): string {
  let root: string
  try { root = realpathSync(path.resolve(cwd)) } catch { return '' }
  const gitDir = path.join(root, '.git')
  const allow = [
    ...GIT_DATA_DIRS.map((dir) => `(subpath ${sbplString(path.join(gitDir, dir))})`),
    ...GIT_DATA_FILES.map((file) => `(literal ${sbplString(path.join(gitDir, file))})`),
  ]
  const reDeny = GIT_ALTERNATES.map((file) => `(literal ${sbplString(path.join(gitDir, file))})`)
  // A quote would end the #"..." literal; such a root keeps the top-level rules only.
  const escaped = sbplRegexEscape(root)
  const nestedPrefix = `^${escaped}/(.+/)?\\.git/(modules/[^/]+/)*`
  const nestedDeny = root.includes('"') ? '' : `
      (regex #"^${escaped}/.+/\\.git(/.*)?$")`
  const nestedAllow = root.includes('"') ? '' : `
      (regex #"${nestedPrefix}(${GIT_DATA_DIRS.join('|')})(/.*)?$")
      (regex #"${nestedPrefix}(${GIT_DATA_FILES.map(sbplRegexEscape).join('|')})$")`
  const nestedReDeny = root.includes('"') ? '' : `
      (regex #"${nestedPrefix}objects/info/(http-)?alternates$")
      (regex #"^${escaped}/.+/\\.git$")`
  // Later SBPL rules win: deny the trees, re-allow data paths, then deny alternates and nested .git entries again.
  return `
(deny file-write*
      (subpath ${sbplString(gitDir)})${nestedDeny})
(allow file-write*
      ${allow.join('\n      ')}${nestedAllow})
(deny file-write*
      ${reDeny.join('\n      ')}${nestedReDeny})`
}

// xcrun caches its lookups in the shared user temp dir; only those cache files stay writable there.
function xcrunCacheRules(): string {
  const dirs = uniqueExistingPaths([os.tmpdir(), process.env.TMPDIR, darwinUserTempDir()]).filter((dir) => !dir.includes('"'))
  if (!dirs.length) return ''
  return `
(allow file-read* file-write*
      ${dirs.map((dir) => `(regex #"^${sbplRegexEscape(dir)}/xcrun_db[^/]*$")`).join('\n      ')})`
}

let cachedDeveloperDir: string | null | undefined
function developerDir(): string | null {
  if (cachedDeveloperDir === undefined) cachedDeveloperDir = resolveDeveloperReadRoot()
  return cachedDeveloperDir
}

// xcrun caches lookups in DARWIN_USER_TEMP_DIR even when a scrubbed launch environment omits TMPDIR.
let cachedUserTempDir: string | null | undefined
function darwinUserTempDir(): string | null {
  if (cachedUserTempDir === undefined) {
    const result = process.platform === 'darwin' ? spawnSync('/usr/bin/getconf', ['DARWIN_USER_TEMP_DIR'], { encoding: 'utf8', timeout: 2000 }) : null
    cachedUserTempDir = result?.status === 0 && result.stdout.trim() ? result.stdout.trim() : null
  }
  return cachedUserTempDir
}

function sbplRegexEscape(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

export function uniqueExistingPaths(paths: Array<string | null | undefined>): string[] {
  const out: string[] = []
  const seen = new Set<string>()
  for (const item of paths) {
    if (!item) continue
    try {
      const resolved = realpathSync(path.resolve(item))
      if (!seen.has(resolved)) {
        seen.add(resolved)
        out.push(resolved)
      }
    } catch { /* ignore missing roots */ }
  }
  return out
}

export function sbplString(value: string): string {
  return JSON.stringify(value)
}
