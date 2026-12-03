import { constants, promises as fs } from 'node:fs'
import path from 'node:path'
import { formatName } from './cli'
import { isRepoId, repoCacheDir } from './paths'

const MAX_CACHED_ENTRIES = 4096
const MAX_CONFIG_BYTES = 4 * 1024 * 1024

export async function cachedModelRepos(hub: string): Promise<string[]> {
  const directory = await fs.opendir(hub).catch(() => null)
  if (!directory) return []
  const repos: string[] = []
  let entries = 0
  for await (const entry of directory) {
    if (++entries > MAX_CACHED_ENTRIES) break
    if (!entry.isDirectory() || !entry.name.startsWith('models--')) continue
    const repo = entry.name.slice('models--'.length).split('--').join('/')
    if (isRepoId(repo)) repos.push(repo)
  }
  return repos.sort()
}

async function readCacheFile(file: string, maxBytes: number): Promise<string | null> {
  const handle = await fs.open(file, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK)
  try {
    const stat = await handle.stat()
    if (!stat.isFile() || stat.size > maxBytes) return null
    const bytes = Buffer.alloc(stat.size)
    if ((await handle.read(bytes, 0, bytes.length, 0)).bytesRead !== bytes.length) return null
    return bytes.toString('utf8')
  } finally {
    await handle.close()
  }
}

// Follow the native engine's selection when another client prunes or omits refs/main.
async function unpinnedSnapshot(root: string, snapshots: string): Promise<string | null> {
  const refs = path.join(root, 'refs')
  if (await fs.realpath(refs).catch(() => null) === refs) {
    const revision = (await readCacheFile(path.join(refs, 'main'), 256).catch(() => null))?.trim()
    if (revision && /^[0-9a-fA-F]{40}$/.test(revision)) {
      const directory = path.join(snapshots, revision)
      if ((await fs.lstat(directory).catch(() => null))?.isDirectory()) return directory
    }
  }
  const entries = await fs.opendir(snapshots)
  let newest: { directory: string; mtime: number } | null = null
  let count = 0
  for await (const entry of entries) {
    if (++count > MAX_CACHED_ENTRIES) break
    if (!entry.isDirectory()) continue
    const directory = path.join(snapshots, entry.name)
    const stat = await fs.lstat(directory).catch(() => null)
    if (!stat?.isDirectory() || newest && stat.mtimeMs <= newest.mtime) continue
    if (!(await fs.lstat(path.join(directory, 'config.json')).catch(() => null))) continue
    newest = { directory, mtime: stat.mtimeMs }
  }
  return newest?.directory ?? null
}

export async function cachedModelMetadata(hub: string, repo: string, selectedSnapshot: string | null) {
  try {
    const root = repoCacheDir(await fs.realpath(hub), repo)
    const snapshots = path.join(root, 'snapshots')
    if (await fs.realpath(snapshots) !== snapshots) return null
    const snapshot = selectedSnapshot ?? await unpinnedSnapshot(root, snapshots)
    if (!snapshot || path.dirname(snapshot) !== snapshots || await fs.realpath(snapshot) !== snapshot) return null
    const configFile = path.join(snapshot, 'config.json')
    let configPath = configFile
    if ((await fs.lstat(configFile)).isSymbolicLink()) {
      const blobs = path.join(root, 'blobs')
      if (await fs.realpath(blobs) !== blobs) return null
      configPath = await fs.realpath(configFile)
      if (path.dirname(configPath) !== blobs || configPath.endsWith('.incomplete') || configPath.endsWith('.ranges')) return null
    }
    const text = await readCacheFile(configPath, MAX_CONFIG_BYTES)
    if (!text) return null
    const config = JSON.parse(text) as Record<string, unknown>
    if (!config || typeof config.model_type !== 'string' || !/^[A-Za-z0-9_.-]{1,100}$/.test(config.model_type)) return null
    const drafterOnly = Boolean(config.dflash_config)
    if (!drafterOnly && !(await fs.readdir(snapshot)).some(file => file.endsWith('.safetensors'))) return null
    return { modelType: config.model_type, format: formatName(config), drafterOnly }
  } catch {
    return null
  }
}
