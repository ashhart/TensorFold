import { constants, promises as fs } from 'node:fs'
import path from 'node:path'
import { formatName } from './cli'
import { cachedSnapshot, isRepoId, repoCacheDir } from './paths'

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

function inside(root: string, target: string): boolean {
  const relative = path.relative(root, target)
  return relative !== '' && relative !== '..' && !relative.startsWith(`..${path.sep}`) && !path.isAbsolute(relative)
}

export async function cachedModelMetadata(hub: string, repo: string, selectedSnapshot: string | null) {
  try {
    const root = repoCacheDir(await fs.realpath(hub), repo)
    const snapshot = selectedSnapshot ?? await cachedSnapshot(path.dirname(root), repo)
    if (!snapshot || !inside(path.join(root, 'snapshots'), snapshot) || await fs.realpath(snapshot) !== snapshot) return null
    const configPath = await fs.realpath(path.join(snapshot, 'config.json'))
    if (!inside(snapshot, configPath) && !inside(path.join(root, 'blobs'), configPath)) return null
    const handle = await fs.open(configPath, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK)
    let config: Record<string, unknown>
    try {
      const stat = await handle.stat()
      if (!stat.isFile() || stat.size < 2 || stat.size > MAX_CONFIG_BYTES) return null
      const bytes = Buffer.alloc(stat.size)
      if ((await handle.read(bytes, 0, bytes.length, 0)).bytesRead !== bytes.length) return null
      config = JSON.parse(bytes.toString('utf8'))
    } finally {
      await handle.close()
    }
    if (!config || typeof config.model_type !== 'string' || !/^[A-Za-z0-9_.-]{1,100}$/.test(config.model_type)) return null
    const files = await fs.readdir(snapshot)
    if (!files.some(file => file.endsWith('.safetensors'))) return null
    return { modelType: config.model_type, format: formatName(config), drafterOnly: !!config.dflash_config }
  } catch {
    return null
  }
}
