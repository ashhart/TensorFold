import { promises as fs } from 'node:fs'
import path from 'node:path'
import { repoCacheDir } from '../paths'

// A private hub whose refs/main names the admitted revision; its snapshot and other repos link to the real cache.
export async function pinnedBenchmarkHub(directory: string, model: string, revision: string, snapshot: string): Promise<string> {
  const source = await fs.realpath(snapshot)
  const hub = path.dirname(path.dirname(path.dirname(source)))
  if (source !== path.join(repoCacheDir(hub, model), 'snapshots', revision)) throw new Error('The admitted checkpoint is not a cached snapshot of this model.')
  const root = path.join(directory, 'hub')
  const repo = repoCacheDir(root, model)
  await fs.mkdir(path.join(repo, 'refs'), { recursive: true, mode: 0o700 })
  await fs.mkdir(path.join(repo, 'snapshots'), { mode: 0o700 })
  await fs.writeFile(path.join(repo, 'refs', 'main'), revision, { mode: 0o600 })
  await fs.symlink(source, path.join(repo, 'snapshots', revision), 'junction')
  for (const name of await fs.readdir(hub)) {
    if (name.startsWith('models--') && name !== path.basename(repo)) await fs.symlink(path.join(hub, name), path.join(root, name), 'junction')
  }
  return root
}
