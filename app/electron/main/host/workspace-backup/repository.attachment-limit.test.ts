// Run: node electron/main/host/workspace-backup/repository.attachment-limit.test.ts
import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import type { Settings, Thread } from '../../../agent/types'
import { buildBackupArchive, encodeArchive, parseArchive } from '../../../workspace-backup/archive'
import { createWorkspaceBackupRepository, type BackupHostState } from './repository'

const roots: string[] = []
async function host(threads: Thread[]) {
  const root = await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(), 'tensorfold-backup-limit-')))
  roots.push(root)
  let state: BackupHostState = { settings: { theme: 'dark', agentPresets: [] } as unknown as Settings, threads, projects: [] }
  const repository = createWorkspaceBackupRepository({
    profileRoot: () => root, getState: () => state, setState: (next) => { state = next }, persist: async () => {}, validateOwner: () => {},
    readProtectedJson: async <T>(file: string, fallback: T) => {
      const text = await fs.readFile(file, 'utf8').catch((error: NodeJS.ErrnoException) => { if (error.code === 'ENOENT') return null; throw error })
      return text === null ? fallback : JSON.parse(text) as T
    },
    writeProtectedJson: async (file, value) => { await fs.mkdir(path.dirname(file), { recursive: true }); await fs.writeFile(file, JSON.stringify(value)) },
  })
  return { repository, state: () => state }
}
const chat = (id: string, fills: number[]): Thread => ({
  id, title: `Synthetic ${id}`, kind: 'chat', cwd: '', providerId: null, model: null, createdAt: 1, updatedAt: 2, status: 'idle', apiMessages: [],
  timeline: [{ id: 'user', kind: 'user', text: 'Synthetic prompt', attachments: fills.map(fill => ({
    id: `image-${fill}`, kind: 'image', name: 'Synthetic.png', mime: 'image/png', dataUrl: `data:image/png;base64,${Buffer.alloc(9 * 1024 * 1024, fill).toString('base64')}`,
  })) }],
} as unknown as Thread)
async function plan(thread: Thread, expectedRevision: string) {
  const source = await host([thread])
  const archive = buildBackupArchive(await source.repository.snapshot(), { settings: false, conversationIds: [thread.id], drafts: false, attachments: true }, 1)
  const parsed = parseArchive(encodeArchive(archive))
  return { mode: 'merge' as const, expectedRevision, sourceDigest: 'b'.repeat(64), data: parsed.archive.data, blobs: parsed.blobs, selection: parsed.archive.selection }
}

try {
  const target = await host([])
  const first = await plan(chat('first', [1, 2]), (await target.repository.snapshot()).revision)
  const firstStage = await target.repository.stage(first)
  await target.repository.commit(firstStage, first.expectedRevision)
  await target.repository.discard(firstStage)
  assert.equal((await target.repository.snapshot()).blobs.size, 2, 'a restore within the limit keeps its managed attachments')

  const second = await plan(chat('second', [3, 4]), (await target.repository.snapshot()).revision)
  await assert.rejects(async () => {
    const stage = await target.repository.stage(second)
    await target.repository.commit(stage, second.expectedRevision)
    await target.repository.discard(stage)
  }, /managed attachment storage limit/, 'a merge past the managed attachment limit is refused')
  assert.deepEqual(target.state().threads.map(thread => thread.id), ['first'], 'the refused restore leaves the workspace unchanged')
  const after = await target.repository.snapshot()
  assert.equal(after.blobs.size, 2, 'later backup snapshots still read the managed attachments')
  const staging = await fs.readdir(path.join(roots[0], 'state', 'workspace-restore-staging'))
  assert.deepEqual(staging, [], 'no staging checkpoint is left behind')
} finally {
  for (const root of roots) await fs.rm(root, { recursive: true, force: true })
}
console.log('PASS workspace backup: a merge restore cannot write a managed attachment store its reader refuses')
