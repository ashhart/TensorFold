import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import type { Settings } from '../../../agent/types'
import type { BackupHostState } from './repository'
import { registerWorkspaceBackupRuntime } from './runtime'

const base = await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(), 'tensorfold-backup-listener-')))
let root = path.join(base, 'profile-a')
for (const profile of ['profile-a', 'profile-b']) await fs.mkdir(path.join(base, profile), { mode: 0o700 })
const files = new Map<string, string>()
let state: BackupHostState = { settings: { theme: 'dark', agentPresets: [] } as unknown as Settings, threads: [], projects: [] }
const destroyed: Array<() => void> = []
const event = { sender: { once: (name: 'destroyed', callback: () => void) => { assert.equal(name, 'destroyed'); destroyed.push(callback) } } }
const handlers = new Map<string, (event: any, ...args: any[]) => any>()

try {
  registerWorkspaceBackupRuntime({
    profileRoot: () => root, getState: () => state, setState: (next) => { state = next }, persist: async () => {},
    readProtectedJson: async <T>(file: string, fallback: T) => files.has(file) ? JSON.parse(files.get(file)!) as T : fallback,
    writeProtectedJson: async (file, value) => { files.set(file, JSON.stringify(value)) },
    handle: (channel, listener) => handlers.set(channel, listener), authorize: () => {}, assertIdle: () => {},
    acquireLease: async () => ({ release: () => {} }), flushDrafts: async () => {}, pauseDraftWrites: async () => {}, resumeDraftWrites: () => {},
    chooseOpen: async () => null, chooseSave: async () => path.join(base, 'synthetic.tfbackup'), publishRestored: () => {},
  })
  const invoke = (channel: string, ...args: unknown[]) => handlers.get(`workspace-backup:${channel}`)!(event, ...args)

  for (let cycle = 0; cycle < 3; cycle++) {
    await invoke('preview-export', { settings: true })
    await invoke('cancel')
  }
  assert.equal(destroyed.length, 1, 'cancelled sessions do not each leave a destroyed listener on the window')

  await invoke('preview-export', { settings: true })
  root = path.join(base, 'profile-b')
  const current = await invoke('preview-export', { settings: true })
  assert.equal(destroyed.length, 1, 'a profile change replaces the session without another destroyed listener')

  destroyed[0]()
  await assert.rejects(invoke('export', { approvalId: current.approvalId, password: 'synthetic password' }), /preview|approval|expired|unavailable/i,
    'closing the window disposes the session that is current at that time')

  console.log('PASS workspace-backup runtime: one destroyed listener per window tears down whichever session is current')
} finally {
  await fs.rm(base, { recursive: true, force: true })
}
