import assert from 'node:assert/strict'
import { ClusterWorkspaceStore, emptyClusterState } from './store'

let data: any = emptyClusterState()
const store = new ClusterWorkspaceStore({ profile: '/synthetic/profile', assertCurrent() {}, read: async () => structuredClone(data), write: async (next) => { data = structuredClone(next) } })
const preview = (id: string, expiresAt: number): any => ({ id, digest: 'a'.repeat(64), sshHostId: `ssh-${id}`, platform: 'linux', nodeAvailable: true, engineAvailable: true, steps: ['Install the per-user service.'], blockers: [], expiresAt })
const realNow = Date.now
let clock = realNow()
Date.now = () => clock

try {
  await store.savePreview(preview('applying-host', clock + 1_000), { record: 1 })
  await store.savePreview(preview('stale-host', clock + 1_000), { record: 2 })
  await store.markPreview('applying-host', 'command_aaaaaaaaaaaa', { state: 'applying' })

  // The review window lapses while setup is still running, and another host is previewed meanwhile.
  clock += 5_000
  await store.savePreview(preview('next-host', clock + 600_000), { record: 3 })
  assert.deepEqual(data.previews.map((row: any) => row.public.id).sort(), ['applying-host', 'next-host'])

  // The running setup can still record its outcome, and the expired receipt is pruned once it has one.
  await store.markPreview('applying-host', 'command_aaaaaaaaaaaa', { state: 'verified' })
  assert.equal(data.previews.find((row: any) => row.public.id === 'applying-host').state, 'verified')
  await store.savePreview(preview('last-host', clock + 600_000), { record: 4 })
  assert.deepEqual(data.previews.map((row: any) => row.public.id).sort(), ['last-host', 'next-host'])
} finally {
  Date.now = realNow
}

console.log('PASS cluster store: a new setup preview never prunes the receipt of a setup that is still applying')
