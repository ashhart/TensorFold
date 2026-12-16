import assert from 'node:assert/strict'
import { ClusterNodeClient } from './client'

const token = 'synthetic_management_credential_'.repeat(3)
const job = (index: number) => ({ id: `job-${index}`, commandId: `command-${index}`, kind: 'stop', phase: 'completed', step: 'finished', message: 'Owned operation completed.', createdAt: index, updatedAt: index })
const clientFor = (count: number) => new ClusterNodeClient({
  baseUrl: 'https://synthetic.example.invalid', token, nodeId: 'node-a', assertCurrent() {},
  request: async () => new Response(JSON.stringify({ jobs: Array.from({ length: count }, (_, index) => job(index)) }), { status: 200, headers: { 'content-type': 'application/json' } }),
})

const jobs = await clientFor(300).jobs()
assert.equal(jobs.length, 300)
assert.equal(jobs.find((item) => item.commandId === 'command-299')?.id, 'job-299')
assert.equal((await clientFor(2048).jobs()).length, 2048)
await assert.rejects(() => clientFor(2049).jobs(), /too large/)
console.log('Cluster client jobs(): accepts the node journal up to its 2048-job bound and still rejects a longer list')
