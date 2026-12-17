import assert from 'node:assert/strict'
import { createClusterDiscovery, CLUSTER_BONJOUR_SERVICE, type DiscoveryCommandResult } from './discovery'

const resolved = `=;eth0;IPv6;Synthetic node;${CLUSTER_BONJOUR_SERVICE};local;node-1.local;2001:db8::1;8766;"protocol=1"`
const noDaemon: DiscoveryCommandResult = { code: 1, stdout: '', stderr: 'Failed to create client object: Daemon not running' }
let next: DiscoveryCommandResult = noDaemon
const scanner = createClusterDiscovery({ platform: 'linux', now: () => 100, run: async () => next })

await assert.rejects(scanner.scan(), /Bonjour discovery failed; start the Avahi daemon/, 'an avahi-browse that could not browse is an error, not "No matches."')

next = { code: 0, stdout: resolved, stderr: '' }
assert.deepEqual((await scanner.scan()).map(item => item.host), ['node-1.local'], 'a later scan runs again after the failure')
next = { code: 0, stdout: '', stderr: '' }
assert.deepEqual(await scanner.scan(), [], 'a browse that finished and found nothing is still an empty result')
next = { code: null, stdout: resolved, stderr: '' }
assert.equal((await scanner.scan()).length, 1, 'output read before a timeout kill is still used')

let release!: () => void
const cancelled = createClusterDiscovery({ platform: 'linux', run: async () => { await new Promise<void>(resolve => { release = resolve }); return noDaemon } })
const pending = cancelled.scan()
cancelled.cancel()
release()
assert.deepEqual(await pending, [], 'a cancelled scan still settles quietly')
console.log('PASS cluster discovery: a Linux scan whose avahi-browse exits with an error reports it instead of no matches')
