import assert from 'node:assert/strict'
import { createClusterDiscovery, parseAvahiCandidates, CLUSTER_BONJOUR_SERVICE } from './discovery'

// One resolved service as avahi-browse --parsable prints it on a given interface and IP protocol.
const resolved = (iface: string, protocol: 'IPv4' | 'IPv6', node: number, address: string) =>
  `=;${iface};${protocol};Synthetic node ${node};${CLUSTER_BONJOUR_SERVICE};local;node-${node}.local;${address};8766;"protocol=1"`
const lines = (nodes: number, interfaces: string[]) => Array.from({ length: nodes }, (_, node) => interfaces.flatMap(iface => [
  resolved(iface, 'IPv4', node, `203.0.113.${node + 1}`),
  resolved(iface, 'IPv6', node, `2001:db8::${node + 1}`),
])).flat().join('\n')

const dualStack = parseAvahiCandidates(lines(20, ['eth0']), 0)
assert.equal(dualStack.length, 20, 'twenty dual-stack nodes are twenty candidates, not 32 lines collapsed later')
assert.equal(new Set(dualStack.map(item => item.id)).size, 20)
assert.deepEqual(dualStack.map(item => item.host), Array.from({ length: 20 }, (_, node) => `node-${node}.local`))

const twoInterfaces = parseAvahiCandidates(lines(40, ['eth0', 'wlan0']), 0)
assert.equal(twoInterfaces.length, 32, 'the cap still bounds distinct machines')
assert.equal(new Set(twoInterfaces.map(item => item.id)).size, 32)

const scanner = createClusterDiscovery({ platform: 'linux', now: () => 100, run: async () => ({ code: 0, stdout: lines(12, ['eth0', 'wlan0']), stderr: '' }) })
assert.equal((await scanner.scan()).length, 12, 'a Linux scan over two interfaces lists every node once')

console.log('PASS cluster discovery: avahi lines for the same node on several interfaces or IP protocols count once toward the cap')
