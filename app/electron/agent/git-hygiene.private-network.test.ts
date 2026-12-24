import assert from 'node:assert/strict'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { scanGitHygiene } from './git-hygiene'

// Addresses are joined from their octets so this file holds none the scan would report.
const ip = (...octets: string[]): string => octets.join('.')

const root = await mkdtemp(path.join(tmpdir(), 'hygiene-private-network-'))
try {
  const reported = [
    ip('10', '1', '2', '3'), ip('192', '168', '1', '7'), ip('172', '16', '4', '9'), ip('172', '31', '0', '1'), ip('169', '254', '10', '2'),
    // A zero-padded octet names the same host.
    ip('192', '168', '001', '7'), ip('010', '1', '2', '3'), ip('010', '001', '002', '003'), ip('172', '016', '4', '9'), ip('172', '031', '0', '1'),
  ]
  const ignored = [
    ip('8', '8', '8', '8'), ip('11', '1', '2', '3'), ip('110', '1', '2', '3'), ip('210', '1', '2', '3'), ip('1010', '1', '2', '3'),
    ip('172', '15', '0', '1'), ip('172', '32', '0', '1'), ip('172', '015', '0', '1'), ip('172', '032', '0', '1'), ip('172', '160', '1', '1'),
  ]
  const hosts = [...reported, ...ignored].map((address, index) => `host${index} = ${address}`).join('\n') + '\n'
  await writeFile(path.join(root, 'hosts.txt'), hosts, 'utf8')

  const report = await scanGitHygiene(root, '')
  const found = report.findings.filter((f) => f.kind === 'private_network' && f.source === 'working_tree' && f.file === 'hosts.txt')
  assert.deepEqual(found.map((f) => f.line).sort((a, b) => a! - b!), reported.map((_, index) => index + 1),
    'every private address is reported once, zero-padded or not, and no public one is')
  assert.ok(found.every((f) => f.severity === 'low' && !f.autoFixable), 'a private address is a low finding that the app does not rewrite')
} finally {
  await rm(root, { recursive: true, force: true })
}
