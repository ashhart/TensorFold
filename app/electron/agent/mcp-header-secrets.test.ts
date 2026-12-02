import assert from 'node:assert/strict'
import type { McpServerConfig } from './types'
import { mergeMcpServerSecrets } from './settings-secrets'

const existing: McpServerConfig = {
  id: 'mcp-fixture', name: 'Fixture MCP', transport: 'streamable_http',
  url: 'https://mcp.example.com/mcp', allowPrivateNetwork: false,
  headers: { authorization: 'Bearer fixture-secret' },
  command: '', args: [], enabled: true, autoConnect: false, approvalMode: 'ask', createdAt: 1, updatedAt: 1,
}

for (const mask of ['[set]', '••••••••']) {
  const retained = mergeMcpServerSecrets({ ...existing, headers: { authorization: mask } }, existing)
  assert.equal(retained.headers?.authorization, 'Bearer fixture-secret', 'same-name masked saves retain the credential')
}

assert.throws(() => mergeMcpServerSecrets({ ...existing, headers: { 'x-authorization': '[set]' } }, existing),
  /Re-enter the MCP header value before renaming the header/, 'a same-endpoint masked rename must be refused')

const renamed = mergeMcpServerSecrets({ ...existing, headers: { 'x-authorization': 'Bearer replacement-secret' } }, existing)
assert.deepEqual(renamed.headers, { 'x-authorization': 'Bearer replacement-secret' }, 'an explicitly re-entered value can be renamed')

for (const changed of [
  { url: 'https://mcp.example.com/other' },
  { allowPrivateNetwork: true },
]) {
  assert.throws(() => mergeMcpServerSecrets({ ...existing, ...changed, headers: { authorization: '[set]' } }, existing),
    /Re-enter MCP headers after changing the endpoint or network access/, 'masked credentials remain scoped to their endpoint and network access')
}

console.log('MCP header same-name retention, masked rename refusal, explicit rename and endpoint scoping passed')
