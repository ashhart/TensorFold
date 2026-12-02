import assert from 'node:assert/strict'
import { generateKeyPairSync, sign } from 'node:crypto'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { canonicalMcpManifest, createMcpServer, McpHost, verifyConfiguredManifest } from './mcp-client'
import { mcpHttpManifestIdentity } from './mcp-http-config'

async function main() {
  const profile = await fs.mkdtemp(path.join(os.tmpdir(), 'tf-mcp-http-secrets-'))
  const previous = process.env.VONTRA_HOME
  process.env.VONTRA_HOME = profile
  const { saveMcpServers, loadMcpServers, vontraPath, readProtectedJson } = await import('../store')
  const config = createMcpServer({ id: 'fixture', transport: 'streamable_http', url: 'https://mcp.example.com/mcp',
    headers: { Authorization: 'Bearer SYNTHETIC-HTTP-SECRET', 'X-Tenant': 'SYNTHETIC-TENANT' } })
  const host = new McpHost()
  try {
    await saveMcpServers([config])
    const disk = await fs.readFile(vontraPath('state', 'mcp-servers.json'), 'utf8')
    assert.match(disk, /safe-json:v1:/)
    assert.ok(!disk.includes('SYNTHETIC-HTTP-SECRET') && !disk.includes('SYNTHETIC-TENANT'))
    const protectedData = await readProtectedJson<any[]>(vontraPath('state', 'mcp-servers.json'), [])
    assert.ok(!JSON.stringify(protectedData).includes('SYNTHETIC-HTTP-SECRET'), 'headers also receive field encryption')
    const reloaded = await loadMcpServers()
    assert.deepEqual(reloaded[0].headers, config.headers)
    host.setConfigs(reloaded)
    assert.ok(!JSON.stringify(host.snapshot()).includes('SYNTHETIC-'))

    const manifest = { schemaVersion: 1, ...mcpHttpManifestIdentity(config) }
    assert.ok(!JSON.stringify(manifest).includes('SYNTHETIC-'), 'signed identity stores a header digest')
    const { publicKey, privateKey } = generateKeyPairSync('ed25519')
    const manifestPath = path.join(profile, 'manifest.json')
    await fs.writeFile(manifestPath, JSON.stringify(manifest))
    const signed = { ...config, autoConnect: true, manifestPath,
      manifestSignature: sign(null, Buffer.from(canonicalMcpManifest(manifest)), privateKey).toString('base64'),
      manifestPublicKey: publicKey.export({ type: 'spki', format: 'pem' }).toString() }
    assert.equal((await verifyConfiguredManifest(signed)).ok, true)
    for (const changed of [
      { ...signed, url: 'https://other.example.com/mcp' },
      { ...signed, allowPrivateNetwork: true },
      { ...signed, headers: { authorization: 'Bearer changed' } },
    ]) assert.equal((await verifyConfiguredManifest(changed)).ok, false, 'signed HTTP identity binds destination, scope and credentials')
    await fs.writeFile(manifestPath, JSON.stringify({ ...manifest, allowPrivateNetwork: true }))
    assert.equal((await verifyConfiguredManifest(signed)).ok, false, 'manifest tampering invalidates its signature')

    const { mergeMcpServerSecrets, SECRET_MASK } = await import('./security')
    const saved = { ...config, headers: { Authorization: 'Bearer SYNTHETIC-HTTP-SECRET' } }
    const moved = { ...saved, url: 'https://other.example.com/mcp', headers: { Authorization: SECRET_MASK } }
    assert.throws(() => mergeMcpServerSecrets(moved, saved), /Re-enter MCP headers/,
      'a masked header cannot be carried to a new endpoint')
    assert.deepEqual(mergeMcpServerSecrets({ ...saved, headers: { Authorization: SECRET_MASK } }, saved).headers, saved.headers,
      'an unchanged endpoint keeps them')
    const named = mergeMcpServerSecrets({ ...saved, headers: { AUTHORIZATION: SECRET_MASK } }, saved)
    assert.deepEqual(named.headers, { AUTHORIZATION: 'Bearer SYNTHETIC-HTTP-SECRET' }, 'saved headers: own keys, any case')
    assert.throws(() => mergeMcpServerSecrets({ ...saved, headers: { constructor: SECRET_MASK } }, saved), /Re-enter the MCP header value/,
      'a masked header with no saved value is refused, never read from the object prototype')

    const { writeProtectedJson, SECRET_PREFIX } = await import('../store')
    const unreadable = SECRET_PREFIX + 'SYNTHETIC-not-decryptable-here'
    await writeProtectedJson(vontraPath('state', 'mcp-servers.json'), [{ ...config, headers: { Authorization: unreadable } }])
    const kept = await loadMcpServers()
    assert.equal(kept[0].headers?.Authorization, '')
    await saveMcpServers(kept)
    let stored = await readProtectedJson<any[]>(vontraPath('state', 'mcp-servers.json'), [])
    assert.equal(stored[0].headers.Authorization, unreadable, 'an unchanged endpoint keeps ciphertext it cannot read')
    await saveMcpServers([{ ...kept[0], url: 'https://other.example.com/mcp' }])
    stored = await readProtectedJson<any[]>(vontraPath('state', 'mcp-servers.json'), [])
    assert.notEqual(stored[0].headers.Authorization, unreadable, 'unreadable ciphertext never moves to another endpoint')
    console.log('MCP HTTP encrypted persistence, redaction and signed endpoint/header binding passed')
  } finally {
    await host.shutdown()
    if (previous === undefined) delete process.env.VONTRA_HOME; else process.env.VONTRA_HOME = previous
    await fs.rm(profile, { recursive: true, force: true })
  }
}
main().catch((error) => { console.error(error); process.exitCode = 1 })
