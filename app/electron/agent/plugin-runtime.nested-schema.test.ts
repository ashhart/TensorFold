import assert from 'node:assert/strict'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import os from 'node:os'
import path from 'node:path'
import { PluginRuntime } from './plugin-runtime.ts'

// Plugin entries load with require(); an ESM test runner has none at module scope, so lend it one.
;(globalThis as any).require ??= createRequire(import.meta.url)

const dir = mkdtempSync(path.join(os.tmpdir(), 'nested-schema-plugin-'))
writeFileSync(path.join(dir, 'vontra-plugin.json'), JSON.stringify({ id: 'nested-schema', name: 'Nested Schema', version: '1.0.0', main: 'index.cjs', trustLevel: 'unknown' }))
writeFileSync(path.join(dir, 'index.cjs'), `module.exports.register = function register(ctx) {
  ctx.registerTool({ function: { name: 'lookup_order', description: 'Look up an order by id.', parameters: { type: 'object', properties: { id: { type: 'string' } }, required: ['id'] } } }, async () => 'ok')
  ctx.registerTool({ name: 'flat_tool', description: 'Flat shape.', parameters: { type: 'object', properties: { q: { type: 'string' } } } }, async () => 'ok')
}
`)
try {
  const runtime = new PluginRuntime()
  const loaded = await runtime.loadPlugin(dir)
  assert.equal(loaded.ok, true, loaded.error)
  const schemas = runtime.listToolSchemas() as any[]
  assert.deepEqual(schemas[0], {
    type: 'function',
    function: { name: 'lookup_order', description: 'Look up an order by id.', parameters: { type: 'object', properties: { id: { type: 'string' } }, required: ['id'] } },
  }, 'a nested schema without type: "function" keeps its description and parameters')
  assert.deepEqual(schemas[1], { type: 'function', function: { name: 'flat_tool', description: 'Flat shape.', parameters: { type: 'object', properties: { q: { type: 'string' } } } } })
  assert.ok(runtime.getRegisteredTool('lookup_order'))
} finally {
  rmSync(dir, { recursive: true, force: true })
}
console.log('plugin-runtime nested schema: ok')
