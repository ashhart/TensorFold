import assert from 'node:assert/strict'
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { streamGeminiCli } from './gemini-cli'
import type { Provider } from './types'

const dir = mkdtempSync(path.join(tmpdir(), 'tfq-gemini-utf8-'))
const bin = path.join(dir, 'gemini')
// The fake CLI writes the JSON reply in two pipe chunks that split the UTF-8 bytes of 日 (e6 97 a5) and 😀.
writeFileSync(bin, [
  '#!/bin/sh',
  'cat > /dev/null',
  "printf '{\"response\":\"\\346'",
  'sleep 0.3',
  "printf '\\227\\245本 ok \\360\\237'",
  'sleep 0.3',
  "printf '\\230\\200\"}\\n'",
].join('\n') + '\n')
chmodSync(bin, 0o755)

const provider = { id: 'gemini', name: 'Gemini', kind: 'cli', transport: 'gemini-cli', cliPath: bin } as unknown as Provider
try {
  let content = ''
  for await (const chunk of streamGeminiCli({ provider, model: 'gemini-default', messages: [{ role: 'user', content: 'hi' }], cwd: dir })) {
    if (chunk.type === 'content') content += chunk.text
  }
  assert.equal(content, '日本 ok 😀', 'characters split across stdout chunks are decoded intact')
} finally {
  rmSync(dir, { recursive: true, force: true })
}
console.log('gemini-cli decodes UTF-8 across stdout chunks: ok')
