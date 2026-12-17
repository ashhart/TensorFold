import assert from 'node:assert/strict'
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { streamPiCli } from './pi-cli.ts'
import type { Provider } from './types'

// A fake pi that answers the prompt with one text delta whose UTF-8 bytes arrive in two stdout writes.
const dir = mkdtempSync(path.join(tmpdir(), 'pi-utf8-split-'))
const bin = path.join(dir, 'pi')
writeFileSync(bin, `#!${process.execPath}
process.stdin.on('data', (d) => {
  if (!String(d).includes('"prompt"')) return
  const line = Buffer.from(JSON.stringify({ type: 'message_update', assistantMessageEvent: { type: 'text_delta', delta: 'café 日本' } }) + '\\n')
  const cut = line.indexOf(Buffer.from('本')) + 1
  process.stdout.write(line.subarray(0, cut))
  setTimeout(() => { process.stdout.write(line.subarray(cut)); process.stdout.write('{"type":"agent_end","messages":[]}\\n') }, 50)
})
process.stdin.on('end', () => process.exit(0))
`)
chmodSync(bin, 0o755)
const provider = { id: 'pi', name: 'Pi', kind: 'cloud', baseUrl: '', apiKey: '', models: [], transport: 'pi-cli', cliPath: bin } as Provider

try {
  let text = ''
  const messages = [{ role: 'user', content: 'hi' }] as any
  for await (const chunk of streamPiCli({ provider, model: 'pi-default', messages, newSessionId: () => 's1' })) {
    if (chunk.type === 'content') text += chunk.text
  }
  assert.equal(text, 'café 日本')
} finally {
  rmSync(dir, { recursive: true, force: true })
}
console.log('pi-cli: a character split across stdout chunks is decoded whole')
