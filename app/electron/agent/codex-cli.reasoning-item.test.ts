import assert from 'node:assert/strict'
import { chmodSync, mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { streamCodexCli } from './codex-cli'

const events = [
  { type: 'thread.started', thread_id: 't1' },
  { type: 'turn.started' },
  { type: 'item.started', item: { id: 'item_0', type: 'reasoning', text: '' } },
  { type: 'item.completed', item: { id: 'item_0', type: 'reasoning', text: '**Planning the answer**' } },
  { type: 'item.completed', item: { id: 'item_1', type: 'agent_message', text: 'The answer is 4.' } },
  { type: 'turn.completed', usage: { input_tokens: 10, output_tokens: 5 } },
]
const dir = mkdtempSync(path.join(tmpdir(), 'codex-reasoning-'))
const bin = path.join(dir, 'codex')
writeFileSync(bin, `#!/bin/sh\ncat > /dev/null\ncat <<'JSON'\n${events.map((event) => JSON.stringify(event)).join('\n')}\nJSON\n`)
chmodSync(bin, 0o755)

let content = ''
let reasoning = ''
for await (const chunk of streamCodexCli({
  provider: { cliPath: bin } as any,
  model: 'codex-cli-default',
  messages: [{ role: 'user', content: 'What is 2 + 2?' }] as any,
})) {
  if (chunk.type === 'content') content += chunk.text
  else reasoning += chunk.text
}
assert.equal(content, 'The answer is 4.')
assert.doesNotMatch(content, /Planning/)
assert.match(reasoning, /reasoning/)
console.log('codex-cli reasoning item: ok')
