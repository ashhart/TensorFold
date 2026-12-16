import assert from 'node:assert/strict'
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { streamCodexCli } from './codex-cli'

const dir = mkdtempSync(path.join(tmpdir(), 'tfq-codex-multi-'))

async function run(events: unknown[]): Promise<string> {
  const bin = path.join(dir, `codex-${Math.random().toString(36).slice(2)}`)
  writeFileSync(bin, `#!/bin/sh\ncat > /dev/null\ncat <<'JSON'\n${events.map((event) => JSON.stringify(event)).join('\n')}\nJSON\n`)
  chmodSync(bin, 0o755)
  let content = ''
  for await (const chunk of streamCodexCli({ provider: { cliPath: bin } as any, model: 'codex-cli-default', messages: [{ role: 'user', content: 'Fix it' }] as any })) {
    if (chunk.type === 'content') content += chunk.text
  }
  return content
}

try {
  const preambled = await run([
    { type: 'turn.started' },
    { type: 'item.completed', item: { id: 'item_0', type: 'agent_message', text: 'I will inspect the config first.' } },
    { type: 'item.started', item: { id: 'item_1', type: 'command_execution', command: 'cat app.json' } },
    { type: 'item.completed', item: { id: 'item_1', type: 'command_execution', command: 'cat app.json', exit_code: 0 } },
    { type: 'item.completed', item: { id: 'item_2', type: 'agent_message', text: 'The port is 8080.\nACTION: FINAL Port found.' } },
    { type: 'turn.completed' },
  ])
  assert.equal(preambled, 'I will inspect the config first.\n\nThe port is 8080.\nACTION: FINAL Port found.', 'the final answer after a preamble is kept')

  const streamed = await run([
    { type: 'response.output_text.delta', delta: 'The answer ' },
    { type: 'response.output_text.delta', delta: 'is 4.' },
    { type: 'item.completed', item: { id: 'item_0', type: 'agent_message', text: 'The answer is 4.' } },
    { type: 'turn.completed' },
  ])
  assert.equal(streamed, 'The answer is 4.', 'a completed message already streamed as deltas is not repeated')

  const twoStreamed = await run([
    { type: 'response.output_text.delta', delta: 'Checking.' },
    { type: 'item.completed', item: { id: 'item_0', type: 'agent_message', text: 'Checking.' } },
    { type: 'response.output_text.delta', delta: 'Done.' },
    { type: 'item.completed', item: { id: 'item_1', type: 'agent_message', text: 'Done.' } },
  ])
  assert.equal(twoStreamed, 'Checking.\n\nDone.')
  console.log('PASS codex exec keeps every agent message, not only the first one')
} finally {
  rmSync(dir, { recursive: true, force: true })
}
