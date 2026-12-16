import assert from 'node:assert/strict'
import { chmodSync, mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { streamCodexCli } from './codex-cli'

const events = [
  { type: 'thread.started', thread_id: 't1' },
  { type: 'item.completed', item: { id: 'item_1', type: 'agent_message', text: 'Step one of the plan' } },
]
const dir = mkdtempSync(path.join(tmpdir(), 'codex-signal-'))

function fakeCodex(name: string, tail: string): string {
  const bin = path.join(dir, name)
  writeFileSync(bin, `#!/bin/sh\ncat > /dev/null\ncat <<'JSON'\n${events.map((e) => JSON.stringify(e)).join('\n')}\nJSON\n${tail}\n`)
  chmodSync(bin, 0o755)
  return bin
}

async function run(bin: string): Promise<{ content: string; error: string }> {
  let content = ''
  try {
    const messages = [{ role: 'user', content: 'Plan the change' }] as any
    for await (const chunk of streamCodexCli({ provider: { cliPath: bin } as any, model: 'codex-cli-default', messages })) {
      if (chunk.type === 'content') content += chunk.text
    }
  } catch (error) {
    return { content, error: (error as Error).message }
  }
  return { content, error: '' }
}

const killed = await run(fakeCodex('killed', 'kill -KILL $$'))
assert.equal(killed.content, 'Step one of the plan')
assert.equal(killed.error, 'Codex CLI was stopped by SIGKILL')
assert.deepEqual(await run(fakeCodex('clean', 'exit 0')), { content: 'Step one of the plan', error: '' })
assert.equal((await run(fakeCodex('failed', 'exit 3'))).error, 'Codex CLI exited with code 3')
console.log('codex-cli: a CLI killed by a signal is an error, not a finished answer')
