import assert from 'node:assert/strict'
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { streamClaudeCli, type ClaudeCliChunk } from './claude-cli'
import type { Provider } from './types'

const dir = mkdtempSync(path.join(tmpdir(), 'claude-signal-'))
const bin = path.join(dir, 'claude')
writeFileSync(bin, `#!/bin/sh
cat > /dev/null
echo '{"type":"stream_event","event":{"type":"content_block_delta","delta":{"type":"text_delta","text":"partial"}}}'
kill -9 $$
`)
chmodSync(bin, 0o755)
const provider = { id: 'claude', name: 'Claude', kind: 'cloud', baseUrl: '', apiKey: '', models: [], transport: 'claude-cli', cliPath: bin } as unknown as Provider

async function run(consumerDelayMs: number): Promise<ClaudeCliChunk[]> {
  const chunks: ClaudeCliChunk[] = []
  for await (const chunk of streamClaudeCli({ provider, model: 'claude-code-default', messages: [{ role: 'user', content: 'hi' }] as any })) {
    chunks.push(chunk)
    await new Promise((resolve) => setTimeout(resolve, consumerDelayMs))
  }
  return chunks
}

function within<T>(work: Promise<T>, ms: number): Promise<T> {
  let timer: NodeJS.Timeout | undefined
  const timeout = new Promise<never>((_, reject) => { timer = setTimeout(() => reject(new Error('run did not settle')), ms) })
  return Promise.race([work, timeout]).finally(() => clearTimeout(timer))
}

try {
  for (const delay of [0, 200]) {
    await assert.rejects(within(run(delay), 5_000), /exited with code 1: terminated by SIGKILL/,
      `a CLI killed by a signal fails the run instead of hanging or passing (consumer delay ${delay} ms)`)
  }
} finally {
  rmSync(dir, { recursive: true, force: true })
}
console.log('claude-cli signal exit: ok')
