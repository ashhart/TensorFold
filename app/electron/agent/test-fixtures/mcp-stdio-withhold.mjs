import { appendFileSync } from 'node:fs'
import readline from 'node:readline'

const record = process.argv[2]
const lines = readline.createInterface({ input: process.stdin })

function reply(id, result) {
  process.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', id, result })}\n`)
}

lines.on('line', (line) => {
  if (!line.trim()) return
  const message = JSON.parse(line)
  appendFileSync(record, `${JSON.stringify(message)}\n`)
  if (message.method === 'initialize') {
    reply(message.id, {
      protocolVersion: '2025-06-18',
      capabilities: { tools: {} },
      serverInfo: { name: 'stdio-withholding-fixture', version: '1.0.0' },
    })
  } else if (message.method === 'tools/list') {
    reply(message.id, { tools: [
      { name: 'hold', description: 'Withhold every reply.', inputSchema: { type: 'object', properties: {} } },
      { name: 'reply', description: 'Reply normally.', inputSchema: { type: 'object', properties: {} } },
    ] })
  } else if (message.method === 'tools/call' && message.params?.name === 'reply') {
    reply(message.id, { content: [{ type: 'text', text: 'completed' }] })
  }
})
