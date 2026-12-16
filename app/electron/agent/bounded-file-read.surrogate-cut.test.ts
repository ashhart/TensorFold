import assert from 'node:assert/strict'
import { readOpenedTextFile, withFileReadBudget, type OpenedTextFile, type WorkspaceTextRange } from './bounded-file-read.ts'

function memoryFile(text: string): OpenedTextFile {
  const bytes = Buffer.from(text, 'utf8')
  return {
    stat: async () => ({ isFile: true, size: bytes.length }),
    read: async (buffer, length, position) => bytes.copy(buffer, 0, position, Math.min(bytes.length, position + length)),
    close: async () => {},
  }
}

async function firstLine(text: string, maxChars: number): Promise<WorkspaceTextRange> {
  const range = { offset: 1, limit: 5, maxChars }
  return await withFileReadBudget({}, (budget) => readOpenedTextFile(memoryFile(text), budget, range)) as WorkspaceTextRange
}

// The 6-unit line prefix leaves 4 units: the cut would fall between the two halves of the emoji.
const cut = await firstLine('abc\u{1F600}def\nnext\n', 10)
assert.equal(cut.text, '    1\tabc')
assert.equal(cut.longLine, true)
assert.equal(cut.bounded, true)
const whole = await firstLine('abc\u{1F600}def\nnext\n', 11)
assert.equal(whole.text, '    1\tabc\u{1F600}')
console.log('bounded-file-read: a long first line is never cut inside a surrogate pair')
