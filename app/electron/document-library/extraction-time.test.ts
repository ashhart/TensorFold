import assert from 'node:assert/strict'
import { readSupportedDocument } from '../agent/document-parser'
import { extractWorkbook } from './xlsx'

const LIMIT = 1_000_000
const BUDGET_MS = 2_000

function zipStore(files: Array<[string, string]>): Buffer {
  const chunks: Buffer[] = []
  for (const [name, content] of files) {
    const nameBytes = Buffer.from(name, 'utf8'), data = Buffer.from(content, 'utf8'), header = Buffer.alloc(30)
    header.writeUInt32LE(0x04034b50, 0)
    header.writeUInt16LE(20, 4)
    header.writeUInt32LE(data.length, 18)
    header.writeUInt32LE(data.length, 22)
    header.writeUInt16LE(nameBytes.length, 26)
    chunks.push(header, nameBytes, data)
  }
  return Buffer.concat(chunks)
}

const WORKBOOK = '<workbook><sheets><sheet name="Data" r:id="rId1"/></sheets></workbook>'
const RELATIONSHIPS = '<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>'
const SHEET = '<worksheet><sheetData><row r="1"><c r="A1"><v>1</v></c></row></sheetData></worksheet>'

function book(parts: { workbook?: string; relationships?: string; sheet?: string; shared?: string }): Buffer {
  const files: Array<[string, string]> = [
    ['xl/workbook.xml', parts.workbook ?? WORKBOOK],
    ['xl/_rels/workbook.xml.rels', parts.relationships ?? RELATIONSHIPS],
    ['xl/worksheets/sheet1.xml', parts.sheet ?? SHEET],
  ]
  if (parts.shared) files.push(['xl/sharedStrings.xml', parts.shared])
  return zipStore(files)
}

function pdf(body: string): Buffer {
  return Buffer.from(`%PDF-1.4\n${body}\n%%EOF`, 'latin1')
}

function pdfStream(content: string): Buffer {
  return pdf(`1 0 obj << /Length ${content.length} >>\nstream\n${content}\nendstream\nendobj`)
}

const cell = (body: string, attrs = '') => `<worksheet><sheetData><row r="1"><c r="A1"${attrs}>${body}</c></row></sheetData></worksheet>`
const noSheets = /sheet relationships are unavailable/

// Each case is markup that never closes what it opens, sized near the default one-megabyte document limit.
const workbooks: Array<[string, Buffer, RegExp | null]> = [
  ['rows that never close', book({ sheet: '<row>'.repeat(180_000) }), null],
  ['cells that never close', book({ sheet: `<row r="1">${'<c>'.repeat(280_000)}</row>` }), null],
  ['shared strings that never close', book({ shared: '<si>'.repeat(200_000) }), null],
  ['shared string runs that never close', book({ shared: `<si>${'<t>'.repeat(200_000)}</si>` }), null],
  ['inline text that never closes', book({ sheet: cell('<t>'.repeat(200_000), ' t="inlineStr"') }), null],
  ['cell values that never close', book({ sheet: cell('<v>'.repeat(200_000)) }), null],
  ['a sheet tag with no end', book({ workbook: '<sheet '.repeat(2_000) + ' '.repeat(20_000) }), noSheets],
  ['a relationship tag with no end', book({ relationships: '<Relationship '.repeat(2_000) + ' '.repeat(20_000) }), noSheets],
  ['sheets that share one worksheet part', book({ workbook: '<sheet r:id="rId1"/>'.repeat(20_000), sheet: '<row r="1"></row>'.repeat(20_000) }), noSheets],
]

const documents: Array<[string, string, Buffer]> = [
  ['a text array that never closes', 'case.pdf', pdfStream(`BT [${' '.repeat(64)} ET`)],
  ['text arrays that never close', 'case.pdf', pdfStream(`BT ${'['.repeat(300_000)} ET`)],
  ['array closers with no operator', 'case.pdf', pdfStream(`BT [${`]${' '.repeat(63)}`.repeat(8_000)} ET`)],
  ['text objects that never end', 'case.pdf', pdfStream('BT '.repeat(200_000))],
  ['literal strings that never close', 'case.pdf', pdfStream(`BT ${'('.repeat(300_000)} ET`)],
  ['nested literal strings with no operator', 'case.pdf', pdfStream(`BT ${'('.repeat(300_000)})${' '.repeat(300_000)} ET`)],
  ['dictionary openers with no stream', 'case.pdf', pdf('<<'.repeat(400_000))],
  ['stream markers before a late dictionary', 'case.pdf', pdf(`${'>>stream\n'.repeat(100_000)}<<`)],
  ['a filter name before a whitespace run', 'case.pdf', pdf(`<< /Filter${' '.repeat(3_900)}>>\nstream\nx\nendstream\n`.repeat(200))],
  ['a flattened workbook sheet tag with no end', 'case.xlsx', book({ workbook: '<sheet '.repeat(120_000) })],
  ['a flattened workbook with rows that never close', 'case.xlsx', book({ sheet: '<row>'.repeat(180_000) })],
]

async function withinBudget(name: string, run: () => unknown): Promise<unknown> {
  const started = performance.now()
  let failure: unknown = null
  try { await run() } catch (error) { failure = error }
  const elapsed = performance.now() - started
  assert.ok(elapsed < BUDGET_MS, `${name}: extraction took ${Math.round(elapsed)} ms`)
  return failure
}

async function main() {
  const cases: Array<[string, () => Promise<void>]> = [
    ...workbooks.map(([name, bytes, refusal]): [string, () => Promise<void>] => [name, async () => {
      const failure = await withinBudget(name, () => extractWorkbook(bytes, LIMIT))
      if (refusal) assert.match(String((failure as Error | null)?.message), refusal, name)
      else assert.equal(failure, null, `${name}: an unclosed element is skipped, not refused`)
    }]),
    ...documents.map(([name, file, bytes]): [string, () => Promise<void>] => [name, async () => {
      await withinBudget(name, () => readSupportedDocument(file, LIMIT, bytes))
    }]),
  ]
  for (const [, run] of cases) await run()
  console.log(`PASS document extraction time: ${cases.length} unterminated workbook and PDF shapes finish within ${BUDGET_MS} ms each`)
}
main().catch(error => { console.error(error); process.exitCode = 1 })
