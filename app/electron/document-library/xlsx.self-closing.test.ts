// Run: node electron/document-library/xlsx.self-closing.test.ts
import assert from 'node:assert/strict'
import { extractWorkbook } from './xlsx'

function zipStore(files: Array<[string, string]>): Buffer {
  return Buffer.concat(files.flatMap(([name, content]) => {
    const nameBytes = Buffer.from(name, 'utf8'), data = Buffer.from(content, 'utf8'), header = Buffer.alloc(30)
    header.writeUInt32LE(0x04034b50, 0)
    header.writeUInt16LE(20, 4)
    header.writeUInt32LE(data.length, 18)
    header.writeUInt32LE(data.length, 22)
    header.writeUInt16LE(nameBytes.length, 26)
    return [header, nameBytes, data]
  }))
}

const book = (rows: string) => zipStore([
  ['xl/workbook.xml', '<workbook><sheets><sheet name="Data" r:id="rId1"/></sheets></workbook>'],
  ['xl/_rels/workbook.xml.rels', '<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>'],
  ['xl/worksheets/sheet1.xml', `<worksheet><sheetData>${rows}</sheetData></worksheet>`],
])

const styledGap = extractWorkbook(book('<row r="1"><c r="A1"><v>1</v></c><c r="B1" s="3"/><c r="C1"><v>5</v></c></row>'), 1_000_000)
assert.equal(styledGap.content, '1\t\t5\n', 'a self-closing styled cell is empty and does not take the next cell value')
assert.equal(styledGap.sections[0].location.kind === 'table' && styledGap.sections[0].location.range, 'A1:C1')

const emptyRow = extractWorkbook(book('<row r="1"><c r="A1"><v>1</v></c></row><row r="2" ht="30" customHeight="1"/><row r="3"><c r="A3"><v>3</v></c><c r="B3"/></row>'), 1_000_000)
assert.equal(emptyRow.content, '1\n3\t\n', 'a self-closing row is skipped, and the next row keeps its own cells')
assert.deepEqual(emptyRow.sections.map(section => section.location.kind === 'table' ? section.location.range : null), ['A1:A1', 'A3:B3'])

const plain = extractWorkbook(book('<row r="1"><c r="A1" t="inlineStr"><is><t>a</t></is></c><c r="B1"><v>2</v></c></row>'), 1_000_000)
assert.equal(plain.content, 'a\t2\n')
console.log('PASS workbook extraction: self-closing cells and rows keep every cell at its own coordinate')
