import assert from 'node:assert/strict'
import { extractWorkbook } from '../document-library/xlsx'
import { readSupportedDocument } from './document-parser'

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
  ['xl/sharedStrings.xml', '<sst><si><t>total</t></si></sst>'],
  ['xl/worksheets/sheet1.xml', `<worksheet><sheetData>${rows}</sheetData></worksheet>`],
])
const read = (rows: string) => readSupportedDocument('/data/book.xlsx', 1_000_000, book(rows))

assert.equal(await read('<row r="1"><c r="A1"><v>1</v></c><c r="B1" s="3"/><c r="C1" t="s"><v>0</v></c></row>'), '1\t\ttotal',
  'a self-closing styled cell is empty and the next cell keeps its own value and type')
assert.equal(await read('<row r="1"><c r="A1"><v>1</v></c></row><row r="2" ht="30" customHeight="1"/><row r="3"><c r="A3"><v>3</v></c><c r="B3"><v>4</v></c></row>'), '1\n3\t4',
  'a self-closing row is skipped and the next row keeps its cells')
assert.equal(await read('<row r="1"><c r="A1" t="inlineStr"><is><t>a</t></is></c><c r="B1"><v>2</v></c></row>'), 'a\t2')
assert.equal(await read('<row r="1"><c r="A1"><v>1</v></c><c r="B1" s="3" t="s"/><c r="C1" t="s"><v>0</v></c></row>'), '1\t\ttotal',
  'a self-closing shared-string cell has no value, so it stays empty')
assert.equal(await read('<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"/></row>'), 'total\t', 'a trailing one stays empty too')
assert.equal(await read('<row r="1"><c r="A1"><v>1</v></c><c r="B1" t="s"><v></v></c><c r="C1" t="s"><v>0</v></c></row>'), '1\t\ttotal')
assert.equal(extractWorkbook(book('<row r="1"><c r="A1"><v>1</v></c><c r="B1" s="3" t="s"/><c r="C1" t="s"><v>0</v></c></row>'), 1_000_000).content,
  '1\t\ttotal\n', 'the document library workbook reader shares the cell decoder')
