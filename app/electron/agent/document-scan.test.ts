import assert from 'node:assert/strict'
import { PDF_SHOW_OPERATOR, firstSheetRelationshipId, pdfStreamHeads, pdfStringTokens, pdfTextArrays, pdfTextObjects, xmlElements, xmlOpenTags, xmlSpans } from './document-scan'

// Each linear scanner must match its replaced regex on generated inputs built from steering tokens.
let seed = 0x2f6e2b1
function pick(n: number): number {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
  return seed % n
}
function build(pieces: string[], most: number): string {
  let out = ''
  for (let n = 1 + pick(most); n > 0; n--) out += pieces[pick(pieces.length)]
  return out
}
function agree(name: string, pieces: string[], most: number, rounds: number, ours: (text: string) => unknown, theirs: (text: string) => unknown) {
  for (let round = 0; round < rounds; round++) {
    const text = build(pieces, most)
    assert.deepEqual(ours(text), theirs(text), `${name}: ${JSON.stringify(text)}`)
  }
}

const xml = ['<row', '<rows', '</row>', '<c', '</c>', '<t', '</t>', '<v>', '</v>', '<si', '</si>', '<sheet', '<Relationship', '>', '/>', ' >', ' r="1"', ' r:id="a"', ' r:id="', 'xr:id="b"', '"', ' ', 'x', '<', '\n']
agree('open tags', xml, 14, 4000, text => [...xmlOpenTags(text, 'sheet')], text => [...text.matchAll(/<sheet\b([^>]*)\/?\s*>/g)].map(m => m[1]))
agree('open tags, no space form', xml, 14, 4000, text => [...xmlOpenTags(text, 'Relationship')], text => [...text.matchAll(/<Relationship\b([^>]*)\/?>/g)].map(m => m[1]))
agree('rows', xml, 16, 6000, text => [...xmlElements(text, 'row')], text => [...text.matchAll(/<row\b([^>]*)>([\s\S]*?)<\/row>/g)].map(m => [m[1], m[2]]))
agree('cells', xml, 16, 6000, text => [...xmlElements(text, 'c')], text => [...text.matchAll(/<c\b([^>]*)>([\s\S]*?)<\/c>/g)].map(m => [m[1], m[2]]))
agree('text runs', xml, 16, 4000, text => [...xmlElements(text, 't')].map(([, body]) => body), text => [...text.matchAll(/<t\b[^>]*>([\s\S]*?)<\/t>/g)].map(m => m[1]))
agree('first value', xml, 16, 4000, text => xmlElements(text, 'v').next().value?.[1] ?? '', text => /<v\b[^>]*>([\s\S]*?)<\/v>/.exec(text)?.[1] ?? '')
agree('shared strings', xml, 16, 4000, text => [...xmlSpans(text, 'si')], text => [...text.matchAll(/<si\b[\s\S]*?<\/si>/g)].map(m => m[0]))
agree('first sheet id', xml, 14, 8000, firstSheetRelationshipId, text => /<sheet\b[^>]*\br:id="([^"]+)"/.exec(text)?.[1] ?? null)

const pdf = ['BT', 'ET', ' BT ', ' ET ', 'xBT', 'ETx', '[', ']', 'TJ', ' TJ', 'TJx', 'Tj', ' Tj', "'", '"', '(', ')', '\\', '\\)', '\\\n', '<', '>', '<41', ' 4a ', 'g', ' ', '\n', 'x']
agree('text objects', pdf, 14, 6000, pdfTextObjects, text => text.match(/\bBT\b[\s\S]*?\bET\b/g))
agree('text arrays', pdf, 14, 6000, pdfTextArrays, text => [...text.matchAll(/\[([\s\S]*?)\]\s*TJ\b/g)].map(m => m[1]))
// the expression as it was written, on text short enough for its two ways of matching each space
agree('text arrays, as written', pdf, 7, 3000, pdfTextArrays, text => [...text.matchAll(/\[((?:\s|.|\r|\n)*?)\]\s*TJ\b/g)].map(m => m[1]))
agree('shown strings', pdf, 14, 12000, text => pdfStringTokens(text, PDF_SHOW_OPERATOR), text => [...text.matchAll(/(\((?:\\.|[^\\)])*\)|<[\da-fA-F\s]+>)\s*(?:Tj|'|")\b/g)].map(m => m[1]))
agree('array strings', pdf, 14, 12000, text => pdfStringTokens(text, null), text => [...text.matchAll(/\((?:\\.|[^\\)])*\)|<[\da-fA-F\s]+>/g)].map(m => m[0]))

// a stream's dictionary reaches back 4000 characters from its closing brackets, and no further
const far = (gap: number) => `<<${'a'.repeat(gap)}>>stream\n`
const streams = ['<<', '>>', '>>stream\n', '>> stream\r\n', '>>stream', 'stream\n', '<', '>', ' ', '/Filter', far(3998), far(4000), far(4001), `<<${far(3999)}`, `<<<${far(3999)}`]
agree('stream heads', streams, 9, 6000, text => {
  const next = pdfStreamHeads(text)
  const out: Array<[string, number]> = []
  for (let head = next(0); head; head = next(head.end)) out.push([head.dict, head.end])
  return out
}, text => {
  const expression = /<<(?:[\s\S]{0,4000}?)>>\s*stream\r?\n/g
  const out: Array<[string, number]> = []
  for (let match = expression.exec(text); match; match = expression.exec(text)) out.push([match[0], expression.lastIndex])
  return out
})
console.log('PASS document scanners answer as the expressions they replace')
