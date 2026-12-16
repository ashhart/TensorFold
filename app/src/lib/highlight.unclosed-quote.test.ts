import assert from 'node:assert/strict'
import React from 'react'
import { jsx, load } from '../components/reading/reading-test-harness'

const { tokenize } = load('src/lib/highlight.tsx', {
  react: React, 'react/jsx-runtime': jsx, './markdown-link': { MarkdownLink: 'a' },
  '../components/reading/CodeBlock': { CodeBlock: 'code-fixture' }, '../components/reading/DiagramBlock': { DiagramBlock: 'diagram-fixture' },
  '../components/reading/SafeMath': { SafeMath: 'math-fixture' },
})
const classes = (code: string) => tokenize(code).filter((tok: { c: string }) => tok.c !== 'punc').map((tok: { t: string; c: string }) => `${tok.c}:${tok.t}`)

// An apostrophe in log output or prose opens no string past its own line, so later code is still highlighted.
assert.deepEqual(classes("Error: can't open file\nconst x = 1"), ['type:Error', 'id:can', "str:'t open file", 'kw:const', 'id:x', 'num:1'])
assert.deepEqual(classes('echo "unterminated\nreturn 2'), ['id:echo', 'str:"unterminated', 'kw:return', 'num:2'])

// Closed strings, escapes and escaped line continuations are unchanged.
assert.deepEqual(classes('const s = "a\\"b"'), ['kw:const', 'id:s', 'str:"a\\"b"'])
assert.deepEqual(classes("x = 'one \\\ntwo'"), ['id:x', "str:'one \\\ntwo'"])

// Escaped line endings stay in one string token for both quote styles.
for (const quote of ['"', "'"]) {
  for (const newline of ['\n', '\r', '\r\n']) {
    const code = quote + 'a' + '\\' + newline + 'return' + quote
    assert.deepEqual(tokenize(code), [{ t: code, c: 'str' }], JSON.stringify(code))
    assert.equal(tokenize(code).map((tok: { t: string }) => tok.t).join(''), code)
  }
}

// Unescaped line endings release the next line for normal tokenization.
for (const quote of ['"', "'"]) {
  for (const newline of ['\n', '\r', '\r\n']) {
    const code = quote + 'open' + newline + 'return 2'
    assert.deepEqual(classes(code), ['str:' + quote + 'open', 'kw:return', 'num:2'])
    assert.equal(tokenize(code).map((tok: { t: string }) => tok.t).join(''), code)
  }
}

// Template literals may still span lines.
assert.deepEqual(classes('const t = `a\nb`\nlet y'), ['kw:const', 'id:t', 'str:`a\nb`', 'kw:let', 'id:y'])

// Every character of the input is kept, whichever way it is tokenized.
for (const code of ["it's\n", 'say "hi', "a = '\\", '`open\nstill open']) assert.equal(tokenize(code).map((tok: { t: string }) => tok.t).join(''), code)

console.log('highlight: unclosed quotes end at the line break')
