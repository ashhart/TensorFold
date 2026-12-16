import assert from 'node:assert/strict'
import React from 'react'
import { jsx, load } from '../components/reading/reading-test-harness'

const { tokenize } = load('src/lib/highlight.tsx', {
  react: React, 'react/jsx-runtime': jsx, './markdown-link': { MarkdownLink: 'a' },
  '../components/reading/CodeBlock': { CodeBlock: 'code-fixture' }, '../components/reading/DiagramBlock': { DiagramBlock: 'diagram-fixture' },
  '../components/reading/SafeMath': { SafeMath: 'math-fixture' },
})
const classes = (code: string) => tokenize(code).filter((tok: { c: string }) => tok.c !== 'punc').map((tok: { t: string; c: string }) => `${tok.c}:${tok.t}`)
const joined = (code: string) => tokenize(code).map((tok: { t: string }) => tok.t).join('')

// A shell glob opens no comment, so the commands after it are still highlighted.
assert.deepEqual(classes('rm -rf dist/*\nnpm run build\nls'), ['id:rm', 'id:rf', 'id:dist', 'id:npm', 'id:run', 'id:build', 'id:ls'])
assert.deepEqual(classes('cp build/* out/ && echo "done"'), ['id:cp', 'id:build', 'id:out', 'id:echo', 'str:"done"'])
assert.deepEqual(classes('ls src/*.ts lib/*.js\nconst x = 1'), ['id:ls', 'id:src', 'id:ts', 'id:lib', 'id:js', 'kw:const', 'id:x', 'num:1'])

// Closed block comments, including several on a line and one spanning lines, are unchanged.
assert.deepEqual(classes('a /* one */ b /* two\nlines */ c'), ['id:a', 'com:/* one */', 'id:b', 'com:/* two\nlines */', 'id:c'])
assert.deepEqual(classes('/** doc */\nfunction f() {}'), ['com:/** doc */', 'kw:function', 'fn:f'])
assert.deepEqual(classes('x // note /* not a block'), ['id:x', 'com:// note /* not a block'])
assert.deepEqual(classes('/* closed */ y = 2 /* open'), ['com:/* closed */', 'id:y', 'num:2', 'id:open'])

// Every character of the input is kept.
for (const code of ['rm -rf dist/*\nls', '/*', 'a/*b/*c', '/* x */ /*', 'glob/**/*.ts']) assert.equal(joined(code), code)

console.log('highlight: a /* that never closes is not a comment')
