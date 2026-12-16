import assert from 'node:assert/strict'
import { checkEditedSyntax } from './edit-syntax-gate'

const bom = '﻿'
assert.deepEqual(await checkEditedSyntax('package.json', `${bom}{\n  "name": "app",\n  "version": "1.0.1"\n}\n`), { checked: true, ok: true }, 'a JSON file saved with a byte order mark still parses')
assert.deepEqual(await checkEditedSyntax('tsconfig.json', `${bom}{\n  // comment\n  "compilerOptions": { "strict": true, },\n}\n`), { checked: true, ok: true }, 'the same holds for JSON with comments')

const broken = await checkEditedSyntax('package.json', `${bom}{\n  "name": "app",\n`)
assert.equal(broken.checked, true)
assert.equal(broken.ok, false, 'a byte order mark does not hide a real parse error')
const inner = await checkEditedSyntax('data.json', `{"a": 1}${bom}`)
assert.equal(inner.ok, false, 'only a leading byte order mark is skipped')
