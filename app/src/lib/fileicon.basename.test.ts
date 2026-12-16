import assert from 'node:assert/strict'
import { jsx, load } from '../components/reading/reading-test-harness'

const clsx = (...values: unknown[]) => values.filter((value) => typeof value === 'string' && value).join(' ')
const { FileGlyph } = load('src/lib/fileicon.tsx', { clsx: { __esModule: true, default: clsx }, 'react/jsx-runtime': jsx })
const badge = (path: string): string => FileGlyph({ path }).props.children

// A dot in a folder name is not the file's extension, so the badge depends on the file name alone.
assert.equal(badge('packages/app.v2/run'), badge('run'))
assert.equal(badge('lib/bundle.js/LICENSE'), badge('LICENSE'))
assert.equal(badge('vendor/zlib-1.3/src/Makefile'), badge('Makefile'))
assert.equal(badge('src/Makefile'), 'MA', 'a nested file reads like the same file at the root')
assert.equal(badge('src\\lib\\Makefile'), 'MA', 'Windows separators are folders too')

// Known extensions and the fallbacks keep their labels.
assert.equal(badge('src/app.v2/main.ts'), 'TS')
assert.equal(badge('README.md'), 'MD')
assert.equal(badge('scripts/build.SH'), 'SH')
assert.equal(badge('assets/logo.svg'), 'SV')
assert.equal(badge('notes/draft.'), '··')

console.log('fileicon: badges come from the file name, not its folders')
