import assert from 'node:assert/strict'
import { readdirSync, readFileSync } from 'node:fs'
import path from 'node:path'
import React from 'react'
import { jsx, load } from '../components/reading/reading-test-harness'

const { Icon } = load('src/lib/icons.tsx', { react: React, 'react/jsx-runtime': jsx })
const drawn = (name: string) => React.Children.toArray(Icon({ name }).props.children).length > 0

// Used by the Bots banner, context preview, Kokoro, SSH prompt, model picker, done gate and provider test button.
for (const name of ['alert', 'info', 'download', 'lock', 'chevronUp', 'circle', 'signal']) assert.ok(drawn(name), name)

// Every icon name written literally in a component, as an Icon name or an icon prop, has a glyph.
const files = (dir: string): string[] => readdirSync(dir, { withFileTypes: true }).flatMap((entry) =>
  entry.isDirectory() ? files(path.join(dir, entry.name)) : /\.tsx$/.test(entry.name) && !/\.test\.tsx$/.test(entry.name) ? [path.join(dir, entry.name)] : [])
const used = new Set<string>()
for (const file of files(path.join(process.cwd(), 'src/components'))) {
  const source = readFileSync(file, 'utf8')
  for (const match of source.matchAll(/<Icon\s+name=(?:"([A-Za-z]+)"|\{([^{}]*)\})/g)) {
    if (match[1]) used.add(match[1])
    for (const quoted of (match[2] ?? '').matchAll(/(?:^|[?:])\s*'([A-Za-z]+)'/g)) used.add(quoted[1])
  }
  for (const match of source.matchAll(/\bicon="([A-Za-z]+)"/g)) used.add(match[1])
}
assert.ok(used.size > 40, `found ${used.size} icon names`)
assert.deepEqual([...used].filter((name) => !drawn(name)).sort(), [])

// Control: an unknown name still renders an empty icon rather than throwing.
assert.equal(drawn('no-such-icon'), false)

console.log('icons: every icon name used by a component draws a glyph')
