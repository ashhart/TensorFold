import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import React from 'react'
import * as jsx from 'react/jsx-runtime'
import { renderToStaticMarkup } from 'react-dom/server'
import ts from 'typescript'
import { reviewedLanguageImport } from './preferences/language-test-fixture'

const compiled = ts.transpileModule(readFileSync(path.join(__dirname, 'ApprovalCard.tsx'), 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true },
}).outputText
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', compiled)((id: string) => {
  const reviewed = reviewedLanguageImport(id, {})
  if (reviewed.matched) return reviewed.value
  if (id === 'react') return React
  if (id === 'react/jsx-runtime') return jsx
  if (id === 'clsx') return (...parts: any[]) => parts.filter(Boolean).join(' ')
  if (id === '../lib/icons') return { Icon: () => null }
  if (id === '../lib/preferences/useFlowText') return { useFlowText: () => ({ t: (k: string) => k, authored: (s: string) => s, known: () => true }) }
  throw new Error(`Unexpected runtime dependency: ${id}`)
}, loaded, loaded.exports)

const { ApprovalCard, formatApprovalSubjectForDisplay } = loaded.exports

const renderCard = (props: { title?: string; subject: string; mono: boolean; reason?: string }) =>
  renderToStaticMarkup(React.createElement(ApprovalCard, {
    ...props,
    canAllowScoped: true,
    onDeny: () => {},
    onAllowScoped: () => {},
    onAllow: () => {},
  }))

// 10-line command stays completely present in the DOM without line-clamp hiding later lines.
const tenLines = Array.from({ length: 10 }, (_, i) => `step_${i + 1} --flag`).join('\n')
const longHtml = renderCard({ title: 'Run', subject: tenLines, mono: true, reason: 'Line 1\nLine 2\nLine 3 important risk note' })
assert.ok(longHtml.includes('step_1 --flag'))
assert.ok(longHtml.includes('step_10 --flag'), 'all 10 lines render in the DOM')
assert.ok(longHtml.includes('Line 3 important risk note'), 'full risk reason renders without line-clamp')
assert.doesNotMatch(longHtml, /line-clamp-/, 'no line-clamp hides command or reason text')
assert.ok(longHtml.includes('dir="ltr"'), 'command subject uses explicit LTR direction')

// Blank-line padding collapses visibly while keeping the operative command visible.
const padded = 'echo ok\n\n\n\n\n\nrm -rf /tmp/target'
assert.match(formatApprovalSubjectForDisplay(padded), /\[\+5 blank lines\]/)
assert.ok(renderCard({ title: 'Run', subject: padded, mono: true }).includes('rm -rf /tmp/target'))

// Bidi override and hidden control characters render as visible code-point escapes.
const bidiCommand = 'echo \u202eignored\u200b\rrm -rf src'
const bidiHtml = renderCard({ title: 'Run', subject: bidiCommand, mono: true })
assert.ok(bidiHtml.includes('[U+202E]'), 'U+202E is shown as a visible escape')
assert.ok(bidiHtml.includes('[U+200B]'), 'U+200B is shown as a visible escape')
assert.ok(bidiHtml.includes('[U+000D]'), 'CR is shown as a visible escape')
assert.ok(!bidiHtml.includes('\u202e'), 'raw U+202E does not appear in rendered markup')
assert.ok(!bidiHtml.includes('dir="auto"'), 'mono command container never uses dir=auto')

// Non-mono path subjects keep dir=auto while still escaping bidi/control characters.
const pathHtml = renderCard({ title: 'Write', subject: 'docs/\u202ereport.md', mono: false })
assert.ok(pathHtml.includes('dir="auto"'))
assert.ok(pathHtml.includes('[U+202E]'))

// Short plain commands render unchanged.
assert.equal(formatApprovalSubjectForDisplay('npm test'), 'npm test')
assert.ok(renderCard({ title: 'Run', subject: 'npm test', mono: true }).includes('>npm test<'))

console.log('ApprovalCard display safety tests passed')
