import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import React from 'react'
import * as jsx from 'react/jsx-runtime'
import { renderToStaticMarkup } from 'react-dom/server'
import ts from 'typescript'

const compiled = ts.transpileModule(readFileSync(path.join(__dirname, 'RenderErrorBoundary.tsx'), 'utf8'), {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true },
}).outputText
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', compiled)((id: string) => {
  if (id === 'react') return React
  if (id === 'react/jsx-runtime') return jsx
  throw new Error(`Unexpected runtime dependency: ${id}`)
}, loaded, loaded.exports)
const { RenderErrorBoundary } = loaded.exports

// Healthy children render verbatim.
const okMarkup = renderToStaticMarkup(
  React.createElement(
    'div',
    null,
    React.createElement(RenderErrorBoundary, { resetKey: 'ok', fallbackText: 'fallback' }, React.createElement('p', null, 'Row 1')),
    React.createElement(RenderErrorBoundary, { resetKey: 'ok2', fallbackText: 'fallback2' }, React.createElement('p', null, 'Row 2')),
  ),
)
assert.match(okMarkup, /Row 1/)
assert.match(okMarkup, /Row 2/)

// A caught render error transitions only the failing boundary to its fallback while sibling rows stay mounted.
const failing = new RenderErrorBoundary({
  resetKey: 'bad',
  fallbackText: '$x^2$ raw source',
  children: React.createElement('p', null, 'never shown'),
})
failing.state = { ...failing.state, ...RenderErrorBoundary.getDerivedStateFromError() }
const isolatedMarkup = renderToStaticMarkup(
  React.createElement(
    'div',
    null,
    React.createElement('p', null, 'Sibling before'),
    failing.render() as React.ReactElement,
    React.createElement('p', null, 'Sibling after'),
  ),
)
assert.match(isolatedMarkup, /Sibling before/)
assert.match(isolatedMarkup, /This message block could not be rendered/)
assert.match(isolatedMarkup, /\$x\^2\$ raw source/)
assert.match(isolatedMarkup, /Sibling after/)

// Changing resetKey recovers the boundary for subsequent content.
assert.deepEqual(
  RenderErrorBoundary.getDerivedStateFromProps({ resetKey: 'next', children: null }, failing.state),
  { failed: false, resetKey: 'next' },
)

// Root fullPage boundary renders an accessible recovery surface instead of blanking the window.
const rootBoundary = new RenderErrorBoundary({ fullPage: true, children: null })
rootBoundary.state = { ...rootBoundary.state, ...RenderErrorBoundary.getDerivedStateFromError() }
const rootMarkup = renderToStaticMarkup(rootBoundary.render() as React.ReactElement)
assert.match(rootMarkup, /This view could not be rendered/)
assert.match(rootMarkup, /Retry/)

console.log('RenderErrorBoundary isolation tests passed')
