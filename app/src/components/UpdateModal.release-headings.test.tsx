import assert from 'node:assert/strict'
import React from 'react'
import { harness, jsx, load, nodes, text } from './reading/reading-test-harness'

const hook = harness()
const state: any = { updateModalOpen: true, updateInstallPending: false, closeUpdateModal: () => {}, updateStatus: null }
const useStore = Object.assign((selector: (input: any) => unknown) => selector(state), { getState: () => state })
const Button = (props: any) => jsx.jsx('button', props, undefined)
const { UpdateModal } = load('src/components/UpdateModal.tsx', {
  react: { ...hook.hooks, useEffect: () => {}, useLayoutEffect: () => {} }, 'react/jsx-runtime': jsx, '../lib/store': { useStore },
  '../lib/icons': { Icon: () => null }, './ui': { Button }, './UpdateActions': { UpdateActions: () => null },
  '../lib/update-status': { updateEmptyMessage: () => 'No notes.' },
})
const notes = (releaseNotes: string) => {
  state.updateStatus = { state: 'available', version: '2.4.0', releaseNotes }
  const tree = hook.render(() => UpdateModal())
  const list = nodes(tree).find((node) => node.type === 'div' && node.props.className === 'space-y-4')
  assert.ok(list, 'The release notes render as sections')
  return React.Children.toArray(list.props.children).map((section: any) => {
    const parts = React.Children.toArray(section.props.children) as any[]
    const title = parts.find((node) => node.type === 'div')
    const items = parts.find((node) => node.type === 'ul')
    return { title: title ? text(title) : null, lines: React.Children.toArray(items.props.children).map(text) }
  })
}

assert.deepEqual(notes('Bug fixes:\n- Fixed a crash on launch\n- Fixed the tray icon\nNew features:\n* Added a dark theme'), [
  { title: 'Bug fixes', lines: ['Fixed a crash on launch', 'Fixed the tray icon'] },
  { title: 'New features', lines: ['Added a dark theme'] },
], 'A short label ending in a colon starts a titled section')
assert.deepEqual(notes("What's new:\n1. Faster model loading"), [{ title: "What's new", lines: ['Faster model loading'] }])
assert.deepEqual(notes('## Fixes\n- Fixed sync\nIMPROVEMENTS\n- Quicker search'), [
  { title: 'Fixes', lines: ['Fixed sync'] },
  { title: 'IMPROVEMENTS', lines: ['Quicker search'] },
], 'Markdown and all-caps headings still start sections')
assert.deepEqual(notes('Fixed a crash when the window closes: thanks for the report.'), [
  { title: null, lines: ['Fixed a crash when the window closes: thanks for the report.'] },
], 'A sentence with a colon inside stays a line')
console.log('Release-note labels ending in a colon become section titles.')
