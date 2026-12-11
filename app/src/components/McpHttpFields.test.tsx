import assert from 'node:assert/strict'
import type { ReactElement, ReactNode } from 'react'
import type { McpServerConfig } from '../lib/types'
import { find, harness, jsx, load } from './reading/reading-test-harness'

const Input = 'input-fixture', Button = 'button-fixture', Toggle = 'toggle-fixture'
const hooks = harness()
const { McpHttpFields } = load('src/components/McpHttpFields.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx,
  '../lib/preferences/useAuthoredText': { useAuthoredText: () => (value: string) => value },
  './ui': { Input, Button, Toggle },
})

type FixtureProps = {
  'aria-label'?: string
  role?: string
  children?: ReactNode
  onChange?: (event: { target: { value: string } }) => void
}
type FixtureElement = ReactElement<FixtureProps>

let draft: Partial<McpServerConfig> = {
  transport: 'streamable_http', url: 'https://mcp.example.com/mcp', allowPrivateNetwork: false,
  headers: { authorization: '••••••••' },
}
const patches: Partial<McpServerConfig>[] = []
const change = (patch: Partial<McpServerConfig>) => { patches.push(patch); draft = { ...draft, ...patch } }
const render = () => hooks.render(() => McpHttpFields({ draft, change })) as FixtureElement
const field = (tree: FixtureElement, label: string) => find(tree, node => node.type === Input && node.props['aria-label'] === label) as FixtureElement
const alert = (tree: FixtureElement) => find(tree, node => node.props?.role === 'alert') as FixtureElement | undefined

let tree = render()
field(tree, 'Header name').props.onChange!({ target: { value: 'x-authorization' } })
assert.equal(patches.length, 0, 'a masked rename cannot replace the saved header name')
assert.deepEqual(draft.headers, { authorization: '••••••••' })
const refusal = alert(render())
assert.ok(refusal)
assert.match(String(refusal.props.children), /Re-enter the saved header value before renaming/, 'the refusal is visible before save')

tree = render()
field(tree, 'Header value').props.onChange!({ target: { value: 'Bearer replacement-secret' } })
assert.deepEqual(patches.at(-1)?.headers, { authorization: 'Bearer replacement-secret' })
assert.equal(alert(render()), undefined, 'secret re-entry clears the rename refusal')

tree = render()
field(tree, 'Header name').props.onChange!({ target: { value: 'x-authorization' } })
assert.deepEqual(patches.at(-1)?.headers, { 'x-authorization': 'Bearer replacement-secret' }, 'an unmasked rename remains allowed')
assert.equal(alert(render()), undefined)

console.log('MCP masked header rename refusal, visible re-entry requirement and ordinary rename passed')
