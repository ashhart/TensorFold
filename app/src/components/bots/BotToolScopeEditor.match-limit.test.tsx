import assert from 'node:assert/strict'
import * as policy from '../../../shared/bot-tool-policy'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const tools = Array.from({ length: 100 }, (_, i) => ({ callName: `mcp__files__tool_${i}`, serverName: 'files', name: `tool_${i}`, title: i === 7 ? 'Special export' : `Tool ${i}` }))
const hooks = harness()
const { BotToolScopeEditor } = load('src/components/bots/BotToolScopeEditor.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../../../shared/bot-tool-policy': policy,
  '../../lib/ipc': { api: { getMcpSnapshot: async () => ({ tools }) } }, '../ui': { Button: 'button', Input: 'input' },
})
const bot = { id: 'bot_fixture', name: 'Fixture bot', executionTarget: 'workspace', toolScope: { mode: 'selected', names: [] } }
const render = () => hooks.render(() => BotToolScopeEditor({ bot, onChange() {} }))
const note = /Showing up to 80 matches/
render(); hooks.flush(); await settle()
let tree = render()
assert.match(text(tree), note, 'More than 80 matching MCP tools are capped and the note says so')
const search = find(tree, (node) => node.type === 'input' && node.props['aria-label'] === 'Find a tool')
assert.ok(search, 'the tool search box is rendered')
search.props.onChange({ target: { value: 'special' } })
tree = render()
assert.ok(find(tree, (node) => node.type === 'label' && text(node).includes('Special export')), 'the one matching MCP tool is listed')
assert.doesNotMatch(text(tree), note, 'A search with one match does not claim the list is capped at 80')
search.props.onChange({ target: { value: 'tool_' } })
assert.match(text(render()), note, 'A search that still matches more than 80 tools keeps the note')
console.log('PASS the 80-match note follows the number of MCP tools that match the search')
