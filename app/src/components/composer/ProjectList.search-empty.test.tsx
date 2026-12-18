import assert from 'node:assert/strict'
import { find, harness, jsx, load, nodes, text } from '../reading/reading-test-harness'

const project = (id: string, name: string) => ({ id, name, cwd: `/work/${id}` })
const hooks = harness()
const { ProjectList } = load('src/components/composer/ProjectList.tsx', { react: hooks.hooks, 'react/jsx-runtime': jsx, '../ui': { MenuItem: 'menu-item' }, '../../lib/icons': { Icon: 'icon' } })
const list = (projects: unknown[]) => hooks.render(() => ProjectList({ value: null, projects, onSelect() {}, onAdd: async () => null, close() {} }))
const listed = (tree: unknown) => nodes(tree).filter((node) => node.type === 'menu-item' && node.props.active !== undefined).map(text)
const empty = (tree: unknown) => nodes(tree).filter((node) => node.type === 'div' && node.props.className === 'px-2.5 py-1.5 text-[13px] text-ink-3').map(text)
const projects = [project('p1', 'Billing service'), project('p2', 'Docs site')]
let tree = list(projects)
assert.deepEqual([listed(tree), empty(tree)], [['Billing service', 'Docs site'], []], 'existing projects are listed')
find(tree, (node) => node.type === 'input' && node.props.placeholder === 'Search projects').props.onChange({ target: { value: 'zzz' } })
tree = list(projects)
assert.deepEqual(listed(tree), [], 'no project matches the search')
assert.deepEqual(empty(tree), ['No matches.'], 'A search with no match says so instead of claiming there are no projects')
find(tree, (node) => node.type === 'input' && node.props.placeholder === 'Search projects').props.onChange({ target: { value: 'docs' } })
tree = list(projects)
assert.deepEqual(listed(tree), ['Docs site'], 'a matching search lists the project')
assert.deepEqual(empty(list([])), ['No projects yet'], 'an empty project list still says there are no projects')
console.log('PASS the project search says No matches when projects exist but none match')
