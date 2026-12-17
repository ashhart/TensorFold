import assert from 'node:assert/strict'
import { harness, jsx, load, nodes, text } from '../../reading/reading-test-harness'
import { RUN_BUDGETS } from '../../../../electron/agent/connector-spine'
import * as format from '../../../lib/format'
import * as styles from '../styles'

const hooks = harness()
const { RunClassesPanel } = load('src/components/command-centre/panels/ConnectorHealthPanel.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '),
  '../../../lib/preferences/useAuthoredText': { useAuthoredText: () => (source: string) => source },
  '../../../lib/format': format, '../../../lib/brand': { BrandIcon: 'brand-icon', connectorBrand: () => 'generic' },
  '../../../lib/icons': { Icon: 'icon' }, '../../ui': { Button: 'button' }, '../ui': { EmptyState: 'empty', Panel: 'panel' }, '../styles': styles,
})
const tree = hooks.render(() => RunClassesPanel({ snapshot: { budgets: RUN_BUDGETS } }))
const tiles = Object.fromEntries(nodes(tree).filter((node) => node.type === 'div' && node.props?.className === 'bg-card px-2.5 py-2').map((node) => {
  const [label, wall] = node.props.children.map((child: unknown) => text(child))
  return [label, wall]
}))
assert.deepEqual(Object.keys(tiles), RUN_BUDGETS.map((budget) => budget.label), 'every host run class has a tile')
assert.equal(tiles.Unbounded, 'No time limit', 'The Unbounded class, which the host runs with no wall deadline, is not shown as a 0s limit')
assert.equal(tiles.Interactive, format.formatDuration(30_000))
assert.equal(tiles.Mission, format.formatDuration(3_600_000))
console.log('Run Classes shows each host wall limit and No time limit for the heartbeat-bounded Unbounded class')
