import assert from 'node:assert/strict'
import { find, harness, jsx, load } from '../../reading/reading-test-harness'

const account = (id: string) => ({ id, email: `${id}@example.com`, revision: 1, capabilities: ['gmail.read'], status: 'connected', connectedAt: 1 })
let snapshot: unknown = { clientConfigured: true, accounts: [], reviews: [], recentActions: [] }
const hooks = harness()
const { GoogleWorkspaceConnector } = load('src/components/settings/connectors/GoogleWorkspaceConnector.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../../../lib/ipc': { api: { platform: 'darwin' } }, '../../ui': { Button: 'button' }, '../shared': { Section: 'section' },
  './google/GoogleAccountSetup': { GoogleAccountSetup: 'setup' }, './google/GoogleActionReviews': { GoogleActionReviews: 'reviews' }, './google/GoogleCalendarReader': { GoogleCalendarReader: 'calendar' },
  './google/GoogleMailDrafts': { GoogleMailDrafts: 'drafts' }, './google/GoogleMailReader': { GoogleMailReader: 'mail' },
  './google/useGoogleWorkspace': { useGoogleWorkspace: () => ({ snapshot, error: '', accountErrors: {}, busy: '', hostOnly: false, refresh: async () => {}, action() {} }) },
})
const render = () => { for (let i = 0; i < 3; i++) { hooks.render(() => GoogleWorkspaceConnector()); hooks.flush() } return hooks.render(() => GoogleWorkspaceConnector()) }
const select = (tree: any) => find(tree, (node) => node.type === 'select' && node.props['aria-label'] === 'Google account')
const reader = (tree: any) => find(tree, (node) => node.type === 'mail')?.props.account.id ?? null
render()
snapshot = { clientConfigured: true, accounts: [account('first')], reviews: [], recentActions: [] }
let tree = render()
assert.equal(select(tree).props.value, 'first', 'The first Google account to finish sign-in becomes the selected account')
assert.equal(reader(tree), 'first', 'its Gmail tools appear instead of the sign-in form')
select(tree).props.onChange({ target: { value: 'new' } })
snapshot = { clientConfigured: true, accounts: [account('first'), account('second')], reviews: [], recentActions: [] }
tree = render()
assert.equal(select(tree).props.value, 'new', 'an explicit choice to connect another account is kept')
assert.equal(reader(tree), null, 'no account tools show while connecting another account')
console.log('PASS signing in the first Google account selects it instead of staying on the sign-in form')
