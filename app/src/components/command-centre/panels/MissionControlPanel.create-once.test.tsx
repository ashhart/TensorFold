import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../../reading/reading-test-harness'
import * as attention from '../attention'
import * as format from '../../../lib/format'
import * as model from '../model'
import * as work from '../work'

const hooks = harness()
const { MissionControlPanel } = load('src/components/command-centre/panels/MissionControlPanel.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '),
  '../../../lib/preferences/useAuthoredText': { useAuthoredText: () => (source: string) => source },
  '../../../lib/format': format, '../../../lib/icons': { Icon: 'icon' }, '../../ui': { Button: 'button' },
  '../ui': { EmptyState: 'empty', Panel: 'panel', StatusIcon: 'status' }, '../attention': attention, '../model': model, '../work': work,
})
const creates: (() => void)[] = []
const createMissionFromDraft = () => new Promise<void>((done) => { creates.push(done) })
const props = {
  activeMissions: 0, missionRows: [], snapshot: null, projects: [], missionFormsOpen: true, showAllMissions: false,
  prTitle: '', prObjective: '', prProjectId: '', prApprovals: '', prAutoStart: false, prPublishRemote: false, prBusy: false,
  missionTitle: '', missionObjective: 'Summarise the open tickets', missionStopCondition: '', missionRepeat: 'until_condition',
  missionContext: 'build_on_previous', missionRoleProfile: 'operator', missionFanOut: 'single', missionMaxRuns: '15',
  missionCostCap: '25', missionExpiresDays: '3', missionBudget: 'mission', missionGateDestructive: true,
  missionInspection: null, missionInspectingId: null, createMissionFromDraft,
}
const createButton = () => {
  const tree = hooks.render(() => MissionControlPanel(props))
  hooks.flush()
  const node = find(tree, (item) => item.type === 'button' && text(item) === 'Create')
  assert.ok(node, 'the mission form shows its Create button')
  return node
}

createButton().props.onClick()
assert.equal(createButton().props.disabled, true, 'Create is disabled while the mission is being created')
createButton().props.onClick()
assert.equal(creates.length, 1, 'A second click while the first create is pending does not create the mission again')
creates[0]()
await settle()
assert.equal(createButton().props.disabled, false, 'Create is available again once the request finishes')
createButton().props.onClick()
assert.equal(creates.length, 2, 'A later create after the first one finished is sent')
creates[1]()
await settle()
hooks.cleanup()
console.log('Mission Control sends one create per pending request and re-enables Create when it finishes')
