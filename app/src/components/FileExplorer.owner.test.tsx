import assert from 'node:assert/strict'
import { find, harness, jsx, load, nodes, settle, text } from './reading/reading-test-harness'

type Call = { cwd: string; workspace: unknown; resolve: (value: any) => void; reject: (error: unknown) => void }
const leftovers: Call[] = []

// Mounts one FileExplorer instance; Row elements render through a separate harness so their handlers can be inspected.
function mount(initial: { cwd: string; workspace?: unknown }) {
  const main = harness()
  const rowHooks = harness()
  let active = main.hooks
  const react = {
    ...main.hooks,
    useState: (...args: any[]) => active.useState(...args),
    useEffect: (...args: any[]) => active.useEffect(...args),
    useMemo: (...args: any[]) => active.useMemo(...args),
  }
  const lists: Call[] = []
  const gits: Call[] = []
  const call = (into: Call[]) => (cwd: string, workspace: unknown) => new Promise((resolve, reject) => {
    const entry = { cwd, workspace, resolve, reject }
    into.push(entry)
    leftovers.push(entry)
  })
  const mentions: string[] = []
  const state = { settings: { uiPreferences: { locale: 'en' } }, addFileMention: (path: string) => { mentions.push(path) } }
  const useStore = Object.assign((selector: (value: typeof state) => unknown) => selector(state), { getState: () => state })
  const { FileExplorer } = load('src/components/FileExplorer.tsx', {
    react, 'react/jsx-runtime': jsx,
    clsx: (...values: unknown[]) => values.filter(Boolean).join(' '),
    '../lib/store': { useStore },
    '../lib/ipc': { api: { listFiles: call(lists), gitStatus: call(gits) } },
    '../lib/icons': { Icon: () => null },
    '../lib/fileicon': { FileGlyph: () => null },
  })
  let props = { workspace: null, ...initial }
  let tree: any
  const render = (next = props) => {
    props = next
    main.render(() => FileExplorer(props))
    main.flush()
    tree = main.render(() => FileExplorer(props))
    return tree
  }
  const rows = () => nodes(render()).filter((node) => typeof node.type === 'function' && node.props?.node)
  const paths = () => rows().map((row) => row.props.node.path)
  const renderRow = (row: any) => {
    active = rowHooks.hooks
    try { return rowHooks.render(() => row.type(row.props)) } finally { active = main.hooks }
  }
  const changedCount = () => text(find(render(), (node) => node.type === 'button' && text(node).startsWith('Changed files only')))
  const alert = () => find(render(), (node) => node.props?.role === 'alert')
  render()
  return { lists, gits, mentions, render, rows, paths, renderRow, changedCount, alert, unmount: () => main.cleanup() }
}
const fileStatus = (path: string) => ({ branch: 'main', files: [{ path, status: 'M', additions: 1, deletions: 0 }], additions: 1, deletions: 0 })
const emptyStatus = () => ({ branch: 'main', files: [], additions: 0, deletions: 0 })
const turn = () => new Promise((resolve) => setImmediate(resolve))

const rejections: unknown[] = []
const onRejection = (reason: unknown) => { rejections.push(reason) }
process.on('unhandledRejection', onRejection)
try {
  {
    const view = mount({ cwd: '/workspace/one' })
    view.lists[0].resolve(['only-one.ts'])
    view.gits[0].resolve(fileStatus('only-one.ts'))
    await settle()
    assert.deepEqual(view.paths(), ['only-one.ts'])
    assert.equal(view.changedCount(), 'Changed files only 1')
    const row = view.renderRow(view.rows()[0])
    assert.equal(row.props.draggable, true, 'the loaded row is an actionable file mention')
    assert.match(row.props.title, /only-one\.ts/)

    view.render({ cwd: '/workspace/two', workspace: null })
    assert.equal(view.lists[1].cwd, '/workspace/two')
    view.gits[1].resolve(emptyStatus())
    await settle()
    assert.deepEqual(view.paths(), [], 'the next folder never exposes the previous folder rows')
    assert.equal(view.changedCount(), 'Changed files only 0')
    assert.match(text(view.render()), /Loading…/)

    view.lists[1].reject(new Error('Fixture folder unavailable'))
    await settle()
    await turn()
    assert.deepEqual(view.paths(), [], 'a failed load keeps the previous folder rows hidden')
    assert.equal(view.changedCount(), 'Changed files only 0')
    assert.deepEqual(view.mentions, [])
    assert.doesNotMatch(text(view.render()), /Loading…/)
    assert.match(text(view.alert()), /Fixture folder unavailable/, 'the failure is shown as a load error')
    assert.doesNotMatch(text(view.render()), /No files\./)
    assert.deepEqual(rejections, [], 'the folder failure is handled')
    view.unmount()
    console.log('  ok file_explorer_folder_change_discards_old_rows_even_when_loading_fails')
  }

  {
    const view = mount({ cwd: '/workspace/one' })
    view.lists[0].resolve(['only-one.ts'])
    view.gits[0].resolve(fileStatus('only-one.ts'))
    await settle()
    view.render({ cwd: '/workspace/one', workspace: { kind: 'ssh', hostId: 'fixture-host', path: '/workspace/one' } })
    assert.equal(view.lists.length, 2)
    assert.deepEqual(view.paths(), [], 'a workspace-only change drops the old owner')
    assert.match(text(view.render()), /Loading…/)
    view.unmount()
    console.log('  ok a workspace change drops the previous rows')
  }

  {
    const view = mount({ cwd: '/workspace/one' })
    view.render({ cwd: '/workspace/two', workspace: null })
    view.lists[0].resolve(['late-one.ts'])
    view.gits[0].resolve(fileStatus('late-one.ts'))
    await settle()
    assert.deepEqual(view.paths(), [], 'a late previous-folder result does not appear while the next folder loads')
    view.lists[1].resolve(['two.ts'])
    view.gits[1].resolve(emptyStatus())
    await settle()
    assert.deepEqual(view.paths(), ['two.ts'])
    view.unmount()
    console.log('  ok a late completion never restores the previous folder')
  }

  {
    const view = mount({ cwd: '/workspace/empty' })
    view.lists[0].resolve([])
    view.gits[0].resolve(emptyStatus())
    await settle()
    assert.match(text(view.render()), /No files\./, 'a valid empty folder still says so')
    assert.equal(view.alert(), undefined)
    view.unmount()
    console.log('  ok a valid empty result shows No files.')
  }

  {
    const view = mount({ cwd: '/workspace/plain' })
    view.lists[0].resolve(['plain.ts'])
    view.gits[0].reject(new Error('Fixture repository unavailable'))
    await settle()
    await turn()
    assert.deepEqual(view.paths(), ['plain.ts'], 'an optional Git failure keeps the file list')
    assert.equal(view.changedCount(), 'Changed files only 0')
    assert.equal(view.alert(), undefined)
    view.unmount()
    console.log('  ok a Git status failure still shows the file list')
  }
  assert.deepEqual(rejections, [])
} finally {
  for (const entry of leftovers) entry.resolve([])
  await settle()
  process.off('unhandledRejection', onRejection)
}
console.log('FileExplorer owner tests passed')
