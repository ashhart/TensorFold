import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { stripTypeScriptTypes } from 'node:module'

// Load the real production module: strip its types and import it as JavaScript; its only runtime import is node:os.
const source = stripTypeScriptTypes(readFileSync(new URL('./workspace-git.ts', import.meta.url), 'utf8'), { mode: 'strip' })
const { parsePorcelain, parseNumstat, gitStatus, gitDiff } = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`)

const quoted = String.raw`"caf\303\251.txt"`
const porcelain = ` M ${quoted}\n`
const numstat = `3\t1\t${quoted}\n`
const fixtureDiff = '--- a/café.txt\n+++ b/café.txt\n@@ -1 +1 @@\n-old\n+new\n'

function recordingRunner(responses) {
  const calls = []
  return {
    calls,
    async exec(command, options) {
      calls.push({ command, cwd: options?.cwd })
      return { code: 0, stdout: responses[command] ?? '', stderr: '' }
    },
  }
}

const statusCommands = { 'git rev-parse --abbrev-ref HEAD': 'main\n', 'git status --porcelain=v1': porcelain, 'git diff HEAD --numstat': numstat }

// git_quoted_paths_keep_their_filename_counts_and_diff: both parsers decode the same filename.
assert.ok(quoted.includes('\\303\\251'), 'the fixture carries Git escapes, not JavaScript octal escapes')
assert.deepEqual(parsePorcelain(porcelain), [{ path: 'café.txt', status: 'M' }])
const counts = parseNumstat(numstat)
assert.deepEqual([...counts.keys()], ['café.txt'])
assert.deepEqual(counts.get('café.txt'), { additions: 3, deletions: 1 })

// The status consumer joins both parsers, so the decoded path keeps its real counts.
const status = await gitStatus(recordingRunner(statusCommands), '/fixture/repo')
assert.equal(status.branch, 'main')
assert.deepEqual(status.files, [{ path: 'café.txt', status: 'M', additions: 3, deletions: 1 }])
assert.equal(status.additions, 3)
assert.equal(status.deletions, 1)

// Selecting the real filename finds the entry and asks Git for that file's diff.
const diffCommand = "git diff HEAD --no-color -- 'café.txt'"
const runner = recordingRunner({ ...statusCommands, [diffCommand]: fixtureDiff })
const diffs = await gitDiff(runner, '/fixture/repo', ['café.txt'])
assert.deepEqual(diffs, [{ path: 'café.txt', status: 'M', additions: 3, deletions: 1, diff: fixtureDiff }])
assert.deepEqual(runner.calls.map((call) => call.command).filter((command) => command.startsWith('git diff HEAD --no-color')), [diffCommand])
assert.ok(runner.calls.every((call) => call.cwd === '/fixture/repo'))

// Controls: plain paths and plain/brace renames keep their current results.
assert.deepEqual(parsePorcelain(' M src/a.ts\n?? new.txt\nR  old.ts -> renamed.ts'), [
  { path: 'src/a.ts', status: 'M' },
  { path: 'new.txt', status: '?' },
  { path: 'renamed.ts', status: 'R' },
])
const plain = parseNumstat('2\t0\tsrc/a.ts\n5\t2\told.txt => new.txt\n1\t0\tsrc/{a => b}/f.ts\n-\t-\tbin.png')
assert.deepEqual([...plain.entries()], [
  ['src/a.ts', { additions: 2, deletions: 0 }],
  ['new.txt', { additions: 5, deletions: 2 }],
  ['src/b/f.ts', { additions: 1, deletions: 0 }],
  ['bin.png', { additions: 0, deletions: 0 }],
])

// Controls: quoted control and backslash escapes decode to the literal characters.
const tabbed = String.raw`"tab\there.txt"`
const slashed = String.raw`"back\\slash \"q\".txt"`
assert.deepEqual(parsePorcelain(` M ${tabbed}\n?? ${slashed}`), [
  { path: 'tab\there.txt', status: 'M' },
  { path: 'back\\slash "q".txt', status: '?' },
])
assert.deepEqual([...parseNumstat(`4\t0\t${tabbed}\n0\t2\t${slashed}`).entries()], [
  ['tab\there.txt', { additions: 4, deletions: 0 }],
  ['back\\slash "q".txt', { additions: 0, deletions: 2 }],
])

// Controls: a rename to a quoted non-ASCII destination, including a quoted source holding the separator text.
assert.deepEqual(parsePorcelain(`R  plain.txt -> ${quoted}\nR  ${String.raw`"a -> b\tc.txt"`} -> ${quoted}`), [
  { path: 'café.txt', status: 'R' },
  { path: 'café.txt', status: 'R' },
])
assert.deepEqual([...parseNumstat(`6\t2\tplain.txt => ${quoted}`).entries()], [['café.txt', { additions: 6, deletions: 2 }]])
assert.deepEqual([...parseNumstat(`1\t1\t${String.raw`"x => y\tz.txt"`} => ${quoted}`).entries()], [['café.txt', { additions: 1, deletions: 1 }]])

// Control: an ordinary modified filename containing ` -> ` is not a rename.
assert.deepEqual(parsePorcelain(' M draft -> final.txt'), [{ path: 'draft -> final.txt', status: 'M' }])

console.log('workspace-git quoted paths: decoded filenames keep their counts and diff')
