import assert from 'node:assert/strict'
import { commandClass, isReadOnlyShellCommand } from './approval-policy'
import { sandboxProfileForCommand } from './sandbox'

const writers = [
  "sed -i 's/a/b/' notes.txt",
  "sed -i.bak 's/a/b/' notes.txt",
  "sed -Ei 's/a+/b/' notes.txt",
  "sed -n -i '1p' notes.txt",
  "sed --in-place=.orig 's/a/b/' notes.txt",
  'find . -name "*.log" -fprint found.txt',
  'find . -fprint0 found.bin',
  "awk -i inplace '{ print toupper($0) }' notes.txt",
]
for (const command of writers) {
  assert.equal(isReadOnlyShellCommand(command), false, `${command} writes files`)
  assert.notEqual(commandClass(command), 'read-only', `${command} is not classed read-only`)
  assert.notEqual(sandboxProfileForCommand(command), 'read-only', `${command} does not get the read-only sandbox`)
}

const readers = ["sed -n '1,20p' notes.txt", "sed 's/a/b/' notes.txt", "sed -e 's/x/y/' -E notes.txt", 'find . -name "*.ts" -print', "awk '{ print $1 }' notes.txt"]
for (const command of readers) assert.equal(isReadOnlyShellCommand(command), true, `${command} stays read-only`)
console.log('approval policy in-place edit tests passed')
