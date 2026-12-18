import assert from 'node:assert/strict'
import { createSharedMemory, readBlock, writeBlock } from './shared-room-memory'

const m = createSharedMemory()
writeBlock(m, { name: 'decisions', content: '-1 is the sentinel for no limit\n--force is never allowed on main', author: 'a', mode: 'append-bullet' })
writeBlock(m, { name: 'decisions', content: '*args are forwarded unchanged\n- keep the retry at 3\n* ship on Friday\n**Freeze** is lifted\n-\n', author: 'b', mode: 'append-bullet' })
assert.equal(
  readBlock(m, 'decisions')!.content,
  '- -1 is the sentinel for no limit\n- --force is never allowed on main\n- *args are forwarded unchanged\n- keep the retry at 3\n- ship on Friday\n- **Freeze** is lifted',
  'a leading "-" or "*" is only a bullet marker when a space follows it',
)
writeBlock(m, { name: 'decisions', content: '- -1 is the sentinel for no limit', author: 'c', mode: 'append-bullet' })
assert.equal(readBlock(m, 'decisions')!.content.split('\n').length, 6, 'a re-added bullet is still de-duplicated')
console.log('shared room memory bullet-marker tests passed')
