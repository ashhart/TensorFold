import assert from 'node:assert/strict'
import { normalizeTag, tagColorDef, tagIconColor, tagTone } from './project-tags'

// The tag editors save a colour under the normalized tag; the host keeps a saved tag's own case and spacing.
const colors = { [normalizeTag('Client  A')]: 'red', [normalizeTag('Q3 launch')]: 'orange' }
assert.equal(tagColorDef('Client  A', colors).name, 'red')
assert.equal(tagColorDef('client\tA', colors).name, 'red')
assert.equal(tagIconColor(' Q3   Launch ', colors), 'text-warn')
assert.equal(tagTone('Q3 launch', colors), 'bg-warn/15 text-warn')

// Exact and case-only matches, preset defaults and unknown colours read as before.
assert.equal(tagColorDef('client a', colors).name, 'red')
assert.equal(tagColorDef('CLIENT A', colors).name, 'red')
assert.equal(tagColorDef('Work', colors).name, 'purple')
assert.equal(tagColorDef(' personal ', null).name, 'green')
assert.equal(tagColorDef('client  b', colors).name, 'neutral')
assert.equal(tagColorDef('client a', { 'client a': 'teal' }).name, 'neutral')

console.log('project tag colours follow the normalized tag')
