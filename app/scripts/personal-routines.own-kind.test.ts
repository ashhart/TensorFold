import assert from 'node:assert/strict'
import test from 'node:test'
import { buildPersonalRoutine, type PersonalRoutineInput } from '../shared/personal-routines'

const input: PersonalRoutineInput = {
  kind: 'morning-brief', botId: 'helper', providerId: 'local', model: 'model', sourceScope: [], timeZone: 'UTC',
}

test('routine kinds cannot select inherited object properties', () => {
  for (const kind of ['constructor', 'toString', '__proto__', 'hasOwnProperty']) {
    assert.throws(() => buildPersonalRoutine({ ...input, kind: kind as PersonalRoutineInput['kind'] }), /Choose a bot/)
  }
})

test('supported routines retain their names, prompts and disabled preview defaults', () => {
  for (const [kind, name] of [['morning-brief', 'Morning brief'], ['meeting-prep', 'Meeting preparation'], ['follow-up', 'Follow-up suggestions']]) {
    const routine = buildPersonalRoutine({ ...input, kind: kind as PersonalRoutineInput['kind'] })
    assert.equal(routine.name, name)
    assert.equal(typeof routine.prompt, 'string')
    assert.ok(routine.prompt!.length > 0)
    assert.equal(routine.enabled, false)
    assert.equal(routine.previewOnly, true)
  }
  assert.throws(() => buildPersonalRoutine({ ...input, kind: 'unknown' as PersonalRoutineInput['kind'] }))
})
