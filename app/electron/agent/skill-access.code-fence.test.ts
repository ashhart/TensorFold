import assert from 'node:assert/strict'
import { parseSkillSections } from './skill-access'

{
  const template = '```markdown\n## Summary\nOne line.\n\n## Testing\n- npm test\n```'
  const body = `Write the PR description.\n\n## Templates\n${template}\n\n## Examples\nSee the last release.`
  const parsed = parseSkillSections(body)
  assert.equal(parsed.instructions, 'Write the PR description.')
  assert.equal(parsed.sections.templates, template)
  assert.equal(parsed.sections.examples, 'See the last release.')
}

{
  const script = '~~~~sh\n## Scripts\n~~~\nmake ship\n~~~~'
  const parsed = parseSkillSections(`Deploy steps.\n${script}\n## Tests\nmake check`)
  assert.equal(parsed.instructions, `Deploy steps.\n${script}`)
  assert.equal(parsed.sections.scripts, undefined)
  assert.equal(parsed.sections.tests, 'make check')
}

{
  const parsed = parseSkillSections('```npm test```\n## Tests\nmake check')
  assert.equal(parsed.instructions, '```npm test```')
  assert.equal(parsed.sections.tests, 'make check')
  const tilde = parseSkillSections('~~~ sh `quoted` info\n## Tests\n~~~\n## Tests\nmake check')
  assert.equal(tilde.instructions, '~~~ sh `quoted` info\n## Tests\n~~~')
  assert.equal(tilde.sections.tests, 'make check')
}
console.log('skill-access code fences: ok')
