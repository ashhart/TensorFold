import assert from 'node:assert/strict'
import { ALL_FILTER, UNTAGGED_FILTER, addTag, collectTags, hasUntaggedProjects, projectMatchesTag, removeTag, toggleTag } from './project-tags'

// project_tag_filter_matches_saved_case_variants: the host trims saved tags but keeps their case and spacing.
const projects = [{ tags: ['work'] }, { tags: ['Work'] }, { tags: ['Client  A'] }, { tags: ['ALL'] }, { tags: [] as string[] }]
{
  const chips = collectTags(projects)
  assert.deepEqual(chips, ['work', 'client a'])
  for (const chip of chips) {
    const shown = projects.filter((project) => projectMatchesTag(project, chip)).length
    const counted = projects.filter((project) => (project.tags ?? []).some((tag) => tag.trim().toLowerCase().replace(/\s+/g, ' ') === chip)).length
    assert.equal(shown, counted, `the ${chip} chip shows every project it counts`)
  }
  assert.equal(projectMatchesTag({ tags: ['Work'] }, 'work'), true)
  assert.equal(projectMatchesTag({ tags: ['Client  A'] }, 'client a'), true)
}

// A project whose only saved tag is not a usable tag is untagged, as the chip bar already treats it.
{
  assert.equal(projectMatchesTag({ tags: ['ALL'] }, UNTAGGED_FILTER), true)
  assert.equal(projectMatchesTag({ tags: ['  '] }, UNTAGGED_FILTER), true)
  assert.equal(hasUntaggedProjects([{ tags: ['work'] }, { tags: ['ALL'] }]), true)
  assert.equal(projectMatchesTag({ tags: ['Work'] }, UNTAGGED_FILTER), false)
}

// Editing a project's saved variant toggles it off instead of adding a duplicate beside it.
{
  assert.deepEqual(toggleTag(['Work', 'personal'], 'work'), ['personal'])
  assert.deepEqual(toggleTag(['Client  A'], 'client a'), [])
  assert.deepEqual(addTag(['Work'], 'WORK'), ['Work'])
  assert.deepEqual(removeTag(['Work', 'personal'], 'work'), ['personal'])
  assert.deepEqual(removeTag(['Work', 'personal'], '   '), ['Work', 'personal'], 'a blank tag removes nothing')
}

// Controls: canonical tags, the all filter and other tags behave as before.
{
  assert.equal(projectMatchesTag({ tags: ['Work'] }, ALL_FILTER), true)
  assert.equal(projectMatchesTag({ tags: ['Work'] }, 'personal'), false)
  assert.deepEqual(toggleTag(['work'], 'personal'), ['work', 'personal'])
  assert.equal(hasUntaggedProjects([{ tags: ['Work'] }]), false)
}

console.log('project tags: saved case and spacing variants filter, toggle and remove as their canonical tag')
