import assert from 'node:assert/strict'
import { buildThemeVars, swatchTextColor } from './theme'
import { PRESETS } from '../../shared/theme-presets'

const vars = (css: string) => Object.fromEntries(css.split(';').map((entry) => { const at = entry.indexOf(':'); return [entry.slice(0, at), entry.slice(at + 1)] }))
const dark = PRESETS.tensorfold.dark
const opaque = vars(buildThemeVars({ ...dark, background: '#1e1e1e', foreground: '#e7e7ec' }, true))

// Theme JSON copied from other editors may write colours as #RRGGBBAA; the alpha byte is not a colour channel.
const withAlpha = vars(buildThemeVars({ ...dark, background: '#1e1e1eff', foreground: '#E7E7ECff' }, true))
assert.equal(withAlpha['--canvas'], '#1e1e1e')
assert.equal(withAlpha['--ink'], '231 231 236')
for (const name of ['--bg', '--card', '--card-2', '--line', '--ink-4-alpha']) assert.equal(withAlpha[name], opaque[name], name)

// The short #RGBA form, and the swatch text colour, read the same colour as the opaque form.
assert.equal(vars(buildThemeVars({ ...dark, background: '#222f' }, true))['--canvas'], '#222222')
assert.equal(swatchTextColor('#ffff00ff'), swatchTextColor('#ffff00'))
assert.equal(swatchTextColor('#ffff00ff'), '#0d0d0d')

// Six- and three-digit colours read as before.
assert.equal(vars(buildThemeVars({ ...dark, background: '#222' }, true))['--canvas'], '#222222')
assert.equal(opaque['--canvas'], '#1e1e1e')
assert.equal(swatchTextColor('#111216'), '#ffffff')

console.log('theme colours with an alpha byte keep their colour')
