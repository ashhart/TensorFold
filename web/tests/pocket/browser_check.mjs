/** Checks the page in a real browser. Usage: node browser_check.mjs [BROWSER [FLAG...]]; the address goes last. */
import { spawn } from 'node:child_process'
import { serveCheck } from './check_server.mjs'

const [command, ...flags] = process.argv.slice(2)
const check = await serveCheck({ say: (line) => console.log(line) })
let browser = null
if (command) {
  check.expectPage()
  browser = spawn(command, [...flags, check.url], { stdio: 'ignore' })
  browser.on('error', (error) => check.fail(`the browser did not start: ${error.message}`))
  browser.on('exit', (code) => { if (code) check.fail(`the browser ended with code ${code}`) })
} else {
  console.log(`Open ${check.url} in the browser to check. Ctrl-C stops waiting.`)
}
process.exitCode = await check.finished ? 0 : 1
browser?.kill()
check.close()
