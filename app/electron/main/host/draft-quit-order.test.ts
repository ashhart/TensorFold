import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import ts from 'typescript'
import { headlessBootstrapMessages, prepareHeadlessRemoteControl } from './headless-bootstrap'

// Execute the production callbacks with inert lifecycle collaborators. Importing
// main-app would launch Electron; AST extraction keeps this seam isolated.
function parseComposition(name: string): ts.SourceFile {
  const file = path.join(process.cwd(), 'electron/main/composition', name)
  return ts.createSourceFile(file, readFileSync(file, 'utf8'), ts.ScriptTarget.Latest, true)
}
const tree = parseComposition('shutdown.ts')
const startup = parseComposition('startup.ts')
function find(predicate: (node: ts.Node) => boolean, source = tree): ts.Node {
  let result: ts.Node | undefined
  const visit = (node: ts.Node) => { if (predicate(node)) result = node; ts.forEachChild(node, visit) }
  visit(source); assert.ok(result); return result
}
function compile(node: ts.Node): string {
  return ts.transpileModule(ts.createPrinter().printNode(ts.EmitHint.Unspecified, node, tree), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } }).outputText
}
const readyCallback = find((node) => ts.isArrowFunction(node) && ts.isCallExpression(node.body) && node.body.expression.getText(startup) === 'bootAppState', startup) as ts.ArrowFunction
const headlessImport = find((node) => ts.isImportDeclaration(node) && ts.isStringLiteral(node.moduleSpecifier) && node.moduleSpecifier.text === '../host/headless-bootstrap', startup)
const printer = ts.createPrinter()
const readySource = ts.transpileModule(`${printer.printNode(ts.EmitHint.Unspecified, headlessImport, startup)}\nreturn (${printer.printNode(ts.EmitHint.Unspecified, readyCallback, startup)});`, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const bootOptions = (readyCallback.body as ts.CallExpression).arguments[0] as ts.ObjectLiteralExpression
const collaboratorNames = bootOptions.properties.flatMap((property) => {
  if (ts.isShorthandPropertyAssignment(property)) return [property.name.text]
  return ts.isPropertyAssignment(property) && ts.isIdentifier(property.initializer) ? [property.initializer.text] : []
})
collaboratorNames.push('agent', 'workspaceApi', 'appWindowApi', 'desktopModeRuntime', 'automationApi', 'botPollingApi', 'jobControlApi', 'roomJobApi')
const parameterNames = [...new Set(collaboratorNames)].filter((name) => !['HEADLESS_MODE', 'headlessBootstrapMessages', 'prepareHeadlessRemoteControl'].includes(name))
const inert: (...args: unknown[]) => unknown = new Proxy((..._args: unknown[]) => {}, { get: () => inert })
const recoverInterruptedConnectorDeliveries = async () => {}
type CapturedBoot = { HEADLESS_MODE: boolean; prepareHeadlessRemoteControl: typeof prepareHeadlessRemoteControl; headlessBootstrapMessages: typeof headlessBootstrapMessages; recoverConnectorDeliveries: typeof recoverInterruptedConnectorDeliveries }
function captureReadyCallback(headless: boolean, bootAppState: (deps: CapturedBoot) => unknown) {
  const load = (specifier: string) => {
    assert.equal(specifier, '../host/headless-bootstrap')
    return { headlessBootstrapMessages, prepareHeadlessRemoteControl }
  }
  return new Function('require', 'exports', 'bootAppState', 'HEADLESS_MODE', ...parameterNames, readySource)(
    load, {}, bootAppState, headless, ...parameterNames.map((name) => name === 'recoverInterruptedConnectorDeliveries' ? recoverInterruptedConnectorDeliveries : inert),
  ) as () => unknown
}
for (const headless of [false, true]) {
  const boots: CapturedBoot[] = []
  await captureReadyCallback(headless, (deps) => { boots.push(deps) })()
  assert.equal(boots.length, 1)
  assert.equal(boots[0].HEADLESS_MODE, headless, 'app-ready preserves GUI/headless boot selection')
  assert.equal(boots[0].prepareHeadlessRemoteControl, prepareHeadlessRemoteControl)
  assert.equal(boots[0].headlessBootstrapMessages, headlessBootstrapMessages, 'app-ready resolves the imported bootstrap messages instead of a free identifier')
  assert.equal(boots[0].recoverConnectorDeliveries, recoverInterruptedConnectorDeliveries, 'app-ready wires the durable interrupted-send recovery callback')
}
const registration = compile(find((node) => ts.isCallExpression(node) && node.expression.getText(tree) === 'app.on' && node.arguments[0]?.getText(tree) === "'before-quit'"))
const resume = compile(find((node) => ts.isFunctionDeclaration(node) && node.name?.text === 'resumeAfterFailedQuit'))
let handler!: (event: { preventDefault(): void }) => void
let log: string[] = [], hold: string | null = null, enabled = true
const gate = (name: string) => (event: { preventDefault(): void }) => { log.push(name); if (hold === name) { event.preventDefault(); return true }; return false }
const teardown = (name: string) => () => { log.push(name) }
const store = { win: { isDestroyed: () => false, setEnabled(value: boolean) { enabled = value; log.push(`enabled:${value}`) } } }
const collaborators: Record<string, unknown> = {
  app: { on(_name: string, callback: typeof handler) { handler = callback } }, store,
  quitAdmissionPause: null, workspaceMutationGuard: { pauseAdmission() { log.push('pause-admission'); return { release() {} } } },
  aborters: new Map([['thread', { abort: teardown('abort-thread') }]]), roomAborters: new Map([['room', { abort: teardown('abort-room') }]]), missionAborters: new Map([['mission', { abort: teardown('abort-mission') }]]),
  automationRuntime: { abortAll: teardown('abort-automation') },
  telegramRemoteRuntime: { cancelPending: teardown('abort-telegram-remote') },
  deferLearningQuit: gate('learning'), deferQuestionQuit: gate('questions'), deferPhoneQuit: gate('phone'), deferBotVmQuit: gate('vm'), deferDocumentQuit: gate('documents'), deferDraftQuit: gate('drafts'),
  desktopModeRuntime: { dispose: teardown('dispose-desktop') }, botPollingApi: { stopBotControlPolling: teardown('stop-polling') },
  stopAllWhatsAppBridges: teardown('stop-whatsapp'), closeBrowserAutomationSessions: teardown('stop-browser'), stopCaffeinate: teardown('stop-power'), shutdownComputerUse: teardown('stop-computer'),
  attachmentTextService: { shutdown: teardown('stop-ocr') }, killAllTerminals: teardown('stop-terminal'), closeAllCodexAppServerSessions: teardown('stop-codex'),
  engineService: () => ({ shutdown: teardown('stop-engine') }), mcpHost: { shutdown: async () => { log.push('stop-mcp') } }, webhookServer: { stop: async () => { log.push('stop-webhooks') } }, mobileBridgeRuntime: { stop: async () => { log.push('stop-mobile') } }, remoteServer: { stop: async () => { log.push('stop-remote') } },
}
new Function(...Object.keys(collaborators), registration)(...Object.values(collaborators))
const gates = ['learning', 'questions', 'phone', 'vm', 'documents', 'drafts']
for (const name of gates) {
  hold = name; log = []; enabled = true; let prevented = 0
  handler({ preventDefault() { prevented++ } })
  assert.equal(enabled, false, 'native input is frozen before an asynchronous Quit fence')
  assert.equal(log[0], 'enabled:false')
  assert.ok(log.indexOf('abort-telegram-remote') > log.indexOf('enabled:false') && log.indexOf('abort-telegram-remote') < log.indexOf('learning'), 'remote inference is cancelled after input freezes and before any asynchronous quit fence or draft flush')
  assert.deepEqual(log.filter((entry) => gates.includes(entry)), gates.slice(0, gates.indexOf(name) + 1), 'draft flush is last, after every device/model fence')
  assert.equal(prevented, 1)
  assert.equal(log.includes('dispose-desktop'), false, 'no final teardown while any fence is pending')
}
hold = null; log = []
handler({ preventDefault() { throw new Error('Settled Quit should proceed') } })
assert.deepEqual(log.filter((entry) => gates.includes(entry)), gates)
assert.ok(log.indexOf('drafts') < log.indexOf('dispose-desktop'))
assert.ok(log.includes('stop-ocr') && log.includes('stop-engine'))
let released = 0
const resumeFixture = new Function('store', 'userQuestions', 'phones', 'botVms', 'resumeDocumentLibrary', 'resumeModelQualifications', 'resumeModelHelpers', 'release', 'resumeQuickAsk', `
let documentQuitSettled = true, draftQuitSettled = true, questionQuitSettled = true, phoneQuitSettled = true, botVmQuitSettled = true;
let quitAdmissionPause = { release };
${resume}
resumeAfterFailedQuit();
return { documentQuitSettled, draftQuitSettled, questionQuitSettled, phoneQuitSettled, botVmQuitSettled, quitAdmissionPause };
`)
log = []; enabled = false
const flags = resumeFixture(store, { resume: teardown('resume-questions') }, { service: { resume: teardown('resume-phone') } }, { resume: teardown('resume-vm') }, teardown('resume-documents'), teardown('resume-qualifications'), teardown('resume-helpers'), () => { released++ }, teardown('resume-quick-ask'))
assert.ok(log.includes('resume-quick-ask'), 'A failed Quit restores Quick Ask admission and input')
assert.equal(enabled, true, 'a failed Quit restores native input')
assert.deepEqual(flags, { documentQuitSettled: false, draftQuitSettled: false, questionQuitSettled: false, phoneQuitSettled: false, botVmQuitSettled: false, quitAdmissionPause: null })
assert.equal(released, 1)
console.log('Production app-ready and Quit callbacks: imported boot collaborators, GUI/headless selection, native input freeze, model/device fences, final draft flush and failed-Quit recovery passed')
