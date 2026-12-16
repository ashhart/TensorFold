import { currentIntlLocale } from '../lib/preferences/current-locale'
import { statusText } from '../lib/preferences/display'
import { OriginalDiagnostic } from './OriginalDiagnostic'
import { useAuthoredText } from '../lib/preferences/useAuthoredText'
import { useEffect, useRef, useState } from 'react'
import clsx from 'clsx'
import { Icon } from '../lib/icons'
import { BrandIcon, connectorBrand } from '../lib/brand'
import { Button, Input, Toggle } from './ui'
import { api } from '../lib/ipc'
import { useStore, requestConnectorSetup } from '../lib/store'
import { CONNECTOR_CATALOG, CONNECTOR_SETUP_IDS } from '../../shared/connector-catalog'
import { WebhooksPanel } from './WebhooksPanel'
import { Labeled, McpTransportFields } from './McpTransportFields'
import type { AssistantControlSnapshot, McpServerConfig, McpServerStatus, McpSnapshot, WebhookSnapshot } from '../lib/types'
import { BUILTIN_CAPABILITIES, type BuiltInCapability } from '../lib/capabilities'
import { formatMcpArguments, matchesPluginSearch, parseMcpArguments } from '../lib/plugin-library'
import { CapabilityTile, ExecutableTrustCard, LibraryEmpty, SourceCapabilityCard, capabilityHealthCheck, pluginTrustItem, scriptTrustItem, sourceCards, type ExecutableTrustItem } from './PluginLibraryCards'

const CONNECTORS = CONNECTOR_SETUP_IDS.map((id) => {  return (({ id, name: CONNECTOR_CATALOG[id].name, tag: CONNECTOR_CATALOG[id].tag, desc: CONNECTOR_CATALOG[id].description })) })

const LIBRARY_TABS = ['Built-in', 'Installed', 'Connections', 'Advanced'] as const
type LibraryTab = typeof LIBRARY_TABS[number]

const MCP_STATUS_COLOR: Record<McpServerStatus, string> = {
  connected: 'bg-positive',
  connecting: 'bg-warn',
  stopped: 'bg-ink-4',
  error: 'bg-danger',
}

type McpDraft = Partial<McpServerConfig> & { argsText?: string; envAllowlistText?: string }

export function Plugins() {
  const tx = useAuthoredText()
  const settings = useStore((s) => s.settings)
  const status = useStore((s) => s.status)
  const threads = useStore((s) => s.threads)
  const [tab, setTab] = useState<LibraryTab>('Built-in')
  const [query, setQuery] = useState('')
  const [snapshot, setSnapshot] = useState<AssistantControlSnapshot | null>(null)
  const [mcp, setMcp] = useState<McpSnapshot | null>(null)
  const [webhooks, setWebhooks] = useState<WebhookSnapshot | null>(null)
  const [mcpBusy, setMcpBusy] = useState<string | null>(null)
  const [mcpDraft, setMcpDraft] = useState<McpDraft | null>(null)
  const [settingsBusy, setSettingsBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [loadErrors, setLoadErrors] = useState<string[]>([])
  const [loading, setLoading] = useState(true)
  const settingsLock = useRef(false)
  const mcpLock = useRef(false)
  const refreshId = useRef(0)
  const activeRuns = threads.some((thread) => ['thinking', 'streaming', 'tool', 'awaiting'].includes(status[thread.id] ?? (thread.status === 'running' ? 'thinking' : 'idle')))
  const executableTrustItems = [
    ...(settings?.capabilities?.packagedPlugins ?? []).map(pluginTrustItem),
    ...(settings?.capabilities?.localScripts ?? []).map(scriptTrustItem),
  ]
  const builtins = BUILTIN_CAPABILITIES.filter((item) => matchesPluginSearch(query, item.name, item.description, item.mention))
  const installed = executableTrustItems.filter((item) => matchesPluginSearch(query, item.name, item.description, item.kind, ...item.tools))
  const connectors = CONNECTORS.filter((item) => matchesPluginSearch(query, item.name, item.desc, item.tag))
  const servers = mcp?.servers.filter((item) => matchesPluginSearch(query, item.name, item.url || '', item.command, ...item.args)) ?? []

  const refreshLibrary = async () => {
    const id = ++refreshId.current
    setLoading(true)
    const next = await Promise.allSettled([api.getAssistantSnapshot(), api.getMcpSnapshot(), api.getWebhooks()])
    if (refreshId.current !== id) return
    const labels = ['Connections', 'MCP servers', 'Webhooks']
    const failures: string[] = []
    next.forEach((result, i) => {
      if (result.status === 'rejected') failures.push(`${labels[i]}: ${message(result.reason)}`)
    })
    if (next[0].status === 'fulfilled') setSnapshot(next[0].value)
    if (next[1].status === 'fulfilled') setMcp(next[1].value)
    if (next[2].status === 'fulfilled') setWebhooks(next[2].value)
    setLoadErrors(failures)
    setLoading(false)
  }
  useEffect(() => {
    void refreshLibrary()
    return () => { refreshId.current++ }
  }, [])

  const changeSettings = async (update: (current: NonNullable<typeof settings>) => NonNullable<typeof settings>) => {
    if (settingsLock.current || activeRuns) return
    const current = useStore.getState().settings
    if (!current) return
    settingsLock.current = true
    setSettingsBusy(true)
    setError(null)
    try { await useStore.getState().saveSettings(update(current)) }
    catch (reason) { setError(message(reason)) }
    finally { settingsLock.current = false; setSettingsBusy(false) }
  }
  const updateCapabilityEnabled = (capabilityId: string, enabled: boolean) => changeSettings((current) => {
    const disabled = new Set(current.capabilities.disabledCapabilityIds)
    if (enabled) disabled.delete(capabilityId)
    else disabled.add(capabilityId)
    // A setup check made before the toggle describes the old state, so drop it instead of showing it as current.
    const health = Object.fromEntries(Object.entries(current.capabilities.health).filter(([id]) => id !== capabilityId))
    return { ...current, capabilities: { ...current.capabilities, disabledCapabilityIds: [...disabled], health } }
  })
  const checkCapability = (capability: BuiltInCapability, enabled: boolean) => changeSettings((current) => ({
    ...current, capabilities: { ...current.capabilities, health: { ...current.capabilities.health, [capability.id]: capabilityHealthCheck(capability, enabled) } },
  }))
  const updateExecutableEnabled = (item: ExecutableTrustItem, enabled: boolean) => changeSettings((current) => ({
    ...current,
    capabilities: item.source === 'plugin'
      ? { ...current.capabilities, packagedPlugins: current.capabilities.packagedPlugins.map((plugin) => plugin.id === item.id ? { ...plugin, enabled: enabled && plugin.trusted === true } : plugin) }
      : { ...current.capabilities, localScripts: current.capabilities.localScripts.map((script) => script.id === item.id ? { ...script, enabled } : script) },
  }))
  const startMcpDraft = (server?: McpServerConfig) => {
    setMcpDraft(server ? { ...server, env: undefined, argsText: formatMcpArguments(server.args), envAllowlistText: server.dockerGateway?.envAllowlist?.join(', ') ?? '' } : {
      name: 'New MCP server',
      transport: 'stdio',
      launchMode: 'direct',
      command: '',
      args: [],
      argsText: '',
      cwd: '',
      dockerGateway: null,
      envAllowlistText: '',
      enabled: true,
      autoConnect: false,
      approvalMode: 'ask',
    })
  }
  const saveMcpDraft = async () => {
    if (!mcpDraft || mcpLock.current) return
    mcpLock.current = true
    refreshId.current++
    setLoading(false)
    setMcpBusy('save')
    setError(null)
    try {
      const payload: Partial<McpServerConfig> = {
        id: mcpDraft.id,
        name: mcpDraft.name?.trim() || 'MCP server',
        transport: mcpDraft.transport === 'streamable_http' ? 'streamable_http' : 'stdio',
        url: mcpDraft.url,
        headers: mcpDraft.headers,
        allowPrivateNetwork: mcpDraft.allowPrivateNetwork === true,
        command: mcpDraft.command?.trim() || '',
        args: mcpDraft.transport === 'streamable_http' ? [] : parseMcpArguments(mcpDraft.argsText || ''),
        cwd: mcpDraft.cwd?.trim() || null,
        launchMode: mcpDraft.launchMode === 'docker_gateway' ? 'docker_gateway' : 'direct',
        dockerGateway: mcpDraft.launchMode === 'docker_gateway'
          ? {
              image: mcpDraft.dockerGateway?.image?.trim() || '',
              network: mcpDraft.dockerGateway?.network ?? 'none',
              readOnlyRootfs: mcpDraft.dockerGateway?.readOnlyRootfs !== false,
              envAllowlist: splitCsv(mcpDraft.envAllowlistText || ''),
              mounts: mcpDraft.dockerGateway?.mounts ?? [],
              workdir: mcpDraft.dockerGateway?.workdir ?? null,
            }
          : null,
        enabled: mcpDraft.enabled ?? true,
        autoConnect: mcpDraft.autoConnect ?? false,
        approvalMode: mcpDraft.approvalMode ?? 'ask',
      }
      setMcp(await api.saveMcpServer(payload))
      setMcpDraft(null)
    } catch (reason) {
      setError(message(reason))
    } finally {
      mcpLock.current = false
      setMcpBusy(null)
    }
  }
  const withMcpBusy = async (label: string, action: () => Promise<McpSnapshot>) => {
    if (mcpLock.current) return
    mcpLock.current = true
    refreshId.current++
    setLoading(false)
    setMcpBusy(label)
    setError(null)
    try { setMcp(await action()) }
    catch (reason) { setError(message(reason)) }
    finally { mcpLock.current = false; setMcpBusy(null) }
  }
  const testMcpTool = (callName: string) => withMcpBusy(`test:${callName}`, async () => {
    const result = await api.testMcpTool(callName)
    const next = await api.getMcpSnapshot()
    if (!result.ok) { setMcp(next); throw new Error(result.output || tx("The tool check failed.")) }
    return next
  })

  return (
    <div className="scroll-thin h-full overflow-y-auto xl:pr-[304px]">
      <div className="mx-auto w-full max-w-[800px] px-4 py-7 sm:px-7 sm:py-9">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h1 className="text-[20px] font-semibold tracking-[-0.02em] text-ink">{tx("Plugins")}</h1>
            <p className="mt-1 text-[13px] leading-relaxed text-ink-2">{tx("Choose the tools and connections your assistant can use.")}</p>
          </div>
          <Button variant="ghost" size="sm" icon="refresh" disabled={loading || !!mcpBusy} onClick={() => void refreshLibrary()}>{loading ? tx("Checking") : tx("Refresh status")}</Button>
        </div>
        <nav aria-label={tx("Plugin categories")} className="mt-6 grid grid-cols-2 gap-1 rounded-xl border border-line bg-card-2 p-1 sm:grid-cols-4">
          {LIBRARY_TABS.map((name) => <button key={name} type="button" aria-pressed={tab === name} onClick={() => setTab(name)} className={clsx('rounded-lg px-3 py-2 text-[13px] font-medium transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent', tab === name ? 'bg-card text-ink shadow-card' : 'text-ink-2 hover:bg-ink-5 hover:text-ink')}>
            {name}{name === 'Installed' && executableTrustItems.length > 0 ? ` · ${executableTrustItems.length}` : ''}
          </button>)}
        </nav>
        <div className="relative mt-4">
          <Icon name="search" size={16} className="pointer-events-none absolute left-3 top-2.5 text-ink-2" />
          <Input aria-label={tx("Search plugins and connections")} value={query} onChange={(event) => setQuery(event.target.value)} placeholder={tab === 'Built-in' ? tx("Search built-in tools") : tab === 'Installed' ? tx("Search installed plugins and scripts") : tab === 'Connections' ? tx("Search connections") : tx("Search MCP servers and services")} className="pl-9" />
        </div>
        {(error || loadErrors.length > 0) && <div role="alert" className="mt-3 rounded-xl border border-danger/30 bg-danger/5 p-3 text-[13px] leading-relaxed text-danger">
          {error && <p>{<OriginalDiagnostic>{error}</OriginalDiagnostic>}</p>}{loadErrors.map((detail) => <p key={detail}>{detail}</p>)}
          {loadErrors.length > 0 && <button type="button" className="mt-2 font-medium underline" disabled={loading} onClick={() => void refreshLibrary()}>{tx("Retry status check")}</button>}
        </div>}
        {activeRuns && (tab === 'Built-in' || tab === 'Installed') && <p role="status" className="mt-3 text-[13px] leading-relaxed text-ink-2">{tx("Finish or stop active tasks before changing tools, because settings changes reload registered plugins.")}</p>}

        {tab === 'Built-in' && <section aria-label={tx("Built-in tools")} className="mt-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-[14px] font-medium text-ink">{tx("Included with TensorFold")}</h2>
            <span className="text-[12px] text-ink-2">{BUILTIN_CAPABILITIES.filter((item) => item.status === 'available').length} {tx("available · ")}{BUILTIN_CAPABILITIES.filter((item) => item.status === 'contract').length} {tx("need a worker")}</span>
          </div>
          <p className="mt-1 text-[13px] leading-relaxed text-ink-2">{tx("Type ")}<span className="font-mono">@</span> {tx("in a chat to select a tool; access still follows your approval settings.")}</p>
          <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
            {builtins.map((capability) => {
              const enabled = !(settings?.capabilities?.disabledCapabilityIds ?? []).includes(capability.id)
              return <CapabilityTile key={capability.id} capability={capability} enabled={enabled} health={settings?.capabilities?.health?.[capability.id]} disabled={!settings || settingsBusy || activeRuns} onToggle={(next) => void updateCapabilityEnabled(capability.id, next)} onCheck={() => void checkCapability(capability, enabled)} />
            })}
          </div>
          {!builtins.length && <LibraryEmpty title={tx("No built-in tools match")} detail="Try another name, such as browser or documents." />}
        </section>}

        {tab === 'Installed' && <section aria-label={tx("Installed plugins")} className="mt-5">
          <h2 className="text-[14px] font-medium text-ink">{tx("On this Mac")}</h2>
          <p className="mt-1 text-[13px] leading-relaxed text-ink-2">{tx("Manage existing local plugin and script registrations; enabling a trusted plugin loads its code into the app.")}</p>
          <div className="mt-3 space-y-3">{installed.map((item) => <ExecutableTrustCard key={item.key} item={item} disabled={!settings || settingsBusy || activeRuns} onToggle={(enabled) => void updateExecutableEnabled(item, enabled)} />)}</div>
          {!installed.length && <LibraryEmpty title={query.trim() ? tx("No installed plugins match") : tx("No local plugins registered")} detail={query.trim() ? 'Try another name or clear your search.' : 'Built-in tools are available in the first tab; external tool servers can be configured in Advanced.'} />}
          <p className="mt-3 text-[12px] leading-relaxed text-ink-2">{tx("Plugin registration does not isolate code or confirm successful loading; review the source before approving trust.")}</p>
        </section>}

        {tab === 'Connections' && <section aria-label={tx("Connections")} className="mt-5">
          <h2 className="text-[14px] font-medium text-ink">{tx("Connect your services")}</h2>
          <p className="mt-1 text-[13px] leading-relaxed text-ink-2">{tx("Setup opens the connection settings with credential fields, scope controls and connection checks.")}</p>
          <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
            {connectors.map((connector) => {
              const contract = snapshot?.connectors.find((item) => item.id === connector.id)
              const state = contract?.status
              const label = !snapshot ? tx("Status unavailable") : state === 'mock' ? tx("Demo connection") : state === 'connected' ? tx("Connected") : state === 'error' ? tx("Needs attention") : tx("Not connected")
              return <div key={connector.id} className="flex flex-col rounded-xl border border-line bg-card p-4 shadow-card">
                <div className="flex items-start gap-3">
                  <BrandIcon brand={connectorBrand(connector.id)} size={36} />
                  <div className="min-w-0"><h3 className="text-[14px] font-medium text-ink">{connector.name}</h3><p className="mt-0.5 text-[12px] text-ink-2">{connector.tag}</p></div>
                </div>
                <p className="mt-3 flex-1 text-[13px] leading-relaxed text-ink-2">{connector.desc}</p>
                {contract?.error && <p className="mt-2 break-words text-[13px] text-danger">{<OriginalDiagnostic>{contract.error}</OriginalDiagnostic>}</p>}
                <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-3">
                  <span className={clsx('text-[12px]', state === 'connected' ? 'text-positive' : state === 'error' ? 'text-danger' : 'text-ink-2')}>{label}</span>
                  <Button variant="default" size="xs" icon="chevronRight" onClick={() => { requestConnectorSetup(connector.id); useStore.getState().setView({ name: 'settings', section: 'connectors' }) }}>{state === 'connected' ? tx("Manage") : tx("Set up")}</Button>
                </div>
              </div>
            })}
          </div>
          {!connectors.length && <LibraryEmpty title={tx("No connections match")} detail="Try another service name or clear your search." />}
        </section>}

        {tab === 'Advanced' && <section aria-label={tx("Advanced plugin connections")}>
        <div className="mt-5 flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 className="text-[14px] font-medium text-ink">{tx("MCP servers")}</h2>
            <p className="mt-1 text-[13px] text-ink-2">{tx("Connect a tool server; use Ask to review each action, or explicitly choose Trusted.")}</p>
          </div>
          <div className="flex gap-2">
            <Button variant="default" icon="play" disabled={!!mcpBusy || !mcp?.servers.length} onClick={() => withMcpBusy('refresh', () => api.refreshMcpServer())}>{mcpBusy === 'refresh' ? tx("Refreshing") : tx("Refresh")}</Button>
            <Button variant="primary" icon="plus" disabled={!!mcpBusy} onClick={() => startMcpDraft()}>{tx("Add server")}</Button>
          </div>
        </div>

        <div className="mt-3 rounded-xl border border-line bg-card-2 px-3.5 py-2.5 text-[13px] text-ink-2">
          {mcp ? tx("{value0}/{value1} servers connected · {value2} tools · {value3} resources · {value4} prompts.", { value0: mcp.servers.filter((server) => server.runtime.status === 'connected').length, value1: mcp.servers.length, value2: mcp.tools.length, value3: mcp.resources.length, value4: mcp.prompts.length }) : loading ? tx("Checking MCP servers…") : tx("MCP status unavailable; retry the status check.")}
        </div>

        {mcpDraft && (
          <fieldset disabled={!!mcpBusy} className="mt-3 min-w-0 rounded-xl border border-accent/40 bg-card p-3.5 shadow-card">
            <div className="mb-3 flex items-center justify-between">
              <div>
                <div className="text-[13px] font-medium text-ink">{mcpDraft.id ? tx("Edit MCP server") : tx("New MCP server")}</div>
                <div className="text-[13px] text-ink-2">{tx("Connect a local process or a Streamable HTTP endpoint.")}</div>
              </div>
              <Button variant="ghost" size="sm" disabled={!!mcpBusy} onClick={() => setMcpDraft(null)}>{tx("Cancel")}</Button>
            </div>
            <McpTransportFields draft={mcpDraft} change={(patch) => setMcpDraft({ ...mcpDraft, ...patch })} />
            {mcpDraft.transport !== 'streamable_http' && <div className="mt-3 rounded-xl border border-line bg-card-2 p-3">
              <div className="mb-2 flex flex-wrap items-center gap-2">
                <span className="text-[13px] font-medium text-ink-2">{tx("Launch mode")}</span>
                <button onClick={() => setMcpDraft({ ...mcpDraft, launchMode: 'direct', dockerGateway: null })} className={clsx('rounded-lg px-2.5 py-1.5 text-[13px] font-medium transition-colors', (mcpDraft.launchMode ?? 'direct') !== 'docker_gateway' ? 'bg-accent text-accent-ink' : 'bg-ink-5 text-ink-2 hover:text-ink')}>{tx("Direct")}</button>
                <button onClick={() => setMcpDraft({ ...mcpDraft, launchMode: 'docker_gateway', dockerGateway: { image: mcpDraft.dockerGateway?.image ?? '', network: mcpDraft.dockerGateway?.network ?? 'none', readOnlyRootfs: mcpDraft.dockerGateway?.readOnlyRootfs !== false, envAllowlist: splitCsv(mcpDraft.envAllowlistText || ''), mounts: mcpDraft.dockerGateway?.mounts ?? [], workdir: mcpDraft.dockerGateway?.workdir ?? null } })} className={clsx('rounded-lg px-2.5 py-1.5 text-[13px] font-medium transition-colors', mcpDraft.launchMode === 'docker_gateway' ? 'bg-accent text-accent-ink' : 'bg-ink-5 text-ink-2 hover:text-ink')}>{tx("Docker gateway")}</button>
              </div>
              {mcpDraft.launchMode === 'docker_gateway' && (
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <Labeled label={tx("Docker image digest")}><Input value={mcpDraft.dockerGateway?.image || ''} onChange={(e) => setMcpDraft({ ...mcpDraft, dockerGateway: { ...(mcpDraft.dockerGateway ?? { network: 'none', readOnlyRootfs: true, mounts: [], envAllowlist: [] }), image: e.target.value } })} placeholder={tx("mcp/server@sha256:…")} spellCheck={false} /></Labeled>
                  <Labeled label={tx("Env allowlist")}><Input value={mcpDraft.envAllowlistText || ''} onChange={(e) => setMcpDraft({ ...mcpDraft, envAllowlistText: e.target.value })} placeholder={"API_TOKEN, TENANT_ID"} spellCheck={false} /></Labeled>
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-[13px] text-ink-2">{tx("Network")}</span>
                    {(['none', 'bridge'] as const).map((mode) => (
                      <button key={mode} onClick={() => setMcpDraft({ ...mcpDraft, dockerGateway: { ...(mcpDraft.dockerGateway ?? { image: '', readOnlyRootfs: true, mounts: [], envAllowlist: [] }), network: mode } })} className={clsx('rounded-lg px-2.5 py-1.5 text-[13px] font-medium transition-colors', (mcpDraft.dockerGateway?.network ?? 'none') === mode ? 'bg-accent text-accent-ink' : 'bg-ink-5 text-ink-2 hover:text-ink')}>{mode}</button>
                    ))}
                    {mcpDraft.dockerGateway?.network === 'host' && <span className="text-[12px] text-danger">{tx("Host networking is blocked; choose none or bridge.")}</span>}
                  </div>
                  <SwitchRow label={tx("Read-only rootfs")} checked={mcpDraft.dockerGateway?.readOnlyRootfs !== false} onChange={(readOnlyRootfs) => setMcpDraft({ ...mcpDraft, dockerGateway: { ...(mcpDraft.dockerGateway ?? { image: '', network: 'none', mounts: [], envAllowlist: [] }), readOnlyRootfs } })} />
                </div>
              )}
            </div>}
            <div className="mt-3 flex flex-wrap items-center gap-4">
              <SwitchRow label={tx("Enabled")} checked={mcpDraft.enabled ?? true} onChange={(enabled) => setMcpDraft({ ...mcpDraft, enabled })} />
              <SwitchRow label={tx("Auto-connect")} checked={mcpDraft.autoConnect ?? false} onChange={(autoConnect) => setMcpDraft({ ...mcpDraft, autoConnect })} />
              <div className="flex items-center gap-2">
                <span className="text-[13px] text-ink-2">{tx("Policy")}</span>
                <button onClick={() => setMcpDraft({ ...mcpDraft, approvalMode: 'ask' })} className={clsx('rounded-lg px-2.5 py-1.5 text-[13px] font-medium transition-colors', (mcpDraft.approvalMode ?? 'ask') === 'ask' ? 'bg-accent text-accent-ink' : 'bg-ink-5 text-ink-2 hover:text-ink')}>{tx("Ask")}</button>
                <button onClick={() => setMcpDraft({ ...mcpDraft, approvalMode: 'trusted' })} className={clsx('rounded-lg px-2.5 py-1.5 text-[13px] font-medium transition-colors', mcpDraft.approvalMode === 'trusted' ? 'bg-accent text-accent-ink' : 'bg-ink-5 text-ink-2 hover:text-ink')}>{tx("Trusted")}</button>
              </div>
              <Button variant="primary" size="sm" icon="check" onClick={saveMcpDraft} disabled={!!mcpBusy || (mcpDraft.transport === 'streamable_http' ? !mcpDraft.url?.trim() : !mcpDraft.command?.trim() || (mcpDraft.launchMode === 'docker_gateway' && !mcpDraft.dockerGateway?.image?.trim()))}>{mcpBusy === 'save' ? tx("Saving") : tx("Save server")}</Button>
            </div>
          </fieldset>
        )}

        {servers.length > 0 ? (
          <div className="mt-3 space-y-2.5">
            {servers.map((server) => {
              const connected = server.runtime.status === 'connected'
              return (
                <div key={server.id} className="rounded-xl border border-line bg-card p-3.5 shadow-card">
                  <div className="flex flex-col items-start gap-3 sm:flex-row">
                    <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-ink-5 text-ink-2"><Icon name="plug" size={18} /></span>
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-[14px] font-medium text-ink">{server.name}</span>
                        <span className="flex items-center gap-1.5 text-[12px] text-ink-2"><span className={clsx('h-1.5 w-1.5 rounded-full', MCP_STATUS_COLOR[server.runtime.status])} />{statusText(server.runtime.status, tx)}</span>
                        {server.launchMode === 'docker_gateway' && <span className="rounded-md bg-ink-5 px-1.5 py-0.5 text-[12px] font-medium text-ink-2">{tx("docker gateway")}</span>}
                        {server.approvalMode === 'trusted' && <span className="rounded-md bg-accent-soft px-1.5 py-0.5 text-[12px] font-medium text-accent">{tx("trusted")}</span>}
                      </div>
                      <div className="mt-1 truncate font-mono text-[13px] text-ink-2">{server.transport === 'streamable_http' ? server.url : `${server.command} ${server.args.join(' ')}`}</div>
                      {server.runtime.lastError && <div className="mt-1 text-[13px] text-danger">{<OriginalDiagnostic>{server.runtime.lastError}</OriginalDiagnostic>}</div>}
                    </div>
                    <div className="flex shrink-0 flex-wrap justify-end gap-1.5">
                      <Button variant="ghost" size="xs" icon="edit" disabled={!!mcpBusy} onClick={() => startMcpDraft(server)}>{tx("Edit")}</Button>
                      {connected
                        ? <Button variant="default" size="xs" icon="stop" disabled={!!mcpBusy} onClick={() => withMcpBusy(`disconnect:${server.id}`, () => api.disconnectMcpServer(server.id))}>{tx("Stop")}</Button>
                        : <Button variant="default" size="xs" icon="play" disabled={!!mcpBusy || !server.enabled} onClick={() => withMcpBusy(`connect:${server.id}`, () => api.connectMcpServer(server.id))}>{tx("Connect")}</Button>}
                      <Button variant="ghost" size="xs" icon="trash" disabled={!!mcpBusy} onClick={() => withMcpBusy(`delete:${server.id}`, () => api.deleteMcpServer(server.id))}>{tx("Delete")}</Button>
                    </div>
                  </div>
                  <div className="mt-3 flex flex-wrap items-center gap-2 text-[13px] text-ink-2">
                    <span>{tx("Tools: {count}", { count: server.runtime.tools.length })}</span>
                    <span>{tx("Resources: {count}", { count: server.runtime.resources.length })}</span>
                    <span>{tx("Prompts: {count}", { count: server.runtime.prompts.length })}</span>
                    {server.runtime.pid && <span>{tx("pid ")}{server.runtime.pid}</span>}
                    {server.runtime.lastConnectedAt && <span>{tx("connected ")}{new Date(server.runtime.lastConnectedAt).toLocaleTimeString(currentIntlLocale())}</span>}
                    <button disabled={!!mcpBusy} className="font-medium text-ink-2 hover:text-ink disabled:opacity-40" onClick={() => withMcpBusy(`refresh:${server.id}`, () => api.refreshMcpServer(server.id))}>{tx("refresh")}</button>
                  </div>
                  {server.runtime.tools.length > 0 && (
                    <div className="mt-2 grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                      {server.runtime.tools.slice(0, 6).map((tool) => (
                        <div key={tool.callName} className="flex items-center gap-2 rounded-lg border border-line bg-card-2 px-2.5 py-2">
                          <Icon name={tool.readOnlyHint ? 'search' : tool.destructiveHint ? 'warning' : 'terminal'} size={13} className={tool.destructiveHint ? 'text-ink-2' : 'text-ink-2'} />
                          <div className="min-w-0 flex-1">
                            <div className="truncate text-[13px] font-medium text-ink-2">{tool.title || tool.name}</div>
                            <div className="truncate font-mono text-[12px] text-ink-4">{tool.callName}</div>
                          </div>
                          {tool.readOnlyHint && <Button variant="ghost" size="xs" disabled={!!mcpBusy} onClick={() => void testMcpTool(tool.callName)}>{tx("Test")}</Button>}
                        </div>
                      ))}
                    </div>
                  )}
                  {server.runtime.logs.length > 0 && (
                    <div className="mt-2 rounded-lg bg-card-2 px-2.5 py-2 font-mono text-[12px] leading-relaxed text-ink-2">
                      {server.runtime.logs.slice(-2).map((line, i) => <div key={i} className="truncate">{line}</div>)}
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        ) : (
          <div className="mt-3 flex flex-col items-center justify-center rounded-xl border border-dashed border-line py-10 text-center">
            <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-ink-5 text-ink-2"><Icon name="grid" size={20} /></span>
            <div className="mt-2.5 text-[13px] font-medium text-ink-2">{query.trim() ? tx("No MCP servers match") : tx("No MCP servers yet")}</div>
            <div className="mt-0.5 max-w-[340px] text-[13px] text-ink-2">{query.trim() ? tx("Try another server name or clear your search.") : tx("Add a local or HTTP MCP server to make tools available to Chat and Code runs.")}</div>
          </div>
        )}
        <h2 className="mt-7 text-[14px] font-medium text-ink">{tx("Runtime status")}</h2>
        <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
          {sourceCards(snapshot, mcp, webhooks).filter((card) => matchesPluginSearch(query, card.title, card.detail, card.tools)).map((card) => <SourceCapabilityCard key={card.title} {...card} />)}
        </div>
        {matchesPluginSearch(query, 'webhooks incoming events endpoints') && <WebhooksPanel />}
        </section>}
      </div>
    </div>
  )
}

function SwitchRow({ label, checked, onChange }: { label: string; checked: boolean; onChange: (checked: boolean) => void }) {
  const tx = useAuthoredText()
  return (
    <div className="flex items-center gap-2">
      <Toggle label={label} checked={checked} onChange={onChange} />
      <span className="text-[13px] text-ink-2">{label}</span>
    </div>
  )
}

function message(reason: unknown): string {
  return reason instanceof Error ? reason.message : String(reason)
}

function splitCsv(value: string): string[] {
  return [...new Set(value.split(',').map((item) => item.trim()).filter(Boolean))]
}
