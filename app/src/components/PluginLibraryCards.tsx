import clsx from 'clsx'
import { Icon, type IconName } from '../lib/icons'
import { Button, Toggle } from './ui'
import { authoredText } from '../lib/preferences/language-packs'
import { useAuthoredText } from '../lib/preferences/useAuthoredText'
import { useStore as useLocaleStore } from '../lib/store'
import { executableEvidence, pluginRegistrationEnabled } from '../lib/plugin-library'
import type { AssistantControlSnapshot, CapabilityHealthState, ConnectorDefinition, ConnectorStatus, LocalScriptCapability, McpSnapshot, PackagedPluginCapability, WebhookSnapshot } from '../lib/types'
import type { BuiltInCapability } from '../lib/capabilities'

export function capabilityHealthCheck(capability: BuiltInCapability, enabled: boolean): CapabilityHealthState {
  if (!enabled) {
    return { status: 'warning', checkedAt: Date.now(), lastError: 'Capability is disabled in Settings.' }
  }
  if (capability.status === 'available') {
    return { status: 'ok', checkedAt: Date.now(), lastError: null }
  }
  return {
    status: 'warning',
    checkedAt: Date.now(),
    lastError: 'Capability contract is registered, but its worker is not installed yet.',
  }
}

function shortTime(value: number | null | undefined): string {
  if (!value) return authoredText(useLocaleStore.getState().settings?.uiPreferences?.locale, "never checked")
  const minutes = Math.max(0, Math.round((Date.now() - value) / 60_000))
  if (minutes < 1) return authoredText(useLocaleStore.getState().settings?.uiPreferences?.locale, "just now")
  if (minutes < 60) return authoredText(useLocaleStore.getState().settings?.uiPreferences?.locale, "{value0}m ago", { value0: String(minutes) })
  const hours = Math.round(minutes / 60)
  return hours < 24 ? authoredText(useLocaleStore.getState().settings?.uiPreferences?.locale, "{value0}h ago", { value0: String(hours) }) : authoredText(useLocaleStore.getState().settings?.uiPreferences?.locale, "{value0}d ago", { value0: String(Math.round(hours / 24)) })
}

export type ExecutableTrustItem = {
  key: string
  id: string
  source: 'script' | 'plugin'
  icon: IconName
  name: string
  kind: string
  enabled: boolean
  canEnable: boolean
  description: string | null
  detail: string
  evidence: string
  access: string
  checksum: string | null
  recordedAt: number | null
  tools: string[]
}

export function scriptTrustItem(script: LocalScriptCapability): ExecutableTrustItem {
  return {
    key: `script:${script.id}`, id: script.id, source: 'script', icon: 'terminal',
    name: script.name || script.id, kind: 'Local script', enabled: script.enabled !== false,
    canEnable: true, description: script.description ?? null, detail: script.path,
    evidence: executableEvidence(script), access: script.sandboxProfile ?? 'No execution profile configured',
    checksum: script.checksumSha256 ?? null, recordedAt: script.signatureVerifiedAt ?? null, tools: [],
  }
}

export function pluginTrustItem(plugin: PackagedPluginCapability): ExecutableTrustItem {
  return {
    key: `plugin:${plugin.id}`, id: plugin.id, source: 'plugin', icon: 'plug',
    name: plugin.name || plugin.id, kind: plugin.trusted ? 'Trust approved' : 'Trust required',
    enabled: pluginRegistrationEnabled(plugin), canEnable: plugin.trusted === true,
    description: plugin.description ?? null, detail: plugin.manifestPath,
    evidence: executableEvidence(plugin), access: 'Runs inside the app with host access',
    checksum: plugin.checksumSha256 ?? null, recordedAt: plugin.signatureVerifiedAt ?? null,
    tools: plugin.toolNames ?? [],
  }
}

export function CapabilityTile({
  capability,
  enabled,
  health,
  onToggle,
  onCheck,
  disabled,
}: {
  capability: BuiltInCapability
  enabled: boolean
  health?: CapabilityHealthState
  onToggle: (enabled: boolean) => void
  onCheck: () => void
  disabled: boolean
}) {
  const tx = useAuthoredText()
  const healthStatus = health?.status ?? 'unknown'
  return (
    <div className="rounded-xl border border-line bg-card p-3.5 shadow-card">
      <div className="flex items-start gap-3">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg text-white shadow-[inset_0_1px_rgba(255,255,255,.18)]" style={{ background: capability.color }}>
          <Icon name={capability.icon} size={19} strokeWidth={1.9} />
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex items-start justify-between gap-2">
            <span className="text-[14px] font-medium text-ink">{capability.name}</span>
            <Toggle disabled={disabled} checked={enabled} onChange={onToggle} label={`${enabled ? 'Disable' : 'Enable'} ${capability.name}`} />
          </div>
          <span className={clsx('mt-1 inline-block rounded-md px-1.5 py-0.5 text-[12px] font-medium', enabled && capability.status === 'available' ? 'bg-positive/10 text-positive' : 'bg-ink-5 text-ink-2')}>
            {!enabled ? tx("Disabled") : capability.status === 'available' ? tx("Available") : tx("Worker required")}
          </span>
          <p className="mt-1 text-[13px] leading-snug text-ink-2">{capability.description}</p>
          <div className="mt-2 flex items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="font-mono text-[12px] text-ink-2">@{capability.mention}</div>
              <div className={clsx("mt-0.5 text-[12px] leading-snug", healthStatus === 'error' ? 'text-danger' : 'text-ink-2')}>{health?.lastError ?? (capability.status === 'contract' ? tx("The document worker is not installed.") : tx("Uses your existing tool approval settings."))}</div>
            </div>
            <Button variant="ghost" size="xs" icon="check" className="shrink-0 whitespace-nowrap" disabled={disabled} onClick={onCheck}>{tx("Check setup")}</Button>
          </div>
        </div>
      </div>
    </div>
  )
}

export function SourceCapabilityCard({
  icon,
  title,
  status,
  statusTone,
  detail,
  provenance,
  tools,
}: {
  icon: IconName
  title: string
  status: string
  statusTone: string
  detail: string
  provenance: string
  tools: string
}) {
  const tx = useAuthoredText()
  return (
    <div className="rounded-xl border border-line bg-card p-3.5 shadow-card">
      <div className="flex items-start gap-3">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-ink-5 text-ink-2">
          <Icon name={icon} size={18} />
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[14px] font-medium text-ink">{title}</span>
            <span className={clsx('rounded-md px-1.5 py-0.5 text-[12px] font-medium', statusTone)}>{status}</span>
          </div>
          <p className="mt-1 text-[13px] leading-snug text-ink-2">{detail}</p>
          <div className="mt-2 grid grid-cols-1 gap-1 text-[12px] text-ink-2">
            <span className="truncate">{tools}</span>
            <span className="truncate font-mono">{provenance}</span>
          </div>
        </div>
      </div>
    </div>
  )
}

export function ExecutableTrustCard({ item, disabled, onToggle }: { item: ExecutableTrustItem; disabled: boolean; onToggle: (enabled: boolean) => void }) {
  const tx = useAuthoredText()
  return (
    <div className="rounded-xl border border-line bg-card p-4 shadow-card">
      <div className="flex items-start gap-3">
        <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-ink-5 text-ink-2"><Icon name={item.icon} size={18} /></span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="break-words text-[14px] font-medium text-ink">{item.name}</span>
            <span className={clsx('rounded-md px-1.5 py-0.5 text-[12px] font-medium', item.enabled ? 'bg-positive/10 text-positive' : 'bg-ink-5 text-ink-2')}>{item.enabled ? tx("Enabled in settings") : item.canEnable ? tx("Disabled") : tx("Blocked")}</span>
          </div>
          <p className="mt-1 text-[13px] leading-snug text-ink-2">{item.description || (item.source === 'plugin' ? tx("A local packaged plugin registered on this Mac.") : tx("A local script registered on this Mac."))}</p>
        </div>
        <Toggle checked={item.enabled} disabled={disabled || (!item.enabled && !item.canEnable)} label={`${item.enabled ? 'Disable' : 'Enable'} ${item.name}`} onChange={onToggle} />
      </div>
      <div className="mt-3 flex flex-wrap gap-2 text-[12px] text-ink-2">
        <span className="rounded-md bg-ink-5 px-2 py-1">{item.kind}</span>
        <span className="rounded-md bg-ink-5 px-2 py-1">{item.evidence}</span>
      </div>
      <p className="mt-2 text-[13px] leading-snug text-ink-2">{item.access}</p>
      {!item.canEnable && <p className="mt-2 text-[13px] leading-snug text-ink-2">{tx("This registration has no persisted trust approval, so it cannot load.")}</p>}
      <details className="mt-3 text-[13px] text-ink-2">
        <summary className="cursor-pointer font-medium text-ink-2">{tx("Registration details")}</summary>
        <div className="mt-2 space-y-2 rounded-lg bg-card-2 p-3">
          <div className="break-all font-mono text-[12px]">{item.detail}</div>
          {item.checksum && <div className="break-all font-mono text-[12px]">{tx("SHA-256 record: ")}{item.checksum}</div>}
          {item.recordedAt && <div>{tx("Signature record saved ")}{shortTime(item.recordedAt)}.</div>}
          {item.source === 'plugin' && <>
            <div>{item.tools.length ? tx("Configured tools: {value0}", { value0: item.tools.join(', ') }) : tx("No tool names recorded in settings.")}</div>
            <p>{tx("Configured metadata does not confirm successful loading or restrict host access.")}</p>
          </>}
        </div>
      </details>
    </div>
  )
}

export function LibraryEmpty({ title, detail }: { title: string; detail: string }) {
  const tx = useAuthoredText()
  return <div className="mt-4 rounded-xl border border-dashed border-line px-5 py-10 text-center">
    <Icon name="plug" size={24} className="mx-auto text-ink-2" />
    <p className="mt-3 text-[14px] font-medium text-ink-2">{title}</p>
    <p className="mx-auto mt-1 max-w-[380px] text-[13px] leading-relaxed text-ink-2">{detail}</p>
  </div>
}

function connectorStatusTone(status: ConnectorStatus | 'inactive'): string {
  if (status === 'connected') return 'bg-positive/10 text-positive'
  if (status === 'error') return 'bg-danger/10 text-danger'
  return 'bg-ink-5 text-ink-2'
}

function connectorCapabilityDetail(connector: ConnectorDefinition | null | undefined, fallback: string): string {
  if (!connector) return fallback
  if (connector.error) return connector.error
  return connector.description
}

function connectorToolLabel(connector: ConnectorDefinition | null | undefined): string {
  if (!connector) return '0 tools registered'
  const approvals = connector.pendingApprovals ? ` · ${connector.pendingApprovals} approvals` : ''
  return `${connector.tools.length} tool${connector.tools.length === 1 ? '' : 's'}${approvals}`
}

export function sourceCards(snapshot: AssistantControlSnapshot | null, mcp: McpSnapshot | null, webhooks: WebhookSnapshot | null) {
  const email = snapshot?.connectors.find((connector) => connector.id === 'email')
  const calendar = snapshot?.connectors.find((connector) => connector.kind === 'calendar')
  const mcpErrors = mcp?.servers.filter((server) => server.runtime.status === 'error').length ?? 0
  const mcpConnected = mcp?.servers.filter((server) => server.runtime.status === 'connected').length ?? 0
  const mcpTools = mcp?.tools.length ?? 0
  const mcpResources = mcp?.resources.length ?? 0
  const mcpPrompts = mcp?.prompts.length ?? 0
  const webhookEnabled = webhooks?.endpoints.filter((endpoint) => endpoint.enabled).length ?? 0
  const webhookListening = webhooks?.listener.listening ?? false
  const webhookStatus = webhookListening ? 'connected' : webhookEnabled ? 'pending' : 'inactive'
  const mcpStatus = mcpErrors ? 'error' : mcpConnected ? 'connected' : (mcp?.servers.length ? 'pending' : 'inactive')
  return [
    {
      icon: 'mail' as IconName,
      title: 'Email',
      status: email?.status === 'mock' ? 'contract' : (email?.status ?? 'pending'),
      statusTone: connectorStatusTone(email?.status ?? 'pending'),
      detail: connectorCapabilityDetail(email, 'Local email connector is not configured yet.'),
      tools: connectorToolLabel(email),
      provenance: email?.transport ? `transport:${email.transport}` : 'transport:local connector',
    },
    {
      icon: 'clock' as IconName,
      title: 'Calendar',
      status: calendar?.status === 'mock' ? 'contract' : (calendar?.status ?? 'pending'),
      statusTone: connectorStatusTone(calendar?.status ?? 'pending'),
      detail: connectorCapabilityDetail(calendar, 'Calendar integration is not available yet.'),
      tools: connectorToolLabel(calendar),
      provenance: calendar?.transport ? `transport:${calendar.transport}` : 'provenance:contract only',
    },
    {
      icon: 'globe' as IconName,
      title: 'Webhooks',
      status: webhookStatus,
      statusTone: webhookStatus === 'connected' ? 'bg-positive/10 text-positive' : webhookStatus === 'pending' ? 'bg-warn/10 text-ink-2' : 'bg-ink-5 text-ink-2',
      detail: webhooks ? `${webhooks.endpoints.length} endpoint${webhooks.endpoints.length === 1 ? '' : 's'} configured; listener ${webhookListening ? 'online' : 'offline'}.` : 'Loading webhook listener and endpoint state.',
      tools: `${webhookEnabled} enabled endpoint${webhookEnabled === 1 ? '' : 's'}`,
      provenance: webhooks ? `loopback:${webhooks.listener.port ?? 'off'} routes:${webhooks.listener.routes}` : 'provenance:loading',
    },
    {
      icon: 'plug' as IconName,
      title: 'MCP',
      status: mcpStatus,
      statusTone: mcpStatus === 'connected' ? 'bg-positive/10 text-positive' : mcpStatus === 'error' ? 'bg-danger/10 text-danger' : 'bg-ink-5 text-ink-2',
      detail: mcp ? `${mcp.servers.length} server${mcp.servers.length === 1 ? '' : 's'} registered; ${mcpConnected} connected.` : 'Loading MCP server runtime state.',
      tools: `${mcpTools} tool${mcpTools === 1 ? '' : 's'} · ${mcpResources} resource${mcpResources === 1 ? '' : 's'} · ${mcpPrompts} prompt${mcpPrompts === 1 ? '' : 's'}`,
      provenance: mcp?.servers.find((server) => server.runtime.provenance)?.runtime.provenance?.commandSha256 ? `sha256:${mcp.servers.find((server) => server.runtime.provenance)?.runtime.provenance?.commandSha256.slice(0, 12)}` : 'provenance:not checked',
    },
  ]
}
