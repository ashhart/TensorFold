export type AgentConnectId = 'claude-code' | 'codex' | 'cursor' | 'opencode' | 'continue' | 'cline'
export type AgentConnectLocale = 'en' | 'es'
export type AgentApplyMode = 'cli-snippet' | 'settings-ui' | 'manual-config'

export const AGENT_CONNECT_IDS: readonly AgentConnectId[] = [
  'claude-code',
  'codex',
  'cursor',
  'opencode',
  'continue',
  'cline',
]

export const DEFAULT_BASE_URL = 'http://127.0.0.1:8080'
export const DEFAULT_MODEL_NAME = 'default'
export const DEFAULT_API_KEY_ENV = 'TENSORFOLD_API_KEY'

const ENV_VAR_NAME_RE = /^[A-Z][A-Z0-9_]{0,63}$/
const SAFE_SHELL_TOKEN_RE = /^[A-Za-z0-9._:/@-]+$/
const CTRL_CHAR_RE = /[\x00-\x1f\x7f]+/g

export const AGENT_CONNECT_STRINGS = {
  en: {
    heading: 'Connect Coding Agents',
    subheading: 'One-click setup commands and config previews for your local TensorFold server.',
    serverReady: 'Local server ready',
    serverPending: 'Start local server after setup',
    copyCommand: 'Copy command',
    copyConfig: 'Copy config',
    copiedCommand: 'Copied',
    copyPreview: 'Copy preview',
    copiedPreview: 'Preview copied',
    applyAction: 'Apply config',
    applyingAction: 'Applying…',
    appliedAction: 'Applied',
    previewHeading: 'Configuration preview for {label}',
    configTargetLabel: 'Target',
    securityNote: 'Secrets stay in your environment: {envVar} is referenced by name and never echoed.',
    manualCliNote: 'Manual configuration file only (no tensorfold setup CLI subcommand yet).',
    listAria: 'Supported coding agents',
    previewRegionAria: 'Configuration preview for {label}',
    copyAria: 'Copy {label} setup command: {command}',
    copyConfigAria: 'Copy {label} configuration snippet',
    copyPreviewAria: 'Copy {label} configuration preview',
    applyAria: 'Apply {label} configuration',
    previewToggleAria: 'Toggle configuration preview for {label}',
    copiedAnnouncement: 'Copied {label} command.',
    copiedPreviewAnnouncement: 'Copied {label} configuration preview.',
    copyFailedAnnouncement: 'Copy failed for {label}. Copy the snippet manually.',
    appliedAnnouncement: 'Applied {label} configuration.',
    applyFailedFallback: 'Could not apply configuration for {label}.',
    noticeUrlSanitized: 'Base URL was normalized to remove credentials, query text, or invalid schemes.',
    noticeEnvRejected: 'API key environment setting must be an uppercase variable name; using TENSORFOLD_API_KEY.',
    descClaudeCode: 'Anthropic Messages API shell exports via tensorfold setup claude-code.',
    descCodex: 'OpenAI Responses API provider block for ~/.codex/config.toml.',
    descCursor: 'OpenAI-compatible base URL and custom model ID for Cursor Settings.',
    descOpenCode: 'Local OpenAI-compatible provider block for opencode.json.',
    descContinue: 'Local OpenAI-compatible model block for ~/.continue/config.json.',
    descCline: 'OpenAI-compatible endpoint settings and CLI auth for Cline.',
    modeCliSnippet: 'CLI setup',
    modeSettingsUi: 'Settings UI',
    modeManualConfig: 'Manual YAML',
  },
  es: {
    heading: 'Conectar agentes de código',
    subheading: 'Comandos en un clic y vista previa de configuración para tu servidor local de TensorFold.',
    serverReady: 'Servidor local listo',
    serverPending: 'Inicia el servidor local tras configurar',
    copyCommand: 'Copiar comando',
    copyConfig: 'Copiar config',
    copiedCommand: 'Copiado',
    copyPreview: 'Copiar vista previa',
    copiedPreview: 'Vista previa copiada',
    applyAction: 'Aplicar configuración',
    applyingAction: 'Aplicando…',
    appliedAction: 'Aplicado',
    previewHeading: 'Vista previa de configuración para {label}',
    configTargetLabel: 'Destino',
    securityNote: 'Los secretos quedan en tu entorno: {envVar} se referencia por nombre y nunca se muestra.',
    manualCliNote: 'Solo archivo de configuración manual (aún sin subcomando CLI tensorfold setup).',
    listAria: 'Agentes de código compatibles',
    previewRegionAria: 'Vista previa de configuración para {label}',
    copyAria: 'Copiar comando de configuración de {label}: {command}',
    copyConfigAria: 'Copiar bloque de configuración de {label}',
    copyPreviewAria: 'Copiar vista previa de configuración de {label}',
    applyAria: 'Aplicar configuración de {label}',
    previewToggleAria: 'Alternar vista previa de configuración de {label}',
    copiedAnnouncement: 'Comando de {label} copiado.',
    copiedPreviewAnnouncement: 'Vista previa de {label} copiada.',
    copyFailedAnnouncement: 'No se pudo copiar para {label}. Copia el bloque manualmente.',
    appliedAnnouncement: 'Configuración de {label} aplicada.',
    applyFailedFallback: 'No se pudo aplicar la configuración de {label}.',
    noticeUrlSanitized: 'La URL base se normalizó para quitar credenciales, parámetros o esquemas no válidos.',
    noticeEnvRejected: 'La variable de clave API debe ser un nombre en mayúsculas; se usa TENSORFOLD_API_KEY.',
    descClaudeCode: 'Exportaciones de shell Anthropic Messages mediante tensorfold setup claude-code.',
    descCodex: 'Proveedor de la API OpenAI Responses para ~/.codex/config.toml.',
    descCursor: 'URL base compatible con OpenAI e ID de modelo para los ajustes de Cursor.',
    descOpenCode: 'Proveedor local compatible con OpenAI para opencode.json.',
    descContinue: 'Bloque de modelo local compatible con OpenAI para ~/.continue/config.json.',
    descCline: 'Ajustes de endpoint compatible con OpenAI y CLI auth para Cline.',
    modeCliSnippet: 'CLI setup',
    modeSettingsUi: 'Ajustes UI',
    modeManualConfig: 'YAML manual',
  },
} as const

export type AgentConnectStringKey = keyof typeof AGENT_CONNECT_STRINGS.en

export function normalizeAgentLocale(locale: string | null | undefined): AgentConnectLocale {
  return typeof locale === 'string' && locale.toLowerCase().startsWith('es') ? 'es' : 'en'
}

export function agentConnectText(
  locale: string | null | undefined,
  key: AgentConnectStringKey,
  params?: Record<string, string>,
): string {
  const table = AGENT_CONNECT_STRINGS[normalizeAgentLocale(locale)]
  let template: string = table[key]
  if (params) {
    for (const [name, value] of Object.entries(params)) {
      template = template.replaceAll(`{${name}}`, value)
    }
  }
  return template
}

export function shellQuoteArg(value: string): string {
  if (value.length > 0 && SAFE_SHELL_TOKEN_RE.test(value)) return value
  return `'${value.replaceAll("'", "'\\''")}'`
}

function escapeDoubleQuoted(value: string): string {
  return value.replaceAll('\\', '\\\\').replaceAll('"', '\\"')
}

export function sanitizeBaseUrl(raw: string | null | undefined): { url: string; sanitized: boolean } {
  if (typeof raw !== 'string' || !raw.trim()) return { url: DEFAULT_BASE_URL, sanitized: false }
  const trimmed = raw.trim()
  if (CTRL_CHAR_RE.test(trimmed)) return { url: DEFAULT_BASE_URL, sanitized: true }
  try {
    const parsed = new URL(trimmed)
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return { url: DEFAULT_BASE_URL, sanitized: true }
    }
    const hadCredentialsOrQuery = Boolean(parsed.username || parsed.password || parsed.search || parsed.hash)
    const cleanPath = parsed.pathname.replace(/\/+$/, '').replace(/\/v1$/i, '')
    const normalized = `${parsed.protocol}//${parsed.host}${cleanPath}`
    const strippedInput = trimmed.replace(/\/+$/, '').replace(/\/v1$/i, '')
    const sanitized = hadCredentialsOrQuery || normalized !== strippedInput
    return { url: normalized, sanitized }
  } catch {
    return { url: DEFAULT_BASE_URL, sanitized: true }
  }
}

export function sanitizeApiKeyEnv(raw: string | null | undefined): { envVar: string; rejected: boolean } {
  if (raw == null || raw === '') return { envVar: DEFAULT_API_KEY_ENV, rejected: false }
  if (typeof raw === 'string' && ENV_VAR_NAME_RE.test(raw)) return { envVar: raw, rejected: false }
  return { envVar: DEFAULT_API_KEY_ENV, rejected: true }
}

export function sanitizeModelName(raw: string | null | undefined): string {
  if (typeof raw !== 'string') return DEFAULT_MODEL_NAME
  const cleaned = raw.replace(CTRL_CHAR_RE, '').trim().slice(0, 160)
  return cleaned || DEFAULT_MODEL_NAME
}

export function agentConfigSignature(baseUrl: string, model: string, apiKeyEnv: string): string {
  return `${baseUrl}\0${model}\0${apiKeyEnv}`
}

interface AgentDescriptor {
  id: AgentConnectId
  label: string
  protocol: string
  configTarget: string
  applyMode: AgentApplyMode
  cliSupported: boolean
  managedApply: boolean
  descKey: 'descClaudeCode' | 'descCodex' | 'descCursor' | 'descOpenCode' | 'descContinue' | 'descCline'
}

const AGENT_DESCRIPTORS: readonly AgentDescriptor[] = [
  {
    id: 'claude-code',
    label: 'Claude Code',
    protocol: 'Anthropic Messages',
    configTarget: '~/.claude/settings.json, ~/.claude.json',
    applyMode: 'cli-snippet',
    cliSupported: true,
    managedApply: true,
    descKey: 'descClaudeCode',
  },
  {
    id: 'codex',
    label: 'Codex',
    protocol: 'OpenAI Responses',
    configTarget: '~/.codex/config.toml',
    applyMode: 'cli-snippet',
    cliSupported: true,
    managedApply: true,
    descKey: 'descCodex',
  },
  {
    id: 'cursor',
    label: 'Cursor',
    protocol: 'OpenAI Chat',
    configTarget: 'Cursor Settings / ~/.cursor/mcp.json',
    applyMode: 'settings-ui',
    cliSupported: true,
    managedApply: true,
    descKey: 'descCursor',
  },
  {
    id: 'opencode',
    label: 'OpenCode',
    protocol: 'OpenAI Compatible',
    configTarget: '~/.config/opencode/opencode.json',
    applyMode: 'cli-snippet',
    cliSupported: true,
    managedApply: true,
    descKey: 'descOpenCode',
  },
  {
    id: 'continue',
    label: 'Continue',
    protocol: 'OpenAI Compatible',
    configTarget: '~/.continue/config.json',
    applyMode: 'cli-snippet',
    cliSupported: true,
    managedApply: true,
    descKey: 'descContinue',
  },
  {
    id: 'cline',
    label: 'Cline',
    protocol: 'OpenAI Compatible',
    configTarget: 'CLI / VS Code settings',
    applyMode: 'settings-ui',
    cliSupported: true,
    managedApply: false,
    descKey: 'descCline',
  },
]

function buildSetupCommand(desc: AgentDescriptor, baseUrl: string, model: string): string | null {
  if (!desc.cliSupported) return null
  const parts = ['tensorfold', 'setup', desc.id]
  if (baseUrl !== DEFAULT_BASE_URL) parts.push('--url', shellQuoteArg(baseUrl))
  if (model !== DEFAULT_MODEL_NAME) parts.push('--model', shellQuoteArg(model))
  if (desc.managedApply) parts.push('--apply')
  return parts.join(' ')
}

function buildPreviewSnippet(agentId: AgentConnectId, baseUrl: string, model: string, envVar: string): string {
  const escapedUrl = escapeDoubleQuoted(`${baseUrl}/v1`)
  const escapedModel = escapeDoubleQuoted(model)
  switch (agentId) {
    case 'claude-code':
      return [
        `export ANTHROPIC_BASE_URL=${shellQuoteArg(baseUrl)}`,
        `export ANTHROPIC_AUTH_TOKEN="\${${envVar}}"`,
        `export ANTHROPIC_MODEL=${shellQuoteArg(model)}`,
        'export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1',
      ].join('\n')
    case 'codex':
      return [
        `model = "${escapedModel}"`,
        'model_provider = "tensorfold"',
        '',
        '[model_providers.tensorfold]',
        'name = "TensorFold"',
        `base_url = "${escapedUrl}"`,
        `env_key = "${envVar}"`,
        'wire_api = "responses"',
      ].join('\n')
    case 'cursor':
      return [
        `Base URL: ${baseUrl}/v1`,
        `API Key: \${${envVar}} (enter from your shell environment)`,
        `Model ID: ${model}`,
      ].join('\n')
    case 'opencode':
      return JSON.stringify(
        {
          provider: {
            tensorfold: {
              npm: '@ai-sdk/openai-compatible',
              options: {
                baseURL: `${baseUrl}/v1`,
                apiKey: `{env:${envVar}}`,
              },
              models: {
                [model]: { name: model },
              },
            },
          },
        },
        null,
        2,
      )
    case 'continue':
      return JSON.stringify(
        {
          models: [
            {
              title: 'TensorFold',
              provider: 'openai',
              model,
              apiBase: `${baseUrl}/v1`,
              apiKey: `\${${envVar}}`,
            },
          ],
        },
        null,
        2,
      )
    case 'cline':
      return [
        `Base URL: ${baseUrl}/v1`,
        `API Key: $${envVar} (enter from your shell environment)`,
        `Model ID: ${model}`,
        `cline auth -p openai -b ${shellQuoteArg(`${baseUrl}/v1`)} -k "\${${envVar}}" -m ${shellQuoteArg(model)}`,
      ].join('\n')
  }
}

export interface AgentConnectInput {
  baseUrl?: string | null
  model?: string | null
  apiKeyEnv?: string | null
  serverReady?: boolean
  locale?: string | null
  selectedAgentId?: AgentConnectId | null
  appliedIds?: readonly AgentConnectId[]
}

export interface AgentConnectItem {
  id: AgentConnectId
  label: string
  protocol: string
  configTarget: string
  applyMode: AgentApplyMode
  cliSupported: boolean
  modeBadge: string
  cliCommand: string | null
  primaryCopyText: string
  previewSnippet: string
  description: string
  ready: boolean
  applied: boolean
  envVarName: string
}

export interface AgentConnectModel {
  locale: AgentConnectLocale
  baseUrl: string
  model: string
  apiKeyEnv: string
  configSignature: string
  serverReady: boolean
  agents: AgentConnectItem[]
  selectedId: AgentConnectId
  securityNote: string
  notices: string[]
}

function modeBadgeKey(mode: AgentApplyMode): 'modeCliSnippet' | 'modeSettingsUi' | 'modeManualConfig' {
  if (mode === 'cli-snippet') return 'modeCliSnippet'
  if (mode === 'settings-ui') return 'modeSettingsUi'
  return 'modeManualConfig'
}

export function buildAgentConnectModel(input: AgentConnectInput = {}): AgentConnectModel {
  const locale = normalizeAgentLocale(input.locale)
  const urlResult = sanitizeBaseUrl(input.baseUrl)
  const envResult = sanitizeApiKeyEnv(input.apiKeyEnv)
  const modelName = sanitizeModelName(input.model)
  const signature = agentConfigSignature(urlResult.url, modelName, envResult.envVar)
  const serverReady = Boolean(input.serverReady)
  const appliedSet = new Set<AgentConnectId>(input.appliedIds ?? [])
  const notices: string[] = []
  if (urlResult.sanitized) notices.push(agentConnectText(locale, 'noticeUrlSanitized'))
  if (envResult.rejected) notices.push(agentConnectText(locale, 'noticeEnvRejected'))

  const agents: AgentConnectItem[] = AGENT_DESCRIPTORS.map((desc) => {
    const cliCommand = buildSetupCommand(desc, urlResult.url, modelName)
    const previewSnippet = buildPreviewSnippet(desc.id, urlResult.url, modelName, envResult.envVar)
    return {
      id: desc.id,
      label: desc.label,
      protocol: desc.protocol,
      configTarget: desc.configTarget,
      applyMode: desc.applyMode,
      cliSupported: desc.cliSupported,
      modeBadge: agentConnectText(locale, modeBadgeKey(desc.applyMode)),
      cliCommand,
      primaryCopyText: cliCommand ?? previewSnippet,
      previewSnippet,
      description: agentConnectText(locale, desc.descKey),
      ready: serverReady,
      applied: appliedSet.has(desc.id),
      envVarName: envResult.envVar,
    }
  })

  const selectedId =
    input.selectedAgentId && AGENT_CONNECT_IDS.includes(input.selectedAgentId)
      ? input.selectedAgentId
      : 'claude-code'

  return {
    locale,
    baseUrl: urlResult.url,
    model: modelName,
    apiKeyEnv: envResult.envVar,
    configSignature: signature,
    serverReady,
    agents,
    selectedId,
    securityNote: agentConnectText(locale, 'securityNote', { envVar: envResult.envVar }),
    notices,
  }
}
