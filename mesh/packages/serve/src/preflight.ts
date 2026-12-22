import {
  isLoopbackHost,
  isUnixSocketOnly,
  type ServeConfig,
} from './config.js';

export type PreflightSeverity = 'ok' | 'advisory' | 'warning';

export type PreflightCheckId =
  | 'ingress_vpn_wireguard'
  | 'backend_vlan_isolation'
  | 'zero_personal_data_hosts'
  | 'unix_socket_0600'
  | 'auth_posture'
  | 'zero_log_and_e2ee';

export interface OperatorPreflightCheck {
  readonly id: PreflightCheckId;
  readonly severity: PreflightSeverity;
  readonly title: string;
  readonly detail: string;
}

export interface OperatorPreflightReport {
  readonly generatedAt: string;
  readonly bindTarget: string;
  readonly publicBind: boolean;
  readonly zeroLogEnabled: boolean;
  readonly e2ePassThroughEnabled: boolean;
  readonly authModes: readonly ('bearer' | 'hashcash' | 'blind_voucher')[];
  readonly preflightAcknowledged: boolean;
  readonly privacyBoundary: string;
  readonly checks: readonly OperatorPreflightCheck[];
}

export const PRIVACY_BOUNDARY_STATEMENT =
  'Zero-log routing, E2EE v4 pass-through, and VPN/VLAN isolation harden edge transport and host hygiene, whereas only hardware-encrypted Confidential Computing TEEs (such as NVIDIA H100/H200/B200 CC-On with SEV-SNP/TDX) protect active prompts and weights in host or GPU memory against a privileged host compromise.';

function listAuthModes(config: ServeConfig): readonly ('bearer' | 'hashcash' | 'blind_voucher')[] {
  const modes: ('bearer' | 'hashcash' | 'blind_voucher')[] = [];
  if (config.auth.bearerKeys && config.auth.bearerKeys.length > 0) modes.push('bearer');
  if (config.auth.hashcash) modes.push('hashcash');
  if (config.auth.blindVouchers) modes.push('blind_voucher');
  return Object.freeze(modes);
}

export function evaluateOperatorPreflight(config: ServeConfig, now = new Date()): OperatorPreflightReport {
  const unixOnly = isUnixSocketOnly(config);
  const publicBind = !unixOnly && config.host.length > 0 && !isLoopbackHost(config.host);
  const bindTarget = unixOnly
    ? `unix://${config.unixSocketPath}`
    : config.unixSocketPath
      ? `${config.host}:${config.port} + unix://${config.unixSocketPath}`
      : `${config.host}:${config.port}`;
  const authModes = listAuthModes(config);
  const hasUnixBackend = config.backends.some((b) => b.kind === 'unix');
  const hasHttpBackend = config.backends.some((b) => b.kind === 'http');
  const hasPublicHttpBackend = config.backends.some((b) => b.kind === 'http' && !b.allowPrivateAddresses);

  const checks: OperatorPreflightCheck[] = [
    {
      id: 'ingress_vpn_wireguard',
      severity: publicBind ? 'warning' : 'advisory',
      title: 'VPN / WireGuard Edge Ingress',
      detail: publicBind
        ? 'Public TCP bind detected: terminate residential/edge ingress over a VPN or WireGuard tunnel so the operator home IP is never exposed.'
        : 'Terminate residential/edge ingress behind a VPN or WireGuard tunnel (or loopback reverse proxy) so the operator home IP is never exposed.',
    },
    {
      id: 'backend_vlan_isolation',
      severity: hasPublicHttpBackend ? 'warning' : 'advisory',
      title: 'Dedicated Backend VLAN',
      detail: hasHttpBackend
        ? 'Place all GPU and Apple Silicon inference boxes on an isolated private backend VLAN with zero public internet exposure.'
        : 'Keep inference compute hosts isolated on a dedicated backend VLAN with zero direct public exposure.',
    },
    {
      id: 'zero_personal_data_hosts',
      severity: 'advisory',
      title: 'Zero Personal Data on Inference Hosts',
      detail: 'Run TensorFold backends on dedicated hosts or VMs with zero personal files, accounts, mail, or browser state.',
    },
    {
      id: 'unix_socket_0600',
      severity: hasUnixBackend || config.unixSocketPath ? 'ok' : 'advisory',
      title: 'Owner-Only 0600 Unix Socket IPC',
      detail: hasUnixBackend || config.unixSocketPath
        ? 'Owner-only 0600 Unix domain socket permissions and UID checks are enforced for local engine IPC.'
        : 'Prefer owner-only 0600 Unix domain sockets over TCP when TensorFold engines run on the same host.',
    },
    {
      id: 'auth_posture',
      severity: authModes.length > 0 ? 'ok' : publicBind ? 'warning' : 'advisory',
      title: 'Zero-IP Authentication',
      detail: authModes.length > 0
        ? `Enabled zero-IP auth modes: ${authModes.join(', ')} (no client IP logging or storage).`
        : publicBind
          ? 'allowUnauthenticated is active on a non-loopback bind; enable bearerKeys, hashcash, or blindVouchers.'
          : 'No auth configured on local loopback/Unix bind; enable bearerKeys, hashcash, or blindVouchers before remote exposure.',
    },
    {
      id: 'zero_log_and_e2ee',
      severity: config.zeroLog && config.e2ePassThrough ? 'ok' : 'warning',
      title: 'Zero-Log & E2EE v4 Pass-Through',
      detail: `zeroLog=${String(config.zeroLog)}, e2ePassThrough=${String(config.e2ePassThrough)} (edge router never decrypts prompts or logs credentials/IPs).`,
    },
  ];

  return Object.freeze({
    generatedAt: now.toISOString(),
    bindTarget,
    publicBind,
    zeroLogEnabled: config.zeroLog,
    e2ePassThroughEnabled: config.e2ePassThrough,
    authModes,
    preflightAcknowledged: config.preflightAcknowledged,
    privacyBoundary: PRIVACY_BOUNDARY_STATEMENT,
    checks: Object.freeze(checks),
  });
}

export function formatOperatorPreflightNotice(input: ServeConfig | OperatorPreflightReport): string {
  const report = 'checks' in input ? input : evaluateOperatorPreflight(input);
  const tag = (s: PreflightSeverity): string => (s === 'ok' ? '[OK]' : s === 'warning' ? '[WARN]' : '[INFO]');
  const lines = [
    '=== TensorFold Serve: Defense-in-Depth Operator Preflight ===',
    `Bind: ${report.bindTarget} | Zero-Log: ${report.zeroLogEnabled ? 'ON' : 'OFF'} | E2EE v4 Pass-Through: ${report.e2ePassThroughEnabled ? 'ON' : 'OFF'}`,
    `Auth: ${report.authModes.length > 0 ? report.authModes.join(', ') : 'none (local/unauthenticated)'}`,
    ...report.checks.map((c) => `  ${tag(c.severity)} ${c.title}: ${c.detail}`),
    `Privacy Boundary: ${report.privacyBoundary}`,
    '=============================================================',
  ];
  return lines.join('\n');
}
