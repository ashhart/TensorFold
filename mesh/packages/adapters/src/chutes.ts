import type { HeaderStageState, PoolSnapshot, TensorFoldServe } from '@tensorfold/serve';
import type { SwarmManifest } from '@tensorfold/swarm';
import type {
  AdapterHealthPayload,
  AdapterHttpHandler,
  AdapterResponseMeta,
  MarketplaceAdapter,
  MarketplaceNetworkKind,
  ServiceDescriptor,
} from './adapter.js';
import {
  AdapterValidationError,
  assertHeaderStageState,
  assertLowerHex,
  buildBaseHealthPayload,
  buildBaseServiceDescriptor,
  createHeaderMap,
  sanitizeHeaderValue,
  stageStateToHttpStatus,
  summarizePoolSnapshot,
  writeAdapterJson,
  writeAdapterText,
} from './header-utils.js';
import { createGuardedAdapterHandler, normalizeAllowedHosts } from './http-guard.js';

export const CHUTES_BACKEND_FAMILIES = ['cuda', 'vulkan_tf', 'mlx_tf'] as const;
export const PROMETHEUS_CONTENT_TYPE = 'text/plain; version=0.0.4; charset=utf-8';

export type ChutesIpcMode = 'unix-0600' | 'http' | 'swarm' | 'mixed' | 'none';

const VALID_IPC_MODES = new Set<string>(['unix-0600', 'http', 'swarm', 'mixed', 'none']);

export interface ChutesAdapterOptions {
  readonly serviceId?: string;
  readonly chuteName?: string;
  readonly minVramGb?: number;
  readonly concurrency?: number;
  readonly zeroLog?: boolean;
  readonly ipcMode?: ChutesIpcMode;
  readonly filesChanged?: boolean | null;
  readonly allowedHosts?: readonly string[];
}

function deriveIpcMode(snapshot: PoolSnapshot, configured?: ChutesIpcMode): ChutesIpcMode {
  if (configured !== undefined) return configured;
  const active = snapshot.backends.filter((b) => b.healthy && b.stageState === 'active');
  if (active.length === 0) return 'none';
  const kinds = new Set(active.map((b) => b.kind));
  if (kinds.size > 1) return 'mixed';
  const only = active[0]!.kind;
  return only === 'unix' ? 'unix-0600' : only;
}

function deriveFilesChanged(snapshot: PoolSnapshot, configured?: boolean | null): boolean | null {
  if (configured !== undefined) return configured;
  if (snapshot.backends.some((b) => b.lastError === 'files_changed')) return true;
  const active = snapshot.backends.filter((b) => b.healthy && b.stageState === 'active');
  if (active.length > 0 && active.every((b) => b.executionWitness && b.witnessDigest !== null)) {
    return false;
  }
  return null;
}

function assertPositiveInt(value: unknown, fieldName: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || !Number.isSafeInteger(value) || value < 1) {
    throw new AdapterValidationError('InvalidInteger', `${fieldName} must be a positive safe integer`);
  }
  return value;
}

export function formatPrometheusMetrics(snapshot: PoolSnapshot): string {
  const summary = summarizePoolSnapshot(snapshot);
  const draining = snapshot.headerStageState === 'STAGE_DRAINING' ? 1 : 0;
  const lines = [
    '# HELP tensorfold_mesh_backends_total Total configured TensorFold backends.',
    '# TYPE tensorfold_mesh_backends_total gauge',
    `tensorfold_mesh_backends_total ${snapshot.totalBackends}`,
    '# HELP tensorfold_mesh_backends_healthy Healthy TensorFold backends.',
    '# TYPE tensorfold_mesh_backends_healthy gauge',
    `tensorfold_mesh_backends_healthy ${summary.healthyBackends}`,
    '# HELP tensorfold_mesh_inflight_requests Current in-flight inference requests.',
    '# TYPE tensorfold_mesh_inflight_requests gauge',
    `tensorfold_mesh_inflight_requests ${snapshot.totalInflight}`,
    '# HELP tensorfold_mesh_stage_draining Whether the node is draining before a compute window transition.',
    '# TYPE tensorfold_mesh_stage_draining gauge',
    `tensorfold_mesh_stage_draining ${draining}`,
    '# HELP tensorfold_mesh_models_served Distinct models served by healthy backends.',
    '# TYPE tensorfold_mesh_models_served gauge',
    `tensorfold_mesh_models_served ${summary.models.length}`,
  ];
  return `${lines.join('\n')}\n`;
}

export class ChutesAdapter implements MarketplaceAdapter {
  readonly name = 'chutes';
  readonly kind: MarketplaceNetworkKind = 'chutes';
  private readonly serviceId: string;
  private readonly chuteName: string;
  private readonly minVramGb: number;
  private readonly concurrency: number;
  private readonly zeroLogOption?: boolean;
  private readonly ipcModeOption?: ChutesIpcMode;
  private readonly filesChangedOption?: boolean | null;
  private readonly allowedHosts?: ReadonlySet<string>;

  constructor(options: ChutesAdapterOptions = {}) {
    this.serviceId = options.serviceId ?? 'tensorfold-chutes-sn64';
    this.chuteName = options.chuteName ?? 'tensorfold-zero-log-inference';
    this.minVramGb = assertPositiveInt(options.minVramGb ?? 24, 'minVramGb');
    this.concurrency = assertPositiveInt(options.concurrency ?? 16, 'concurrency');
    this.zeroLogOption = options.zeroLog;
    if (options.ipcMode !== undefined && !VALID_IPC_MODES.has(options.ipcMode)) {
      throw new AdapterValidationError('InvalidIpcMode', `Unsupported ipcMode: ${String(options.ipcMode)}`);
    }
    this.ipcModeOption = options.ipcMode;
    this.filesChangedOption = options.filesChanged;
    this.allowedHosts =
      options.allowedHosts !== undefined ? normalizeAllowedHosts(options.allowedHosts) : undefined;
  }

  private resolveZeroLog(confidential: boolean, serveZeroLog?: boolean): boolean {
    return (this.zeroLogOption ?? true) && (serveZeroLog ?? true) && confidential;
  }

  private buildDescriptorWithZeroLog(
    snapshot: PoolSnapshot,
    manifests?: readonly SwarmManifest[],
    serveZeroLog?: boolean,
  ): ServiceDescriptor {
    const summary = summarizePoolSnapshot(snapshot);
    const liveZeroLog = this.resolveZeroLog(summary.confidential, serveZeroLog);
    const ipcMode = deriveIpcMode(snapshot, this.ipcModeOption);
    return buildBaseServiceDescriptor({
      id: this.serviceId,
      network: this.kind,
      protocolVersion: 'chutes-sn64/v1',
      snapshot,
      manifests,
      metadata: {
        subnet: 64,
        chuteName: this.chuteName,
        backendFamilies: [...CHUTES_BACKEND_FAMILIES],
        supportedModels: summary.models,
        zeroLog: liveZeroLog,
        noRequestLog: liveZeroLog,
        confidential: summary.confidential,
        witnessVerification: summary.witnessSupported,
        ipcMode,
        minVramGb: this.minVramGb,
        concurrency: this.concurrency,
      },
    });
  }

  private buildHealthWithZeroLog(
    snapshot: PoolSnapshot,
    serveZeroLog?: boolean,
  ): AdapterHealthPayload {
    const summary = summarizePoolSnapshot(snapshot);
    return buildBaseHealthPayload(this.kind, snapshot, {
      confidential: summary.confidential,
      execution_witness: summary.witnessSupported,
      zero_log: this.resolveZeroLog(summary.confidential, serveZeroLog),
      files_changed: deriveFilesChanged(snapshot, this.filesChangedOption),
      ipc_mode: deriveIpcMode(snapshot, this.ipcModeOption),
    });
  }

  buildServiceDescriptor(snapshot: PoolSnapshot, manifests?: readonly SwarmManifest[]): ServiceDescriptor {
    return this.buildDescriptorWithZeroLog(snapshot, manifests);
  }

  formatHealthPayload(snapshot: PoolSnapshot): AdapterHealthPayload {
    return this.buildHealthWithZeroLog(snapshot);
  }

  formatPrometheusMetrics(snapshot: PoolSnapshot): string {
    return formatPrometheusMetrics(snapshot);
  }

  buildResponseHeaders(meta: AdapterResponseMeta): Record<string, string> {
    const headers = createHeaderMap({ 'X-Chutes-Engine': 'tensorfold' });
    if (meta.backend !== undefined) {
      headers['X-TensorFold-Backend'] = sanitizeHeaderValue(meta.backend, 'backend', 64);
    }
    if (meta.witnessDigestHex !== undefined) {
      headers['X-TensorFold-Witness-Digest'] = assertLowerHex(meta.witnessDigestHex, 64, 'witnessDigestHex');
    }
    if (meta.stageState !== undefined) {
      headers['X-TensorFold-Stage-State'] = assertHeaderStageState(meta.stageState);
    }
    if (meta.model !== undefined) {
      headers['X-TensorFold-Model'] = sanitizeHeaderValue(meta.model, 'model', 192);
    }
    if (meta.e2eV4Active === true) {
      headers['X-TensorFold-E2E-V4'] = 'active';
    }
    return headers;
  }

  mapStageStateToHttpStatus(stageState: HeaderStageState): number {
    return stageStateToHttpStatus(stageState);
  }

  createHttpHandler(serve: TensorFoldServe): AdapterHttpHandler {
    return createGuardedAdapterHandler({
      allowedHosts: this.allowedHosts,
      match: (method, path) =>
        method === 'GET' &&
        (path === '/metrics' || path === '/health' || path === '/v1/adapter/chutes/descriptor'),
      handle: ({ path, res }) => {
        const snap = serve.getPoolSnapshot();
        const serveZeroLog = serve.config?.zeroLog;
        if (path === '/metrics') {
          writeAdapterText(res, 200, this.formatPrometheusMetrics(snap), PROMETHEUS_CONTENT_TYPE, {
            'X-Chutes-Engine': 'tensorfold',
          });
          return;
        }
        if (path === '/health') {
          const payload = this.buildHealthWithZeroLog(snap, serveZeroLog);
          writeAdapterJson(
            res,
            payload.status === 'ok' ? 200 : 503,
            payload,
            this.buildResponseHeaders({ stageState: snap.headerStageState }),
          );
          return;
        }
        const descriptor = this.buildDescriptorWithZeroLog(snap, undefined, serveZeroLog);
        writeAdapterJson(
          res,
          200,
          descriptor,
          this.buildResponseHeaders({ stageState: snap.headerStageState }),
        );
      },
    });
  }
}
