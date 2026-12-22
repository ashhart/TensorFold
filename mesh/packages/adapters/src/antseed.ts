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
} from './header-utils.js';
import { createGuardedAdapterHandler, normalizeAllowedHosts } from './http-guard.js';

export type AntseedStageHeaderValue = 'ready' | 'draining' | 'paused';

export const ANTSEED_BRIDGE_PROTOCOL = 'http-ipc-bridge/v1';
export const ANTSEED_CAPABILITIES_VERSION = '1';

export interface AntseedAdapterOptions {
  readonly serviceId?: string;
  readonly retryAfterSeconds?: number;
  readonly allowedHosts?: readonly string[];
}

export function toAntseedStageHeader(stageState: HeaderStageState): AntseedStageHeaderValue {
  const checked = assertHeaderStageState(stageState);
  if (checked === 'STAGE_ACTIVE') return 'ready';
  if (checked === 'STAGE_DRAINING') return 'draining';
  return 'paused';
}

function resolveUnavailableStatus(
  snap: PoolSnapshot,
  activeBackends: number,
): {
  readonly error: 'STAGE_DRAINING' | 'STAGE_PAUSED' | 'UNHEALTHY';
  readonly status: AntseedStageHeaderValue | 'unhealthy';
} {
  const hasHealthy = snap.backends.some((b) => b.healthy);
  if (snap.headerStageState === 'STAGE_DRAINING') {
    return { error: 'STAGE_DRAINING', status: 'draining' };
  }
  if (snap.headerStageState === 'STAGE_PAUSED') {
    if (!hasHealthy && snap.backends.length > 0 && snap.backends.every((b) => b.stageState !== 'paused')) {
      return { error: 'UNHEALTHY', status: 'unhealthy' };
    }
    return { error: 'STAGE_PAUSED', status: 'paused' };
  }
  if (activeBackends === 0) {
    if (!hasHealthy) {
      return { error: 'UNHEALTHY', status: 'unhealthy' };
    }
    if (snap.backends.some((b) => b.healthy && b.stageState === 'draining')) {
      return { error: 'STAGE_DRAINING', status: 'draining' };
    }
    return { error: 'STAGE_PAUSED', status: 'paused' };
  }
  return { error: 'UNHEALTHY', status: 'unhealthy' };
}

export class AntseedAdapter implements MarketplaceAdapter {
  readonly name = 'antseed';
  readonly kind: MarketplaceNetworkKind = 'antseed';
  private readonly serviceId: string;
  private readonly retryAfterSeconds: number;
  private readonly allowedHosts?: ReadonlySet<string>;

  constructor(options: AntseedAdapterOptions = {}) {
    this.serviceId = options.serviceId ?? 'tensorfold-antseed-bridge';
    const retry = options.retryAfterSeconds ?? 5;
    if (typeof retry !== 'number' || !Number.isFinite(retry) || !Number.isSafeInteger(retry) || retry < 1 || retry > 3600) {
      throw new AdapterValidationError('InvalidRetryAfter', 'retryAfterSeconds must be an integer in 1..3600');
    }
    this.retryAfterSeconds = retry;
    this.allowedHosts =
      options.allowedHosts !== undefined ? normalizeAllowedHosts(options.allowedHosts) : undefined;
  }

  buildServiceDescriptor(snapshot: PoolSnapshot, manifests?: readonly SwarmManifest[]): ServiceDescriptor {
    const summary = summarizePoolSnapshot(snapshot);
    return buildBaseServiceDescriptor({
      id: this.serviceId,
      network: this.kind,
      protocolVersion: ANTSEED_BRIDGE_PROTOCOL,
      snapshot,
      manifests,
      metadata: {
        protocol: ANTSEED_BRIDGE_PROTOCOL,
        e2eV4: summary.e2eSupported,
        witnessP256: summary.witnessSupported,
        capabilitiesVersion: Number(ANTSEED_CAPABILITIES_VERSION),
        stageHeader: toAntseedStageHeader(snapshot.headerStageState),
        linkage: 'clean-room-http-ipc',
      },
    });
  }

  formatHealthPayload(snapshot: PoolSnapshot): AdapterHealthPayload {
    const summary = summarizePoolSnapshot(snapshot);
    return buildBaseHealthPayload(this.kind, snapshot, {
      protocol: ANTSEED_BRIDGE_PROTOCOL,
      stage_header: toAntseedStageHeader(snapshot.headerStageState),
      capabilities_version: Number(ANTSEED_CAPABILITIES_VERSION),
      e2e_v4: summary.e2eSupported,
      witness_p256: summary.witnessSupported,
    });
  }

  buildResponseHeaders(meta: AdapterResponseMeta): Record<string, string> {
    const headers = createHeaderMap({
      'X-TensorFold-Capabilities-Version': ANTSEED_CAPABILITIES_VERSION,
    });
    if (meta.backend !== undefined) {
      headers['X-TensorFold-Backend'] = sanitizeHeaderValue(meta.backend, 'backend', 64);
    }
    if (meta.stageState !== undefined) {
      headers['X-TensorFold-Stage-State'] = toAntseedStageHeader(meta.stageState);
    }
    if (meta.witnessDigestHex !== undefined) {
      headers['X-TensorFold-Witness-Digest'] = assertLowerHex(meta.witnessDigestHex, 64, 'witnessDigestHex');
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
        (path === '/v1/adapter/antseed/descriptor' || path === '/v1/adapter/antseed/status'),
      handle: ({ path, res }) => {
        const snap = serve.getPoolSnapshot();
        if (path === '/v1/adapter/antseed/descriptor') {
          writeAdapterJson(
            res,
            200,
            this.buildServiceDescriptor(snap),
            this.buildResponseHeaders({ stageState: snap.headerStageState }),
          );
          return;
        }
        const summary = summarizePoolSnapshot(snap);
        const mappedStatus = this.mapStageStateToHttpStatus(snap.headerStageState);
        const ready = mappedStatus === 200 && summary.healthyBackends > 0;
        const headers = this.buildResponseHeaders({ stageState: snap.headerStageState });
        if (!ready) {
          const reason = resolveUnavailableStatus(snap, summary.healthyBackends);
          headers['Retry-After'] = String(this.retryAfterSeconds);
          writeAdapterJson(
            res,
            503,
            {
              error: reason.error,
              stageState: snap.headerStageState,
              status: reason.status,
              healthyBackends: summary.healthyBackends,
              totalBackends: summary.totalBackends,
            },
            headers,
          );
          return;
        }
        writeAdapterJson(
          res,
          200,
          {
            status: 'ready',
            stageState: snap.headerStageState,
            healthyBackends: summary.healthyBackends,
            totalBackends: summary.totalBackends,
            backends: summary.backends,
            models: summary.models,
          },
          headers,
        );
      },
    });
  }
}
