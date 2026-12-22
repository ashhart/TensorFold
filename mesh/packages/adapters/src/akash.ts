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
  AkashSdlValidationError,
  generateAkashSdl,
  type AkashBackend,
  type AkashSdlSpec,
} from './akash-sdl.js';
import {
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

export {
  AkashSdlValidationError,
  generateAkashSdl,
  type AkashBackend,
  type AkashSdlSpec,
};

export interface AkashAdapterOptions {
  readonly serviceId?: string;
  readonly allowedHosts?: readonly string[];
}

export class AkashAdapter implements MarketplaceAdapter {
  readonly name = 'akash';
  readonly kind: MarketplaceNetworkKind = 'akash';
  private readonly serviceId: string;
  private readonly allowedHosts?: ReadonlySet<string>;

  constructor(options: AkashAdapterOptions = {}) {
    this.serviceId = options.serviceId ?? 'tensorfold-akash-sdl2';
    this.allowedHosts =
      options.allowedHosts !== undefined ? normalizeAllowedHosts(options.allowedHosts) : undefined;
  }

  buildServiceDescriptor(snapshot: PoolSnapshot, manifests?: readonly SwarmManifest[]): ServiceDescriptor {
    return buildBaseServiceDescriptor({
      id: this.serviceId,
      network: this.kind,
      protocolVersion: 'akash-sdl/2.0',
      snapshot,
      manifests,
      metadata: {
        sdlVersion: '2.0',
        supportedBackends: ['cuda', 'vulkan_tf'],
        zeroLog: true,
        privacyMode: 'strict',
        pinnedImageRequired: true,
        pinnedModelCommitRequired: true,
      },
    });
  }

  formatHealthPayload(snapshot: PoolSnapshot): AdapterHealthPayload {
    return buildBaseHealthPayload(this.kind, snapshot, {
      sdl_version: '2.0',
      zero_log: true,
      privacy_mode: 'strict',
    });
  }

  generateSdl(spec: AkashSdlSpec): string {
    return generateAkashSdl(spec);
  }

  buildResponseHeaders(meta: AdapterResponseMeta): Record<string, string> {
    const headers = createHeaderMap({ 'X-Akash-Engine': 'tensorfold' });
    if (meta.backend !== undefined) {
      headers['X-TensorFold-Backend'] = sanitizeHeaderValue(meta.backend, 'backend', 64);
    }
    if (meta.stageState !== undefined) {
      headers['X-TensorFold-Stage-State'] = assertHeaderStageState(meta.stageState);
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
        method === 'GET' && (path === '/v1/adapter/akash/descriptor' || path === '/healthz/akash'),
      handle: ({ path, res }) => {
        if (path === '/v1/adapter/akash/descriptor') {
          const snap = serve.getPoolSnapshot();
          writeAdapterJson(
            res,
            200,
            this.buildServiceDescriptor(snap),
            this.buildResponseHeaders({ stageState: snap.headerStageState }),
          );
          return;
        }
        const snap = serve.getPoolSnapshot();
        const summary = summarizePoolSnapshot(snap);
        const ready = snap.headerStageState === 'STAGE_ACTIVE' && summary.healthyBackends > 0;
        writeAdapterJson(
          res,
          ready ? 200 : 503,
          this.formatHealthPayload(snap),
          this.buildResponseHeaders({ stageState: snap.headerStageState }),
        );
      },
    });
  }
}
