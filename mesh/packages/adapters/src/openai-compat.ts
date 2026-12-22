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

export type OpenAiCompatPreset = 'venice' | 'hyperbolic' | 'private-mesh';

export const OPENAI_COMPAT_PRESETS: readonly OpenAiCompatPreset[] = [
  'venice',
  'hyperbolic',
  'private-mesh',
] as const;

const PRESET_SET = new Set<string>(OPENAI_COMPAT_PRESETS);

export interface OpenAiCompatAdapterOptions {
  readonly preset?: OpenAiCompatPreset;
  readonly name?: string;
  readonly serviceId?: string;
  readonly allowedHosts?: readonly string[];
}

export interface OpenAiModelEntry {
  readonly id: string;
  readonly object: 'model';
  readonly created: number;
  readonly owned_by: string;
}

export interface OpenAiModelsListResponse {
  readonly object: 'list';
  readonly data: OpenAiModelEntry[];
}

export class OpenAiCompatAdapter implements MarketplaceAdapter {
  readonly name: string;
  readonly kind: MarketplaceNetworkKind = 'openai-compat';
  readonly preset: OpenAiCompatPreset;
  private readonly serviceId: string;
  private readonly allowedHosts?: ReadonlySet<string>;

  constructor(options: OpenAiCompatAdapterOptions = {}) {
    const preset = options.preset ?? 'private-mesh';
    if (!PRESET_SET.has(preset)) {
      throw new AdapterValidationError('InvalidPreset', `Unsupported OpenAI-compat preset: ${String(preset)}`);
    }
    this.preset = preset;
    this.name = options.name ?? options.preset ?? 'openai-compat';
    if (this.name.trim().length === 0) {
      throw new AdapterValidationError('InvalidAdapterName', 'Adapter name must be non-empty');
    }
    this.serviceId = options.serviceId ?? `tensorfold-openai-${this.preset}`;
    this.allowedHosts =
      options.allowedHosts !== undefined ? normalizeAllowedHosts(options.allowedHosts) : undefined;
  }

  buildServiceDescriptor(snapshot: PoolSnapshot, manifests?: readonly SwarmManifest[]): ServiceDescriptor {
    return buildBaseServiceDescriptor({
      id: this.serviceId,
      network: this.kind,
      protocolVersion: 'openai-compat/v1',
      snapshot,
      manifests,
      metadata: {
        preset: this.preset,
        zeroLog: true,
        noStore: true,
        e2ePassThrough: true,
        compatiblePresets: [...OPENAI_COMPAT_PRESETS],
      },
    });
  }

  formatHealthPayload(snapshot: PoolSnapshot): AdapterHealthPayload {
    return buildBaseHealthPayload(this.kind, snapshot, {
      preset: this.preset,
      zero_log: true,
      cache_control: 'no-store',
    });
  }

  formatModelsList(snapshot: PoolSnapshot): OpenAiModelsListResponse {
    const summary = summarizePoolSnapshot(snapshot);
    return {
      object: 'list',
      data: summary.models.map((id) => ({
        id,
        object: 'model',
        created: 0,
        owned_by: 'tensorfold',
      })),
    };
  }

  buildResponseHeaders(meta: AdapterResponseMeta): Record<string, string> {
    const headers = createHeaderMap({
      'Cache-Control': 'no-store',
      Pragma: 'no-cache',
      'X-TensorFold-Zero-Log': '1',
      'X-Content-Type-Options': 'nosniff',
    });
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
        method === 'GET' &&
        (path === '/v1/adapter/openai/descriptor' || path === '/v1/adapter/openai/models'),
      handle: ({ path, res }) => {
        const snap = serve.getPoolSnapshot();
        const headers = this.buildResponseHeaders({ stageState: snap.headerStageState });
        if (path === '/v1/adapter/openai/descriptor') {
          writeAdapterJson(res, 200, this.buildServiceDescriptor(snap), headers);
          return;
        }
        writeAdapterJson(res, 200, this.formatModelsList(snap), headers);
      },
    });
  }
}
