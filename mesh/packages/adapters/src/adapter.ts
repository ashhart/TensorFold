import type { IncomingMessage, ServerResponse } from 'node:http';
import type { TensorFoldBackend } from '@tensorfold/core';
import type { HeaderStageState, PoolSnapshot, TensorFoldServe } from '@tensorfold/serve';
import type { SwarmManifest } from '@tensorfold/swarm';
import { AkashAdapter, type AkashAdapterOptions } from './akash.js';
import { AntseedAdapter, type AntseedAdapterOptions } from './antseed.js';
import { ChutesAdapter, type ChutesAdapterOptions } from './chutes.js';
import { GonkaAdapter, type GonkaAdapterOptions } from './gonka.js';
import { AdapterValidationError } from './header-utils.js';
import { OpenAiCompatAdapter, type OpenAiCompatAdapterOptions } from './openai-compat.js';

export type MarketplaceNetworkKind = 'chutes' | 'akash' | 'gonka' | 'antseed' | 'openai-compat';

export interface AdapterResponseMeta {
  readonly model?: string;
  readonly backend?: string;
  readonly witnessDigestHex?: string;
  readonly witnessReceiptJson?: string;
  readonly witnessPubkeyHex?: string;
  readonly stageState?: HeaderStageState;
  readonly e2eV4Active?: boolean;
  readonly seed?: number;
}

export interface ServiceDescriptor {
  readonly id: string;
  readonly network: MarketplaceNetworkKind;
  readonly protocolVersion: string;
  readonly engine: 'tensorfold';
  readonly backends: TensorFoldBackend[];
  readonly models: string[];
  readonly stageState: HeaderStageState;
  readonly healthyBackends: number;
  readonly e2eSupported: boolean;
  readonly witnessSupported: boolean;
  readonly privacyBoundary: string;
  readonly swarmManifestUris: string[];
  readonly metadata: Record<string, unknown>;
}

export interface AdapterHealthPayload {
  readonly status: 'ok' | 'draining' | 'degraded';
  readonly network: MarketplaceNetworkKind;
  readonly stageState: HeaderStageState;
  readonly healthyBackends: number;
  readonly totalBackends: number;
  readonly models: string[];
  readonly backends: string[];
  readonly extra?: Record<string, unknown>;
}

export type AdapterHttpHandler = (
  req: IncomingMessage,
  res: ServerResponse,
) => Promise<boolean>;

export interface MarketplaceAdapter {
  readonly name: string;
  readonly kind: MarketplaceNetworkKind;
  buildServiceDescriptor(snapshot: PoolSnapshot, manifests?: readonly SwarmManifest[]): ServiceDescriptor;
  formatHealthPayload(snapshot: PoolSnapshot): AdapterHealthPayload;
  buildResponseHeaders(meta: AdapterResponseMeta): Record<string, string>;
  mapStageStateToHttpStatus?(stageState: HeaderStageState): number;
  createHttpHandler?(serve: TensorFoldServe): AdapterHttpHandler;
}

export interface DefaultAdapterRegistryOptions {
  readonly chutes?: ChutesAdapterOptions;
  readonly akash?: AkashAdapterOptions;
  readonly gonka?: GonkaAdapterOptions;
  readonly antseed?: AntseedAdapterOptions;
  readonly openAiCompat?: OpenAiCompatAdapterOptions;
}

export class AdapterRegistry {
  private readonly adapters = new Map<string, MarketplaceAdapter>();

  register(adapter: MarketplaceAdapter): this {
    if (!adapter || typeof adapter.name !== 'string' || adapter.name.trim().length === 0) {
      throw new AdapterValidationError('InvalidAdapterName', 'Adapter must have a non-empty name');
    }
    if (this.adapters.has(adapter.name)) {
      throw new AdapterValidationError('DuplicateAdapter', `Adapter already registered: ${adapter.name}`);
    }
    this.adapters.set(adapter.name, adapter);
    return this;
  }

  get(name: string): MarketplaceAdapter | undefined {
    return this.adapters.get(name);
  }

  has(name: string): boolean {
    return this.adapters.has(name);
  }

  list(): MarketplaceAdapter[] {
    return Array.from(this.adapters.values());
  }
}

export function createDefaultAdapterRegistry(options: DefaultAdapterRegistryOptions = {}): AdapterRegistry {
  return new AdapterRegistry()
    .register(new ChutesAdapter(options.chutes))
    .register(new AkashAdapter(options.akash))
    .register(new GonkaAdapter(options.gonka))
    .register(new AntseedAdapter(options.antseed))
    .register(new OpenAiCompatAdapter(options.openAiCompat));
}
