import { isForbiddenKey } from '@tensorfold/core';
import { toHeaderStageState, type HeaderStageState, type PoolSnapshot, type TensorFoldServe } from '@tensorfold/serve';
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
  assertNonNegativeSafeInt,
  assertP256PubkeyHex,
  buildBaseHealthPayload,
  buildBaseServiceDescriptor,
  createHeaderMap,
  isSafeModelId,
  sanitizeHeaderValue,
  stageStateToHttpStatus,
  summarizePoolSnapshot,
  writeAdapterJson,
} from './header-utils.js';
import {
  encodeGonkaReceiptHeader,
  verifyGonkaWitnessHeaders,
  type GonkaWitnessVerificationResult,
  type HeaderLookupMap,
  type VerifyGonkaWitnessOptions,
} from './gonka-receipt.js';
import { createGuardedAdapterHandler, normalizeAllowedHosts } from './http-guard.js';

export {
  MAX_GONKA_WITNESS_RECEIPT_HEADER_LEN,
  createGonkaWitnessReceiptJson,
  encodeGonkaReceiptHeader,
  verifyGonkaWitnessHeaders,
  type GonkaWitnessReceiptPayload,
  type GonkaWitnessVerificationResult,
  type HeaderLookupMap,
  type VerifyGonkaWitnessOptions,
} from './gonka-receipt.js';

export interface GonkaAdapterOptions {
  readonly serviceId?: string;
  readonly defaultSeed?: number;
  readonly networkName?: string;
  readonly allowedHosts?: readonly string[];
  readonly expectedPublicKeyPem?: string;
  readonly expectedPublicKeyHex?: string;
  readonly expectedWitnessDigestHex?: string;
  readonly requirePinnedKey?: boolean;
}

function assertCleanObjectTree(value: unknown, seen: WeakSet<object>, depth: number): void {
  if (value === null || typeof value !== 'object') return;
  if (depth > 64) throw new AdapterValidationError('InvalidRequestBody', 'Request body exceeds maximum nesting depth');
  if (seen.has(value)) throw new AdapterValidationError('InvalidRequestBody', 'Request body contains circular reference');
  seen.add(value);
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) assertCleanObjectTree(value[i], seen, depth + 1);
    return;
  }
  const proto = Object.getPrototypeOf(value);
  if (proto !== Object.prototype && proto !== null) {
    throw new AdapterValidationError('PrototypePollution', 'Request body has an invalid prototype');
  }
  const obj = value as Record<string, unknown>;
  for (const key of Object.getOwnPropertyNames(obj)) {
    if (isForbiddenKey(key)) {
      throw new AdapterValidationError('PrototypePollution', 'Request body contains forbidden prototype key');
    }
    assertCleanObjectTree(obj[key], seen, depth + 1);
  }
}

export function isOpaqueE2eEnvelope(body: Record<string, unknown>): boolean {
  if (Object.hasOwn(body, 'messages') || Object.hasOwn(body, 'prompt') || Object.hasOwn(body, 'input')) return false;
  if (Object.hasOwn(body, 'e2e_v4') && body.e2e_v4 !== false && body.e2e_v4 !== null && body.e2e_v4 !== undefined) return true;
  if (Object.hasOwn(body, 'encrypted') && body.encrypted === true) return true;
  return (Object.hasOwn(body, 'ciphertext') && typeof body.ciphertext === 'string') ||
    (Object.hasOwn(body, 'sealed') && typeof body.sealed === 'string');
}

export function normalizeDeterministicRequest(
  body: Record<string, unknown>,
  defaultSeed = 0,
): Record<string, unknown> {
  if (body === null || typeof body !== 'object' || Array.isArray(body)) {
    throw new AdapterValidationError('InvalidRequestBody', 'Request body must be a JSON object');
  }
  assertCleanObjectTree(body, new WeakSet(), 0);
  if (Object.hasOwn(body, 'model') && body.model !== undefined) {
    if (typeof body.model !== 'string' || !isSafeModelId(body.model)) {
      throw new AdapterValidationError('InvalidModelId', 'Invalid model identifier');
    }
  }
  const clone: Record<string, unknown> = {};
  for (const key of Object.keys(body)) clone[key] = body[key];
  if (isOpaqueE2eEnvelope(body)) return clone;
  const rawSeed = Object.hasOwn(body, 'seed') && body.seed !== undefined ? body.seed : defaultSeed;
  clone.temperature = 0;
  clone.top_p = 1;
  clone.seed = assertNonNegativeSafeInt(rawSeed, 'seed');
  return clone;
}

export class GonkaAdapter implements MarketplaceAdapter {
  readonly name = 'gonka';
  readonly kind: MarketplaceNetworkKind = 'gonka';
  private readonly serviceId: string;
  private readonly defaultSeed: number;
  private readonly networkName: string;
  private readonly allowedHosts?: ReadonlySet<string>;
  private readonly pinDefaults: VerifyGonkaWitnessOptions;

  constructor(options: GonkaAdapterOptions = {}) {
    this.serviceId = options.serviceId ?? 'tensorfold-gonka-poc';
    this.defaultSeed = assertNonNegativeSafeInt(options.defaultSeed ?? 0, 'defaultSeed');
    this.networkName = options.networkName ?? 'mainnet';
    this.allowedHosts = options.allowedHosts !== undefined ? normalizeAllowedHosts(options.allowedHosts) : undefined;
    const hasPin = options.expectedPublicKeyPem !== undefined || options.expectedPublicKeyHex !== undefined;
    this.pinDefaults = {
      ...(options.expectedPublicKeyPem !== undefined ? { expectedPublicKeyPem: options.expectedPublicKeyPem } : {}),
      ...(options.expectedPublicKeyHex !== undefined ? { expectedPublicKeyHex: options.expectedPublicKeyHex } : {}),
      ...(options.expectedWitnessDigestHex !== undefined ? { expectedWitnessDigestHex: options.expectedWitnessDigestHex } : {}),
      ...(options.requirePinnedKey !== undefined ? { requirePinnedKey: options.requirePinnedKey } : hasPin ? { requirePinnedKey: true } : {}),
    };
  }

  buildServiceDescriptor(snapshot: PoolSnapshot, manifests?: readonly SwarmManifest[]): ServiceDescriptor {
    const summary = summarizePoolSnapshot(snapshot);
    return buildBaseServiceDescriptor({
      id: this.serviceId,
      network: this.kind,
      protocolVersion: 'gonka-poc/v1',
      snapshot,
      manifests,
      metadata: {
        pocNetwork: this.networkName,
        deterministicDecoding: true,
        witnessReceiptSigning: 'deterministic-p256',
        rejectFilesChangedWitness: true,
        zeroLog: true,
        witnessVerified: summary.witnessSupported,
      },
    });
  }

  formatHealthPayload(snapshot: PoolSnapshot): AdapterHealthPayload {
    const summary = summarizePoolSnapshot(snapshot);
    return buildBaseHealthPayload(this.kind, snapshot, {
      witness_receipt_signing: 'deterministic-p256',
      execution_witness: summary.witnessSupported,
      zero_log: true,
    });
  }

  normalizeDeterministicRequest(body: Record<string, unknown>, defaultSeed?: number): Record<string, unknown> {
    return normalizeDeterministicRequest(body, defaultSeed ?? this.defaultSeed);
  }

  verifyWitnessHeaders(
    headers: HeaderLookupMap,
    expectedBodySha256HexOrOpts?: string | VerifyGonkaWitnessOptions,
    options?: VerifyGonkaWitnessOptions,
  ): GonkaWitnessVerificationResult {
    const callOpts: VerifyGonkaWitnessOptions =
      typeof expectedBodySha256HexOrOpts === 'string'
        ? { ...options, expectedBodySha256Hex: expectedBodySha256HexOrOpts }
        : { ...(expectedBodySha256HexOrOpts ?? {}), ...(options ?? {}) };
    return verifyGonkaWitnessHeaders(headers, {
      ...this.pinDefaults,
      ...callOpts,
      ...(this.pinDefaults.requirePinnedKey === true ? { requirePinnedKey: true } : {}),
    });
  }

  buildResponseHeaders(meta: AdapterResponseMeta): Record<string, string> {
    const headers = createHeaderMap({ 'X-Gonka-Engine': 'tensorfold' });
    if (meta.backend !== undefined) headers['X-TensorFold-Backend'] = sanitizeHeaderValue(meta.backend, 'backend', 64);
    if (meta.stageState !== undefined) headers['X-TensorFold-Stage-State'] = assertHeaderStageState(meta.stageState);
    if (meta.seed !== undefined) headers['X-Gonka-Deterministic-Seed'] = String(assertNonNegativeSafeInt(meta.seed, 'seed'));
    if (meta.witnessDigestHex !== undefined) headers['X-Gonka-Witness-Digest'] = assertLowerHex(meta.witnessDigestHex, 64, 'witnessDigestHex');
    if (meta.witnessPubkeyHex !== undefined) headers['X-Gonka-Witness-Pubkey'] = assertP256PubkeyHex(meta.witnessPubkeyHex, 'witnessPubkeyHex');
    if (meta.witnessReceiptJson !== undefined) headers['X-Gonka-Witness-Receipt'] = encodeGonkaReceiptHeader(meta.witnessReceiptJson);
    if (meta.e2eV4Active === true) headers['X-TensorFold-E2E-V4'] = 'active';
    return headers;
  }

  mapStageStateToHttpStatus(stageState: HeaderStageState): number {
    return stageStateToHttpStatus(stageState);
  }

  createHttpHandler(serve: TensorFoldServe): AdapterHttpHandler {
    return createGuardedAdapterHandler({
      allowedHosts: this.allowedHosts,
      match: (method, path) =>
        method === 'GET' && (path === '/v1/adapter/gonka/descriptor' || path === '/v1/adapter/gonka/witness'),
      handle: ({ path, url, res }) => {
        if (path === '/v1/adapter/gonka/descriptor') {
          const snap = serve.getPoolSnapshot();
          writeAdapterJson(res, 200, this.buildServiceDescriptor(snap), this.buildResponseHeaders({ stageState: snap.headerStageState }));
          return;
        }
        const rawModels = url.searchParams.getAll('model');
        if (rawModels.length > 1 || (rawModels.length === 1 && !isSafeModelId(rawModels[0]!))) {
          writeAdapterJson(res, 400, { error: 'invalid_model', message: 'Invalid model query parameter' });
          return;
        }
        const snap = serve.getPoolSnapshot();
        if (snap.headerStageState === 'STAGE_DRAINING' || snap.headerStageState === 'STAGE_PAUSED') {
          writeAdapterJson(
            res,
            503,
            { error: { code: 'witness_unavailable', message: 'No verified execution witness available', stageState: snap.headerStageState } },
            this.buildResponseHeaders({ stageState: snap.headerStageState }),
          );
          return;
        }
        const selected = serve.pool.getWitnessForModel(rawModels[0]);
        if (!selected) {
          writeAdapterJson(
            res,
            503,
            { error: { code: 'witness_unavailable', message: 'No verified execution witness available', stageState: snap.headerStageState } },
            this.buildResponseHeaders({ stageState: snap.headerStageState }),
          );
          return;
        }
        writeAdapterJson(res, 200, selected.witness, this.buildResponseHeaders({
          backend: selected.backend,
          stageState: toHeaderStageState(selected.stageState),
          witnessDigestHex: selected.witness.witness,
          witnessPubkeyHex: selected.witness.signing_pubkey,
        }));
      },
    });
  }
}
