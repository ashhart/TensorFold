import { isLowerHex } from '@tensorfold/core';
import {
  STAGE_ACTIVE,
  computeForgeManifestHash,
  type ForgeBackendKind,
  type ForgeJobManifest,
  type ForgeStageState,
} from '@tensorfold/forge';
import { PRIVACY_BOUNDARY_STATEMENT } from '@tensorfold/serve';
import type { AdapterHttpHandler } from './adapter.js';
import { toAntseedStageHeader } from './antseed.js';
import {
  ANTSEED_FORGE_CAPABILITIES,
  ANTSEED_FORGE_PROTOCOL,
  DEFAULT_BASE_CHAIN_ID,
  buildAdapterJobEntry,
  groupManifestsByEscrowChain,
  parseDescriptorQueryFilter,
  summarizeManifest,
  validateBackends,
  validateChainId,
  validateEscrow,
  validateRetryAfter,
  type AntseedForgeAdapterOptions,
  type AntseedForgeAdvertisement,
  type AntseedForgeHandlerOptions,
  type AntseedForgeJobDescriptor,
  type AntseedForgeMultiAdvertisement,
  type ForgeCoordinatorLike,
} from './forge-adapter-types.js';
import {
  AdapterValidationError,
  assertHeaderStageState,
  createHeaderMap,
  sanitizeHeaderValue,
  stageStateToHttpStatus,
  writeAdapterJson,
} from './header-utils.js';
import { createGuardedAdapterHandler, normalizeAllowedHosts } from './http-guard.js';

export {
  ANTSEED_FORGE_CAPABILITIES,
  ANTSEED_FORGE_PROTOCOL,
  type AntseedForgeAdapterOptions,
  type AntseedForgeAdvertisement,
  type AntseedForgeCapability,
  type AntseedForgeHandlerOptions,
  type AntseedForgeJobDescriptor,
  type AntseedForgeMultiAdvertisement,
  type ForgeCoordinatorLike,
  type ForgeJobProgressLike,
} from './forge-adapter-types.js';

const JOBS_PREFIX = '/v1/adapter/antseed/forge/jobs/';
const DESCRIPTOR_PATH = '/v1/adapter/antseed/forge/descriptor';
const JOBS_PATH = '/v1/adapter/antseed/forge/jobs';

export class AntseedForgeAdapter {
  readonly name = 'antseed-forge';
  readonly protocol = ANTSEED_FORGE_PROTOCOL;
  private readonly serviceId: string;
  private readonly defaultBackends: readonly ForgeBackendKind[];
  private readonly defaultEscrowContract?: string;
  private readonly explicitChainId?: number;
  private readonly retryAfterSeconds: number;
  private readonly allowedHosts?: ReadonlySet<string>;
  private stageState: ForgeStageState;

  constructor(options: AntseedForgeAdapterOptions = {}) {
    this.serviceId = sanitizeHeaderValue(options.serviceId ?? 'tensorfold-antseed-forge', 'serviceId', 128);
    this.defaultBackends = options.workerBackends ? validateBackends(options.workerBackends) : ['mlx_tf', 'cuda', 'vulkan_tf'];
    this.defaultEscrowContract = options.escrowContract !== undefined ? validateEscrow(options.escrowContract) : undefined;
    this.explicitChainId = options.chainId !== undefined ? validateChainId(options.chainId) : undefined;
    this.stageState = assertHeaderStageState(options.stageState ?? STAGE_ACTIVE);
    this.retryAfterSeconds = validateRetryAfter(options.retryAfterSeconds ?? 5);
    this.allowedHosts = options.allowedHosts !== undefined ? normalizeAllowedHosts(options.allowedHosts) : undefined;
  }

  setStageState(stageState: ForgeStageState): void { this.stageState = assertHeaderStageState(stageState); }
  getStageState(): ForgeStageState { return this.stageState; }

  buildForgeAdvertisement(
    manifests: readonly ForgeJobManifest[],
    workerBackends: readonly ForgeBackendKind[] = this.defaultBackends,
    escrowContract?: string,
    chainId?: number,
  ): AntseedForgeAdvertisement {
    const validBackends = validateBackends(workerBackends);
    const resolvedEscrow = escrowContract ?? this.defaultEscrowContract ?? manifests[0]?.escrowContract;
    if (!resolvedEscrow) {
      throw new AdapterValidationError('InvalidEscrowContract', 'escrowContract is required when manifests list is empty');
    }
    const validEscrow = validateEscrow(resolvedEscrow);
    const validChainId = validateChainId(chainId ?? this.explicitChainId ?? manifests[0]?.chainId ?? DEFAULT_BASE_CHAIN_ID);
    const jobs: AntseedForgeJobDescriptor[] = [];
    for (const m of manifests) {
      const desc = summarizeManifest(m);
      if (desc.escrowContract.toLowerCase() !== validEscrow.toLowerCase()) {
        throw new AdapterValidationError('EscrowMismatch', 'Manifest escrowContract does not match advertisement escrowContract');
      }
      if (desc.chainId !== validChainId) {
        throw new AdapterValidationError('ChainIdMismatch', 'Manifest chainId does not match advertisement chainId');
      }
      jobs.push(desc);
    }
    return {
      id: this.serviceId,
      network: 'antseed',
      protocol: ANTSEED_FORGE_PROTOCOL,
      capabilities: [...ANTSEED_FORGE_CAPABILITIES],
      workerBackends: validBackends,
      escrowContract: validEscrow,
      chainId: validChainId,
      privacyBoundary: PRIVACY_BOUNDARY_STATEMENT,
      magnetUris: jobs.map((j) => j.magnetUri),
      jobs,
    };
  }

  buildForgeAdvertisements(
    manifests: readonly ForgeJobManifest[],
    workerBackends: readonly ForgeBackendKind[] = this.defaultBackends,
  ): AntseedForgeAdvertisement[] {
    const validBackends = validateBackends(workerBackends);
    return groupManifestsByEscrowChain(manifests).map((g) =>
      this.buildForgeAdvertisement(g.manifests, validBackends, g.escrowContract, g.chainId),
    );
  }

  buildForgeHeaders(stageState: ForgeStageState): Record<string, string> {
    const checked = assertHeaderStageState(stageState);
    return createHeaderMap({
      'X-Antseed-Forge-Protocol': ANTSEED_FORGE_PROTOCOL,
      'X-TensorFold-Stage-State': toAntseedStageHeader(checked),
    });
  }

  private resolveDescriptorResponse(
    coordinator: ForgeCoordinatorLike,
    url: URL,
    backends: readonly ForgeBackendKind[],
    configuredEscrow: string | undefined,
    configuredChain: number | undefined,
    stageState: ForgeStageState,
  ): { readonly status: number; readonly body: unknown; readonly retryAfter?: boolean } {
    const q = parseDescriptorQueryFilter(url);
    if (typeof q === 'string') return { status: 400, body: { error: q, protocol: ANTSEED_FORGE_PROTOCOL } };
    if (q.escrowContract !== undefined && configuredEscrow !== undefined && q.escrowContract.toLowerCase() !== configuredEscrow.toLowerCase()) {
      return { status: 404, body: { error: 'Escrow contract not served', protocol: ANTSEED_FORGE_PROTOCOL } };
    }
    if (q.chainId !== undefined && configuredChain !== undefined && q.chainId !== configuredChain) {
      return { status: 404, body: { error: 'Chain ID not served', protocol: ANTSEED_FORGE_PROTOCOL } };
    }
    const targetEscrow = q.escrowContract ?? configuredEscrow;
    const targetChain = q.chainId ?? configuredChain;
    const filtered = coordinator.listManifests(false).filter((m) =>
      (targetEscrow === undefined || m.escrowContract.toLowerCase() === targetEscrow.toLowerCase()) &&
      (targetChain === undefined || m.chainId === targetChain),
    );
    if (filtered.length === 0) {
      if (q.escrowContract !== undefined || q.chainId !== undefined) {
        return { status: 404, body: { error: 'No active Forge jobs match filter', protocol: ANTSEED_FORGE_PROTOCOL } };
      }
      if (configuredEscrow === undefined) {
        return { status: 503, retryAfter: true, body: { error: 'No active Forge jobs configured', protocol: ANTSEED_FORGE_PROTOCOL, stageState } };
      }
      return { status: 200, body: this.buildForgeAdvertisement([], backends, configuredEscrow, configuredChain) };
    }
    const groups = groupManifestsByEscrowChain(filtered);
    if (groups.length === 1) {
      const g = groups[0]!;
      return { status: 200, body: this.buildForgeAdvertisement(g.manifests, backends, g.escrowContract, g.chainId) };
    }
    const descriptors = groups.map((g) => this.buildForgeAdvertisement(g.manifests, backends, g.escrowContract, g.chainId));
    const multi: AntseedForgeMultiAdvertisement = {
      id: this.serviceId,
      network: 'antseed',
      protocol: ANTSEED_FORGE_PROTOCOL,
      capabilities: [...ANTSEED_FORGE_CAPABILITIES],
      workerBackends: backends,
      privacyBoundary: PRIVACY_BOUNDARY_STATEMENT,
      multiEscrow: true,
      descriptors,
      magnetUris: descriptors.flatMap((d) => d.magnetUris),
      jobs: descriptors.flatMap((d) => d.jobs),
    };
    return { status: 200, body: multi };
  }

  createForgeHttpHandler(coordinator: ForgeCoordinatorLike, options: AntseedForgeHandlerOptions = {}): AdapterHttpHandler {
    const handlerAllowedHosts = options.allowedHosts !== undefined ? normalizeAllowedHosts(options.allowedHosts) : this.allowedHosts;
    const backends = validateBackends(options.workerBackends ?? this.defaultBackends);
    const configuredEscrow = options.escrowContract !== undefined ? validateEscrow(options.escrowContract) : this.defaultEscrowContract;
    const configuredChain = options.chainId !== undefined ? validateChainId(options.chainId) : this.explicitChainId;

    return createGuardedAdapterHandler({
      allowedHosts: handlerAllowedHosts,
      extraErrorFields: { protocol: ANTSEED_FORGE_PROTOCOL },
      match: (method, path) =>
        method === 'GET' && (path === DESCRIPTOR_PATH || path === JOBS_PATH || path.startsWith(JOBS_PREFIX)),
      handle: ({ path, url, res }) => {
        const stageState = assertHeaderStageState(options.getStageState?.() ?? coordinator.getStageState?.() ?? this.stageState);
        const headers = this.buildForgeHeaders(stageState);
        if (stageStateToHttpStatus(stageState) !== 200) {
          headers['Retry-After'] = String(this.retryAfterSeconds);
          writeAdapterJson(res, 503, { error: stageState, status: toAntseedStageHeader(stageState), stageState, protocol: ANTSEED_FORGE_PROTOCOL }, headers);
          return;
        }
        if (path === DESCRIPTOR_PATH) {
          const result = this.resolveDescriptorResponse(coordinator, url, backends, configuredEscrow, configuredChain, stageState);
          if (result.retryAfter) headers['Retry-After'] = String(this.retryAfterSeconds);
          writeAdapterJson(res, result.status, result.body, headers);
          return;
        }
        if (path.startsWith(JOBS_PREFIX)) {
          const jobHash = path.slice(JOBS_PREFIX.length);
          if (!isLowerHex(jobHash, 64)) {
            writeAdapterJson(res, 400, { error: 'Invalid jobHash', protocol: ANTSEED_FORGE_PROTOCOL }, headers);
            return;
          }
          const manifest = typeof coordinator.getManifest === 'function'
            ? coordinator.getManifest(jobHash)
            : coordinator.listManifests(true).find((m) => computeForgeManifestHash(m) === jobHash);
          if (!manifest) {
            writeAdapterJson(res, 404, { error: 'Forge job not found', protocol: ANTSEED_FORGE_PROTOCOL }, headers);
            return;
          }
          writeAdapterJson(res, 200, {
            protocol: ANTSEED_FORGE_PROTOCOL,
            stageState,
            capabilities: [...ANTSEED_FORGE_CAPABILITIES],
            job: buildAdapterJobEntry(manifest, coordinator.getJobProgress(jobHash)),
          }, headers);
          return;
        }
        const includeInactive = url.searchParams.get('includeCompleted') === 'true' || url.searchParams.get('includeInactive') === 'true';
        const jobs = coordinator.listManifests(includeInactive).map((m) =>
          buildAdapterJobEntry(m, coordinator.getJobProgress(computeForgeManifestHash(m))),
        );
        writeAdapterJson(res, 200, { protocol: ANTSEED_FORGE_PROTOCOL, stageState, capabilities: [...ANTSEED_FORGE_CAPABILITIES], jobs }, headers);
      },
    });
  }
}
