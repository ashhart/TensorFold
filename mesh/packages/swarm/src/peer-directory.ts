import type { SwarmPeerDescriptor } from './placement.js';
import type { SwarmRouter } from './router.js';
import {
  DEFAULT_PEER_AD_MAX_CLOCK_SKEW_MS,
  MAX_PEER_AD_TTL_MS,
  PeerDirectoryError,
  isValidPeerAdMaxTtlMs,
  normalizeAllowedKeys,
  verifyPeerAdvertisement,
  type SwarmPeerAdvertisement,
} from './peer-ad.js';

export {
  DEFAULT_PEER_AD_MAX_CLOCK_SKEW_MS,
  DEFAULT_PEER_AD_TTL_MS,
  MAX_CONFIGURABLE_PEER_AD_TTL_MS,
  MAX_PEER_AD_TTL_MS,
  PEER_AD_DOMAIN,
  PeerDirectoryError,
  derivePeerIdFromPublicKey,
  signPeerAdvertisement,
  verifyPeerAdvertisement,
  type PeerDirectoryErrorCode,
  type SignPeerAdvertisementOptions,
  type SwarmPeerAdvertisement,
  type VerifyPeerAdvertisementOptions,
  type VerifyPeerAdvertisementResult,
} from './peer-ad.js';

export const DEFAULT_DIRECTORY_MAX_PEERS = 1024;
const MAX_SEEN_PEER_KEYS = 4096;

export interface SwarmPeerDirectoryOptions {
  readonly maxPeers?: number;
  readonly maxClockSkewMs?: number;
  readonly maxTtlMs?: number;
  readonly allowedPublicKeys?: ReadonlySet<string> | readonly string[];
  readonly allowUntrustedAdvertisers?: boolean;
  readonly requireKeyDerivedPeerId?: boolean;
  readonly nowMs?: () => number;
}

function assertValidNowMs(nowMs: number): void {
  if (!Number.isFinite(nowMs) || nowMs < 0) {
    throw new PeerDirectoryError('InvalidAdvertisement', 'nowMs must be a non-negative finite number');
  }
}

function sanitizeUntrustedPeer(peer: SwarmPeerDescriptor): SwarmPeerDescriptor {
  return {
    peerId: peer.peerId,
    endpoint: peer.endpoint,
    backend: peer.backend,
    region: peer.region,
    stageIndex: peer.stageIndex,
    stageState: peer.stageState,
    freeMemMib: peer.freeMemMib,
    ecoMode: peer.ecoMode,
    rttMs: peer.rttMs,
    witnessVerified: false,
    signingPubkeyHex: peer.signingPubkeyHex,
    tokensPerSec: peer.tokensPerSec,
    lastSeenMs: peer.lastSeenMs,
  };
}

export class SwarmPeerDirectory {
  private readonly maxPeers: number;
  private readonly maxClockSkewMs: number;
  private readonly maxTtlMs: number;
  private readonly allowedKeys?: Set<string>;
  private readonly allowUntrusted: boolean;
  private readonly requireKeyDerivedPeerId: boolean;
  private readonly nowMsFn: () => number;
  private readonly entries = new Map<string, { ad: SwarmPeerAdvertisement; publicKeyHex: string; trusted: boolean }>();
  private readonly seenPeerKeys = new Map<string, string>();
  private readonly syncedPeerIds = new Set<string>();

  constructor(options: SwarmPeerDirectoryOptions = {}) {
    const maxPeers = options.maxPeers ?? DEFAULT_DIRECTORY_MAX_PEERS;
    const maxSkew = options.maxClockSkewMs ?? DEFAULT_PEER_AD_MAX_CLOCK_SKEW_MS;
    const maxTtlMs = options.maxTtlMs ?? MAX_PEER_AD_TTL_MS;
    if (!Number.isSafeInteger(maxPeers) || maxPeers < 1) {
      throw new PeerDirectoryError('InvalidAdvertisement', 'maxPeers must be a positive safe integer');
    }
    if (!Number.isFinite(maxSkew) || maxSkew < 0) {
      throw new PeerDirectoryError('InvalidAdvertisement', 'maxClockSkewMs must be non-negative');
    }
    if (!isValidPeerAdMaxTtlMs(maxTtlMs)) {
      throw new PeerDirectoryError('InvalidAdvertisement', 'maxTtlMs must be a finite positive number <= 30 days');
    }
    const allowedKeys = normalizeAllowedKeys(options.allowedPublicKeys);
    const allowUntrusted = options.allowUntrustedAdvertisers === true;
    if ((!allowedKeys || allowedKeys.size === 0) && !allowUntrusted) {
      throw new PeerDirectoryError(
        'InvalidConfig',
        'SwarmPeerDirectory requires non-empty allowedPublicKeys unless allowUntrustedAdvertisers is true',
      );
    }
    this.maxPeers = maxPeers;
    this.maxClockSkewMs = maxSkew;
    this.maxTtlMs = maxTtlMs;
    this.allowedKeys = allowedKeys && allowedKeys.size > 0 ? allowedKeys : undefined;
    this.allowUntrusted = allowUntrusted;
    this.requireKeyDerivedPeerId = options.requireKeyDerivedPeerId === true;
    this.nowMsFn = options.nowMs ?? Date.now;
  }

  get size(): number {
    return this.entries.size;
  }

  private isTrustedAdvertiser(publicKeyHex: string, publicKeyPem: string): boolean {
    if (!this.allowedKeys || this.allowedKeys.size === 0) return false;
    return this.allowedKeys.has(publicKeyHex) || this.allowedKeys.has(publicKeyPem.trim());
  }

  private rememberPeerKey(peerId: string, publicKeyHex: string): void {
    if (this.seenPeerKeys.has(peerId)) {
      this.seenPeerKeys.delete(peerId);
    } else if (this.seenPeerKeys.size >= MAX_SEEN_PEER_KEYS) {
      for (const oldestId of this.seenPeerKeys.keys()) {
        if (!this.entries.has(oldestId)) {
          this.seenPeerKeys.delete(oldestId);
          break;
        }
      }
      if (this.seenPeerKeys.size >= MAX_SEEN_PEER_KEYS) {
        const oldest = this.seenPeerKeys.keys().next().value;
        if (oldest !== undefined) this.seenPeerKeys.delete(oldest);
      }
    }
    this.seenPeerKeys.set(peerId, publicKeyHex);
  }

  upsert(ad: SwarmPeerAdvertisement, nowMs = this.nowMsFn()): SwarmPeerDescriptor {
    assertValidNowMs(nowMs);
    const verified = verifyPeerAdvertisement(ad, {
      nowMs,
      maxClockSkewMs: this.maxClockSkewMs,
      maxTtlMs: this.maxTtlMs,
      allowedPublicKeys: this.allowUntrusted ? undefined : this.allowedKeys,
      requireKeyDerivedPeerId: this.requireKeyDerivedPeerId,
    });
    if (!verified.ok) throw new PeerDirectoryError(verified.code, verified.reason);

    const seenKey = this.seenPeerKeys.get(verified.peer.peerId);
    if (seenKey !== undefined && seenKey !== verified.publicKeyHex) {
      throw new PeerDirectoryError('InvalidKey', 'Cannot overwrite active or seen peerId with different signing key');
    }
    const existing = this.entries.get(verified.peer.peerId);
    if (existing && nowMs < existing.ad.expiresAtMs) {
      if (existing.publicKeyHex !== verified.publicKeyHex) {
        throw new PeerDirectoryError('InvalidKey', 'Cannot overwrite active peerId with different signing key');
      }
      if (
        ad.issuedAtMs < existing.ad.issuedAtMs ||
        (ad.issuedAtMs === existing.ad.issuedAtMs && ad.signatureB64 !== existing.ad.signatureB64)
      ) {
        throw new PeerDirectoryError('ExpiredAdvertisement', 'Stale or conflicting advertisement for active peer');
      }
    }
    if (!existing) {
      this.prune(nowMs);
      if (this.entries.size >= this.maxPeers) {
        throw new PeerDirectoryError('CapacityExceeded', `Peer directory limit (${this.maxPeers}) reached`);
      }
    }
    const trusted = this.isTrustedAdvertiser(verified.publicKeyHex, ad.publicKeyPem);
    const effectivePeer = trusted ? verified.peer : sanitizeUntrustedPeer(verified.peer);
    this.rememberPeerKey(effectivePeer.peerId, verified.publicKeyHex);
    this.entries.set(effectivePeer.peerId, {
      ad: { ...ad, peer: effectivePeer, publicKeyPem: ad.publicKeyPem.trim() },
      publicKeyHex: verified.publicKeyHex,
      trusted,
    });
    return { ...effectivePeer };
  }

  remove(peerId: string): boolean {
    return this.entries.delete(peerId);
  }

  prune(nowMs = this.nowMsFn()): number {
    assertValidNowMs(nowMs);
    let removed = 0;
    for (const [peerId, rec] of this.entries) {
      if (nowMs >= rec.ad.expiresAtMs) {
        this.entries.delete(peerId);
        removed += 1;
      }
    }
    return removed;
  }

  listActive(nowMs = this.nowMsFn()): readonly SwarmPeerDescriptor[] {
    assertValidNowMs(nowMs);
    this.prune(nowMs);
    return Array.from(this.entries.values(), (rec) =>
      rec.trusted ? { ...rec.ad.peer } : sanitizeUntrustedPeer(rec.ad.peer),
    );
  }

  syncToRouter(router: SwarmRouter, nowMs = this.nowMsFn()): { registered: number; removed: number } {
    const active = this.listActive(nowMs);
    const activeIds = new Set<string>();
    let registered = 0;
    for (const peer of active) {
      activeIds.add(peer.peerId);
      router.registerPeer(peer);
      this.syncedPeerIds.add(peer.peerId);
      registered += 1;
    }
    let removed = 0;
    for (const prevId of Array.from(this.syncedPeerIds)) {
      if (!activeIds.has(prevId)) {
        if (router.unregisterPeer(prevId)) removed += 1;
        this.syncedPeerIds.delete(prevId);
      }
    }
    return { registered, removed };
  }
}
