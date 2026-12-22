import type { SwarmPeerDescriptor } from './placement.js';
import type { MutablePeerRecord } from './router-types.js';

export const DEFAULT_MAX_PENALTY_ENTRIES = 4096;

export interface PeerPenaltyRecord {
  readonly choked: boolean;
  readonly shadowStrikes: number;
  readonly witnessStrikes: number;
  readonly chokeReason?: string;
}

export function extractPenaltyKeys(peer: SwarmPeerDescriptor): string[] {
  const keys = [`id:${peer.peerId}`];
  if (peer.signingPubkeyHex) {
    keys.push(`key:${peer.signingPubkeyHex.toLowerCase()}`);
  }
  return keys;
}

export function isPermanentByzantinePenalty(score: PeerPenaltyRecord): boolean {
  return (
    score.shadowStrikes > 0 ||
    score.witnessStrikes > 0 ||
    (score.choked &&
      (score.chokeReason === 'shadow_verification_failed' ||
        score.chokeReason === 'shadow_verification_mismatch' ||
        score.chokeReason === 'invalid_witness_receipt'))
  );
}

function mergePenalties(a: PeerPenaltyRecord, b: PeerPenaltyRecord): PeerPenaltyRecord {
  return {
    choked: a.choked || b.choked,
    shadowStrikes: Math.max(a.shadowStrikes, b.shadowStrikes),
    witnessStrikes: Math.max(a.witnessStrikes, b.witnessStrikes),
    chokeReason: a.choked ? (a.chokeReason ?? b.chokeReason) : b.choked ? b.chokeReason : undefined,
  };
}

export class PeerPenaltyStore {
  private readonly maxEntries: number;
  private readonly entries = new Map<string, PeerPenaltyRecord>();

  constructor(maxEntries = DEFAULT_MAX_PENALTY_ENTRIES) {
    this.maxEntries = maxEntries;
  }

  private setKey(key: string, entry: PeerPenaltyRecord): void {
    if (this.entries.has(key)) {
      this.entries.delete(key);
    } else if (this.entries.size >= this.maxEntries) {
      const oldest = this.entries.keys().next().value;
      if (oldest !== undefined) this.entries.delete(oldest);
    }
    this.entries.set(key, { ...entry });
  }

  lookupForPeer(peer: SwarmPeerDescriptor): PeerPenaltyRecord | null {
    let merged: PeerPenaltyRecord | null = null;
    for (const key of extractPenaltyKeys(peer)) {
      const found = this.entries.get(key);
      if (!found) continue;
      merged = merged === null ? { ...found } : mergePenalties(merged, found);
    }
    return merged;
  }

  applyToScore(peer: SwarmPeerDescriptor, score: MutablePeerRecord['score']): void {
    const found = this.lookupForPeer(peer);
    if (found && isPermanentByzantinePenalty(found)) {
      score.choked = true;
      score.chokeReason =
        !score.chokeReason || score.chokeReason === 'max_consecutive_failures'
          ? (found.chokeReason ?? score.chokeReason)
          : score.chokeReason;
      score.shadowStrikes = Math.max(score.shadowStrikes, found.shadowStrikes);
      score.witnessStrikes = Math.max(score.witnessStrikes, found.witnessStrikes);
    }
    if (isPermanentByzantinePenalty(score)) {
      this.recordPeerScore(peer, score);
    }
  }

  recordPeerScore(peer: SwarmPeerDescriptor, score: PeerPenaltyRecord): void {
    if (!isPermanentByzantinePenalty(score)) return;
    const keys = extractPenaltyKeys(peer);
    const existing = this.lookupForPeer(peer);
    const choked = (existing?.choked ?? false) || score.choked || score.shadowStrikes > 0 || score.witnessStrikes > 0;
    const merged: PeerPenaltyRecord = {
      choked,
      shadowStrikes: Math.max(existing?.shadowStrikes ?? 0, score.shadowStrikes),
      witnessStrikes: Math.max(existing?.witnessStrikes ?? 0, score.witnessStrikes),
      chokeReason: choked ? (score.chokeReason ?? existing?.chokeReason) : undefined,
    };
    for (const k of keys) this.setKey(k, merged);
  }

  recordByPeerId(peerId: string, mutate: (prev: PeerPenaltyRecord) => PeerPenaltyRecord): void {
    const key = `id:${peerId}`;
    const prev = this.entries.get(key) ?? {
      choked: false,
      shadowStrikes: 0,
      witnessStrikes: 0,
    };
    const next = mutate({ ...prev });
    if (isPermanentByzantinePenalty(next)) this.setKey(key, next);
  }
}
