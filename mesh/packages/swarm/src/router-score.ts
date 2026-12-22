import {
  NEWCOMER_SAMPLE_THRESHOLD,
  WAN_RTT_THRESHOLD_MS,
  clampUnit,
  selectHopDtype,
  type MutablePeerRecord,
  type RouteStageHop,
} from './router-types.js';

export function estimateHopRtt(
  prev: MutablePeerRecord | null,
  next: MutablePeerRecord,
  regionRttMs?: (fromRegion: string, toRegion: string) => number,
): number {
  const nextRtt = Number.isFinite(next.score.ewmaRttMs) && next.score.ewmaRttMs >= 0 ? next.score.ewmaRttMs : WAN_RTT_THRESHOLD_MS;
  if (prev === null) return nextRtt;
  if (regionRttMs) {
    const measured = regionRttMs(prev.peer.region, next.peer.region);
    if (Number.isFinite(measured) && measured >= 0) return measured;
  }
  const prevRtt = Number.isFinite(prev.score.ewmaRttMs) && prev.score.ewmaRttMs >= 0 ? prev.score.ewmaRttMs : WAN_RTT_THRESHOLD_MS;
  const base = Math.max(prevRtt, nextRtt);
  return prev.peer.region === next.peer.region ? base : Math.max(WAN_RTT_THRESHOLD_MS, base);
}

export function scorePeerRecord(prev: MutablePeerRecord | null, next: MutablePeerRecord, hopRttMs: number): number {
  const s = next.score;
  if (!Number.isFinite(hopRttMs) || hopRttMs < 0 || !Number.isFinite(s.ewmaHopMs) || !Number.isFinite(s.tokensPerSec)) {
    return 0;
  }
  const reliability = (s.successes + 1) / (s.successes + s.failures + 2);
  const failPenalty = 1 / (1 + s.consecutiveFailures * 2);
  const tpsFactor = Math.log2(Math.max(1, s.tokensPerSec) + 1);
  const latencyFactor = 100 / (100 + hopRttMs + Math.max(0, s.ewmaHopMs));
  const regionBonus = prev !== null && prev.peer.region === next.peer.region ? 1.2 : 1.0;
  const score = reliability * failPenalty * (1 + tpsFactor) * latencyFactor * regionBonus;
  return Number.isFinite(score) ? score : 0;
}

export function rankStageRecords(
  prev: MutablePeerRecord | null,
  list: readonly MutablePeerRecord[],
  regionRttMs?: (fromRegion: string, toRegion: string) => number,
): Array<{ rec: MutablePeerRecord; hopRtt: number; score: number }> {
  return list
    .map((rec) => {
      const hopRtt = estimateHopRtt(prev, rec, regionRttMs);
      return { rec, hopRtt, score: scorePeerRecord(prev, rec, hopRtt) };
    })
    .sort((a, b) => {
      if (b.score !== a.score) return b.score - a.score;
      if (b.rec.peer.lastSeenMs !== a.rec.peer.lastSeenMs) return b.rec.peer.lastSeenMs - a.rec.peer.lastSeenMs;
      return a.rec.peer.peerId.localeCompare(b.rec.peer.peerId);
    });
}

export function buildRankedRouteHops(
  eligibleByStage: readonly (readonly MutablePeerRecord[])[],
  probeRate: number,
  rng: () => number,
  regionRttMs?: (fromRegion: string, toRegion: string) => number,
): { hops: RouteStageHop[]; optimisticStageIndex: number | null; totalEstimatedRttMs: number } {
  let probeStageIndex: number | null = null;
  if (probeRate > 0 && clampUnit(rng()) < probeRate) {
    const multi = eligibleByStage.map((l, i) => (l.length >= 2 ? i : -1)).filter((i) => i >= 0);
    const withNew = multi.filter((i) =>
      eligibleByStage[i]!.some((r) => r.score.successes + r.score.failures < NEWCOMER_SAMPLE_THRESHOLD),
    );
    const pool = withNew.length > 0 ? withNew : multi;
    if (pool.length > 0) probeStageIndex = pool[Math.floor(clampUnit(rng()) * pool.length)]!;
  }
  const hops: RouteStageHop[] = [];
  let prevRec: MutablePeerRecord | null = null;
  let totalEstimatedRttMs = 0;
  let actualProbeStage: number | null = null;
  for (let s = 0; s < eligibleByStage.length; s++) {
    const ranked = rankStageRecords(prevRec, eligibleByStage[s]!, regionRttMs);
    let chosen = ranked[0]!;
    let optimisticProbe = false;
    if (s === probeStageIndex && ranked.length > 1) {
      const rest = ranked.slice(1);
      const newcomers = rest.filter((item) => item.rec.score.successes + item.rec.score.failures < NEWCOMER_SAMPLE_THRESHOLD);
      const candidates = newcomers.length > 0 ? newcomers : rest;
      chosen = candidates[Math.floor(clampUnit(rng()) * candidates.length)]!;
      optimisticProbe = true;
      actualProbeStage = s;
    }
    prevRec = chosen.rec;
    totalEstimatedRttMs += chosen.hopRtt;
    hops.push({
      stageIndex: s,
      peer: { ...chosen.rec.peer },
      dtype: selectHopDtype(chosen.hopRtt),
      estimatedHopRttMs: chosen.hopRtt,
      optimisticProbe,
      score: chosen.score,
    });
  }
  return { hops, optimisticStageIndex: actualProbeStage, totalEstimatedRttMs };
}
