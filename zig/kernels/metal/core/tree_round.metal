// Deterministic BF16 picks and a bounded verified-tree round.
#include <metal_stdlib>
using namespace metal;
struct Pick { uint token, nonfinite; };
// Integer order of a finite bf16 logit word: both zeros at 0x8000, every finite key above the 0x0080 of -inf.
inline uint tf_round_key(uint u) { return (u & 0x8000u) ? (0x10000u - u) : (u ^ 0x8000u); }
struct Argmax { uint rows, vocab, stride; };
struct Match { uint rows, vocab, budget, eos_count; };
struct Result {
  uint status, stop, nonfinite, consumed_count, emitted_count, matched_count;
  uint bonus_emitted, pending_valid, pending_token, reserved;
  uint path[64], tokens[64];
};
kernel void tf_round_bf16_argmax(const device ushort* logits [[buffer(0)]],
                                 device Pick* picks [[buffer(1)]],
                                 constant Argmax& p [[buffer(2)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
  threadgroup uint values[256];
  threadgroup uint ids[256], masks[256];
  uint best = 0u;
  uint id = 0xffffffffu, mask = 0;
  for (ulong token = lane; token < p.vocab; token += 256) {
    const uint u = uint(logits[ulong(row) * p.stride + token]);
    if ((u & 0x7f80u) == 0x7f80u) mask |= (u & 0x7fffu) > 0x7f80u ? 1u : (u & 0x8000u) == 0u ? 2u : 4u;
    else {
      const uint value = tf_round_key(u);
      if (id == 0xffffffffu || value > best || (value == best && token < id)) {
        best = value;
        id = uint(token);
      }
    }
  }
  values[lane] = best;
  ids[lane] = id;
  masks[lane] = mask;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = 128; step > 0; step >>= 1) {
    if (lane < step) {
      const uint other = values[lane + step];
      const uint other_id = ids[lane + step];
      if (other > values[lane] || (other == values[lane] && other_id < ids[lane])) {
        values[lane] = other;
        ids[lane] = other_id;
      }
      masks[lane] |= masks[lane + step];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lane == 0) picks[row] = { masks[0] != 0 ? 0xffffffffu : ids[0], masks[0] };
}
// tf_round_bf16_argmax with a row on every core: the largest finite value, then the lowest token, chunk by chunk.
struct ChunkBest { uint value, token, mask; };
constant constexpr uint CHUNK_STEPS = 32, CHUNK_TOKENS = 32 * CHUNK_STEPS;
kernel void tf_round_pick_chunks(const device ushort* logits [[buffer(0)]],
                                 device ChunkBest* out [[buffer(1)]],
                                 constant Argmax& p [[buffer(2)]],
                                 uint2 place [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  const uint chunk = place.x, row = place.y, chunks = (p.vocab + CHUNK_TOKENS - 1) / CHUNK_TOKENS;
  uint best = 0u;
  uint id = 0xffffffffu, mask = 0;
  for (uint step = 0; step < CHUNK_STEPS; step++) {
    const uint token = chunk * CHUNK_TOKENS + step * 32 + lane;
    if (token >= p.vocab) break;
    const uint u = uint(logits[ulong(row) * p.stride + token]);
    if ((u & 0x7f80u) == 0x7f80u) mask |= (u & 0x7fffu) > 0x7f80u ? 1u : (u & 0x8000u) == 0u ? 2u : 4u;
    else {
      const uint value = tf_round_key(u);
      if (id == 0xffffffffu || value > best) {
        best = value;
        id = token;
      }
    }
  }
  const uint top = simd_max(best);
  const uint who = simd_min(best == top && id != 0xffffffffu ? id : 0xffffffffu);
  const uint masks = simd_or(mask);
  if (lane == 0) out[row * chunks + chunk] = {top, who, masks};
}
kernel void tf_round_pick_rows(const device ChunkBest* chunks_best [[buffer(0)]],
                               device Pick* picks [[buffer(1)]],
                               constant Argmax& p [[buffer(2)]],
                               uint row [[threadgroup_position_in_grid]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  const uint chunks = (p.vocab + CHUNK_TOKENS - 1) / CHUNK_TOKENS;
  uint best = 0u;
  uint id = 0xffffffffu, mask = 0;
  for (uint chunk = lane; chunk < chunks; chunk += 32) {
    const ChunkBest other = chunks_best[row * chunks + chunk];
    mask |= other.mask;
    if (other.token != 0xffffffffu && (id == 0xffffffffu || other.value > best || (other.value == best && other.token < id))) {
      best = other.value;
      id = other.token;
    }
  }
  const uint top = simd_max(best);
  const uint who = simd_min(best == top && id != 0xffffffffu ? id : 0xffffffffu);
  const uint masks = simd_or(mask);
  if (lane == 0) picks[row] = { masks != 0 ? 0xffffffffu : who, masks };
}
kernel void tf_tree_round_match(const device uint* tokens [[buffer(0)]],
                                const device int* parents [[buffer(1)]],
                                const device Pick* picks [[buffer(2)]],
                                const device uint* eos [[buffer(3)]],
                                device Result& out [[buffer(4)]],
                                constant Match& p [[buffer(5)]]) {
  out.status = 0;
  out.stop = 0;
  out.nonfinite = 0;
  out.consumed_count = 0;
  out.emitted_count = 0;
  out.matched_count = 0;
  out.bonus_emitted = 0;
  out.pending_valid = 0;
  out.pending_token = 0;
  out.reserved = 0;
  for (uint i = 0; i < 64; i++) { out.path[i] = 0; out.tokens[i] = 0; }
  for (uint row = 0; row < p.rows; row++) {
    if (tokens[row] >= p.vocab || (row == 0 ? parents[row] != -1 : parents[row] < 0 || parents[row] >= int(row))) {
      out.status = 2; out.stop = 3; return;
    }
  }
  for (uint i = 0; i < p.eos_count; i++) if (eos[i] >= p.vocab) { out.status = 2; out.stop = 3; return; }
  bool bad_pick = false;
  for (uint row = 0; row < p.rows; row++) {
    out.nonfinite |= picks[row].nonfinite & 7u;
    bad_pick = bad_pick || (picks[row].nonfinite & ~7u) != 0 || (picks[row].nonfinite == 0 && picks[row].token >= p.vocab);
  }
  if (bad_pick || out.nonfinite != 0) { out.status = bad_pick ? 3u : 1u; out.stop = 3; return; }
  if (p.budget == 0) { out.stop = 1; return; }
  out.path[out.consumed_count++] = 0;
  uint node = 0;
  for (;;) {
    const uint token = picks[node].token;
    uint child = 0xffffffffu;
    for (uint row = node + 1; row < p.rows; row++) {
      if (parents[row] == int(node) && tokens[row] == token) { child = row; break; }
    }
    out.tokens[out.emitted_count++] = token;
    if (child == 0xffffffffu) out.bonus_emitted = 1;
    else out.matched_count++;
    bool hit_eos = false;
    for (uint i = 0; i < p.eos_count; i++) hit_eos = hit_eos || eos[i] == token;
    if (hit_eos) { out.stop = 2; return; }
    if (out.emitted_count == p.budget) { out.stop = 1; return; }
    if (child == 0xffffffffu) {
      out.pending_valid = 1;
      out.pending_token = token;
      return;
    }
    out.path[out.consumed_count++] = child;
    node = child;
  }
}
