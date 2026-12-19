// Shared DFlash2 drafter kernels (head prep, SiLU gate*up, chunked top-k, greedy walk) for MiniMax-M3 and Ripple.
#ifdef TF_DF_PREP_ROPE_FLAG
struct TF_DF_PREP_ARGS { uint rows, heads, kv_heads, pos0, stride, q_off, k_off, v_off, ring, rope; float eps, theta; };
#else
struct TF_DF_PREP_ARGS { uint rows, heads, kv_heads, pos0, stride, q_off, k_off, v_off, ring; float eps, theta; };
#endif

// Per-head RMSNorm + optional RoPE: q heads to Q, k (and v) into the ring.
[[kernel]] void TF_DF_PREP(const device bfloat* X [[buffer(0)]], const device bfloat* qw [[buffer(1)]],
    const device bfloat* kw [[buffer(2)]], constant TF_DF_PREP_ARGS& a [[buffer(3)]], device bfloat* Q [[buffer(4)]],
    device bfloat* K [[buffer(5)]], device bfloat* V [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y;
  if (unit >= a.heads + a.kv_heads || row >= a.rows) return;
  const bool is_q = unit < a.heads;
  const uint head = is_q ? unit : unit - a.heads;
  const device bfloat* src = X + (size_t)row * a.stride + (is_q ? a.q_off : a.k_off) + (size_t)head * 128;
  const device bfloat* w = is_q ? qw : kw;
  const uint p = a.pos0 + row;
  const size_t slot = p % a.ring;
  device bfloat* y = is_q ? Q + ((size_t)row * a.heads + head) * 128 : K + (slot * a.kv_heads + head) * 128;
  float v[4];
  float sum = 0.0f;
  for (uint j = 0; j < 4; ++j) {
    v[j] = float(src[lane + 32 * j]);
    sum = fma(v[j], v[j], sum);
  }
  const float inv = precise::rsqrt(simd_sum(sum) / 128.0f + a.eps);
  threadgroup float nrm[128];
  for (uint j = 0; j < 4; ++j) nrm[lane + 32 * j] = float(bfloat(float(w[lane + 32 * j]) * float(bfloat(v[j] * inv))));
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = 0; j < 4; ++j) {
    const uint d = lane + 32 * j;
#ifdef TF_DF_PREP_ROPE_FLAG
    if (a.rope == 0) {
      y[d] = bfloat(nrm[d]);
      continue;
    }
#endif
    const uint i = d % 64;
    const float angle = float(p) * (1.0f / precise::pow(a.theta, float(2 * i) / 128.0f));
    const float c = float(bfloat(precise::cos(angle))), s = float(bfloat(precise::sin(angle)));
    const float rot = d < 64 ? -nrm[d + 64] : nrm[d - 64];
    y[d] = bfloat(float(bfloat(nrm[d] * c)) + float(bfloat(rot * s)));
  }
  if (is_q) return;
  const device bfloat* vs = X + (size_t)row * a.stride + a.v_off + (size_t)head * 128;
  device bfloat* vd = V + (slot * a.kv_heads + head) * 128;
  for (uint j = 0; j < 4; ++j) vd[lane + 32 * j] = vs[lane + 32 * j];
}

struct TF_DF_ACT_ARGS { uint rows, width; };

// MLP activation (silu, no clamp) on a stacked gate|up row: bf16(bf16(silu(g)) * u).
[[kernel]] void TF_DF_SILU(const device bfloat* GU [[buffer(0)]], constant TF_DF_ACT_ARGS& a [[buffer(1)]],
    device bfloat* A [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
  if (p.x >= a.width || p.y >= a.rows) return;
  const size_t at = (size_t)p.y * 2 * a.width + p.x;
  const float g = float(GU[at]);
  const float e = precise::exp(-fabs(g)), y = 1.0f / (1.0f + e);
  const float s = g < 0.0f ? e * y : y; // e / (1 + e) below 0, which 1 - y would cancel
  A[(size_t)p.y * a.width + p.x] = bfloat(float(bfloat(g * s)) * float(GU[at + a.width]));
}

struct TF_DF_TOPK_ARGS { uint n, stride, chunks, from_ids; };

inline bool TF_DF_BEFORE(float a, uint ia, float b, uint ib) { return a > b || (a == b && ia < ib); }

// The best 32 of a row's 2048-value chunk (value desc, id asc) by a bitonic sort, out at (r * chunks + c) * 32.
[[kernel]] void TF_DF_TOPK(const device bfloat* L [[buffer(0)]], const device float* VIN [[buffer(1)]],
    const device uint* IIN [[buffer(2)]], constant TF_DF_TOPK_ARGS& a [[buffer(3)]], device float* VOUT [[buffer(4)]],
    device uint* IOUT [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float v[2048];
  threadgroup uint id[2048];
  const uint row = tg.y, chunk = tg.x;
  for (uint i = t; i < 2048; i += 1024) {
    const uint at = chunk * 2048 + i;
    if (at < a.n) {
      const size_t src = (size_t)row * a.stride + at;
      v[i] = a.from_ids ? VIN[src] : float(L[src]);
      id[i] = a.from_ids ? IIN[src] : at;
    } else {
      v[i] = -INFINITY;
      id[i] = 0xffffffffu;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 2; k <= 2048; k <<= 1)
    for (uint j = k >> 1; j > 0; j >>= 1) {
      for (uint i = t; i < 2048; i += 1024) {
        const uint l = i ^ j;
        if (l > i) {
          const bool down = (i & k) == 0; // descending runs where the k-bit is clear
          const bool swap = down ? TF_DF_BEFORE(v[l], id[l], v[i], id[i]) : TF_DF_BEFORE(v[i], id[i], v[l], id[l]);
          if (swap) {
            const float tv = v[i]; v[i] = v[l]; v[l] = tv;
            const uint ti = id[i]; id[i] = id[l]; id[l] = ti;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  if (t < 32) {
    VOUT[((size_t)row * a.chunks + chunk) * 32 + t] = v[t];
    IOUT[((size_t)row * a.chunks + chunk) * 32 + t] = id[t];
  }
}

struct TF_DF_WALK_ARGS { uint slots, rank, top, vocab; };

// Greedy selector walk over candidate top-K slots; optional bf16 rounding on pair/unary sum.
[[kernel]] void TF_DF_WALK(const device float* UV [[buffer(0)]], const device uint* UI [[buffer(1)]],
    const device bfloat* H [[buffer(2)]], const device bfloat* A [[buffer(3)]], const device bfloat* B [[buffer(4)]],
    constant TF_DF_WALK_ARGS& a [[buffer(5)]], device uint* seq [[buffer(6)]], uint t [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float part[8][32];
  threadgroup uint prev;
  if (t == 0) prev = seq[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = 0; e < a.slots; ++e) {
    const float ah = float(bfloat(float(A[(size_t)prev * a.rank + t]) * float(H[(size_t)e * a.rank + t])));
    for (uint c = 0; c < a.top; ++c) {
      const uint cand = UI[e * a.top + c];
      const float s = simd_sum(ah * float(B[(size_t)min(cand, a.vocab - 1) * a.rank + t]));
      if (lane == 0) part[sg][c] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
      float best = -INFINITY;
      uint bi = 0;
      for (uint c = 0; c < a.top; ++c) {
#ifdef TF_DF_WALK_BF16_ROUND
        float pair = 0.0f;
        for (uint k = 0; k < a.rank / 32; ++k) pair += part[k][c];
        const float s = float(bfloat(UV[e * a.top + c] + float(bfloat(pair))));
#else
        float s = UV[e * a.top + c];
        for (uint k = 0; k < a.rank / 32; ++k) s += part[k][c];
#endif
        if (UI[e * a.top + c] < a.vocab && s > best) { best = s; bi = c; }
      }
      prev = UI[e * a.top + bi];
      seq[1 + e] = prev;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
