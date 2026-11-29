// Two independent router chains a thread; each chain keeps ink_chain's pair and block order.
inline float2 ink_router_chain2(const device bfloat* w0, const device bfloat* w1, const device bfloat* x, uint k) {
  const device uint4* a0 = (const device uint4*)w0;
  const device uint4* a1 = (const device uint4*)w1;
  const device uint4* bx = (const device uint4*)x;
  uint4 cur0[4], cur1[4];
  for (uint i = 0; i < 4; ++i) {
    cur0[i] = a0[i];
    cur1[i] = a1[i];
  }
  float2 sums = float2(0.0f);
  for (uint d = 0; d < k; d += 32) {
    uint4 next0[4], next1[4];
    if (d + 32 < k) {
      for (uint i = 0; i < 4; ++i) {
        next0[i] = a0[d / 8 + 4 + i];
        next1[i] = a1[d / 8 + 4 + i];
      }
    }
    for (uint i = 0; i < 4; ++i) {
      const uint4 xv = bx[d / 8 + i];
      sums[0] = ink_pair(sums[0], cur0[i].x, xv.x);
      sums[1] = ink_pair(sums[1], cur1[i].x, xv.x);
      sums[0] = ink_pair(sums[0], cur0[i].y, xv.y);
      sums[1] = ink_pair(sums[1], cur1[i].y, xv.y);
      sums[0] = ink_pair(sums[0], cur0[i].z, xv.z);
      sums[1] = ink_pair(sums[1], cur1[i].z, xv.z);
      sums[0] = ink_pair(sums[0], cur0[i].w, xv.w);
      sums[1] = ink_pair(sums[1], cur1[i].w, xv.w);
    }
    if (d + 32 < k) for (uint i = 0; i < 4; ++i) {
      cur0[i] = next0[i];
      cur1[i] = next1[i];
    }
  }
  return sums;
}

[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_router_chains2(
    const device bfloat* x [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device float* bias [[buffer(2)]], device uint* ids [[buffer(3)]],
    device float* weights [[buffer(4)]], constant InkRouteArgs& a [[buffer(5)]],
    uint t [[thread_position_in_threadgroup]], uint row [[threadgroup_position_in_grid]]) {
  if (row >= a.rows) return;
  threadgroup float scores[128], key[128], chosen[8];
  threadgroup uint picked[8], selected[128], any_nan;
  if (t < 64) {
    const float2 dots = ink_router_chain2(weight + size_t(2 * t) * 2304,
      weight + size_t(2 * t + 1) * 2304, x + size_t(row) * 2304, 2304);
    scores[2 * t] = ink_sigmoid(dots[0]);
    scores[2 * t + 1] = ink_sigmoid(dots[1]);
    key[2 * t] = scores[2 * t] + bias[2 * t];
    key[2 * t + 1] = scores[2 * t + 1] + bias[2 * t + 1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 128) {
    uint rank = 0;
    bool nan = false;
    for (uint f = 0; f < 128; ++f) {
      nan = nan || isnan(key[f]);
      rank += (key[f] > key[t] || (key[f] == key[t] && f < t)) ? 1u : 0u;
    }
    selected[t] = rank < 8 ? 1u : 0u;
    if (t == 0) any_nan = nan ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (any_nan != 0) {
    if (t == 0) {
      bool used[128] = {};
      for (uint j = 0; j < 8; ++j) {
        uint best = 128;
        for (uint e = 0; e < 128; ++e) if (!used[e]) {
          if (best == 128 || key[e] > key[best]) best = e;
        }
        used[best] = true; picked[j] = best; chosen[j] = scores[best];
      }
      for (uint j = 1; j < 8; ++j) {
        uint id = picked[j]; float score = chosen[j]; uint k = j;
        while (k > 0 && picked[k - 1] > id) { picked[k] = picked[k - 1]; chosen[k] = chosen[k - 1]; --k; }
        picked[k] = id; chosen[k] = score;
      }
    }
  } else if (t < 128 && selected[t] != 0) {
    uint at = 0;
    for (uint f = 0; f < t; ++f) at += selected[f];
    picked[at] = t; chosen[at] = scores[t];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 8) {
    float den = 1e-20f;
    for (uint j = 0; j < 8; ++j) den += chosen[j];
    ids[row * 8 + t] = picked[t];
    weights[row * 8 + t] = precise::divide(chosen[t], den) * 8.0f;
  }
}
