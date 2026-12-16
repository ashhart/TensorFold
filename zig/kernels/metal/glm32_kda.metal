// GLM-5.3-Flash opt-in float32 KDA recurrence, causal conv, norm, decay, beta and output gate kernel.
#include <metal_stdlib>
using namespace metal;

inline float glm32_kda_sigmoid(float x) {
  const float e = metal::precise::exp(metal::abs(x));
  const float y = 1.0f / (1.0f + e);
  return (x < 0.0f) ? y : (1.0f - y);
}

struct Glm32KdaArgs {
  uint rows, proj_stride, heads, dim, taps;
  float lower_bound, eps;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void glm32_kda_step_f32(const device float* proj [[buffer(0)]], const device float* cs_in [[buffer(1)]],
                               const device float* conv_w [[buffer(2)]], const device float* fb [[buffer(3)]],
                               const device float* gb [[buffer(4)]], const device float* a_exp [[buffer(5)]],
                               const device float* dt_bias [[buffer(6)]], const device float* st_in [[buffer(7)]],
                               const device float* onw [[buffer(8)]], device float* y_out [[buffer(9)]],
                               device float* st_out [[buffer(10)]], device float* cs_out [[buffer(11)]],
                               constant Glm32KdaArgs& a [[buffer(12)]], uint h [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  if (h >= a.heads) return;
  const uint D = a.dim;
  const uint W = a.heads * D;
  const uint C3 = 3u * W;
  const uint BO = C3 + 2u * D;
  const uint ndv = D / 8u;
  const uint ndk = D / 32u;
  threadgroup float q_row[128], k_row[128], v_row[128], g_row[128], y_row[128];
  const device float* si = st_in + size_t(h) * D * D;
  float st_reg[16][4];
  for (uint j = 0u; j < ndv; ++j) {
    const uint dv = sg + 8u * j;
    for (uint i = 0u; i < ndk; ++i) st_reg[j][i] = si[size_t(dv) * D + lane * ndk + i];
  }
  const float a_h = a_exp[h];
  const float qscale = metal::precise::rsqrt(float(D));
  for (uint r = 0u; r < a.rows; ++r) {
    for (uint idx = tid; idx < 3u * D; idx += 256u) {
      const uint part = idx / D;
      const uint d = idx - part * D;
      const uint c = part * W + h * D + d;
      float acc = 0.0f;
      for (uint j = 0u; j < a.taps; ++j) {
        const uint e = r + j;
        const float xv = (e < a.taps - 1u)
            ? cs_in[size_t(e) * C3 + c]
            : proj[size_t(e - (a.taps - 1u)) * a.proj_stride + c];
        const float term = xv * conv_w[size_t(j) * C3 + c];
        acc = (j == 0u) ? term : (acc + term);
      }
      const float sl = acc * glm32_kda_sigmoid(acc);
      if (part == 0u) q_row[d] = sl;
      else if (part == 1u) k_row[d] = sl;
      else v_row[d] = sl;
    }
    if (tid < D) {
      const float av = fb[size_t(r) * W + h * D + tid] + dt_bias[h * D + tid];
      g_row[tid] = metal::precise::exp(a.lower_bound * glm32_kda_sigmoid(a_h * av));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float pq = 0.0f, pk = 0.0f;
      for (uint i = 0u; i < ndk; ++i) {
        const uint d = lane * ndk + i;
        pq += q_row[d] * q_row[d];
        pk += k_row[d] * k_row[d];
      }
      const float rq = metal::precise::rsqrt(simd_sum(pq) + 1.0e-6f);
      const float rk = metal::precise::rsqrt(simd_sum(pk) + 1.0e-6f);
      for (uint i = 0u; i < ndk; ++i) {
        const uint d = lane * ndk + i;
        q_row[d] = (q_row[d] * rq) * qscale;
        k_row[d] = k_row[d] * rk;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float beta = glm32_kda_sigmoid(proj[size_t(r) * a.proj_stride + BO + h]);
    for (uint j = 0u; j < ndv; ++j) {
      const uint dv = sg + 8u * j;
      float kv = 0.0f;
      for (uint i = 0u; i < ndk; ++i) {
        const uint s = lane * ndk + i;
        st_reg[j][i] = st_reg[j][i] * g_row[s];
        kv += st_reg[j][i] * k_row[s];
      }
      kv = simd_sum(kv);
      const float delta = (v_row[dv] - kv) * beta;
      float o = 0.0f;
      for (uint i = 0u; i < ndk; ++i) {
        const uint s = lane * ndk + i;
        st_reg[j][i] = st_reg[j][i] + k_row[s] * delta;
        o += st_reg[j][i] * q_row[s];
      }
      o = simd_sum(o);
      if (lane == 0u) y_row[dv] = o;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float po = 0.0f;
    for (uint i = 0u; i < ndk; ++i) {
      const float v = y_row[lane * ndk + i];
      po += v * v;
    }
    const float rn = metal::precise::rsqrt(simd_sum(po) / float(D) + a.eps);
    if (tid < D) {
      const float gv = glm32_kda_sigmoid(gb[size_t(r) * W + h * D + tid]);
      y_out[size_t(r) * W + h * D + tid] = (y_row[tid] * rn) * onw[tid] * gv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  device float* so = st_out + size_t(h) * D * D;
  for (uint j = 0u; j < ndv; ++j) {
    const uint dv = sg + 8u * j;
    for (uint i = 0u; i < ndk; ++i) so[size_t(dv) * D + lane * ndk + i] = st_reg[j][i];
  }
  for (uint idx = tid; idx < 3u * D * (a.taps - 1u); idx += 256u) {
    const uint m = idx / (3u * D);
    const uint rem = idx - m * 3u * D;
    const uint part = rem / D;
    const uint d = rem - part * D;
    const uint c = part * W + h * D + d;
    const uint e = a.rows + m;
    cs_out[size_t(m) * C3 + c] = (e < a.taps - 1u)
        ? cs_in[size_t(e) * C3 + c]
        : proj[size_t(e - (a.taps - 1u)) * a.proj_stride + c];
  }
}
