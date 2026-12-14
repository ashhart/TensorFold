#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

// Each statistic, score or output element has one writer and a fixed serial accumulation order.
struct Q4D2Norm { uint rows, heads, dim; float eps; };
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_q4d2_rms_sum(device const bfloat* X [[buffer(0)]],
    constant Q4D2Norm& a [[buffer(1)]], device float* inverse [[buffer(2)]],
    uint h [[thread_position_in_grid]]) {
  if (h >= a.rows * a.heads) return;
  float sum = 0.0f;
  for (uint d = 0; d < a.dim; ++d) {
    const float x = float(X[size_t(h) * a.dim + d]);
    sum = fma(x, x, sum);
  }
  inverse[h] = 1.0f / precise::sqrt(sum / float(a.dim) + a.eps);
}
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_q4d2_rms(device const bfloat* X [[buffer(0)]],
    device const float* W [[buffer(1)]], device const float* inverse [[buffer(2)]],
    constant Q4D2Norm& a [[buffer(3)]], device bfloat* Y [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= a.rows * a.heads * a.dim) return;
  Y[i] = bfloat(float(X[i]) * inverse[i / a.dim] * W[i % a.dim]);
}
struct Q4D2Rope { uint rows, heads, dim; };
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_q4d2_rope(device const bfloat* X [[buffer(0)]],
    constant int* positions [[buffer(1)]], device const float* table [[buffer(2)]],
    constant Q4D2Rope& a [[buffer(3)]], device bfloat* Y [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
  const uint pairs = a.dim / 2;
  if (i >= a.rows * a.heads * pairs) return;
  const uint col = i % pairs, h = i / pairs, row = h / a.heads;
  const size_t at = size_t(h) * a.dim + col;
  const size_t trig = pairs + 2 * (size_t(row) * pairs + col);
  const float cs = table[trig], sn = table[trig + 1];
  const float lo = float(X[at]), hi = float(X[at + pairs]);
  Y[at] = bfloat(lo * cs - hi * sn);
  Y[at + pairs] = bfloat(hi * cs + lo * sn);
}
struct Q4D2Attention { uint rows, cap, kept, window, causal; float scale; ulong begin, end; };
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_q4d2_scores(device const bfloat* Q [[buffer(0)]],
    device const bfloat* K [[buffer(1)]], device const bfloat* ring [[buffer(2)]],
    constant Q4D2Attention& a [[buffer(3)]], device float* scores [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
  const uint keys = a.kept + a.rows;
  if (i >= a.rows * TF_QH * keys) return;
  const uint j = i % keys, h = (i / keys) % TF_QH, row = i / (keys * TF_QH);
  const uint kh = h / (TF_QH / TF_KVH);
  const bool visible = j < a.kept ? a.end + row - (a.begin + j) <= a.window : (!a.causal || j - a.kept <= row);
  float score = -INFINITY;
  if (visible) {
    const size_t at = (j < a.kept ? (a.begin + j) % a.cap : j - a.kept) * TF_KVH * TF_D + kh * TF_D;
    float dot = 0.0f;
    for (uint d = 0; d < TF_D; ++d) {
      const float key = j < a.kept ? float(ring[at + d]) : float(K[at + d]);
      dot = fma(float(Q[(size_t(row) * TF_QH + h) * TF_D + d]), key, dot);
    }
    score = dot * a.scale;
  }
  scores[i] = score;
}
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_q4d2_attention(device const float* scores [[buffer(0)]],
    device const bfloat* V [[buffer(1)]], device const bfloat* ring [[buffer(2)]],
    constant Q4D2Attention& a [[buffer(3)]], device bfloat* Y [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= a.rows * TF_QH * TF_D) return;
  const uint d = i % TF_D, h = (i / TF_D) % TF_QH, row = i / (TF_D * TF_QH);
  const uint keys = a.kept + a.rows, kh = h / (TF_QH / TF_KVH);
  const size_t first = (size_t(row) * TF_QH + h) * keys;
  float most = -INFINITY;
  for (uint j = 0; j < keys; ++j) most = max(most, scores[first + j]);
  float total = 0.0f, acc = 0.0f;
  for (uint j = 0; j < keys; ++j) {
    const float score = scores[first + j];
    if (score == -INFINITY) continue;
    const float p = precise::exp(score - most);
    total += p;
    const size_t at = (j < a.kept ? (a.begin + j) % a.cap : j - a.kept) * TF_KVH * TF_D + kh * TF_D + d;
    const float value = j < a.kept ? float(ring[at]) : float(V[at]);
    acc = fma(p, value, acc);
  }
  Y[i] = bfloat(acc / total);
}
