// Shared Nemotron routed-expert projection template (up: TOPK > 0 + ReLU2; down: TOPK == 0).
template <int K, int N, int GS, int RPS, int SG, int TOPK = 0>
[[kernel]] void nemotron_rows_expert(
  const device bfloat16_t* X [[buffer(0)]],
  const device uint32_t* UIDS [[buffer(1)]],
  const device int32_t* START [[buffer(2)]],
  const device int32_t* COUNT [[buffer(3)]],
  const device int32_t* MEMBERS [[buffer(4)]],
  const constant int32_t* UCOUNT [[buffer(5)]],
  const device uint32_t* W [[buffer(6)]],
  const device bfloat16_t* S [[buffer(7)]],
  const device bfloat16_t* B [[buffer(8)]],
  device bfloat16_t* OUT [[buffer(9)]],
  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {

  const uint lane = thread_index_in_simdgroup;
  const int u = int(threadgroup_position_in_grid.z);
  if (u >= UCOUNT[0]) return;
  const size_t e = size_t(UIDS[u]);
  const int row0 = (int(threadgroup_position_in_grid.y) * SG + int(simdgroup_index_in_threadgroup)) * RPS;
  const size_t at = e * N + size_t(row0);
  const int first = START[u], last = START[u] + COUNT[u];
  constexpr int DIV = TOPK > 0 ? TOPK : 1;

  #pragma clang loop unroll(disable)
  for (int m = first; m < last; m++) {
    const int p = MEMBERS[m];
    float acc[RPS];
    const size_t xrow = TOPK > 0 ? size_t(p / DIV) : size_t(p);
    tf_rowdot<K, GS, RPS>((const device uint8_t*)W + at * (K / 2), S + at * (K / GS), B + at * (K / GS),
                          X + xrow * K, lane, acc);
    if (lane == 0) {
      if (TOPK > 0) {
        for (int j = 0; j < RPS; j++) {
          const float h = metal::max(float(bfloat(acc[j])), 0.0f);
          OUT[size_t(p) * N + row0 + j] = bfloat(h * h);
        }
      } else {
        for (int j = 0; j < RPS; j++) OUT[size_t(p) * N + row0 + j] = bfloat(acc[j]);
      }
    }
  }
}
