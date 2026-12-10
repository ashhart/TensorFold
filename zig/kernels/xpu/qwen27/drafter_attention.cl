// Split-grid qualification candidate; dattn is the byte oracle, the engine launches dscore4 + dchain_s.
#include "drafter.cl"

#define SCORE_STRIDE 2063

// One key per subgroup. The dot product and subgroup sum keep dattn's operations and lane layout.
KERNEL(16) void dattn_scores(global const ushort *Q, global const ushort *KC, int CAP, int c0,
                            int pos0, int L, int WIN, float scale, global float *S,
                            global const int4 *ROWS, global const ulong *PTRS) {
  const int r = get_group_id(0), h = get_group_id(1), key = get_group_id(2);
  const int lane = get_sub_group_local_id();
  int p = pos0 + r, bs = pos0;
  if (ROWS) {
    const int4 ri = ROWS[r];
    p = ri.x; c0 = ri.y; bs = ri.z;
    KC = (global const ushort *)PTRS[ri.w * 2];
  }
  const int first = max(c0, p - WIN), j = first + key;
  if (j >= bs + L) return;
  const long jr = (long)h * CAP + j % CAP;
  float kv[8];
  for (int i = 0; i < 8; i++) kv[i] = bf2f(KC[jr * HD + i * 16 + lane]);
  for (int a = 0; a < 4; a++) {
    float d = 0.0f;
    for (int i = 0; i < 8; i++)
      d += bf2f(Q[((long)r * NH + h * 4 + a) * HD + i * 16 + lane]) * kv[i];
    const float score = sub_group_reduce_add(d) * scale;
    if (lane == 0) S[((long)(r * NKV + h) * 4 + a) * SCORE_STRIDE + key] = score;
  }
}

// Replay every key in dattn's order. Merging partial softmax sums would change its rounding chain.
KERNEL(16) void dattn_replay(global const float *S, global const ushort *VC, int CAP, int c0,
                            int pos0, int L, int WIN, global half *O,
                            global const int4 *ROWS, global const ulong *PTRS) {
  const int r = get_group_id(0), h = get_group_id(1), lane = get_sub_group_local_id();
  int p = pos0 + r, bs = pos0;
  if (ROWS) {
    const int4 ri = ROWS[r];
    p = ri.x; c0 = ri.y; bs = ri.z;
    VC = (global const ushort *)PTRS[ri.w * 2 + 1];
  }
  float o[4][8], m[4], l[4];
  for (int a = 0; a < 4; a++) {
    for (int i = 0; i < 8; i++) o[a][i] = 0.0f;
    m[a] = -INFINITY;
    l[a] = 0.0f;
  }
  const int first = max(c0, p - WIN);
  for (int j = first; j < bs + L; j++) {
    float kv[8];
    const long jr = (long)h * CAP + j % CAP;
    for (int i = 0; i < 8; i++) kv[i] = bf2f(VC[jr * HD + i * 16 + lane]);
    for (int a = 0; a < 4; a++) {
      const float sc = S[((long)(r * NKV + h) * 4 + a) * SCORE_STRIDE + j - first];
      const float mn = fmax(m[a], sc);
      const float al = exp(m[a] - mn), p = exp(sc - mn);
      l[a] = l[a] * al + p;
      for (int i = 0; i < 8; i++) o[a][i] = o[a][i] * al + p * kv[i];
      m[a] = mn;
    }
  }
  for (int a = 0; a < 4; a++)
    for (int i = 0; i < 8; i++) O[(long)r * NH * HD + (h * 4 + a) * HD + i * 16 + lane] = convert_half_rte(rbf(o[a][i] / l[a]));
}
