struct TfMoePlan {
  uint ind[5][4]; // 5 x MTLDispatchThreadgroupsIndirectArguments: 0:H6_R1, 1:H6_R2..4, 2:H5_R1..4, 3:H8_R1..4, 4:other
  uint off[5];
  uint pad[3];
  TfMoeJob jobs[224];
};

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_exl3_fast_moe_plan(
    const device uint* routes [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    device TfMoePlan* plan [[buffer(2)]],
    constant TfExl3FastArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint ex_arr[224];
  threadgroup uint cnt_arr[224];
  threadgroup uint row_arr[224][4];
  threadgroup uint bkt_arr[224];
  threadgroup uint bcnt[5];
  threadgroup uint boff[5];
  if (tid == 0u) {
    uint nj = 0u;
    const uint n = min(a.rows, 224u);
    for (uint i = 0u; i < n; ++i) {
      const uint ex = routes[i];
      if (ex >= a.experts) continue;
      uint found = nj;
      for (uint j = 0u; j < nj; ++j) {
        if (ex_arr[j] == ex && cnt_arr[j] < 4u) {
          found = j;
          break;
        }
      }
      if (found == nj) {
        ex_arr[nj] = ex;
        cnt_arr[nj] = 1u;
        row_arr[nj][0] = i;
        ++nj;
      } else {
        const uint c = cnt_arr[found];
        row_arr[found][c] = i;
        cnt_arr[found] = c + 1u;
      }
    }
    for (uint b = 0u; b < 5u; ++b) bcnt[b] = 0u;
    for (uint j = 0u; j < nj; ++j) {
      const TfExl3FastExpert d = descriptors[ex_arr[j]];
      const bool width_ok = (a.splits != 128u) || (d.reserved == 0u) || ((d.reserved & 127u) == 0u);
      const bool fast_ok = width_ok && (d.codebook == 2u) && ((ulong(d.trellis) & 3u) == 0u) &&
                           ((d.tile_k_stride & 3u) == 0u) && ((d.tile_n_stride & 3u) == 0u);
      uint b = 4u;
      if (fast_ok && d.halves == 6u) b = (cnt_arr[j] == 1u) ? 0u : 1u;
      else if (fast_ok && d.halves == 5u) b = 2u;
      else if (fast_ok && d.halves == 8u) b = 3u;
      bkt_arr[j] = b;
      bcnt[b] += 1u;
    }
    uint acc = 0u;
    const uint gx = (a.splits == 128u) ? (a.n / 128u) : (a.n / 16u);
    for (uint b = 0u; b < 5u; ++b) {
      boff[b] = acc;
      plan->off[b] = acc;
      const uint c = bcnt[b];
      plan->ind[b][0] = c > 0u ? gx : 0u;
      plan->ind[b][1] = c;
      plan->ind[b][2] = c > 0u ? 1u : 0u;
      plan->ind[b][3] = 0u;
      acc += c;
    }
    uint cur[5] = { boff[0], boff[1], boff[2], boff[3], boff[4] };
    for (uint j = 0u; j < nj; ++j) {
      const uint dst = cur[bkt_arr[j]]++;
      const uint c = cnt_arr[j];
      plan->jobs[dst].expert = ex_arr[j];
      plan->jobs[dst].count = c;
      TF_FAST_UNROLL
      for (uint r = 0u; r < 4u; ++r) plan->jobs[dst].rows[r] = (r < c) ? row_arr[j][r] : 0u;
    }
  }
}
