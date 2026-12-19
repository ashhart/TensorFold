//! Pure 0-ULP-exact CUDA C++ variant emitters for norm, decode/prefill attention, and GatedDeltaNet OpenKinds.
const dk = @import("day0_cuda_kernels.zig");
const dp = @import("day0_cuda_prefill_kernels.zig");
const dd = @import("day0_cuda_deltanet_kernels.zig");
const cg = @import("day0_cuda_codegen.zig");

fn align16(n: u32) u32 {
    return (n + 15) & ~@as(u32, 15);
}

pub fn emitAddNorm(o: anytype, key: cg.OpenKey, g: cg.CudaGenome) !void {
    const smem: u32 = if (g.smem_stages > 0) align16(key.k * 2) else 0;
    try o.print("// MYELIN_BLOCK: {d}, 1, 1\n// MYELIN_SMEM: {d}\n", .{ g.block_x, smem });
    try o.writeAll(dk.cuda_prelude);
    try o.writeAll(dk.core_structs);
    try o.writeAll(
        \\extern "C" __global__ void day0_cuda_fused_add_norm(
        \\    const bf16_t* H,
        \\    const bf16_t* __restrict__ R,
        \\    const bf16_t* __restrict__ W,
        \\    bf16_t* HO,
        \\    bf16_t* __restrict__ XO,
        \\    NormArgs a) {
        \\  __shared__ float red[8];
        \\  const u32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
        \\  const u64_t base = (u64_t)blockIdx.y * a.hidden;
        \\
    );
    if (smem > 0) {
        try o.print("  extern __shared__ bf16_t ho_sh[];\n  const bool use_sh = (a.hidden <= {d}u);\n", .{key.k});
    }
    if (g.block_x == 128) {
        try o.print(
            \\  float ss0 = 0.0f, ss1 = 0.0f;
            \\  #pragma unroll {d}
            \\  for (u32_t blk = tid * 4u; blk < a.hidden; blk += 1024u) {{
            \\    for (u32_t u = 0u; u < 4u && blk + u < a.hidden; ++u) {{
            \\      const u32_t i = blk + u;
            \\      const bf16_t h = f32_to_bf16(bf16_to_f32(H[base + i]) + bf16_to_f32(R[base + i]));
            \\      HO[base + i] = h;
            \\      {s}
            \\      const float hf = bf16_to_f32(h);
            \\      ss0 = fmaf(hf, hf, ss0);
            \\    }}
            \\  }}
            \\  #pragma unroll {d}
            \\  for (u32_t blk = (tid + 128u) * 4u; blk < a.hidden; blk += 1024u) {{
            \\    for (u32_t u = 0u; u < 4u && blk + u < a.hidden; ++u) {{
            \\      const u32_t i = blk + u;
            \\      const bf16_t h = f32_to_bf16(bf16_to_f32(H[base + i]) + bf16_to_f32(R[base + i]));
            \\      HO[base + i] = h;
            \\      {s}
            \\      const float hf = bf16_to_f32(h);
            \\      ss1 = fmaf(hf, hf, ss1);
            \\    }}
            \\  }}
            \\  ss0 = warp_sum(ss0);
            \\  ss1 = warp_sum(ss1);
            \\  if (lane == 0u) {{ red[wid] = ss0; red[wid + 4u] = ss1; }}
            \\  __syncthreads();
            \\  float total = 0.0f;
            \\  for (u32_t w = 0u; w < 8u; ++w) total += red[w];
            \\  const float inv = rsqrtf(total / (float)a.hidden + a.eps);
            \\  for (u32_t i = tid; i < a.hidden; i += 128u) {{
            \\    const bf16_t h = {s};
            \\    XO[base + i] = f32_to_bf16(bf16_to_f32(W[i]) * (bf16_to_f32(h) * inv));
            \\  }}
            \\}}
            \\
        , .{
            g.unroll,
            if (smem > 0) "if (use_sh) ho_sh[i] = h;" else "",
            g.unroll,
            if (smem > 0) "if (use_sh) ho_sh[i] = h;" else "",
            if (smem > 0) "(use_sh ? ho_sh[i] : HO[base + i])" else "HO[base + i]",
        });
    } else {
        try o.print(
            \\  float ss = 0.0f;
            \\  #pragma unroll {d}
            \\  for (u32_t blk = tid * 4u; blk < a.hidden; blk += 1024u) {{
            \\    for (u32_t u = 0u; u < 4u && blk + u < a.hidden; ++u) {{
            \\      const u32_t i = blk + u;
            \\      const bf16_t h = f32_to_bf16(bf16_to_f32(H[base + i]) + bf16_to_f32(R[base + i]));
            \\      HO[base + i] = h;
            \\      {s}
            \\      const float hf = bf16_to_f32(h);
            \\      ss = fmaf(hf, hf, ss);
            \\    }}
            \\  }}
            \\  ss = warp_sum(ss);
            \\  if (lane == 0u) red[wid] = ss;
            \\  __syncthreads();
            \\  float total = 0.0f;
            \\  for (u32_t w = 0u; w < 8u; ++w) total += red[w];
            \\  const float inv = rsqrtf(total / (float)a.hidden + a.eps);
            \\  #pragma unroll {d}
            \\  for (u32_t blk = tid * 4u; blk < a.hidden; blk += 1024u) {{
            \\    for (u32_t u = 0u; u < 4u && blk + u < a.hidden; ++u) {{
            \\      const u32_t i = blk + u;
            \\      const bf16_t h = {s};
            \\      XO[base + i] = f32_to_bf16(bf16_to_f32(W[i]) * (bf16_to_f32(h) * inv));
            \\    }}
            \\  }}
            \\}}
            \\
        , .{
            g.unroll,
            if (smem > 0) "if (use_sh) ho_sh[i] = h;" else "",
            g.unroll,
            if (smem > 0) "(use_sh ? ho_sh[i] : HO[base + i])" else "HO[base + i]",
        });
    }
}

pub fn emitAttn(o: anytype, g: cg.CudaGenome, is_prefill: bool) !void {
    try o.print("// MYELIN_BLOCK: 128, 1, 1\n// MYELIN_SMEM: 0\n// MYELIN_TILE: 1, 1, {d}\n", .{g.tile_k});
    try o.writeAll(dk.cuda_prelude);
    if (is_prefill) try o.writeAll(dp.prefill_structs) else try o.writeAll(dk.core_structs);
    if (is_prefill) {
        try o.writeAll(
            \\extern "C" __global__ void day0_cuda_gqa_prefill(
            \\    const bf16_t* __restrict__ Q, const bf16_t* __restrict__ K_CACHE,
            \\    const bf16_t* __restrict__ V_CACHE, bf16_t* __restrict__ OUT, AttnPrefillArgs a) {
            \\  const u32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
            \\  const u32_t qh = blockIdx.x, r = blockIdx.y;
            \\  if (qh >= a.heads || r >= a.m) return;
            \\  const u32_t seq_len = a.start_pos + r + 1u;
            \\  const u32_t D = a.head_dim;
            \\  const bf16_t* q = Q + ((u64_t)r * a.heads + qh) * D;
            \\  bf16_t* out_row = OUT + ((u64_t)r * a.heads + qh) * D;
            \\
        );
    } else {
        try o.writeAll(
            \\extern "C" __global__ void day0_cuda_gqa_attn(
            \\    const bf16_t* __restrict__ Q, const bf16_t* __restrict__ K_CACHE,
            \\    const bf16_t* __restrict__ V_CACHE, bf16_t* __restrict__ OUT, AttnArgs a) {
            \\  const u32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
            \\  const u32_t qh = blockIdx.x;
            \\  if (qh >= a.heads) return;
            \\  const u32_t seq_len = a.seq_len;
            \\  const u32_t D = a.head_dim;
            \\  const bf16_t* q = Q + (u64_t)qh * D;
            \\  bf16_t* out_row = OUT + (u64_t)qh * D;
            \\
        );
    }
    try o.print(
        \\  const u32_t t_start = (a.window > 0u && seq_len > a.window) ? (seq_len - a.window) : 0u;
        \\  const u32_t kh = qh / (a.heads / a.kv_heads);
        \\  const bf16_t* kc = K_CACHE + (u64_t)kh * a.max_seq * D;
        \\  const bf16_t* vc = V_CACHE + (u64_t)kh * a.max_seq * D;
        \\  __shared__ float sg_out[4 * 256];
        \\  __shared__ float sg_m[4];
        \\  __shared__ float sg_l[4];
        \\  {s}
        \\  float m_sg = neg_inf_f32(), l_sg = 0.0f;
        \\  float os[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
        \\  #pragma unroll {d}
        \\  for (u32_t t = t_start + wid; t < seq_len; t += 4u) {{
        \\    const u64_t tbase = (u64_t)t * D;
        \\    float dotp = 0.0f;
        \\    u32_t c = 0u;
        \\    #pragma unroll {d}
        \\    for (u32_t d = lane; d < D; d += 32u, ++c) dotp = fmaf({s}, kv_load(kc, tbase + d, a.kv_fp16), dotp);
        \\    float score = warp_sum(dotp) * a.scale;
        \\    if (a.softcap > 0.0f) score = a.softcap * tanhf(clamp_f(score / a.softcap, -15.0f, 15.0f));
        \\    const float m_new = fmaxf(m_sg, score);
        \\    const float alpha = (m_sg > neg_inf_f32()) ? expf(m_sg - m_new) : 0.0f;
        \\    const float p = expf(score - m_new);
        \\    l_sg = l_sg * alpha + p;
        \\    m_sg = m_new;
        \\    c = 0u;
        \\    #pragma unroll {d}
        \\    for (u32_t d = lane; d < D; d += 32u, ++c) os[c] = fmaf(p, kv_load(vc, tbase + d, a.kv_fp16), os[c] * alpha);
        \\  }}
        \\  u32_t c = 0u;
        \\  for (u32_t d = lane; d < D; d += 32u, ++c) sg_out[wid * 256u + d] = os[c];
        \\  if (lane == 0u) {{ sg_m[wid] = m_sg; sg_l[wid] = l_sg; }}
        \\  __syncthreads();
        \\  float m_all = neg_inf_f32();
        \\  for (u32_t s = 0u; s < 4u; ++s) if (sg_l[s] > 0.0f) m_all = fmaxf(m_all, sg_m[s]);
        \\  float sc[4], l_all = 0.0f;
        \\  for (u32_t s = 0u; s < 4u; ++s) {{
        \\    sc[s] = (sg_l[s] > 0.0f) ? expf(sg_m[s] - m_all) : 0.0f;
        \\    l_all += sg_l[s] * sc[s];
        \\  }}
        \\  const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        \\  for (u32_t d = tid; d < D; d += 128u) {{
        \\    float acc = 0.0f;
        \\    for (u32_t s = 0u; s < 4u; ++s) acc = fmaf(sc[s], sg_out[s * 256u + d], acc);
        \\    out_row[d] = f32_to_bf16(acc * inv_l);
        \\  }}
        \\}}
        \\
    , .{
        if (g.smem_stages > 0)
            "__shared__ float q_sh[256]; for (u32_t d = tid; d < D; d += 128u) q_sh[d] = bf16_to_f32(q[d]); __syncthreads();"
        else
            "float q_reg[8]; u32_t qc = 0u; for (u32_t d = lane; d < D; d += 32u, ++qc) q_reg[qc] = bf16_to_f32(q[d]);",
        g.tile_k,
        g.unroll,
        if (g.smem_stages > 0) "q_sh[d]" else "q_reg[c]",
        g.unroll,
    });
}

pub fn emitDeltaNet(o: anytype, key: cg.OpenKey, g: cg.CudaGenome) !void {
    const use_sh = g.smem_stages > 0 and g.warps > 1;
    const smem: u32 = if (use_sh) align16(key.k * 8) else 0;
    try o.print("// MYELIN_BLOCK: {d}, 1, 1\n// MYELIN_SMEM: {d}\n// MYELIN_COLS: {d}\n", .{ g.block_x, smem, g.warps });
    try o.writeAll(dk.cuda_prelude);
    try o.writeAll(dd.deltanet_structs);
    try o.print(
        \\extern "C" __global__ void day0_cuda_gdn_step(
        \\    const bf16_t* __restrict__ QKV_ACT, const bf16_t* __restrict__ A_IN,
        \\    const bf16_t* __restrict__ B_IN, const float* __restrict__ A_LOG,
        \\    const float* __restrict__ DT_BIAS, float* __restrict__ STATE,
        \\    bf16_t* __restrict__ Y_REC, GdnStepArgs a) {{
        \\  const u32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
        \\  const u32_t vh = blockIdx.x, vd = blockIdx.y * {d}u + wid;
        \\  if (vh >= a.nv) return;
        \\  const bool active = (vd < a.dv);
        \\  const u32_t kh = vh / (a.nv / a.nk);
        \\  const u32_t count = a.dk >> 5u;
        \\  const u32_t conv_dim = 2u * a.nk * a.dk + a.nv * a.dv;
        \\  const u64_t scol = ((u64_t)vh * a.dv + (active ? vd : 0u)) * a.dk + lane * count;
        \\  float state[8];
        \\  if (active) for (u32_t p = 0u; p < count; ++p) state[p] = STATE[scol + p];
        \\  const float a_log = A_LOG[vh], dt_b = DT_BIAS[vh];
        \\  const float q_sc = bf16_to_f32(f32_to_bf16(1.0f / (float)a.dk));
        \\  const float k_sc = bf16_to_f32(f32_to_bf16(rsqrtf((float)a.dk)));
        \\
    , .{g.warps});
    if (use_sh) {
        try o.print(
            \\  extern __shared__ float qk_sh[];
            \\  float* q_sh = qk_sh;
            \\  float* k_sh = qk_sh + {d}u;
            \\  for (u32_t r = 0u; r < a.m; ++r) {{
            \\    const u64_t rbase = (u64_t)r * conv_dim;
            \\    if (wid == 0u) {{
            \\      const u64_t qbase = rbase + (u64_t)kh * a.dk + lane * count;
            \\      const u64_t kbase = rbase + (u64_t)(a.nk + kh) * a.dk + lane * count;
            \\      float qv[8], kv[8], q_sq = 0.0f, k_sq = 0.0f;
            \\      #pragma unroll {d}
            \\      for (u32_t p = 0u; p < count; ++p) {{
            \\        qv[p] = bf16_to_f32(QKV_ACT[qbase + p]);
            \\        kv[p] = bf16_to_f32(QKV_ACT[kbase + p]);
            \\        q_sq = fmaf(qv[p], qv[p], q_sq);
            \\        k_sq = fmaf(kv[p], kv[p], k_sq);
            \\      }}
            \\      const float q_inv = rsqrtf(warp_sum(q_sq) / (float)a.dk + 1e-6f);
            \\      const float k_inv = rsqrtf(warp_sum(k_sq) / (float)a.dk + 1e-6f);
            \\      #pragma unroll {d}
            \\      for (u32_t p = 0u; p < count; ++p) {{
            \\        q_sh[lane * count + p] = bf16_to_f32(f32_to_bf16(q_sc * bf16_to_f32(f32_to_bf16(qv[p] * q_inv))));
            \\        k_sh[lane * count + p] = bf16_to_f32(f32_to_bf16(k_sc * bf16_to_f32(f32_to_bf16(kv[p] * k_inv))));
            \\      }}
            \\    }}
            \\    __syncthreads();
            \\    if (active) {{
            \\      const u64_t at = (u64_t)r * a.nv + vh;
            \\      const float shifted = bf16_to_f32(f32_to_bf16(bf16_to_f32(A_IN[at]) + dt_b));
            \\      const float sp = bf16_to_f32(f32_to_bf16(fmaxf(shifted, 0.0f) + logf(1.0f + expf(-fabsf(shifted)))));
            \\      const float forget = expf(-expf(a_log) * sp);
            \\      const float mix = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-bf16_to_f32(B_IN[at])))));
            \\      const float val = bf16_to_f32(QKV_ACT[rbase + (u64_t)(2u * a.nk * a.dk) + (u64_t)vh * a.dv + vd]);
            \\      float remembered = 0.0f;
            \\      #pragma unroll {d}
            \\      for (u32_t p = 0u; p < count; ++p) {{
            \\        state[p] *= forget;
            \\        remembered = fmaf(state[p], k_sh[lane * count + p], remembered);
            \\      }}
            \\      remembered = warp_sum(remembered);
            \\      const float corr = (val - remembered) * mix;
            \\      float res = 0.0f;
            \\      #pragma unroll {d}
            \\      for (u32_t p = 0u; p < count; ++p) {{
            \\        state[p] = fmaf(k_sh[lane * count + p], corr, state[p]);
            \\        res = fmaf(state[p], q_sh[lane * count + p], res);
            \\      }}
            \\      res = warp_sum(res);
            \\      if (lane == 0u) Y_REC[at * a.dv + vd] = f32_to_bf16(res);
            \\    }}
            \\    __syncthreads();
            \\  }}
            \\
        , .{ key.k, g.unroll, g.unroll, g.unroll, g.unroll });
    } else {
        try o.print(
            \\  if (!active) return;
            \\  for (u32_t r = 0u; r < a.m; ++r) {{
            \\    const u64_t rbase = (u64_t)r * conv_dim;
            \\    const u64_t qbase = rbase + (u64_t)kh * a.dk + lane * count;
            \\    const u64_t kbase = rbase + (u64_t)(a.nk + kh) * a.dk + lane * count;
            \\    float qv[8], kv[8], q_sq = 0.0f, k_sq = 0.0f;
            \\    #pragma unroll {d}
            \\    for (u32_t p = 0u; p < count; ++p) {{
            \\      qv[p] = bf16_to_f32(QKV_ACT[qbase + p]);
            \\      kv[p] = bf16_to_f32(QKV_ACT[kbase + p]);
            \\      q_sq = fmaf(qv[p], qv[p], q_sq);
            \\      k_sq = fmaf(kv[p], kv[p], k_sq);
            \\    }}
            \\    const float q_inv = rsqrtf(warp_sum(q_sq) / (float)a.dk + 1e-6f);
            \\    const float k_inv = rsqrtf(warp_sum(k_sq) / (float)a.dk + 1e-6f);
            \\    #pragma unroll {d}
            \\    for (u32_t p = 0u; p < count; ++p) {{
            \\      qv[p] = bf16_to_f32(f32_to_bf16(q_sc * bf16_to_f32(f32_to_bf16(qv[p] * q_inv))));
            \\      kv[p] = bf16_to_f32(f32_to_bf16(k_sc * bf16_to_f32(f32_to_bf16(kv[p] * k_inv))));
            \\    }}
            \\    const u64_t at = (u64_t)r * a.nv + vh;
            \\    const float shifted = bf16_to_f32(f32_to_bf16(bf16_to_f32(A_IN[at]) + dt_b));
            \\    const float sp = bf16_to_f32(f32_to_bf16(fmaxf(shifted, 0.0f) + logf(1.0f + expf(-fabsf(shifted)))));
            \\    const float forget = expf(-expf(a_log) * sp);
            \\    const float mix = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-bf16_to_f32(B_IN[at])))));
            \\    const float val = bf16_to_f32(QKV_ACT[rbase + (u64_t)(2u * a.nk * a.dk) + (u64_t)vh * a.dv + vd]);
            \\    float remembered = 0.0f;
            \\    #pragma unroll {d}
            \\    for (u32_t p = 0u; p < count; ++p) {{
            \\      state[p] *= forget;
            \\      remembered = fmaf(state[p], kv[p], remembered);
            \\    }}
            \\    remembered = warp_sum(remembered);
            \\    const float corr = (val - remembered) * mix;
            \\    float res = 0.0f;
            \\    #pragma unroll {d}
            \\    for (u32_t p = 0u; p < count; ++p) {{
            \\      state[p] = fmaf(kv[p], corr, state[p]);
            \\      res = fmaf(state[p], qv[p], res);
            \\    }}
            \\    res = warp_sum(res);
            \\    if (lane == 0u) Y_REC[at * a.dv + vd] = f32_to_bf16(res);
            \\  }}
            \\
        , .{ g.unroll, g.unroll, g.unroll, g.unroll });
    }
    try o.writeAll("  if (active) for (u32_t p = 0u; p < count; ++p) STATE[scol + p] = state[p];\n}\n");
}
