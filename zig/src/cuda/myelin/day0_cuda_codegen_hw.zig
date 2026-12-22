//! Hardware-ceiling CUDA Day-0 emitters: SM80+ mma.sync.aligned.m16n8k16 + cp.async, fused SwiGLU, MoE.
const dk = @import("day0_cuda_kernels.zig");
const dq = @import("day0_cuda_quant_kernels.zig");
const dp = @import("day0_cuda_prefill_kernels.zig");
const cg = @import("day0_cuda_codegen.zig");

fn align16(n: u32) u32 {
    return (n + 15) & ~@as(u32, 15);
}

/// Baseline fused Gate+Up+SwiGLU GEMV kernel (0-ULP oracle for OpenKind.day0_gate_up).
pub const baseline_gate_up_body =
    \\// MYELIN_BLOCK: 64, 1, 1
    \\// MYELIN_COLS: 1
    \\extern "C" __global__ void day0_cuda_fused_gate_up_silu(
    \\    const bf16_t* __restrict__ X,
    \\    const bf16_t* __restrict__ WG,
    \\    const bf16_t* __restrict__ WU,
    \\    bf16_t* __restrict__ OUT,
    \\    GemvArgs a) {
    \\  const u32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5u, nwarps = blockDim.x >> 5u;
    \\  const u32_t row = blockIdx.x * nwarps + wid;
    \\  if (row >= a.n) return;
    \\  const u64_t off = (u64_t)row * a.k;
    \\  const bf16_t* wg = WG + off;
    \\  const bf16_t* wu = WU + off;
    \\  float ag = 0.0f, au = 0.0f;
    \\  if ((a.k & 7u) == 0u) {
    \\    for (u32_t j = lane * 8u; j < a.k; j += 256u) {
    \\      ag += bf16_dot4(X + j, wg + j) + bf16_dot4(X + j + 4u, wg + j + 4u);
    \\      au += bf16_dot4(X + j, wu + j) + bf16_dot4(X + j + 4u, wu + j + 4u);
    \\    }
    \\  } else {
    \\    const u32_t k4 = a.k & ~3u;
    \\    for (u32_t j = lane * 4u; j < k4; j += 128u) {
    \\      ag += bf16_dot4(X + j, wg + j);
    \\      au += bf16_dot4(X + j, wu + j);
    \\    }
    \\    for (u32_t j = k4 + lane; j < a.k; j += 32u) {
    \\      const float xv = bf16_to_f32(X[j]);
    \\      ag = fmaf(xv, bf16_to_f32(wg[j]), ag);
    \\      au = fmaf(xv, bf16_to_f32(wu[j]), au);
    \\    }
    \\  }
    \\  const float sg_g = bf16_to_f32(f32_to_bf16(warp_sum(ag)));
    \\  const float sg_u = bf16_to_f32(f32_to_bf16(warp_sum(au)));
    \\  if (lane == 0u) OUT[row] = f32_to_bf16((sg_g / (1.0f + expf(-sg_g))) * sg_u);
    \\}
    \\
;

/// Headerless SM80+ PTX helpers for async shared-memory staging and BF16 Tensor Core MMA.
pub const ptx_sm80_cp_async =
    \\__device__ __forceinline__ void day0_cp_async_16(void* smem_dst, const void* gmem_src) {
    \\  u32_t saddr = (u32_t)__cvta_generic_to_shared(smem_dst);
    \\  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
    \\}
    \\__device__ __forceinline__ void day0_cp_async_commit() {
    \\  asm volatile("cp.async.commit_group;\n" ::: "memory");
    \\}
    \\__device__ __forceinline__ void day0_cp_async_wait_0() {
    \\  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    \\}
    \\__device__ __forceinline__ void day0_cp_async_wait_1() {
    \\  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    \\}
    \\
;

pub const ptx_sm80_mma =
    \\__device__ __forceinline__ void day0_mma_m16n8k16_bf16(
    \\    float* d, const u32_t* a, const u32_t* b, const float* c) {
    \\  asm volatile(
    \\    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    \\    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
    \\    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
    \\    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
    \\      "r"(b[0]), "r"(b[1]),
    \\      "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    \\  );
    \\}
    \\
;

/// Double-buffered cp.async + mma.sync.aligned.m16n8k16 BF16 prefill GEMM (strictly SM >= 80).
pub fn emitGemmMma(o: anytype, g: cg.CudaGenome) !void {
    const tm: u32 = g.tile_m;
    const tn: u32 = g.tile_n;
    const tk: u32 = 16;
    const bx: u32 = g.block_x;
    const warps_n: u32 = if (tn >= 32) 2 else 1;
    const warps_m: u32 = @max(1, @as(u32, g.warps) / warps_n);
    const wm_step: u32 = @max(16, tm / warps_m);
    const wn_step: u32 = @max(8, tn / warps_n);
    const m_frags: u32 = @max(1, wm_step / 16);
    const n_frags: u32 = @max(1, wn_step / 8);
    const stride: u32 = 16; // 16 bf16 = 32 bytes (16-byte aligned for cp.async)
    const stage_bf16: u32 = (tm + tn) * stride;
    const stages: u32 = 2;
    const smem: u32 = align16(stages * stage_bf16 * 2);
    try o.print("// MYELIN_BLOCK: {d}, 1, 1\n// MYELIN_SMEM: {d}\n// MYELIN_TILE: {d}, {d}, 16\n", .{ bx, smem, tm, tn });
    try o.writeAll(dk.cuda_prelude);
    try o.writeAll(dp.prefill_structs);
    try o.writeAll(ptx_sm80_cp_async);
    try o.writeAll(ptx_sm80_mma);
    try o.print(
        \\extern "C" __global__ void day0_cuda_gemm_bf16(
        \\    const bf16_t* __restrict__ X,
        \\    const bf16_t* __restrict__ W,
        \\    const bf16_t* __restrict__ B,
        \\    bf16_t* __restrict__ Y,
        \\    GemmArgs a) {{
        \\  const u32_t r0 = blockIdx.y * {d}u, c0 = blockIdx.x * {d}u;
        \\  if (r0 >= a.m || c0 >= a.n) return;
        \\  extern __shared__ bf16_t smem[];
        \\  const u32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
        \\  const u32_t wm = wid / {d}u, wn = wid % {d}u;
        \\  const u32_t gid = lane >> 2u, tid4 = lane & 3u;
        \\  float acc[{d}][{d}][4];
        \\  #pragma unroll
        \\  for (u32_t mi = 0u; mi < {d}u; ++mi)
        \\    #pragma unroll
        \\    for (u32_t ni = 0u; ni < {d}u; ++ni)
        \\      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;
        \\  const u32_t n_tiles = (a.k + 15u) >> 4u;
        \\  const bool aligned_k = ((a.k & 7u) == 0u);
        \\  const bool aligned_x = aligned_k && ((((u64_t)X) & 15ULL) == 0ULL);
        \\  const bool aligned_w = aligned_k && ((((u64_t)W) & 15ULL) == 0ULL);
        \\  const bool warp_active = (wm * {d}u < {d}u) && (wn * {d}u < {d}u);
        \\  auto stage_tile = [&](u32_t stage, u32_t k0) {{
        \\    bf16_t* xs = smem + stage * {d}u;
        \\    bf16_t* ws = xs + {d}u;
        \\    for (u32_t i = tid; i < {d}u * 2u; i += {d}u) {{
        \\      const u32_t r = i >> 1u, c = (i & 1u) * 8u;
        \\      if (aligned_x && r0 + r < a.m && k0 + c + 8u <= a.k) {{
        \\        day0_cp_async_16(xs + r * 16u + c, X + (u64_t)(r0 + r) * a.k + k0 + c);
        \\      }} else {{
        \\        for (u32_t e = 0u; e < 8u; ++e)
        \\          xs[r * 16u + c + e] = (r0 + r < a.m && k0 + c + e < a.k) ? X[(u64_t)(r0 + r) * a.k + k0 + c + e] : (bf16_t)0u;
        \\      }}
        \\    }}
        \\    for (u32_t i = tid; i < {d}u * 2u; i += {d}u) {{
        \\      const u32_t n = i >> 1u, c = (i & 1u) * 8u;
        \\      if (aligned_w && c0 + n < a.n && k0 + c + 8u <= a.k) {{
        \\        day0_cp_async_16(ws + n * 16u + c, W + (u64_t)(c0 + n) * a.k + k0 + c);
        \\      }} else {{
        \\        for (u32_t e = 0u; e < 8u; ++e)
        \\          ws[n * 16u + c + e] = (c0 + n < a.n && k0 + c + e < a.k) ? W[(u64_t)(c0 + n) * a.k + k0 + c + e] : (bf16_t)0u;
        \\      }}
        \\    }}
        \\    day0_cp_async_commit();
        \\  }};
        \\  if (n_tiles > 0u) stage_tile(0u, 0u);
        \\  for (u32_t kt = 0u; kt < n_tiles; ++kt) {{
        \\    const u32_t cur = kt & 1u;
        \\    if (kt + 1u < n_tiles) {{
        \\      stage_tile(cur ^ 1u, (kt + 1u) * 16u);
        \\      day0_cp_async_wait_1();
        \\    }} else {{
        \\      day0_cp_async_wait_0();
        \\    }}
        \\    __syncthreads();
        \\    if (warp_active) {{
        \\      const bf16_t* xs = smem + cur * {d}u;
        \\      const bf16_t* ws = xs + {d}u;
        \\      #pragma unroll
        \\      for (u32_t mi = 0u; mi < {d}u; ++mi) {{
        \\        const u32_t rbase = wm * {d}u + mi * 16u;
        \\        u32_t a_reg[4];
        \\        const u32_t r_lo = rbase + gid, r_hi = rbase + gid + 8u;
        \\        a_reg[0] = (u32_t)xs[r_lo * 16u + tid4 * 2u] | ((u32_t)xs[r_lo * 16u + tid4 * 2u + 1u] << 16u);
        \\        a_reg[1] = (u32_t)xs[r_hi * 16u + tid4 * 2u] | ((u32_t)xs[r_hi * 16u + tid4 * 2u + 1u] << 16u);
        \\        a_reg[2] = (u32_t)xs[r_lo * 16u + tid4 * 2u + 8u] | ((u32_t)xs[r_lo * 16u + tid4 * 2u + 9u] << 16u);
        \\        a_reg[3] = (u32_t)xs[r_hi * 16u + tid4 * 2u + 8u] | ((u32_t)xs[r_hi * 16u + tid4 * 2u + 9u] << 16u);
        \\        #pragma unroll
        \\        for (u32_t ni = 0u; ni < {d}u; ++ni) {{
        \\          const u32_t cbase = wn * {d}u + ni * 8u;
        \\          u32_t b_reg[2];
        \\          const u32_t col = cbase + gid;
        \\          b_reg[0] = (u32_t)ws[col * 16u + tid4 * 2u] | ((u32_t)ws[col * 16u + tid4 * 2u + 1u] << 16u);
        \\          b_reg[1] = (u32_t)ws[col * 16u + tid4 * 2u + 8u] | ((u32_t)ws[col * 16u + tid4 * 2u + 9u] << 16u);
        \\          day0_mma_m16n8k16_bf16(acc[mi][ni], a_reg, b_reg, acc[mi][ni]);
        \\        }}
        \\      }}
        \\    }}
        \\    __syncthreads();
        \\  }}
        \\  if (!warp_active) return;
        \\  #pragma unroll
        \\  for (u32_t mi = 0u; mi < {d}u; ++mi) {{
        \\    const u32_t rbase = r0 + wm * {d}u + mi * 16u;
        \\    #pragma unroll
        \\    for (u32_t ni = 0u; ni < {d}u; ++ni) {{
        \\      const u32_t cbase = c0 + wn * {d}u + ni * 8u;
        \\      const u32_t rr[2] = {{ rbase + gid, rbase + gid + 8u }};
        \\      const u32_t cc[2] = {{ cbase + tid4 * 2u, cbase + tid4 * 2u + 1u }};
        \\      for (u32_t ri = 0u; ri < 2u; ++ri) {{
        \\        if (rr[ri] >= a.m) continue;
        \\        for (u32_t ci = 0u; ci < 2u; ++ci) {{
        \\          if (cc[ci] < a.n) {{
        \\            float v = acc[mi][ni][ri * 2u + ci];
        \\            if (a.has_bias) v += bf16_to_f32(B[cc[ci]]);
        \\            Y[(u64_t)rr[ri] * a.n + cc[ci]] = f32_to_bf16(v);
        \\          }}
        \\        }}
        \\      }}
        \\    }}
        \\  }}
        \\}}
        \\
    , .{
        tm,      tn,      warps_n,    warps_n, m_frags,    n_frags, m_frags, n_frags,
        wm_step, tm,      wn_step,    tn,      stage_bf16, tm * tk, tm,      bx,
        tn,      bx,      stage_bf16, tm * tk, m_frags,    wm_step, n_frags, wn_step,
        m_frags, wm_step, n_frags,    wn_step,
    });
}

/// Fused Gate+Up+SwiGLU GEMV variant with multi-col, unroll, and optional SM80+ cp.async X staging.
pub fn emitGateUp(o: anytype, key: cg.OpenKey, g: cg.CudaGenome) !void {
    const smem: u32 = if (g.smem_stages > 0) align16(key.k * 2) else 0;
    const async_x = g.use_cp_async and g.sm_arch >= 80 and smem > 0;
    try o.print("// MYELIN_BLOCK: {d}, 1, 1\n// MYELIN_SMEM: {d}\n// MYELIN_COLS: {d}\n", .{ g.block_x, smem, g.cols_per_warp });
    try o.writeAll(dk.cuda_prelude);
    try o.writeAll(dk.core_structs);
    if (async_x) try o.writeAll(ptx_sm80_cp_async);
    try o.print(
        \\extern "C" __global__ void day0_cuda_fused_gate_up_silu(
        \\    const bf16_t* __restrict__ X,
        \\    const bf16_t* __restrict__ WG,
        \\    const bf16_t* __restrict__ WU,
        \\    bf16_t* __restrict__ OUT,
        \\    GemvArgs a) {{
        \\  const u32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
        \\  const u32_t base_row = (blockIdx.x * {d}u + wid) * {d}u;
        \\
    , .{ g.warps, g.cols_per_warp });
    if (smem > 0) {
        if (async_x) {
            try o.print(
                \\  extern __shared__ bf16_t x_sh[];
                \\  if (a.k <= {d}u) {{
                \\    if ((a.k & 7u) == 0u && ((((u64_t)X) & 15ULL) == 0ULL)) {{
                \\      for (u32_t i = tid * 8u; i < a.k; i += {d}u * 8u) day0_cp_async_16(x_sh + i, X + i);
                \\      day0_cp_async_commit();
                \\      day0_cp_async_wait_0();
                \\    }} else {{
                \\      for (u32_t i = tid; i < a.k; i += {d}u) x_sh[i] = X[i];
                \\    }}
                \\  }}
                \\  __syncthreads();
                \\  const bf16_t* xs = (a.k <= {d}u) ? (const bf16_t*)x_sh : X;
                \\
            , .{ key.k, g.block_x, g.block_x, key.k });
        } else {
            try o.print(
                \\  extern __shared__ bf16_t x_sh[];
                \\  if (a.k <= {d}u) {{
                \\    for (u32_t i = tid; i < a.k; i += {d}u) x_sh[i] = X[i];
                \\  }}
                \\  __syncthreads();
                \\  const bf16_t* xs = (a.k <= {d}u) ? (const bf16_t*)x_sh : X;
                \\
            , .{ key.k, g.block_x, key.k });
        }
    } else {
        try o.writeAll("  const bf16_t* xs = X;\n");
    }
    try o.print(
        \\  if (base_row >= a.n) return;
        \\  const u32_t nc = (a.n - base_row < {d}u) ? (a.n - base_row) : {d}u;
        \\  float ag[{d}], au[{d}];
        \\  #pragma unroll
        \\  for (u32_t c = 0u; c < {d}u; ++c) {{ ag[c] = 0.0f; au[c] = 0.0f; }}
        \\  if ((a.k & 7u) == 0u) {{
        \\    #pragma unroll {d}
        \\    for (u32_t j = lane * 8u; j < a.k; j += 256u) {{
        \\      const bf16_t* xj = xs + j;
        \\      #pragma unroll
        \\      for (u32_t c = 0u; c < {d}u; ++c) {{
        \\        if (c < nc) {{
        \\          const u64_t off = (u64_t)(base_row + c) * a.k + j;
        \\          ag[c] += bf16_dot4(xj, WG + off) + bf16_dot4(xj + 4u, WG + off + 4u);
        \\          au[c] += bf16_dot4(xj, WU + off) + bf16_dot4(xj + 4u, WU + off + 4u);
        \\        }}
        \\      }}
        \\    }}
        \\  }} else {{
        \\    const u32_t k4 = a.k & ~3u;
        \\    #pragma unroll {d}
        \\    for (u32_t j = lane * 4u; j < k4; j += 128u) {{
        \\      const bf16_t* xj = xs + j;
        \\      #pragma unroll
        \\      for (u32_t c = 0u; c < {d}u; ++c) {{
        \\        if (c < nc) {{
        \\          const u64_t off = (u64_t)(base_row + c) * a.k + j;
        \\          ag[c] += bf16_dot4(xj, WG + off);
        \\          au[c] += bf16_dot4(xj, WU + off);
        \\        }}
        \\      }}
        \\    }}
        \\    for (u32_t j = k4 + lane; j < a.k; j += 32u) {{
        \\      const float xv = bf16_to_f32(xs[j]);
        \\      #pragma unroll
        \\      for (u32_t c = 0u; c < {d}u; ++c) {{
        \\        if (c < nc) {{
        \\          const u64_t off = (u64_t)(base_row + c) * a.k + j;
        \\          ag[c] = fmaf(xv, bf16_to_f32(WG[off]), ag[c]);
        \\          au[c] = fmaf(xv, bf16_to_f32(WU[off]), au[c]);
        \\        }}
        \\      }}
        \\    }}
        \\  }}
        \\  #pragma unroll
        \\  for (u32_t c = 0u; c < {d}u; ++c) {{
        \\    if (c < nc) {{
        \\      const float sg_g = bf16_to_f32(f32_to_bf16(warp_sum(ag[c])));
        \\      const float sg_u = bf16_to_f32(f32_to_bf16(warp_sum(au[c])));
        \\      if (lane == 0u) OUT[base_row + c] = f32_to_bf16((sg_g / (1.0f + expf(-sg_g))) * sg_u);
        \\    }}
        \\  }}
        \\}}
        \\
    , .{
        g.cols_per_warp, g.cols_per_warp, g.cols_per_warp, g.cols_per_warp, g.cols_per_warp,
        g.unroll,        g.cols_per_warp, g.unroll,        g.cols_per_warp, g.cols_per_warp,
        g.cols_per_warp,
    });
}

/// Grouped MoE BF16 projection variant with multi-col, unroll, and shared-memory X staging.
pub fn emitMoeBf16(o: anytype, key: cg.OpenKey, g: cg.CudaGenome) !void {
    const smem: u32 = if (g.smem_stages > 0) align16(key.k * 2) else 0;
    try o.print("// MYELIN_BLOCK: {d}, 1, 1\n// MYELIN_SMEM: {d}\n// MYELIN_COLS: {d}\n", .{ g.block_x, smem, g.cols_per_warp });
    try o.writeAll(dk.cuda_prelude);
    try o.writeAll(dq.quant_structs);
    try o.print(
        \\extern "C" __global__ void day0_cuda_moe_linear_bf16(
        \\    const bf16_t* __restrict__ X,
        \\    const bf16_t* __restrict__ W,
        \\    const u32_t* __restrict__ IDS,
        \\    bf16_t* __restrict__ Y,
        \\    MoeLinearArgs a) {{
        \\  const u32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
        \\  const u32_t base_row = (blockIdx.x * {d}u + wid) * {d}u;
        \\
    , .{ g.warps, g.cols_per_warp });
    if (smem > 0) {
        try o.print(
            \\  extern __shared__ bf16_t x_sh[];
            \\  if (a.k <= {d}u) {{
            \\    for (u32_t i = tid; i < a.k; i += {d}u) x_sh[i] = X[i];
            \\  }}
            \\  __syncthreads();
            \\  const bf16_t* xs = (a.k <= {d}u) ? (const bf16_t*)x_sh : X;
            \\
        , .{ key.k, g.block_x, key.k });
    } else {
        try o.writeAll("  const bf16_t* xs = X;\n");
    }
    try o.print(
        \\  if (base_row >= a.n) return;
        \\  const u32_t eid = IDS[a.slot];
        \\  const bf16_t* ew = W + (u64_t)eid * a.w_stride_elems;
        \\  const u32_t nc = (a.n - base_row < {d}u) ? (a.n - base_row) : {d}u;
        \\  float acc[{d}];
        \\  #pragma unroll
        \\  for (u32_t c = 0u; c < {d}u; ++c) acc[c] = 0.0f;
        \\  if ((a.k & 7u) == 0u) {{
        \\    #pragma unroll {d}
        \\    for (u32_t j = lane * 8u; j < a.k; j += 256u) {{
        \\      const bf16_t* xj = xs + j;
        \\      #pragma unroll
        \\      for (u32_t c = 0u; c < {d}u; ++c) {{
        \\        if (c < nc) {{
        \\          const bf16_t* wj = ew + (u64_t)(base_row + c) * a.k + j;
        \\          acc[c] += bf16_dot4(xj, wj) + bf16_dot4(xj + 4u, wj + 4u);
        \\        }}
        \\      }}
        \\    }}
        \\  }} else {{
        \\    for (u32_t j = lane; j < a.k; j += 32u) {{
        \\      const float xv = bf16_to_f32(xs[j]);
        \\      #pragma unroll
        \\      for (u32_t c = 0u; c < {d}u; ++c) {{
        \\        if (c < nc) acc[c] = fmaf(xv, bf16_to_f32(ew[(u64_t)(base_row + c) * a.k + j]), acc[c]);
        \\      }}
        \\    }}
        \\  }}
        \\  #pragma unroll
        \\  for (u32_t c = 0u; c < {d}u; ++c) {{
        \\    if (c < nc) {{
        \\      const float sum = warp_sum(acc[c]);
        \\      if (lane == 0u) Y[base_row + c] = f32_to_bf16(sum);
        \\    }}
        \\  }}
        \\}}
        \\
    , .{ g.cols_per_warp, g.cols_per_warp, g.cols_per_warp, g.cols_per_warp, g.unroll, g.cols_per_warp, g.cols_per_warp, g.cols_per_warp });
}
