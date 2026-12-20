//! Pure 0-ULP-exact CUDA C++ variant emitters for all 8 Day-0 OpenKinds (no #include, no fast-math, clamped tanh).
const dk = @import("day0_cuda_kernels.zig");
const dq = @import("day0_cuda_quant_kernels.zig");
const dp = @import("day0_cuda_prefill_kernels.zig");
const cg = @import("day0_cuda_codegen.zig");
const seq = @import("day0_cuda_codegen_emit_seq.zig");
const hw = @import("day0_cuda_codegen_hw.zig");

pub fn writeVariant(o: anytype, key: cg.OpenKey, g: cg.CudaGenome) !void {
    switch (key.kind) {
        .day0_qmv => try emitQmv(o, key, g),
        .day0_qmm => try emitQmm(o, key, g),
        .day0_gemv => try emitGemv(o, key, g),
        .day0_gemm => if (g.use_mma and g.sm_arch >= 80) try hw.emitGemmMma(o, g) else try emitGemm(o, g),
        .day0_add_norm => try seq.emitAddNorm(o, key, g),
        .day0_attn => try seq.emitAttn(o, g, false),
        .day0_prefill => try seq.emitAttn(o, g, true),
        .day0_deltanet => try seq.emitDeltaNet(o, key, g),
        .day0_gate_up => try hw.emitGateUp(o, key, g),
        .day0_moe_bf16 => try hw.emitMoeBf16(o, key, g),
    }
}

fn align16(n: u32) u32 {
    return (n + 15) & ~@as(u32, 15);
}

fn emitQmv(o: anytype, key: cg.OpenKey, g: cg.CudaGenome) !void {
    const smem: u32 = if (g.smem_stages > 0) align16(key.k * 2) else 0;
    try o.print("// MYELIN_BLOCK: {d}, 1, 1\n// MYELIN_SMEM: {d}\n// MYELIN_COLS: {d}\n", .{ g.block_x, smem, g.cols_per_warp });
    try o.writeAll(dk.cuda_prelude);
    try o.writeAll(dq.quant_structs);
    try o.writeAll(dq.qdot_helpers);
    try o.print(
        \\extern "C" __global__ void day0_cuda_qmv_affine(
        \\    const bf16_t* __restrict__ X,
        \\    const u32_t* __restrict__ W,
        \\    const bf16_t* __restrict__ S,
        \\    const bf16_t* __restrict__ B,
        \\    const bf16_t* __restrict__ BIAS,
        \\    bf16_t* __restrict__ Y,
        \\    QmvArgs a) {{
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
            \\  const bf16_t* x_src = (a.k <= {d}u) ? (const bf16_t*)x_sh : X;
            \\
        , .{ key.k, g.block_x, key.k });
    } else {
        try o.writeAll("  const bf16_t* x_src = X;\n");
    }
    try o.print(
        \\  const u32_t ng = a.k / a.group;
        \\  const u64_t nw = ((u64_t)a.k * a.bits) / 32u;
        \\  #pragma unroll {d}
        \\  for (u32_t c = 0u; c < {d}u; ++c) {{
        \\    const u32_t row = base_row + c;
        \\    if (row >= a.n) break;
        \\    float sum = day0_qdot_row(x_src, W + (u64_t)row * nw, S + (u64_t)row * ng, B + (u64_t)row * ng, a.k, a.bits, a.group, lane);
        \\    if (lane == 0u) {{
        \\      if (a.has_bias) sum += bf16_to_f32(BIAS[row]);
        \\      Y[row] = f32_to_bf16(sum);
        \\    }}
        \\  }}
        \\}}
        \\
    , .{ g.unroll, g.cols_per_warp });
}

fn emitQmm(o: anytype, key: cg.OpenKey, g: cg.CudaGenome) !void {
    const smem: u32 = if (g.smem_stages > 0) align16(@as(u32, g.tile_m) * key.k * 2) else 0;
    try o.print("// MYELIN_BLOCK: {d}, 1, 1\n// MYELIN_SMEM: {d}\n// MYELIN_COLS: {d}\n// MYELIN_TILE: {d}, {d}, 16\n", .{
        g.block_x, smem, g.cols_per_warp, g.tile_m, g.cols_per_warp,
    });
    try o.writeAll(dk.cuda_prelude);
    try o.writeAll(dq.quant_structs);
    try o.writeAll(dq.qdot_helpers);
    try o.print(
        \\extern "C" __global__ void day0_cuda_qmm_affine(
        \\    const bf16_t* __restrict__ X,
        \\    const u32_t* __restrict__ W,
        \\    const bf16_t* __restrict__ S,
        \\    const bf16_t* __restrict__ B,
        \\    const bf16_t* __restrict__ BIAS,
        \\    bf16_t* __restrict__ Y,
        \\    QmmArgs a) {{
        \\  const u32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5u;
        \\  const u32_t base_col = (blockIdx.x * {d}u + wid) * {d}u;
        \\  const u32_t r0 = blockIdx.y * {d}u;
        \\  if (r0 >= a.m) return;
        \\  const u32_t nr = (a.m - r0 < {d}u) ? (a.m - r0) : {d}u;
        \\
    , .{ g.warps, g.cols_per_warp, g.tile_m, g.tile_m, g.tile_m });
    if (smem > 0) {
        try o.print(
            \\  extern __shared__ bf16_t x_sh[];
            \\  const bool use_sh = (a.k <= {d}u);
            \\  if (use_sh) {{
            \\    const u32_t tot = nr * a.k;
            \\    for (u32_t i = tid; i < tot; i += {d}u) x_sh[i] = X[(u64_t)r0 * a.k + i];
            \\  }}
            \\  __syncthreads();
            \\
        , .{ key.k, g.block_x });
    }
    try o.print(
        \\  const u32_t ng = a.k / a.group;
        \\  const u64_t nw = ((u64_t)a.k * a.bits) / 32u;
        \\  #pragma unroll {d}
        \\  for (u32_t c = 0u; c < {d}u; ++c) {{
        \\    const u32_t col = base_col + c;
        \\    if (col >= a.n) break;
        \\    const u32_t* wr = W + (u64_t)col * nw;
        \\    const bf16_t* sr = S + (u64_t)col * ng;
        \\    const bf16_t* br = B + (u64_t)col * ng;
        \\    const float bv = a.has_bias ? bf16_to_f32(BIAS[col]) : 0.0f;
        \\    #pragma unroll {d}
        \\    for (u32_t r = 0u; r < nr; ++r) {{
        \\      const bf16_t* xr = {s};
        \\      const float sum = day0_qdot_row(xr, wr, sr, br, a.k, a.bits, a.group, lane);
        \\      if (lane == 0u) Y[(u64_t)(r0 + r) * a.n + col] = f32_to_bf16(sum + bv);
        \\    }}
        \\  }}
        \\}}
        \\
    , .{
        g.unroll,
        g.cols_per_warp,
        g.unroll,
        if (smem > 0) "use_sh ? (x_sh + (u64_t)r * a.k) : (X + (u64_t)(r0 + r) * a.k)" else "X + (u64_t)(r0 + r) * a.k",
    });
}

fn emitGemv(o: anytype, key: cg.OpenKey, g: cg.CudaGenome) !void {
    const smem: u32 = if (g.smem_stages > 0) align16(key.k * 2) else 0;
    try o.print("// MYELIN_BLOCK: {d}, 1, 1\n// MYELIN_SMEM: {d}\n// MYELIN_COLS: {d}\n", .{ g.block_x, smem, g.cols_per_warp });
    try o.writeAll(dk.cuda_prelude);
    try o.writeAll(dk.core_structs);
    try o.print(
        \\extern "C" __global__ void day0_cuda_gemv_bf16(
        \\    const bf16_t* __restrict__ X,
        \\    const bf16_t* __restrict__ W,
        \\    const bf16_t* __restrict__ B,
        \\    bf16_t* __restrict__ Y,
        \\    GemvArgs a) {{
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
        \\          const bf16_t* wj = W + (u64_t)(base_row + c) * a.k + j;
        \\          acc[c] += bf16_dot4(xj, wj) + bf16_dot4(xj + 4u, wj + 4u);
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
        \\        if (c < nc) acc[c] += bf16_dot4(xj, W + (u64_t)(base_row + c) * a.k + j);
        \\      }}
        \\    }}
        \\    for (u32_t j = k4 + lane; j < a.k; j += 32u) {{
        \\      const float xv = bf16_to_f32(xs[j]);
        \\      #pragma unroll
        \\      for (u32_t c = 0u; c < {d}u; ++c) {{
        \\        if (c < nc) acc[c] = fmaf(xv, bf16_to_f32(W[(u64_t)(base_row + c) * a.k + j]), acc[c]);
        \\      }}
        \\    }}
        \\  }}
        \\  #pragma unroll
        \\  for (u32_t c = 0u; c < {d}u; ++c) {{
        \\    if (c < nc) {{
        \\      float sum = warp_sum(acc[c]);
        \\      if (lane == 0u) {{
        \\        if (a.has_bias) sum += bf16_to_f32(B[base_row + c]);
        \\        Y[base_row + c] = f32_to_bf16(sum);
        \\      }}
        \\    }}
        \\  }}
        \\}}
        \\
    , .{ g.cols_per_warp, g.cols_per_warp, g.cols_per_warp, g.cols_per_warp, g.unroll, g.cols_per_warp, g.unroll, g.cols_per_warp, g.cols_per_warp, g.cols_per_warp });
}

fn emitGemm(o: anytype, g: cg.CudaGenome) !void {
    const tm: u32 = g.tile_m;
    const tn: u32 = g.tile_n;
    const tk: u32 = g.tile_k;
    const bx: u32 = g.block_x;
    const tx_dim: u32 = if (bx == 64) 8 else 16;
    const ty_dim: u32 = bx / tx_dim;
    const rm: u32 = tm / ty_dim;
    const rn: u32 = tn / tx_dim;
    const stride: u32 = tk + 1;
    const stage_floats: u32 = (tm + tn) * stride;
    const stages: u32 = @max(@as(u32, g.smem_stages), 1);
    const smem: u32 = align16(stages * stage_floats * 4);
    try o.print("// MYELIN_BLOCK: {d}, 1, 1\n// MYELIN_SMEM: {d}\n// MYELIN_TILE: {d}, {d}, {d}\n", .{ bx, smem, tm, tn, tk });
    try o.writeAll(dk.cuda_prelude);
    try o.writeAll(dp.prefill_structs);
    try o.print(
        \\extern "C" __global__ void day0_cuda_gemm_bf16(
        \\    const bf16_t* __restrict__ X,
        \\    const bf16_t* __restrict__ W,
        \\    const bf16_t* __restrict__ B,
        \\    bf16_t* __restrict__ Y,
        \\    GemmArgs a) {{
        \\  const u32_t r0 = blockIdx.y * {d}u;
        \\  const u32_t c0 = blockIdx.x * {d}u;
        \\  if (r0 >= a.m || c0 >= a.n) return;
        \\  extern __shared__ float smem[];
        \\  const u32_t tid = threadIdx.x;
        \\  const u32_t tx = tid & {d}u, ty = tid >> {d}u;
        \\  float acc[{d}][{d}];
        \\  #pragma unroll
        \\  for (u32_t mi = 0u; mi < {d}u; ++mi)
        \\    #pragma unroll
        \\    for (u32_t ni = 0u; ni < {d}u; ++ni) acc[mi][ni] = 0.0f;
        \\
    , .{ tm, tn, tx_dim - 1, if (tx_dim == 8) @as(u32, 3) else @as(u32, 4), rm, rn, rm, rn });

    if (stages == 2) {
        try o.print(
            \\  u32_t cur = 0u;
            \\  for (u32_t i = tid; i < {d}u * {d}u; i += {d}u) {{
            \\    const u32_t r = i / {d}u, c = i % {d}u;
            \\    smem[r * {d}u + c] = (r0 + r < a.m && c < a.k) ? bf16_to_f32(X[(u64_t)(r0 + r) * a.k + c]) : 0.0f;
            \\  }}
            \\  for (u32_t i = tid; i < {d}u * {d}u; i += {d}u) {{
            \\    const u32_t r = i / {d}u, c = i % {d}u;
            \\    smem[{d}u + r * {d}u + c] = (c0 + r < a.n && c < a.k) ? bf16_to_f32(W[(u64_t)(c0 + r) * a.k + c]) : 0.0f;
            \\  }}
            \\  __syncthreads();
            \\  for (u32_t k0 = 0u; k0 < a.k; k0 += {d}u) {{
            \\    const u32_t nxt = cur ^ 1u;
            \\    const u32_t k_next = k0 + {d}u;
            \\    if (k_next < a.k) {{
            \\      float* xn = smem + nxt * {d}u;
            \\      float* wn = xn + {d}u;
            \\      for (u32_t i = tid; i < {d}u * {d}u; i += {d}u) {{
            \\        const u32_t r = i / {d}u, c = i % {d}u;
            \\        xn[r * {d}u + c] = (r0 + r < a.m && k_next + c < a.k) ? bf16_to_f32(X[(u64_t)(r0 + r) * a.k + k_next + c]) : 0.0f;
            \\      }}
            \\      for (u32_t i = tid; i < {d}u * {d}u; i += {d}u) {{
            \\        const u32_t r = i / {d}u, c = i % {d}u;
            \\        wn[r * {d}u + c] = (c0 + r < a.n && k_next + c < a.k) ? bf16_to_f32(W[(u64_t)(c0 + r) * a.k + k_next + c]) : 0.0f;
            \\      }}
            \\    }}
            \\
        , .{
            tm,     tk, bx, tk,           tk,          stride,
            tn,     tk, bx, tk,           tk,          tm * stride,
            stride, tk, tk, stage_floats, tm * stride, tm,
            tk,     bx, tk, tk,           stride,      tn,
            tk,     bx, tk, tk,           stride,
        });
        try o.print(
            \\    const float* xs = smem + cur * {d}u;
            \\    const float* ws = xs + {d}u;
            \\    const u32_t klim = (a.k - k0 < {d}u) ? (a.k - k0) : {d}u;
            \\    #pragma unroll {d}
            \\    for (u32_t kk = 0u; kk < klim; ++kk) {{
            \\      float bv[{d}];
            \\      #pragma unroll
            \\      for (u32_t ni = 0u; ni < {d}u; ++ni) bv[ni] = ws[(tx * {d}u + ni) * {d}u + kk];
            \\      #pragma unroll
            \\      for (u32_t mi = 0u; mi < {d}u; ++mi) {{
            \\        const float av = xs[(ty * {d}u + mi) * {d}u + kk];
            \\        #pragma unroll
            \\        for (u32_t ni = 0u; ni < {d}u; ++ni) acc[mi][ni] = fmaf(av, bv[ni], acc[mi][ni]);
            \\      }}
            \\    }}
            \\    __syncthreads();
            \\    cur = nxt;
            \\  }}
            \\
        , .{
            stage_floats, tm * stride, tk,     tk, g.unroll, rn,
            rn,           rn,          stride, rm, rm,       stride,
            rn,
        });
    } else {
        try o.print(
            \\  float* xs = smem;
            \\  float* ws = smem + {d}u;
            \\  for (u32_t k0 = 0u; k0 < a.k; k0 += {d}u) {{
            \\    for (u32_t i = tid; i < {d}u * {d}u; i += {d}u) {{
            \\      const u32_t r = i / {d}u, c = i % {d}u;
            \\      xs[r * {d}u + c] = (r0 + r < a.m && k0 + c < a.k) ? bf16_to_f32(X[(u64_t)(r0 + r) * a.k + k0 + c]) : 0.0f;
            \\    }}
            \\    for (u32_t i = tid; i < {d}u * {d}u; i += {d}u) {{
            \\      const u32_t r = i / {d}u, c = i % {d}u;
            \\      ws[r * {d}u + c] = (c0 + r < a.n && k0 + c < a.k) ? bf16_to_f32(W[(u64_t)(c0 + r) * a.k + k0 + c]) : 0.0f;
            \\    }}
            \\    __syncthreads();
            \\    const u32_t klim = (a.k - k0 < {d}u) ? (a.k - k0) : {d}u;
            \\    #pragma unroll {d}
            \\    for (u32_t kk = 0u; kk < klim; ++kk) {{
            \\      float bv[{d}];
            \\      #pragma unroll
            \\      for (u32_t ni = 0u; ni < {d}u; ++ni) bv[ni] = ws[(tx * {d}u + ni) * {d}u + kk];
            \\      #pragma unroll
            \\      for (u32_t mi = 0u; mi < {d}u; ++mi) {{
            \\        const float av = xs[(ty * {d}u + mi) * {d}u + kk];
            \\        #pragma unroll
            \\        for (u32_t ni = 0u; ni < {d}u; ++ni) acc[mi][ni] = fmaf(av, bv[ni], acc[mi][ni]);
            \\      }}
            \\    }}
            \\    __syncthreads();
            \\  }}
            \\
        , .{
            tm * stride, tk, tm, tk, bx,     tk,     tk, stride,
            tn,          tk, bx, tk, tk,     stride, tk, tk,
            g.unroll,    rn, rn, rn, stride, rm,     rm, stride,
            rn,
        });
    }
    try o.print(
        \\  #pragma unroll
        \\  for (u32_t mi = 0u; mi < {d}u; ++mi) {{
        \\    const u32_t row = r0 + ty * {d}u + mi;
        \\    if (row >= a.m) continue;
        \\    #pragma unroll
        \\    for (u32_t ni = 0u; ni < {d}u; ++ni) {{
        \\      const u32_t col = c0 + tx * {d}u + ni;
        \\      if (col < a.n) {{
        \\        float v = acc[mi][ni];
        \\        if (a.has_bias) v += bf16_to_f32(B[col]);
        \\        Y[(u64_t)row * a.n + col] = f32_to_bf16(v);
        \\      }}
        \\    }}
        \\  }}
        \\}}
        \\
    , .{ rm, rm, rn, rn });
}
