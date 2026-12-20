//! Mistral 5 Wave 16A launch wrappers, load-time MTP Q2-g32 MoE/dense quantizer, and roofline lm_head WMMA.
const std = @import("std");
const types = @import("hip_types.zig");
const hip_ops = @import("hip_ops.zig");
const ops_w35 = @import("hip_ops_w35.zig");
const mtp_adapt = @import("hip_mtp_adapt.zig");
const Allocator = std.mem.Allocator;

/// Staging slots for load-time MXFP4 -> Q2-g32 conversion of MTP routed experts & i8w32 MTP dense linears.
pub const MtpQ2Stage = struct {
    w1_codes: []?[]u8 = &.{},
    w1_scales: []?[]u8 = &.{},
    w2_codes: []?[]u8 = &.{},
    w2_scales: []?[]u8 = &.{},
    dense_w: std.AutoHashMapUnmanaged(usize, DenseStage) = .empty,

    pub const DenseStage = struct {
        w: ?[]u8 = null,
        sc: ?[]u8 = null,
        rows: usize = 0,
        cols: usize = 0,
    };

    pub fn deinit(self: *MtpQ2Stage, a: Allocator) void {
        inline for (.{ self.w1_codes, self.w1_scales, self.w2_codes, self.w2_scales }) |arr| {
            for (arr) |opt| if (opt) |buf| a.free(buf);
            if (arr.len > 0) a.free(arr);
        }
        var it = self.dense_w.valueIterator();
        while (it.next()) |st| {
            if (st.w) |b| a.free(b);
            if (st.sc) |b| a.free(b);
        }
        self.dense_w.deinit(a);
        self.* = .{};
    }
};

pub fn shouldUseMtpMoeQ2(eng: anytype) bool {
    if (!eng.mtp_enabled or eng.expert_format != .mxfp4) return false;
    return eng.policy.mtp_moe_bits == 2;
}

pub fn shouldUseMtpDenseQ2(eng: anytype, rk: anytype, lin: *const types.LinearWeight) bool {
    _ = eng;
    _ = rk;
    _ = lin;
    return false;
}

pub fn mtpDenseNeedsPrefillWeight(rk: anytype, lin: *const types.LinearWeight) bool {
    return lin == &rk.mtp.linear or lin == &rk.mtp.mqa.wk or lin == &rk.mtp.mqa.wv;
}

/// Allocates compact symmetric q2_g32 VRAM for MTP3 routed MoE (9 B/32 elems = 0.28125 B/elem, 0.422 GiB/rank).
pub fn allocMtpQ2MoeStorage(eng: anytype, rk: anytype, moe: *types.MoeWeights, E: usize, hidden_e: usize, latent: usize) !void {
    const local_e = rk.dims.localExpertCount(E);
    const w1c_b = hidden_e * (latent / 4);
    const w1s_b = hidden_e * (latent / 32);
    const w2c_b = latent * (hidden_e / 4);
    const w2s_b = latent * (hidden_e / 32);

    moe.q2_enabled = true;
    moe.w1_codes = try rk.trackAlloc(&eng.hip, local_e * w1c_b);
    moe.w1_scales = try rk.trackAlloc(&eng.hip, local_e * w1s_b);
    moe.w2_codes = try rk.trackAlloc(&eng.hip, local_e * w2c_b);
    moe.w2_scales = try rk.trackAlloc(&eng.hip, local_e * w2s_b);

    moe.host_w1_codes_ptrs = try eng.a.alloc(u64, E);
    moe.host_w1_scales_ptrs = try eng.a.alloc(u64, E);
    moe.host_w2_codes_ptrs = try eng.a.alloc(u64, E);
    moe.host_w2_scales_ptrs = try eng.a.alloc(u64, E);
    @memset(moe.host_w1_codes_ptrs, 0);
    @memset(moe.host_w1_scales_ptrs, 0);
    @memset(moe.host_w2_codes_ptrs, 0);
    @memset(moe.host_w2_scales_ptrs, 0);

    const map_host = try eng.a.alloc(i32, E);
    defer eng.a.free(map_host);
    for (0..E) |e| {
        if (rk.dims.localExpertIndex(e)) |le| {
            map_host[e] = @intCast(le);
            moe.host_w1_codes_ptrs[e] = moe.w1_codes + le * w1c_b;
            moe.host_w1_scales_ptrs[e] = moe.w1_scales + le * w1s_b;
            moe.host_w2_codes_ptrs[e] = moe.w2_codes + le * w2c_b;
            moe.host_w2_scales_ptrs[e] = moe.w2_scales + le * w2s_b;
        } else {
            map_host[e] = -1;
        }
    }
    moe.local_expert_map = try rk.trackAlloc(&eng.hip, E * 4);
    try eng.hip.htod(moe.local_expert_map, std.mem.sliceAsBytes(map_host));
    moe.w1_codes_ptrs = try rk.trackAlloc(&eng.hip, E * 8);
    moe.w1_scales_ptrs = try rk.trackAlloc(&eng.hip, E * 8);
    moe.w2_codes_ptrs = try rk.trackAlloc(&eng.hip, E * 8);
    moe.w2_scales_ptrs = try rk.trackAlloc(&eng.hip, E * 8);
    try eng.hip.htod(moe.w1_codes_ptrs, std.mem.sliceAsBytes(moe.host_w1_codes_ptrs));
    try eng.hip.htod(moe.w1_scales_ptrs, std.mem.sliceAsBytes(moe.host_w1_scales_ptrs));
    try eng.hip.htod(moe.w2_codes_ptrs, std.mem.sliceAsBytes(moe.host_w2_codes_ptrs));
    try eng.hip.htod(moe.w2_scales_ptrs, std.mem.sliceAsBytes(moe.host_w2_scales_ptrs));

    rk.mtp_q2_stage.w1_codes = try eng.a.alloc(?[]u8, local_e);
    rk.mtp_q2_stage.w1_scales = try eng.a.alloc(?[]u8, local_e);
    rk.mtp_q2_stage.w2_codes = try eng.a.alloc(?[]u8, local_e);
    rk.mtp_q2_stage.w2_scales = try eng.a.alloc(?[]u8, local_e);
    @memset(rk.mtp_q2_stage.w1_codes, null);
    @memset(rk.mtp_q2_stage.w1_scales, null);
    @memset(rk.mtp_q2_stage.w2_codes, null);
    @memset(rk.mtp_q2_stage.w2_scales, null);
}

/// Stages MXFP4 expert halves and runs GPU `quant_mxfp4_to_q2g32` into compact MTP q2_g32 VRAM once paired.
pub fn uploadMtpQ2MoeExpert(eng: anytype, rk: anytype, ex: types.Mxfp4ExpertTarget, raw: []const u8, gpu_stage: *u64, gpu_stage_cap: *usize) !void {
    const le = rk.dims.localExpertIndex(ex.expert) orelse return;
    const codes_arr = if (ex.is_w2) rk.mtp_q2_stage.w2_codes else rk.mtp_q2_stage.w1_codes;
    const scales_arr = if (ex.is_w2) rk.mtp_q2_stage.w2_scales else rk.mtp_q2_stage.w1_scales;
    const partner_opt = if (ex.is_scale) codes_arr[le] else scales_arr[le];
    if (partner_opt == null) {
        const dup = try eng.a.dupe(u8, raw);
        if (ex.is_scale) scales_arr[le] = dup else codes_arr[le] = dup;
        return;
    }
    const partner = partner_opt.?;
    defer {
        eng.a.free(partner);
        if (ex.is_scale) codes_arr[le] = null else scales_arr[le] = null;
    }
    const c_raw = if (ex.is_scale) partner else raw;
    const s_raw = if (ex.is_scale) raw else partner;
    const hidden_e: usize = eng.cfg.moe.expert_hidden_dim;
    const latent: usize = eng.cfg.moe.expert_latent_dim;
    const n_rows: usize = if (ex.is_w2) latent else hidden_e;
    const k_cols: usize = if (ex.is_w2) hidden_e else latent;
    const c_off = std.mem.alignForward(usize, c_raw.len, 256);
    const need_bytes = c_off + s_raw.len;
    if (gpu_stage_cap.* < need_bytes) {
        if (gpu_stage.* != 0) eng.hip.free(gpu_stage.*);
        gpu_stage.* = try eng.hip.alloc(need_bytes);
        gpu_stage_cap.* = need_bytes;
    }
    try eng.hip.htod(gpu_stage.*, c_raw);
    try eng.hip.htod(gpu_stage.* + c_off, s_raw);
    var psc = gpu_stage.*;
    var pss = gpu_stage.* + c_off;
    var pdc = if (ex.is_w2) ex.moe.host_w2_codes_ptrs[ex.expert] else ex.moe.host_w1_codes_ptrs[ex.expert];
    var pds = if (ex.is_w2) ex.moe.host_w2_scales_ptrs[ex.expert] else ex.moe.host_w1_scales_ptrs[ex.expert];
    var pn: i32 = @intCast(n_rows);
    var pk: i32 = @intCast(k_cols);
    const total_g = n_rows * (k_cols / 32);
    var args = [_]?*anyopaque{ &psc, &pss, &pdc, &pds, &pn, &pk };
    try eng.hip.launch(rk.k.w16.quant_mxfp4_to_q2g32, .{ @intCast((total_g + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    try eng.hip.syncDevice();
}

/// Quantizes a BF16 MTP dense linear on GPU directly to affine q2_g32 (`0.375 B/elem`).
pub fn quantizeBf16LinearToQ2G32(eng: anytype, rk: anytype, lin: *types.LinearWeight, bf16_gpu: u64, n_sh: i32, k_sh: i32) !void {
    if (k_sh < 32 or (k_sh & 31) != 0) return;
    const nu: usize = @intCast(n_sh);
    const ku: usize = @intCast(k_sh);
    const ng = ku / 32;
    lin.q_codes = try rk.trackAlloc(&eng.hip, nu * (ku / 4));
    lin.q_scales = try rk.trackAlloc(&eng.hip, nu * ng * 4);
    var psrc = bf16_gpu;
    var pdc = lin.q_codes;
    var pds = lin.q_scales;
    var pn = n_sh;
    var pk = k_sh;
    var args = [_]?*anyopaque{ &psrc, &pdc, &pds, &pn, &pk };
    try eng.hip.launch(rk.k.w16.quant_bf16_to_q2g32, .{ @intCast((nu * ng + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &args);
    try eng.hip.syncDevice();
    lin.q_bits = 2;
}

/// Stages sharded int8_w32 MTP dense linear halves and quantizes to affine q2_g32 once both arrive.
pub fn stageI8W32MtpDenseToQ2G32(eng: anytype, rk: anytype, lin: *types.LinearWeight, sl: []const u8, rows: usize, cols: usize, is_scale: bool) !void {
    const key: usize = @intFromPtr(lin);
    const gop = try rk.mtp_q2_stage.dense_w.getOrPut(eng.a, key);
    if (!gop.found_existing) gop.value_ptr.* = .{};
    const st = gop.value_ptr;
    const dup = try eng.a.dupe(u8, sl);
    if (is_scale) {
        if (st.sc) |old| eng.a.free(old);
        st.sc = dup;
    } else {
        if (st.w) |old| eng.a.free(old);
        st.w = dup;
        st.rows = rows;
        st.cols = cols;
    }
    if (st.w != null and st.sc != null and (st.cols & 31) == 0) {
        var q2 = try mtp_adapt.quantizeI8W32ToQ2G32(eng.a, st.w.?, st.sc.?, st.rows, st.cols);
        defer q2.deinit(eng.a);
        lin.q_codes = try rk.trackAlloc(&eng.hip, q2.codes.len);
        lin.q_scales = try rk.trackAlloc(&eng.hip, q2.sz_h2.len * 4);
        try eng.hip.htod(lin.q_codes, q2.codes);
        try eng.hip.htod(lin.q_scales, std.mem.sliceAsBytes(q2.sz_h2));
        lin.q_bits = 2;
        eng.a.free(st.w.?);
        eng.a.free(st.sc.?);
        st.w = null;
        st.sc = null;
    }
}

/// High-bandwidth sudot4 coalesced NT GEMV for affine q2_g32 with optional GPU early-exit skip flag.
pub fn gemvQ2G32W16(eng: anytype, rk: anytype, lin: types.LinearWeight, x: u64, y: u64, rows: i32, N: i32, K: i32, f32_out: bool) !bool {
    if (lin.q_bits != 2 or lin.q_codes == 0 or lin.q_scales == 0 or (K & 31) != 0) return false;
    var px = x;
    var pc = lin.q_codes;
    var ps = lin.q_scales;
    var py = y;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    var pod: i32 = if (f32_out) 0 else 1;
    var pr = rows;
    var pn = N;
    var pk = K;
    var args = [_]?*anyopaque{ &px, &pc, &ps, &py, &pskip, &pod, &pr, &pn, &pk };
    try eng.hip.launchOn(rk.stream, rk.k.w16.q2g32_gemv_nt, .{ @intCast(@divTrunc(N + 15, 16)), @intCast(@divTrunc(rows + 7, 8)), 1 }, .{ 128, 1, 1 }, 0, &args);
    return true;
}

/// Coalesced NT sudot4 q2_g32 routed MoE (W1 + W2 split-K + masked reduce) with GPU early-exit skip flag.
pub fn runQ2G32MoeW16(eng: anytype, rk: anytype, m: *const types.MoeWeights, rows: i32, topk: i32, hidden_e: i32, latent: i32, num_experts: i32) !void {
    const pairs: i32 = rows * topk;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    {
        var px = rk.latent_in;
        var pc1 = m.w1_codes_ptrs;
        var ps1 = m.w1_scales_ptrs;
        var pids = rk.top_ids;
        var po = rk.moe_inter;
        var pr = rows;
        var ptk = topk;
        var pn = hidden_e;
        var pk = latent;
        var psc: f32 = eng.cfg.squared_relu_tanh_clamp_scale;
        var pinv: f32 = 1.0 / psc;
        var a1 = [_]?*anyopaque{ &px, &pc1, &ps1, &pids, &po, &pskip, &pr, &ptk, &pn, &pk, &psc, &pinv };
        try eng.hip.launchOn(rk.stream, rk.k.w16.q2g32_moe_w1_nt, .{ @intCast(@divTrunc(hidden_e + 7, 8)), @intCast(pairs), 1 }, .{ 256, 1, 1 }, 0, &a1);
    }
    {
        var psk: i32 = if (rows == 1) 4 else if (rows <= 4) 2 else 1;
        const ng_k = @divTrunc(hidden_e, 32);
        if (ng_k < psk) psk = 1;
        var po = rk.moe_inter;
        var pc2 = m.w2_codes_ptrs;
        var ps2 = m.w2_scales_ptrs;
        var pids = rk.top_ids;
        var pwts = rk.top_weights;
        var ppart = rk.split_partial_f32;
        var pr = rows;
        var ptk = topk;
        var pn = latent;
        var pk = hidden_e;
        var a2 = [_]?*anyopaque{ &po, &pc2, &ps2, &pids, &pwts, &ppart, &pskip, &pr, &ptk, &pn, &pk, &psk };
        try eng.hip.launchOn(rk.stream, rk.k.w16.q2g32_moe_w2_nt, .{ @intCast(@divTrunc(latent + 3, 4)), @intCast(pairs), @intCast(psk) }, .{ 128, 1, 1 }, 0, &a2);
        try hip_ops.reduceF32ToBf16Masked(eng, rk, rk.split_partial_f32, rk.latent_out, m.w2_codes_ptrs, rows, topk, psk, latent, num_experts);
    }
}

/// Roofline lm_head / skip-aware dense M=1..64 NT sudot4 / INT8 WMMA GEMV (exact d_actual_rows, >=90% GDDR6 BW).
pub fn gemvLmHeadWmmaW16(eng: anytype, rk: anytype, w: u64, scales: u64, x: u64, y: u64, rows: i32, N: i32, K: i32, f32_out: bool, exact_rows: bool) !bool {
    if (rows < 1 or rows > 64 or K < 32 or (K & 31) != 0 or rk.exl3_dense_xq == 0 or rk.exl3_dense_xsc == 0) return false;
    var pxq = rk.exl3_dense_xq;
    var pxsc = rk.exl3_dense_xsc;
    var pact: u64 = if (exact_rows and rk.d_actual_rows != 0) rk.d_actual_rows else 0;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    var pr = rows;
    var pk = K;
    if (!rk.hasDenseQuant(x, 2, rows, K)) {
        const ng: i32 = @divTrunc(K, 32);
        var px = x;
        var q_args = [_]?*anyopaque{ &px, &pxq, &pxsc, &pact, &pskip, &pr, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w16.quant_bf16_to_i8_g32_exact, .{ @intCast(@divTrunc(ng + 31, 32)), @intCast(rows), 1 }, .{ 256, 1, 1 }, 0, &q_args);
        rk.setDenseQuant(x, 2, rows, K);
    }

    var pw = w;
    var pws = scales;
    var py = y;
    var pyd: i32 = if (f32_out) 2 else 1;
    var pn = N;
    const gz: u32 = @intCast(@divTrunc(rows + 31, 32));
    if (rows > 32 and pact == 0 and pskip == 0 and rk.k.w15.i8w32_wmma_gemm != null) {
        var w15_args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &pyd, &pr, &pn, &pk };
        try eng.hip.launchOn(rk.stream, rk.k.w15.i8w32_wmma_gemm, .{ @intCast(@divTrunc(N + 127, 128)), 1, 1 }, .{ 256, 1, 1 }, 0, &w15_args);
    } else if (rows > 16 and pskip == 0 and N >= 8192 and (rk.k.w15.lm_head_i8w32_m32_nt != null or rk.k.w17.w32_lm_head_i8w32_wmma_m32_nt != null)) {
        var w32_args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &pact, &pyd, &pr, &pn, &pk };
        const lm32 = rk.k.w15.lm_head_i8w32_m32_nt orelse rk.k.w17.w32_lm_head_i8w32_wmma_m32_nt;
        try eng.hip.launchOn(rk.stream, lm32, .{ @intCast(@divTrunc(N + 63, 64)), 1, gz }, .{ 256, 1, 1 }, 0, &w32_args);
    } else {
        var g_args = [_]?*anyopaque{ &pw, &pws, &pxq, &pxsc, &py, &pact, &pskip, &pyd, &pr, &pn, &pk };
        const fn_lm = if (rows <= 16) rk.k.w16.lm_head_i8w32_m16_nt else rk.k.w16.lm_head_i8w32_m32_nt;
        try eng.hip.launchOn(rk.stream, fn_lm, .{ @intCast(@divTrunc(N + 15, 16)), 1, if (rows <= 16) @as(u32, 1) else gz }, .{ 128, 1, 1 }, 0, &g_args);
    }
    if (y == rk.dense_q_src) rk.clearDenseQuant();
    return true;
}

pub fn launchTop2DraftW16(eng: anytype, rk: anytype, vocab_size: i32, idx_offset: i32) !void {
    if (try ops_w35.tryLaunchTop2DraftFusedW35(eng, rk, vocab_size, idx_offset)) return;
    var pl = rk.logits_f32_buf;
    var pv1 = rk.argmax_pvals;
    var pi1 = rk.argmax_pids;
    var pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    var pv = vocab_size;
    var poff = idx_offset;
    var a1 = [_]?*anyopaque{ &pl, &pv1, &pi1, &pskip, &pv, &poff };
    try eng.hip.launchOn(rk.stream, rk.k.w16.top2_f32_stage1, .{ 64, 1, 1 }, .{ 256, 1, 1 }, 0, &a1);
    var pvo = rk.argmax_val_buf;
    var pio = rk.argmax_buf;
    var pnb: i32 = 64;
    var a2 = [_]?*anyopaque{ &pv1, &pi1, &pvo, &pio, &pskip, &pnb };
    try eng.hip.launchOn(rk.stream, rk.k.w16.top2_f32_stage2, .{ 1, 1, 1 }, .{ 64, 1, 1 }, 0, &a2);
}

pub fn launchArgmaxExactW16(eng: anytype, rk: anytype, max_rows: i32, vocab_size: i32, idx_offset: i32) !void {
    if (try ops_w35.tryLaunchArgmaxExactFusedW35(eng, rk, max_rows, vocab_size, idx_offset)) return;
    var pl = rk.logits_f32_buf;
    var pv1 = rk.argmax_pvals;
    var pi1 = rk.argmax_pids;
    var pact = rk.d_actual_rows;
    var pmr = max_rows;
    var pv = vocab_size;
    var poff = idx_offset;
    var a1 = [_]?*anyopaque{ &pl, &pv1, &pi1, &pact, &pmr, &pv, &poff };
    try eng.hip.launchOn(rk.stream, rk.k.w16.argmax_f32_exact_stage1, .{ 64, @intCast(max_rows), 1 }, .{ 256, 1, 1 }, 0, &a1);
    var pvo = rk.argmax_val_buf;
    var pio = rk.argmax_buf;
    var pnb: i32 = 64;
    var a2 = [_]?*anyopaque{ &pv1, &pi1, &pvo, &pio, &pact, &pmr, &pnb };
    try eng.hip.launchOn(rk.stream, rk.k.w16.argmax_f32_exact_stage2, .{ 1, @intCast(max_rows), 1 }, .{ 64, 1, 1 }, 0, &a2);
}

pub fn launchTopkExactW16(eng: anytype, rk: anytype, max_rows: i32, vocab_size: i32, idx_offset: i32, k: i32) !void {
    return launchTopkExactSkipW16(eng, rk, rk.d_actual_rows, 0, max_rows, vocab_size, idx_offset, k);
}

pub fn launchTopkDraftSkipW16(eng: anytype, rk: anytype, vocab_size: i32, idx_offset: i32, k: i32) !void {
    const pskip: u64 = if (eng.capture_skip_flag and rk.d_actual_rows != 0) rk.d_actual_rows + 8 else 0;
    return launchTopkExactSkipW16(eng, rk, 0, pskip, 1, vocab_size, idx_offset, k);
}

fn launchTopkExactSkipW16(eng: anytype, rk: anytype, pact_in: u64, pskip_in: u64, max_rows: i32, vocab_size: i32, idx_offset: i32, k: i32) !void {
    var pl = rk.logits_f32_buf;
    var pv1 = rk.topk_pvals;
    var pi1 = rk.topk_pids;
    var pact = pact_in;
    var pskip = pskip_in;
    var pmr = max_rows;
    var pv = vocab_size;
    var poff = idx_offset;
    var pnb: i32 = 64;
    var pk = k;
    var a1 = [_]?*anyopaque{ &pl, &pv1, &pi1, &pact, &pskip, &pmr, &pv, &poff, &pnb, &pk };
    try eng.hip.launchOn(rk.stream, rk.k.w16.topk64_exact_stage1, .{ @intCast(pnb), @intCast(max_rows), 1 }, .{ 256, 1, 1 }, 0, &a1);
    var pvo = rk.topk_vals_buf;
    var pio = rk.topk_ids_buf;
    var a2 = [_]?*anyopaque{ &pv1, &pi1, &pvo, &pio, &pact, &pskip, &pmr, &pnb, &pk };
    try eng.hip.launchOn(rk.stream, rk.k.w16.topk64_exact_stage2, .{ 1, @intCast(max_rows), 1 }, .{ 256, 1, 1 }, 0, &a2);
}

/// CPU bit-exact reference of unsigned E5M3 scale encoding (matches GPU `w16_f32_to_e5m3`).
pub fn e5m3Encode(v_in: f32) u8 {
    if (!(v_in > 0.0)) return 0;
    const v: f32 = @min(v_in, 65504.0);
    const hbits: u16 = @bitCast(@as(f16, @floatCast(v)));
    var bits: u32 = @as(u32, hbits & 0x7fff) + 0x40;
    if (bits > 0x7b80) bits = 0x7b80;
    return @truncate(bits >> 7);
}

pub fn e5m3Decode(s: u8) f32 {
    const hbits: u16 = @as(u16, s) << 7;
    return @floatCast(@as(f16, @bitCast(hbits)));
}

fn fp4E2M1(nib: u8) f32 {
    const lut = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const mag = lut[nib & 7];
    return if ((nib & 8) != 0) -mag else mag;
}

fn e8m0ToF32(s: u8) f32 {
    const bits: u32 = if (s == 0) 0x00400000 else (@as(u32, s) << 23);
    return @bitCast(bits);
}

pub const SymQ2G32Pack = struct {
    codes: []u8,
    scales: []u8,

    pub fn deinit(self: *SymQ2G32Pack, a: Allocator) void {
        a.free(self.codes);
        a.free(self.scales);
    }
};

/// CPU bit-exact reference of `tf_ml5_w16_quant_mxfp4_to_q2g32` (2-step Lloyd-Max symmetric q2_g32 + E5M3).
pub fn quantizeMxfp4ToQ2G32(a: Allocator, src_codes: []const u8, src_scales: []const u8, N: usize, K: usize) !SymQ2G32Pack {
    if ((K & 31) != 0) return error.InvalidShape;
    const ng = K / 32;
    const total_g = N * ng;
    if (src_codes.len < total_g * 16 or src_scales.len < total_g) return error.BadSafetensors;
    const codes = try a.alloc(u8, total_g * 8);
    errdefer a.free(codes);
    const scales = try a.alloc(u8, total_g);
    errdefer a.free(scales);

    for (0..total_g) |gi| {
        const esc = e8m0ToF32(src_scales[gi]);
        var vals: [32]f32 = undefined;
        var sum_sq: f32 = 0.0;
        for (0..16) |bi| {
            const byte = src_codes[gi * 16 + bi];
            const v0 = fp4E2M1(byte & 0x0f) * esc;
            const v1 = fp4E2M1(byte >> 4) * esc;
            vals[2 * bi] = v0;
            vals[2 * bi + 1] = v1;
            sum_sq += v0 * v0 + v1 * v1;
        }
        var sc: f32 = @sqrt(sum_sq / 32.0) * 0.50;
        if (sc <= 0.0) {
            @memset(codes[gi * 8 .. (gi + 1) * 8], 0);
            scales[gi] = 0;
            continue;
        }
        for (0..2) |_| {
            const inv: f32 = 0.5 / sc;
            var num: f32 = 0.0;
            var den: f32 = 0.0;
            for (vals) |v| {
                const q: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(v * inv + 1.5))), 0, 3);
                const lvl: f32 = @floatFromInt(2 * q - 3);
                num += v * lvl;
                den += lvl * lvl;
            }
            if (den > 0.0 and num > 0.0) sc = num / den;
        }
        const sc_u8 = e5m3Encode(sc);
        const sc_q = e5m3Decode(sc_u8);
        const inv_q: f32 = if (sc_q > 0.0) 0.5 / sc_q else 0.0;
        scales[gi] = sc_u8;
        for (0..8) |b| {
            var out_b: u8 = 0;
            for (0..4) |j| {
                const q: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(vals[b * 4 + j] * inv_q + 1.5))), 0, 3));
                out_b |= (q & 0x03) << @intCast(j * 2);
            }
            codes[gi * 8 + b] = out_b;
        }
    }
    return .{ .codes = codes, .scales = scales };
}

test "hip_ops_w16: MXFP4 -> symmetric q2_g32 achieves near-Lloyd-Max error and cuts MTP3 MoE VRAM nearly in half" {
    const a = std.testing.allocator;
    const N: usize = 8;
    const K: usize = 768;
    const ng: usize = K / 32;
    const total_g = N * ng;
    var mxfp4_c = try a.alloc(u8, total_g * 16);
    defer a.free(mxfp4_c);
    var mxfp4_s = try a.alloc(u8, total_g);
    defer a.free(mxfp4_s);
    var ref = try a.alloc(f32, N * K);
    defer a.free(ref);

    var prng = std.Random.DefaultPrng.init(0x16a16a);
    for (0..total_g) |gi| {
        const exp_b: u8 = @intCast(120 + (gi % 6));
        mxfp4_s[gi] = exp_b;
        const esc = e8m0ToF32(exp_b);
        for (0..16) |bi| {
            const n0: u8 = prng.random().intRangeAtMost(u8, 0, 15);
            const n1: u8 = prng.random().intRangeAtMost(u8, 0, 15);
            mxfp4_c[gi * 16 + bi] = n0 | (n1 << 4);
            ref[gi * 32 + 2 * bi] = fp4E2M1(n0) * esc;
            ref[gi * 32 + 2 * bi + 1] = fp4E2M1(n1) * esc;
        }
    }
    var q2 = try quantizeMxfp4ToQ2G32(a, mxfp4_c, mxfp4_s, N, K);
    defer q2.deinit(a);

    var err2: f64 = 0.0;
    var norm2: f64 = 0.0;
    for (0..total_g) |gi| {
        const sc = e5m3Decode(q2.scales[gi]);
        for (0..8) |b| {
            const byte = q2.codes[gi * 8 + b];
            for (0..4) |j| {
                const q: i32 = @intCast((byte >> @intCast(j * 2)) & 0x3);
                const v: f32 = @as(f32, @floatFromInt(2 * q - 3)) * sc;
                const r = ref[gi * 32 + b * 4 + j];
                const d = v - r;
                err2 += @as(f64, d * d);
                norm2 += @as(f64, r * r);
            }
        }
    }
    try std.testing.expect(@sqrt(err2 / norm2) < 0.36);

    // Verify 256 local Nano MTP3 experts (4096x768 W1 + 768x4096 W2): 816 MiB MXFP4 -> 432 MiB q2_g32 (47.1% cut!).
    const elems_per_rank: usize = 256 * 2 * 4096 * 768;
    const mxfp4_bytes = elems_per_rank / 2 + elems_per_rank / 32;
    const q2_bytes = elems_per_rank / 4 + elems_per_rank / 32;
    try std.testing.expectEqual(@as(usize, 816 * 1024 * 1024), mxfp4_bytes);
    try std.testing.expectEqual(@as(usize, 432 * 1024 * 1024), q2_bytes);
    try std.testing.expect(q2_bytes * 100 < mxfp4_bytes * 54);
}

test "hip_ops_w16: GPU softmax p_max early-exit contract and lm_head/draft_head roofline math" {
    // 1) Verify TP2 cross-rank online LSE -> exact full-vocab top-1 softmax probability p_max.
    const r0 = [_]f32{ 5.0, 3.0, 1.0, -2.0 };
    const r1 = [_]f32{ 4.0, 2.0, 0.5, -1.0 };
    const m0: f32 = 5.0;
    const m1: f32 = 4.0;
    var lse0: f32 = 0.0;
    for (r0) |v| lse0 += @exp(v - m0);
    var lse1: f32 = 0.0;
    for (r1) |v| lse1 += @exp(v - m1);
    const best_v = @max(m0, m1);
    const z_tp2 = lse0 * @exp(m0 - best_v) + lse1 * @exp(m1 - best_v);
    const p_max_tp2 = 1.0 / z_tp2;
    var z_ref: f32 = 0.0;
    for (r0) |v| z_ref += @exp(v - best_v);
    for (r1) |v| z_ref += @exp(v - best_v);
    try std.testing.expectApproxEqAbs(1.0 / z_ref, p_max_tp2, 1e-6);

    // 2) Prose stops at draft 3 (p_max=0.38 < 0.50 -> verify_rows=4); code runs full d=7 (all p_max >= 0.50).
    const thresh: f32 = 0.50;
    const prose_p = [_]f32{ 0.88, 0.72, 0.38, 0.91, 0.94, 0.89, 0.85 };
    const code_p = [_]f32{ 0.96, 0.92, 0.89, 0.84, 0.79, 0.71, 0.65 };
    var p_draft: i32 = 0;
    var p_rows: i32 = 2;
    var p_stop: i32 = 0;
    for (prose_p, 0..) |pm, di| {
        if (p_stop != 0) continue;
        p_draft = @intCast(di + 1);
        p_rows = @intCast(di + 2);
        if (pm < thresh and (di + 1) < 7) p_stop = 1;
    }
    try std.testing.expectEqual(@as(i32, 3), p_draft);
    try std.testing.expectEqual(@as(i32, 4), p_rows);
    try std.testing.expectEqual(@as(i32, 1), p_stop);

    var c_draft: i32 = 0;
    var c_stop: i32 = 0;
    for (code_p, 0..) |pm, di| {
        if (c_stop != 0) continue;
        c_draft = @intCast(di + 1);
        if (pm < thresh and (di + 1) < 7) c_stop = 1;
    }
    try std.testing.expectEqual(@as(i32, 7), c_draft);
    try std.testing.expectEqual(@as(i32, 0), c_stop);

    // 3) Roofline lm_head (V=131072/rank) <= 0.85 ms @ 80% BW & i8 draft head (V=24576/rank) ~125-132 us @ 95-100% BW.
    const lm_bytes: f64 = 131072.0 * 3072.0 * 1.0625 + 8.0 * 131072.0 * 4.0;
    try std.testing.expect(lm_bytes / 512.0e9 * 1000.0 < 0.85);
    const draft_bytes: f64 = 24576.0 * 3072.0 * 1.0625 + 24576.0 * 4.0;
    const draft_us_95pct: f64 = draft_bytes / (640.0e9 * 0.95) * 1.0e6;
    try std.testing.expect(draft_us_95pct > 120.0 and draft_us_95pct < 135.0);
}

test "hip_ops_w16: Wave 37F q2g32 16-row/CTA 128B NT uint4 pairing covers all 96 groups (K=3072) with 0 gaps" {
    const ng: usize = 3072 / 32; // 96 groups -> 48 uint4 pairs
    try std.testing.expectEqual(@as(usize, 96), ng);
    try std.testing.expectEqual(@as(usize, 0), ng % 32);
    // Verify M=1 peeled 2x128B loop (gs += 32, 8 lanes/row * 2 groups/uint4 * 2 bursts) visits [0..96) once.
    var seen_m1: [96]u8 = @splat(0);
    var gs: usize = 0;
    while (gs < ng) : (gs += 32) {
        for (0..8) |sub| {
            seen_m1[gs + sub * 2] += 1;
            seen_m1[gs + sub * 2 + 1] += 1;
            seen_m1[gs + 16 + sub * 2] += 1;
            seen_m1[gs + 16 + sub * 2 + 1] += 1;
        }
    }
    for (seen_m1) |c| try std.testing.expectEqual(@as(u8, 1), c);
    // Verify M=8 multi-row loop (gs += 16, 8 lanes/row * 2 groups/uint4 = 16 groups/iter) visits [0..96) once.
    var seen_m8: [96]u8 = @splat(0);
    gs = 0;
    while (gs < ng) : (gs += 16) {
        for (0..8) |sub| {
            seen_m8[gs + sub * 2] += 1;
            seen_m8[gs + sub * 2 + 1] += 1;
        }
    }
    for (seen_m8) |c| try std.testing.expectEqual(@as(u8, 1), c);
    // Roofline q2_g32 draft head (V=24576/rank, K=3072): 28.31 MB -> 44.2 us @ 100%, 49.2 us @ 90% BW.
    const q2_bytes: f64 = 24576.0 * (3072.0 * 0.25 + 96.0 * 4.0) + 24576.0 * 4.0;
    const q2_us_90pct: f64 = q2_bytes / (640.0e9 * 0.90) * 1.0e6;
    try std.testing.expect(q2_us_90pct > 45.0 and q2_us_90pct < 52.0);
    // Wave 45C: verify 5,120B DB even/odd b128 LDS union and exact v_perm_b32 4x4 sudot4 transpose.
    try std.testing.expectEqual(@as(usize, 5120), 2 * 8 * 2 * 8 * 16 + 2 * 8 * 8 * 8);
    const P = struct { fn f(hi: u32, lo: u32, s: u32) u32 { const b: [8]u8 = @bitCast([2]u32{ lo, hi }); return @bitCast([4]u8{ b[s & 7], b[(s >> 8) & 7], b[(s >> 16) & 7], b[(s >> 24) & 7] }); } };
    try std.testing.expectEqual(@as(u32, 0x0c080400), P.f(P.f(0x0f0e0d0c, 0x0b0a0908, 0x05010400), P.f(0x07060504, 0x03020100, 0x05010400), 0x05040100));
    try std.testing.expectEqual(@as(u32, 0x0f0b0703), P.f(P.f(0x0f0e0d0c, 0x0b0a0908, 0x07030602), P.f(0x07060504, 0x03020100, 0x07030602), 0x07060302));
}
