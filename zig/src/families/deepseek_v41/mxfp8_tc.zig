//! Blackwell sm_100/sm_120/sm_121 native MXFP8+UE8M0 weight layout validator, tile planner, and bit-exact oracle.
const std = @import("std");

pub const block_k: usize = 32;
pub const mma_m: usize = 16;
pub const mma_n: usize = 8;
pub const mma_k: usize = 32;
pub const align_bytes: usize = 128;
pub const e8m0_bias: i32 = 127;
pub const e8m0_nan: u8 = 0xff;
pub const e4m3_mag_nan: u8 = 0x7f;
pub const bf16_exact_min_scale: u8 = 73;
pub const bf16_exact_max_scale: u8 = 179;

pub const Error = error{
    UnsupportedArchitecture,
    InvalidRole,
    InvalidShape,
    MisalignedShape,
    Overflow,
    PayloadLengthMismatch,
    NonFiniteWeightCode,
    NonFiniteScale,
    ScaleOutOfBf16ExactDomain,
    NonFiniteAccumulation,
    NonFiniteActivation,
    SharedMemoryExceeded,
    InvalidSplitK,
    InvalidRouting,
    OutOfMemory,
};

pub const TargetArch = enum(u32) {
    sm100 = 100,
    sm120 = 120,
    sm121 = 121,

    pub fn fromSm(sm: u32) Error!TargetArch {
        return switch (sm) {
            100 => .sm100,
            120 => .sm120,
            121 => .sm121,
            else => error.UnsupportedArchitecture,
        };
    }

    pub fn defaultSmemOptIn(self: TargetArch) u32 {
        return switch (self) {
            .sm100 => 227_328,
            .sm120, .sm121 => 101_376,
        };
    }
};

pub const WeightRole = enum {
    dense_proj,
    routed_expert_gate_up,
    routed_expert_down,
    shared_expert,
};

pub const TileClass = enum { decode, mid, prompt };

/// Mirrors Mxfp8TcProj in zig/kernels/cuda/deepseek_v41/mxfp8_tc_proj.cu.
pub const ProjParams = extern struct {
    a_codes: u64,
    a_scales: u64,
    w_codes: u64,
    w_scales: u64,
    out: u64,
    part: u64 = 0,
    out_ld: i64,
    expert_stride_w: i64 = 0,
    expert_stride_s: i64 = 0,
    m: i32,
    n: i32,
    k: i32,
    split_k: i32 = 1,
    expert_id: i32 = 0,
    out_f32: i32 = 0,
};

/// Mirrors Mxfp8TcCombine in zig/kernels/cuda/deepseek_v41/mxfp8_tc_proj.cu.
pub const CombineParams = extern struct {
    part: u64,
    out: u64,
    out_ld: i64,
    m: i32,
    n: i32,
    split_k: i32,
    out_f32: i32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(ProjParams) == 96);
    std.debug.assert(@sizeOf(CombineParams) == 40);
}

/// Validated native MXFP8+UE8M0 weight layout: 1B code + 1B UE8M0 scale per 32 K-elements, zero BF16 expansion.
pub const Layout = struct {
    role: WeightRole,
    experts: usize,
    n: usize,
    k: usize,
    k_blocks: usize,
    expert_data_bytes: usize,
    expert_scale_bytes: usize,
    data_bytes: usize,
    scale_bytes: usize,
    total_bytes: usize,
    bf16_expanded_bytes: usize,

    pub fn validate(role: WeightRole, experts: usize, n: usize, k: usize) Error!Layout {
        if (experts == 0 or n == 0 or k == 0) return error.InvalidShape;
        if ((role == .dense_proj or role == .shared_expert) and experts != 1) return error.InvalidRole;
        if (k % block_k != 0 or n % 32 != 0) return error.MisalignedShape;

        const k_blocks = k / block_k;
        const expert_data = std.math.mul(usize, n, k) catch return error.Overflow;
        const expert_scale = std.math.mul(usize, n, k_blocks) catch return error.Overflow;
        const data_bytes = std.math.mul(usize, experts, expert_data) catch return error.Overflow;
        const scale_bytes = std.math.mul(usize, experts, expert_scale) catch return error.Overflow;
        const aligned_data = alignUp(data_bytes, align_bytes) orelse return error.Overflow;
        const aligned_scale = alignUp(scale_bytes, align_bytes) orelse return error.Overflow;
        const total_bytes = std.math.add(usize, aligned_data, aligned_scale) catch return error.Overflow;
        const bf16_bytes = std.math.mul(usize, data_bytes, 2) catch return error.Overflow;

        return .{
            .role = role,
            .experts = experts,
            .n = n,
            .k = k,
            .k_blocks = k_blocks,
            .expert_data_bytes = expert_data,
            .expert_scale_bytes = expert_scale,
            .data_bytes = data_bytes,
            .scale_bytes = scale_bytes,
            .total_bytes = total_bytes,
            .bf16_expanded_bytes = bf16_bytes,
        };
    }

    pub fn validatePayload(self: Layout, codes: []const u8, scales: []const u8) Error!void {
        if (codes.len != self.data_bytes or scales.len != self.scale_bytes) return error.PayloadLengthMismatch;
        for (codes) |c| if ((c & e4m3_mag_nan) == e4m3_mag_nan) return error.NonFiniteWeightCode;
        for (scales) |s| try validateBf16ExactScale(s);
    }
};

/// Enforces UE8M0 scales [73..179] so E4M3*scale stays normal BF16 and pair products stay finite normal F32.
pub fn validateBf16ExactScale(scale_byte: u8) Error!void {
    if (scale_byte == e8m0_nan) return error.NonFiniteScale;
    if (scale_byte < bf16_exact_min_scale or scale_byte > bf16_exact_max_scale) return error.ScaleOutOfBf16ExactDomain;
}

fn alignUp(n: usize, alignment: usize) ?usize {
    const mask = alignment - 1;
    const sum = std.math.add(usize, n, mask) catch return null;
    return sum & ~mask;
}

/// Deterministic tile and split-K launch plan; split_k depends strictly on weight shape (n, k), never on batch row m.
pub const TilePlan = struct {
    arch: TargetArch,
    class: TileClass,
    role: WeightRole,
    m: usize,
    n: usize,
    k: usize,
    k_blocks: usize,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    warps: u32,
    threads: u32,
    stages: u32,
    smem_bytes: u32,
    split_k: u32,
    grid_m: u32,
    grid_n: u32,
    total_ctas: u32,
    symbol: []const u8,
};

pub fn chooseSplitK(n: usize, k_blocks: usize) u32 {
    const want: u32 = if (k_blocks >= 128 and n <= 2048) 8 else if (k_blocks >= 64 and n <= 4096) 4 else if (k_blocks >= 32) 2 else 1;
    var s = want;
    while (s > 1) : (s >>= 1) {
        if (k_blocks % s == 0) return s;
    }
    return 1;
}

pub fn planTile(arch: TargetArch, layout: Layout, m: usize, max_smem_optin: u32) Error!TilePlan {
    if (m == 0) return error.InvalidShape;
    const class: TileClass = if (m <= 16) .decode else if (m <= 64) .mid else .prompt;
    const is_expert = layout.role == .routed_expert_gate_up or layout.role == .routed_expert_down;

    const geom: struct { tm: u32, tn: u32, tk: u32, warps: u32, stages: u32, sym: []const u8 } = if (is_expert and class == .decode)
        .{ .tm = 16, .tn = 64, .tk = 128, .warps = 4, .stages = 4, .sym = "tf_dsv41_mxfp8_tc_expert_proj" }
    else switch (class) {
        .decode => .{ .tm = 16, .tn = 64, .tk = 128, .warps = 2, .stages = 4, .sym = "tf_dsv41_mxfp8_tc_decode" },
        .mid => .{ .tm = 64, .tn = 64, .tk = 64, .warps = 4, .stages = 4, .sym = "tf_dsv41_mxfp8_tc_mid" },
        .prompt => .{ .tm = 128, .tn = 128, .tk = 64, .warps = 8, .stages = 4, .sym = "tf_dsv41_mxfp8_tc_prompt" },
    };

    const steps = geom.tk / @as(u32, block_k);
    const data_stage = (geom.tm + geom.tn) * geom.tk;
    const raw_scale_stage = (geom.tm + geom.tn) * steps;
    const scale_stage = (raw_scale_stage + 127) & ~@as(u32, 127);
    const smem_bytes = geom.stages * (data_stage + scale_stage);
    if (smem_bytes > max_smem_optin) return error.SharedMemoryExceeded;

    const split_k = chooseSplitK(layout.n, layout.k_blocks);
    const gm_usize = std.math.divCeil(usize, m, geom.tm) catch return error.Overflow;
    const gn_usize = std.math.divCeil(usize, layout.n, geom.tn) catch return error.Overflow;
    const grid_m = std.math.cast(u32, gm_usize) orelse return error.Overflow;
    const grid_n = std.math.cast(u32, gn_usize) orelse return error.Overflow;
    const mn_ctas = std.math.mul(u32, grid_m, grid_n) catch return error.Overflow;
    const total_ctas = std.math.mul(u32, mn_ctas, split_k) catch return error.Overflow;

    return .{
        .arch = arch,
        .class = class,
        .role = layout.role,
        .m = m,
        .n = layout.n,
        .k = layout.k,
        .k_blocks = layout.k_blocks,
        .tile_m = geom.tm,
        .tile_n = geom.tn,
        .tile_k = geom.tk,
        .warps = geom.warps,
        .threads = geom.warps * 32,
        .stages = geom.stages,
        .smem_bytes = smem_bytes,
        .split_k = split_k,
        .grid_m = grid_m,
        .grid_n = grid_n,
        .total_ctas = total_ctas,
        .symbol = geom.sym,
    };
}

/// Exact OCP E4M3FN byte to FP32; rejects NaN codes 0x7f and 0xff fail-closed.
pub fn decodeE4m3(code: u8) Error!f32 {
    const mag: u32 = code & 0x7f;
    if (mag == e4m3_mag_nan) return error.NonFiniteWeightCode;
    const exp: u32 = mag >> 3;
    const mant: u32 = mag & 0x7;
    const val: f32 = if (exp == 0)
        @as(f32, @floatFromInt(mant)) * 0.001953125
    else
        @bitCast(((exp + 120) << 23) | (mant << 20));
    return if ((code & 0x80) != 0) -val else val;
}

/// Exact OCP UE8M0 scale byte to FP32 power of two; rejects NaN sentinel 0xff fail-closed.
pub fn decodeUe8m0(scale: u8) Error!f32 {
    if (scale == e8m0_nan) return error.NonFiniteScale;
    if (scale == 0) return @bitCast(@as(u32, 0x0040_0000));
    return @bitCast(@as(u32, scale) << 23);
}

/// IEEE-754 round-to-nearest-even FP32 to BF16 conversion matching CUDA __float2bfloat16_rn.
pub fn floatToBf16Rn(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @intCast((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7fff + lsb);
    return @intCast(rounded >> 16);
}

pub fn bf16ToFloat(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// Quantize one 32-element activation block to E4M3FN + UE8M0 and its BF16 round-trip (mirrors actq32).
pub fn quantizeActBlock32(x: *const [block_k]f32, codes: *[block_k]u8, scale: *u8, rt_bf16: *[block_k]u16) Error!void {
    var amax: f32 = 0.0;
    for (x) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteActivation;
        amax = @max(amax, @abs(v));
    }
    const p: f32 = @max(amax, 1e-4) * (1.0 / 448.0);
    const pb: u32 = @bitCast(p);
    const raw_exp: i32 = @as(i32, @intCast((pb >> 23) & 0xff)) - e8m0_bias + @as(i32, if ((pb & 0x7f_ffff) != 0) 1 else 0);
    const clamped_exp: i32 = std.math.clamp(raw_exp, -126, 127);
    const scale_byte: u8 = @intCast(clamped_exp + e8m0_bias);
    scale.* = scale_byte;
    const inv_scale: f32 = @bitCast(@as(u32, @intCast(-clamped_exp + e8m0_bias)) << 23);
    const fwd_scale: f32 = try decodeUe8m0(scale_byte);

    for (x, 0..) |v, i| {
        const q = @min(@abs(v) * inv_scale, 448.0);
        const c = encodeE4m3Mag(q);
        const sign: u8 = if (std.math.signbit(v)) 0x80 else 0;
        codes[i] = c | sign;
        const mag_f = try decodeE4m3(c);
        const signed_f = if (sign != 0) -mag_f * fwd_scale else mag_f * fwd_scale;
        rt_bf16[i] = floatToBf16Rn(signed_f);
    }
}

fn encodeE4m3Mag(q: f32) u8 {
    if (q < 0.015625) {
        const rounded: u32 = @intFromFloat(roundToNearestEven(q * 512.0));
        return @intCast(@min(rounded, 8));
    }
    const b: u32 = @bitCast(q);
    const e: i32 = @as(i32, @intCast((b >> 23) & 0xff)) - 127;
    const m: f32 = @bitCast((b & 0x7f_ffff) | 0x3f80_0000);
    const frac_steps = (m - 1.0) * 8.0;
    const frac_int: i32 = @intFromFloat(roundToNearestEven(frac_steps));
    const combined = (e + 7) * 8 + frac_int;
    return @intCast(@min(@max(combined, 0), 126));
}

fn roundToNearestEven(x: f32) f32 {
    const fl = @floor(x);
    const diff = x - fl;
    if (diff > 0.5) return fl + 1.0;
    if (diff < 0.5) return fl;
    const fl_int: i64 = @intFromFloat(fl);
    return if ((fl_int & 1) == 0) fl else fl + 1.0;
}

/// Dequantize a validated MXFP8+UE8M0 weight tensor into BF16 (reference baseline only; native path never expands).
pub fn dequantWeightToBf16(layout: Layout, codes: []const u8, scales: []const u8, out_bf16: []u16) Error!void {
    try layout.validatePayload(codes, scales);
    if (out_bf16.len != layout.data_bytes) return error.PayloadLengthMismatch;
    for (0..layout.experts) |e| {
        const e_w_off = e * layout.expert_data_bytes;
        const e_s_off = e * layout.expert_scale_bytes;
        for (0..layout.n) |col| {
            const row_w = e_w_off + col * layout.k;
            const row_s = e_s_off + col * layout.k_blocks;
            for (0..layout.k_blocks) |kg| {
                const sw = try decodeUe8m0(scales[row_s + kg]);
                const base = row_w + kg * block_k;
                for (0..block_k) |j| {
                    const w = try decodeE4m3(codes[base + j]);
                    out_bf16[base + j] = floatToBf16Rn(w * sw);
                }
            }
        }
    }
}

fn treeCombine(slices: [8]f32, split_k: u32) Error!f32 {
    var v = slices;
    switch (split_k) {
        1 => return v[0],
        2 => return v[0] + v[1],
        4 => {
            v[0] = v[0] + v[1];
            v[1] = v[2] + v[3];
            return v[0] + v[1];
        },
        8 => {
            for (0..4) |i| v[i] = v[2 * i] + v[2 * i + 1];
            for (0..2) |i| v[i] = v[2 * i] + v[2 * i + 1];
            return v[0] + v[1];
        },
        else => return error.InvalidSplitK,
    }
}

/// Native Blackwell MXFP8+UE8M0 TC matmul host simulator: 1B codes + UE8M0 scales, zero BF16 weight expansion.
pub fn simulateNativeTcMatmul(
    plan: TilePlan,
    a_codes: []const u8,
    a_scales: []const u8,
    w_codes: []const u8,
    w_scales: []const u8,
    out_f32: []f32,
    out_bf16: []u16,
) Error!void {
    if (a_codes.len != plan.m * plan.k or a_scales.len != plan.m * plan.k_blocks) return error.PayloadLengthMismatch;
    if (w_codes.len != plan.n * plan.k or w_scales.len != plan.n * plan.k_blocks) return error.PayloadLengthMismatch;
    if (out_f32.len != plan.m * plan.n or out_bf16.len != plan.m * plan.n) return error.PayloadLengthMismatch;
    if (plan.split_k != 1 and plan.split_k != 2 and plan.split_k != 4 and plan.split_k != 8) return error.InvalidSplitK;

    for (0..plan.m) |row| {
        for (0..plan.n) |col| {
            var partials: [8]f32 = @splat(0.0);
            for (0..plan.split_k) |slice| {
                const g0 = (slice * plan.k_blocks) / plan.split_k;
                const g1 = ((slice + 1) * plan.k_blocks) / plan.split_k;
                var acc: f32 = 0.0;
                for (g0..g1) |kg| {
                    const sa_byte = a_scales[row * plan.k_blocks + kg];
                    const sw_byte = w_scales[col * plan.k_blocks + kg];
                    try validateBf16ExactScale(sa_byte);
                    try validateBf16ExactScale(sw_byte);
                    const sa = try decodeUe8m0(sa_byte);
                    const sw = try decodeUe8m0(sw_byte);
                    const scale_prod = sa * sw;
                    const a_off = row * plan.k + kg * block_k;
                    const w_off = col * plan.k + kg * block_k;
                    var blk_sum: f32 = 0.0;
                    for (0..block_k) |j| {
                        const av = try decodeE4m3(a_codes[a_off + j]);
                        const wv = try decodeE4m3(w_codes[w_off + j]);
                        blk_sum += av * wv;
                    }
                    if (blk_sum != 0.0) acc += blk_sum * scale_prod;
                    if (!std.math.isFinite(acc)) return error.NonFiniteAccumulation;
                }
                partials[slice] = acc;
            }
            const total = try treeCombine(partials, plan.split_k);
            if (!std.math.isFinite(total)) return error.NonFiniteAccumulation;
            out_f32[row * plan.n + col] = total;
            out_bf16[row * plan.n + col] = floatToBf16Rn(total);
        }
    }
}

/// BF16-dequantized reference matmul following the exact same K-block and split-K binary tree schedule.
pub fn referenceBf16DequantMatmul(
    plan: TilePlan,
    a_bf16: []const u16,
    w_bf16: []const u16,
    out_f32: []f32,
    out_bf16: []u16,
) Error!void {
    if (a_bf16.len != plan.m * plan.k or w_bf16.len != plan.n * plan.k) return error.PayloadLengthMismatch;
    if (out_f32.len != plan.m * plan.n or out_bf16.len != plan.m * plan.n) return error.PayloadLengthMismatch;
    if (plan.split_k != 1 and plan.split_k != 2 and plan.split_k != 4 and plan.split_k != 8) return error.InvalidSplitK;

    for (0..plan.m) |row| {
        for (0..plan.n) |col| {
            var partials: [8]f32 = @splat(0.0);
            for (0..plan.split_k) |slice| {
                const g0 = (slice * plan.k_blocks) / plan.split_k;
                const g1 = ((slice + 1) * plan.k_blocks) / plan.split_k;
                var acc: f32 = 0.0;
                for (g0..g1) |kg| {
                    const a_off = row * plan.k + kg * block_k;
                    const w_off = col * plan.k + kg * block_k;
                    var blk_sum: f32 = 0.0;
                    for (0..block_k) |j| {
                        blk_sum += bf16ToFloat(a_bf16[a_off + j]) * bf16ToFloat(w_bf16[w_off + j]);
                    }
                    acc += blk_sum;
                    if (!std.math.isFinite(acc)) return error.NonFiniteAccumulation;
                }
                partials[slice] = acc;
            }
            const total = try treeCombine(partials, plan.split_k);
            if (!std.math.isFinite(total)) return error.NonFiniteAccumulation;
            out_f32[row * plan.n + col] = total;
            out_bf16[row * plan.n + col] = floatToBf16Rn(total);
        }
    }
}

/// Routed MoE native MXFP8+UE8M0 projection over E experts without BF16 weight expansion, deterministic top-k combine.
pub fn simulateNativeExpertMoE(
    gpa: std.mem.Allocator,
    layout: Layout,
    plan: TilePlan,
    topk: usize,
    route_ids: []const u32,
    route_weights: []const f32,
    a_codes: []const u8,
    a_scales: []const u8,
    w_codes: []const u8,
    w_scales: []const u8,
    out_f32: []f32,
    out_bf16: []u16,
) Error!void {
    try layout.validatePayload(w_codes, w_scales);
    if (topk == 0 or route_ids.len != plan.m * topk or route_weights.len != plan.m * topk) return error.InvalidRouting;
    if (out_f32.len != plan.m * plan.n or out_bf16.len != plan.m * plan.n) return error.PayloadLengthMismatch;

    const row_f32 = gpa.alloc(f32, plan.n) catch return error.OutOfMemory;
    defer gpa.free(row_f32);
    const row_bf16 = gpa.alloc(u16, plan.n) catch return error.OutOfMemory;
    defer gpa.free(row_bf16);

    var one_row_plan = plan;
    one_row_plan.m = 1;

    for (0..plan.m) |row| {
        const dst_f32 = out_f32[row * plan.n ..][0..plan.n];
        const dst_bf16 = out_bf16[row * plan.n ..][0..plan.n];
        @memset(dst_f32, 0.0);
        const a_c = a_codes[row * plan.k ..][0..plan.k];
        const a_s = a_scales[row * plan.k_blocks ..][0..plan.k_blocks];
        for (0..topk) |slot| {
            const eid = route_ids[row * topk + slot];
            const wt = route_weights[row * topk + slot];
            if (eid >= layout.experts or !std.math.isFinite(wt)) return error.InvalidRouting;
            const ew_c = w_codes[eid * layout.expert_data_bytes ..][0..layout.expert_data_bytes];
            const ew_s = w_scales[eid * layout.expert_scale_bytes ..][0..layout.expert_scale_bytes];
            try simulateNativeTcMatmul(one_row_plan, a_c, a_s, ew_c, ew_s, row_f32, row_bf16);
            for (0..plan.n) |col| dst_f32[col] += bf16ToFloat(row_bf16[col]) * wt;
        }
        for (0..plan.n) |col| dst_bf16[col] = floatToBf16Rn(dst_f32[col]);
    }
}

/// BF16-dequantized routed MoE reference matching simulateNativeExpertMoE bit-for-bit.
pub fn referenceBf16DequantExpertMoE(
    gpa: std.mem.Allocator,
    layout: Layout,
    plan: TilePlan,
    topk: usize,
    route_ids: []const u32,
    route_weights: []const f32,
    a_bf16: []const u16,
    w_bf16: []const u16,
    out_f32: []f32,
    out_bf16: []u16,
) Error!void {
    if (topk == 0 or route_ids.len != plan.m * topk or route_weights.len != plan.m * topk) return error.InvalidRouting;
    if (out_f32.len != plan.m * plan.n or out_bf16.len != plan.m * plan.n) return error.PayloadLengthMismatch;

    const row_f32 = gpa.alloc(f32, plan.n) catch return error.OutOfMemory;
    defer gpa.free(row_f32);
    const row_bf16 = gpa.alloc(u16, plan.n) catch return error.OutOfMemory;
    defer gpa.free(row_bf16);

    var one_row_plan = plan;
    one_row_plan.m = 1;

    for (0..plan.m) |row| {
        const dst_f32 = out_f32[row * plan.n ..][0..plan.n];
        const dst_bf16 = out_bf16[row * plan.n ..][0..plan.n];
        @memset(dst_f32, 0.0);
        const a_row = a_bf16[row * plan.k ..][0..plan.k];
        for (0..topk) |slot| {
            const eid = route_ids[row * topk + slot];
            const wt = route_weights[row * topk + slot];
            if (eid >= layout.experts or !std.math.isFinite(wt)) return error.InvalidRouting;
            const ew = w_bf16[eid * layout.expert_data_bytes ..][0..layout.expert_data_bytes];
            try referenceBf16DequantMatmul(one_row_plan, a_row, ew, row_f32, row_bf16);
            for (0..plan.n) |col| dst_f32[col] += bf16ToFloat(row_bf16[col]) * wt;
        }
        for (0..plan.n) |col| dst_bf16[col] = floatToBf16Rn(dst_f32[col]);
    }
}
