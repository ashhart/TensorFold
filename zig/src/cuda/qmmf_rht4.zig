//! Fused online Block-64 RHT + NVFP4 (E2M1 + E4M3 gs=16 + per-row FP32 scale) decode & verify dispatch (qmmf_rht4.cuh).
//! Keeps qmmf.zig <= 600 lines and allocates zero resources unless TF_THOR_DENSE_RHT4=1 or TF_THOR_HC_RHT4=1.
const std = @import("std");
const q = @import("qmmf.zig");
const launch_ = @import("launch.zig");
const Stream = @import("stream.zig").Stream;
const Driver = @import("driver.zig").Driver;
const Function = @import("module.zig").Function;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;

/// L2-resident transformed activation scratch (512 rows x 8192 cols bf16 = 8 MiB; larger M chunks cleanly).
pub const max_x_rot_bytes: usize = 512 * 8192 * 2;

pub const xform_symbol: [:0]const u8 = "tf_rht4_xform_x";

const variant_names = [15][:0]const u8{
    "16", "16c", "16f", "16_half", "16c_half", "16f_half",
    "32", "32c", "32f", "48",      "48c",      "48f",
    "64", "64c", "64f",
};

fn variantSmem(vi: usize) u32 {
    return switch (vi) {
        0, 1, 2 => q.sharedBytes(.rht4, 16),
        3, 4, 5 => q.halfShared(.rht4),
        6, 7, 8 => q.sharedBytes(.rht4, 32),
        9, 10, 11 => q.sharedBytes(.rht4, 48),
        else => q.sharedBytes(.rht4, 64),
    };
}

pub fn entrySymbol(comptime out: q.Out, comptime vi: usize) [:0]const u8 {
    const sfx = if (out == .f32) "f32" else "bf16";
    return "tf_qmmf_rht4_" ++ variant_names[vi] ++ "_" ++ sfx;
}

pub const shared_symbols = [5][:0]const u8{
    "tf_qmmf_shared_rht4_16_half", "tf_qmmf_shared_rht4_16", "tf_qmmf_shared_rht4_32", "tf_qmmf_shared_rht4_48", "tf_qmmf_shared_rht4_64",
};

pub const pair_symbols = [4][:0]const u8{
    "tf_qmmf_rht4_pair_16", "tf_qmmf_rht4_pair_32", "tf_qmmf_rht4_pair_48", "tf_qmmf_rht4_pair_64",
};

pub const bm128_variant_names = [3][:0]const u8{ "128", "128c", "128f" };
pub const shared_bm128_symbol: [:0]const u8 = "tf_qmmf_shared_rht4_128";
pub const pair_bm128_symbol: [:0]const u8 = "tf_qmmf_rht4_pair_128";

pub const bm128x32_variant_names = [3][:0]const u8{ "128x32", "128x32c", "128x32f" };
pub const shared_bm128x32_symbol: [:0]const u8 = "tf_qmmf_shared_rht4_128x32";
pub const pair_bm128x32_symbol: [:0]const u8 = "tf_qmmf_rht4_pair_128x32";

pub fn bm128EntrySymbol(comptime out: q.Out, comptime ci: usize) [:0]const u8 {
    const sfx = if (out == .f32) "f32" else "bf16";
    return "tf_qmmf_rht4_" ++ bm128_variant_names[ci] ++ "_" ++ sfx;
}

pub fn bm128x32EntrySymbol(comptime out: q.Out, comptime ci: usize) [:0]const u8 {
    const sfx = if (out == .f32) "f32" else "bf16";
    return "tf_qmmf_rht4_" ++ bm128x32_variant_names[ci] ++ "_" ++ sfx;
}

pub const Bm128 = struct {
    fns: [2][3]Function, // [Out][plain, cluster, fused]
    shared_down: Function,
    pair: Function,
};

pub const Set = struct {
    xform: Function,
    fns: [2][15]Function,
    shared_down: [5]Function,
    pair: [4]Function,
    bm128: ?Bm128 = null,
    bm128x32: ?Bm128 = null,
    x_rot: DeviceBuffer,

    pub fn deinit(self: *Set) void {
        self.x_rot.free();
    }
};

fn flagOn(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const s = std.mem.span(raw);
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

pub fn requested() bool {
    return flagOn("TF_THOR_DENSE_RHT4") or flagOn("TF_THOR_HC_RHT4") or flagOn("TF_THOR_DENSE_ALL_NVFP4") or flagOn("TF_THOR_V12_DENSE");
}

/// Thor-optimal split-K slices for RHT-NVFP4 (shape-only -> 100% row-independent Plain === MTP === DFlash2):
/// out_proj (2048x4096) uses SK=4 (128 CTAs = 6.4 waves, 23.9 us); hc_down (260x8192) keeps SK=8 (40 CTAs = 2.0 waves, 12.7 us).
pub fn slices(w: q.Weight) u32 {
    if (w.sk != 0) return w.sk;
    const base = q.splitK(w.n, w.k);
    return if (base == 8 and w.n >= 2048) 4 else base;
}

fn bucket48(m: usize) u32 {
    return if (m <= 16) 16 else if (m <= 32) 32 else if (m <= 48) 48 else 64;
}

/// V16.4 row tile selector: uses BM=128 weight-reuse tile for M > 64 when TF_THOR_V164_QMMF_BM128=1, else exact V16.3 bucket48.
pub fn bucketFor(m: usize, has_bm128: bool) u32 {
    if (has_bm128 and m > 64) return 128;
    return bucket48(m);
}

fn loadBm128(l: *const q.Lane) ?Bm128 {
    if (!q.bm128Enabled()) return null;
    const sm = q.sharedBytes(.rht4, 128);
    var fns: [2][3]Function = undefined;
    inline for (.{ q.Out.bf16, q.Out.f32 }, 0..) |out, oi| {
        inline for (0..3) |ci| {
            const f = l.mod.function(bm128EntrySymbol(out, ci)) catch return null;
            f.allowDynamicShared(sm) catch return null;
            fns[oi][ci] = f;
        }
    }
    const shared_down = l.mod.function(shared_bm128_symbol) catch return null;
    shared_down.allowDynamicShared(sm) catch return null;
    const pair = l.mod.function(pair_bm128_symbol) catch return null;
    pair.allowDynamicShared(sm) catch return null;
    return .{ .fns = fns, .shared_down = shared_down, .pair = pair };
}

fn loadBm128x32(l: *const q.Lane) ?Bm128 {
    if (!q.qmmf2CtaEnabled()) return null;
    const sm = q.sharedBytes2Cta(.rht4);
    var fns: [2][3]Function = undefined;
    inline for (.{ q.Out.bf16, q.Out.f32 }, 0..) |out, oi| {
        inline for (0..3) |ci| {
            const f = l.mod.function(bm128x32EntrySymbol(out, ci)) catch return null;
            f.allowDynamicShared(sm) catch return null;
            fns[oi][ci] = f;
        }
    }
    const shared_down = l.mod.function(shared_bm128x32_symbol) catch return null;
    shared_down.allowDynamicShared(sm) catch return null;
    const pair = l.mod.function(pair_bm128x32_symbol) catch return null;
    pair.allowDynamicShared(sm) catch return null;
    return .{ .fns = fns, .shared_down = shared_down, .pair = pair };
}

/// Load RHT-NVFP4 kernels and allocate L2-resident x_rot scratch only when opt-in RHT4 env flags are enabled.
pub fn apply(l: *q.Lane, d: *const Driver) void {
    if (!requested()) return;
    l.rht4 = load(l, d) catch null;
}

pub fn load(l: *const q.Lane, d: *const Driver) !Set {
    const xform = try l.mod.function(xform_symbol);
    var fns: [2][15]Function = undefined;
    inline for (.{ q.Out.bf16, q.Out.f32 }, 0..) |out, oi| {
        inline for (0..15) |vi| {
            const f = try l.mod.function(entrySymbol(out, vi));
            try f.allowDynamicShared(variantSmem(vi));
            fns[oi][vi] = f;
        }
    }
    var shared_down: [5]Function = undefined;
    const shared_sm = [5]u32{ q.halfShared(.rht4), q.sharedBytes(.rht4, 16), q.sharedBytes(.rht4, 32), q.sharedBytes(.rht4, 48), q.sharedBytes(.rht4, 64) };
    for (shared_symbols, shared_sm, &shared_down) |name, sm, *dst| {
        dst.* = try l.mod.function(name);
        try dst.allowDynamicShared(sm);
    }
    var pair: [4]Function = undefined;
    const pair_sm = [4]u32{ q.halfShared(.rht4), q.sharedBytes(.rht4, 32), q.sharedBytes(.rht4, 48), q.sharedBytes(.rht4, 64) };
    for (pair_symbols, pair_sm, &pair) |name, sm, *dst| {
        dst.* = try l.mod.function(name);
        try dst.allowDynamicShared(sm);
    }
    const bm128 = loadBm128(l);
    const bm128x32 = loadBm128x32(l);
    const x_rot = try DeviceBuffer.alloc(d, max_x_rot_bytes);
    return .{ .xform = xform, .fns = fns, .shared_down = shared_down, .pair = pair, .bm128 = bm128, .bm128x32 = bm128x32, .x_rot = x_rot };
}

/// PDL-overlapped B=64 RHT on X [m, k] (stride ldx) -> contiguous L2-resident x_rot [m, k].
pub fn xformX(set: Set, s: Stream, x: u64, ldx: usize, m: usize, k: usize, pdl: bool) !void {
    const kg = k / q.group;
    const warps = m * kg;
    var a: launch_.Args = .{};
    a.add(x);
    a.add(set.x_rot.ptr);
    a.add(@as(i32, @intCast(m)));
    a.add(@as(i32, @intCast(k)));
    a.add(@as(i32, @intCast(if (m == 1) k else ldx)));
    try launch_.launch(set.xform, .{
        .grid = .{ .x = @intCast((warps + 3) / 4), .y = 1, .z = 1 },
        .block = .{ .x = 128, .y = 1, .z = 1 },
        .pdl = pdl,
    }, s, &a);
}

fn plainVariant(bm: u32) usize {
    return switch (bm) {
        16 => 0,
        32 => 6,
        48 => 9,
        else => 12,
    };
}

fn fusedVariant(bm: u32, half: bool) usize {
    if (bm == 16 and half) return 5;
    return switch (bm) {
        16 => 2,
        32 => 8,
        48 => 11,
        else => 14,
    };
}

/// RHT-NVFP4 matmul (never uses slow sm_110a clusters; uses BN=64 plain for SK=1, FUSE for SK>1 on Thor, or reduce if pre-sm_90).
pub fn matmulOut(l: q.Lane, s: Stream, x: u64, ldx: usize, m: usize, w: q.Weight, y: u64, out: q.Out, part: u64) !void {
    const set = l.rht4 orelse return error.FormatNotLoaded;
    if (w.row_scales == 0 or w.k == 0 or w.k % q.group != 0) return error.FormatMismatch;
    const row_bytes = @as(usize, w.k) * 2;
    const max_rows_raw = set.x_rot.len / row_bytes;
    if (max_rows_raw == 0) return error.FormatMismatch;
    const align_rows: usize = if ((set.bm128x32 != null or set.bm128 != null) and max_rows_raw >= 128) 128 else 64;
    const chunk_rows = if (max_rows_raw >= align_rows) (max_rows_raw / align_rows) * align_rows else max_rows_raw;
    const stride_x = if (m == 1) @as(usize, w.k) else ldx;
    const out_elem: usize = if (out == .f32) 4 else 2;
    var r0: usize = 0;
    while (r0 < m) : (r0 += chunk_rows) {
        const cm = @min(chunk_rows, m - r0);
        const cx = x + r0 * stride_x * 2;
        const cy = y + r0 * @as(usize, w.n) * out_elem;
        try matmulOutChunk(l, set, s, cx, stride_x, cm, w, cy, out, part);
    }
}

fn matmulOutChunk(l: q.Lane, set: Set, s: Stream, x: u64, ldx: usize, m: usize, w: q.Weight, y: u64, out: q.Out, part: u64) !void {
    try xformX(set, s, x, ldx, m, w.k, false);
    const sk = slices(w);
    const use_2cta = m > 64 and set.bm128x32 != null;
    const bm = if (use_2cta) @as(u32, 128) else bucketFor(m, set.bm128 != null);
    const rows_t = (m + bm - 1) / bm;
    const use_reduce = sk > 1 and !l.clusters and part != 0;
    const use_fuse = sk > 1 and !use_reduce;
    const half = use_fuse and bm == 16 and w.n <= 2048;
    const cols: usize = if (use_2cta or half) 32 else 64;
    const vi = if (use_fuse) fusedVariant(bm, half) else plainVariant(bm);
    const f = if (use_2cta) set.bm128x32.?.fns[@backingInt(out)][if (use_fuse) @as(usize, 2) else 0] else if (bm == 128) set.bm128.?.fns[@backingInt(out)][if (use_fuse) @as(usize, 2) else 0] else set.fns[@backingInt(out)][vi];
    const band = @max(1, @min(rows_t, (12 << 20) / (@as(usize, bm) * w.k * 2)));
    var args: launch_.Args = .{};
    args.add(set.x_rot.ptr);
    args.add(w.codes);
    args.add(w.scales);
    args.add(w.row_scales);
    args.add(y);
    args.add(if (use_reduce) part else @as(u64, 0));
    args.add(@as(i32, @intCast(m)));
    args.add(@as(i32, @intCast(w.n)));
    args.add(@as(i32, @intCast(w.k)));
    args.add(@as(i32, @intCast(sk)));
    args.add(@as(i32, @intCast(w.npad)));
    args.add(@as(i32, @intCast(w.k)));
    args.add(@as(i32, @intCast(band)));
    try launch_.launch(f, .{
        .grid = .{ .x = @intCast(rows_t * ((w.n + cols - 1) / cols)), .y = 1, .z = if (use_reduce) sk else 1 },
        .block = .{ .x = if (bm == 128) 256 else 128, .y = 1, .z = 1 },
        .shared = if (use_2cta) q.sharedBytes2Cta(.rht4) else if (bm == 128) q.sharedBytes(.rht4, 128) else variantSmem(vi),
        .cluster = null,
        .pdl = false,
    }, s, &args);
    if (use_reduce) {
        const total: usize = m * w.n;
        var r: launch_.Args = .{};
        r.add(part);
        r.add(y);
        r.add(@as(i64, @intCast(total)));
        r.add(@as(i32, @intCast(sk)));
        r.add(@as(f32, 1.0)); // row_scale already applied in qmmf_rht4_body
        try launch_.launch(l.reduce[@backingInt(out)], .{
            .grid = .{ .x = @intCast((total + 255) / 256), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
            .pdl = false,
        }, s, &r);
    }
}

/// Unclustered split-K FP32 slice matmul writing `[sk, m, n]` (already row-scaled) directly into `part`.
/// Used on Thor decode/verify (m <= 512) for out_proj (SK=4, BN=64) and hc_down (SK=8, BN=64) for 100% row-exact parity.
pub fn matmulF32Slices(l: q.Lane, s: Stream, x: u64, ldx: usize, m: usize, w: q.Weight, part: u64) !u32 {
    const set = l.rht4 orelse return error.FormatNotLoaded;
    if (w.mode != .rht4 or w.row_scales == 0 or m == 0 or m * @as(usize, w.k) * 2 > set.x_rot.len) return error.FormatMismatch;
    try xformX(set, s, x, ldx, m, w.k, false);
    const sk = slices(w);
    const use_2cta = m > 64 and set.bm128x32 != null;
    const bm = if (use_2cta) @as(u32, 128) else bucketFor(m, set.bm128 != null);
    const rows_t = (m + bm - 1) / bm;
    const cols: usize = if (use_2cta) 32 else 64;
    const vi = plainVariant(bm);
    const f = if (use_2cta) set.bm128x32.?.fns[@backingInt(q.Out.f32)][0] else if (bm == 128) set.bm128.?.fns[@backingInt(q.Out.f32)][0] else set.fns[@backingInt(q.Out.f32)][vi];
    const band = @max(1, @min(rows_t, (12 << 20) / (@as(usize, bm) * w.k * 2)));
    var args: launch_.Args = .{};
    args.add(set.x_rot.ptr);
    args.add(w.codes);
    args.add(w.scales);
    args.add(w.row_scales);
    args.add(@as(u64, 0));
    args.add(part);
    args.add(@as(i32, @intCast(m)));
    args.add(@as(i32, @intCast(w.n)));
    args.add(@as(i32, @intCast(w.k)));
    args.add(@as(i32, @intCast(sk)));
    args.add(@as(i32, @intCast(w.npad)));
    args.add(@as(i32, @intCast(w.k)));
    args.add(@as(i32, @intCast(band)));
    try launch_.launch(f, .{
        .grid = .{ .x = @intCast(rows_t * ((w.n + cols - 1) / cols)), .y = 1, .z = sk },
        .block = .{ .x = if (bm == 128) 256 else 128, .y = 1, .z = 1 },
        .shared = if (use_2cta) q.sharedBytes2Cta(.rht4) else if (bm == 128) q.sharedBytes(.rht4, 128) else variantSmem(vi),
        .cluster = null,
        .pdl = false,
    }, s, &args);
    return sk;
}

/// Strided F32 matmul (SK=1) writing directly into MoE slot s.y (shared_expert.down, BN=64: 5.6 us on Thor).
pub fn matmulF32Strided(l: q.Lane, s: Stream, x: u64, ldx: usize, m: usize, w: q.Weight, y: u64, ldy: usize) !void {
    const set = l.rht4 orelse return error.FormatNotLoaded;
    if (w.mode != .rht4 or w.row_scales == 0 or slices(w) != 1) return error.StridedLaneNotSupported;
    const row_bytes = @as(usize, w.k) * 2;
    const max_rows_raw = set.x_rot.len / row_bytes;
    if (max_rows_raw == 0) return error.StridedLaneNotSupported;
    const align_rows: usize = if ((set.bm128x32 != null or set.bm128 != null) and max_rows_raw >= 128) 128 else 64;
    const chunk_rows = if (max_rows_raw >= align_rows) (max_rows_raw / align_rows) * align_rows else max_rows_raw;
    const stride_x = if (m == 1) @as(usize, w.k) else ldx;
    var r0: usize = 0;
    while (r0 < m) : (r0 += chunk_rows) {
        const cm = @min(chunk_rows, m - r0);
        try xformX(set, s, x + r0 * stride_x * 2, stride_x, cm, w.k, false);
        const use_2cta = cm > 64 and set.bm128x32 != null;
        const bm = if (use_2cta) @as(u32, 128) else bucketFor(cm, set.bm128 != null);
        const rows_t = (cm + bm - 1) / bm;
        const cols: usize = if (use_2cta) 32 else 64;
        const f = if (use_2cta) set.bm128x32.?.shared_down else if (bm == 128) set.bm128.?.shared_down else blk: {
            const idx: usize = switch (bm) {
                16 => 1, // BN=64 beats BN=32 on Thor for shared_down (5.6 us vs 7.0 us)
                32 => 2,
                48 => 3,
                else => 4,
            };
            break :blk set.shared_down[idx];
        };
        const band = @max(1, @min(rows_t, (12 << 20) / (@as(usize, bm) * w.k * 2)));
        var a: launch_.Args = .{};
        a.add(set.x_rot.ptr);
        a.add(w.codes);
        a.add(w.scales);
        a.add(w.row_scales);
        a.add(y + r0 * ldy * 4);
        for ([_]usize{ cm, w.n, w.k, w.npad, w.k, band, ldy }) |v| a.add(@as(i32, @intCast(v)));
        try launch_.launch(f, .{
            .grid = .{ .x = @intCast(rows_t * ((w.n + cols - 1) / cols)), .y = 1, .z = 1 },
            .block = .{ .x = if (bm == 128) 256 else 128, .y = 1, .z = 1 },
            .shared = if (use_2cta) q.sharedBytes2Cta(.rht4) else q.sharedBytes(.rht4, bm),
            .pdl = false,
        }, s, &a);
    }
}

/// Eligible for fused same-input RHT4 pair launch (shared_expert gate + up in 1 xform_x + 1 GEMV launch).
pub fn pairEligible(l: q.Lane, m: usize, w0: q.Weight, w1: q.Weight) bool {
    const set = l.rht4 orelse return false;
    return m > 0 and m <= 512 and w0.mode == .rht4 and w1.mode == .rht4 and
        w0.row_scales != 0 and w1.row_scales != 0 and
        w0.n == w1.n and w0.k == w1.k and w0.npad == w1.npad and
        m * @as(usize, w0.k) * 2 <= set.x_rot.len;
}

/// Fused same-input RHT4 pair matmul: transforms x once, computes y0 = x @ w0^T and y1 = x @ w1^T in ONE launch (SK=1).
pub fn matmulPair(l: q.Lane, s: Stream, x: u64, ldx: usize, m: usize, w0: q.Weight, y0: u64, w1: q.Weight, y1: u64) !void {
    if (!pairEligible(l, m, w0, w1)) return error.FormatMismatch;
    const set = l.rht4.?;
    try xformX(set, s, x, ldx, m, w0.k, false);
    const use_2cta = m > 64 and set.bm128x32 != null;
    const bm = if (use_2cta) @as(u32, 128) else bucketFor(m, set.bm128 != null);
    const rows_t = (m + bm - 1) / bm;
    const f = if (use_2cta) set.bm128x32.?.pair else if (bm == 128) set.bm128.?.pair else blk: {
        const pi: usize = switch (bm) {
            16 => 0,
            32 => 1,
            48 => 2,
            else => 3,
        };
        break :blk set.pair[pi];
    };
    const cols: usize = if (use_2cta or bm == 16) 32 else 64;
    const half_blocks = rows_t * ((w0.n + cols - 1) / cols);
    const band = @max(1, @min(rows_t, (12 << 20) / (@as(usize, bm) * w0.k * 2)));
    var a: launch_.Args = .{};
    a.add(set.x_rot.ptr);
    a.add(w0.codes);
    a.add(w0.scales);
    a.add(w0.row_scales);
    a.add(y0);
    a.add(w1.codes);
    a.add(w1.scales);
    a.add(w1.row_scales);
    a.add(y1);
    for ([_]usize{ m, w0.n, w0.k, 1, w0.npad, w0.k, band, half_blocks }) |v| a.add(@as(i32, @intCast(v)));
    try launch_.launch(f, .{
        .grid = .{ .x = @intCast(2 * half_blocks), .y = 1, .z = 1 },
        .block = .{ .x = if (bm == 128) 256 else 128, .y = 1, .z = 1 },
        .shared = if (use_2cta) q.sharedBytes2Cta(.rht4) else if (bm == 16) q.halfShared(.rht4) else q.sharedBytes(.rht4, bm),
        .pdl = false,
    }, s, &a);
}

test "rht4 symbols, slices and shared bytes match qmmf_rht4.cuh" {
    const t = std.testing;
    try t.expectEqualStrings("tf_qmmf_rht4_16_bf16", entrySymbol(.bf16, 0));
    try t.expectEqualStrings("tf_qmmf_rht4_16f_half_f32", entrySymbol(.f32, 5));
    try t.expectEqualStrings("tf_qmmf_rht4_48_f32", entrySymbol(.f32, 9));
    try t.expectEqualStrings("tf_qmmf_rht4_64f_bf16", entrySymbol(.bf16, 14));
    try t.expectEqual(q.sharedBytes(.fp4, 16), q.sharedBytes(.rht4, 16));
    try t.expectEqual(q.halfShared(.fp4), q.halfShared(.rht4));
    const lin_proj: q.Weight = .{ .mode = .rht4, .codes = 1, .scales = 2, .row_scales = 3, .n = 12352, .k = 2048, .npad = 12416 };
    const out_proj: q.Weight = .{ .mode = .rht4, .codes = 1, .scales = 2, .row_scales = 3, .n = 2048, .k = 4096, .npad = 2048 };
    const hc_down: q.Weight = .{ .mode = .rht4, .codes = 1, .scales = 2, .row_scales = 3, .n = 260, .k = 8192, .npad = 384 };
    const hc_up: q.Weight = .{ .mode = .rht4, .codes = 1, .scales = 2, .row_scales = 3, .n = 8192, .k = 256, .npad = 8192 };
    const sh_gate: q.Weight = .{ .mode = .rht4, .codes = 1, .scales = 2, .row_scales = 3, .n = 512, .k = 2048, .npad = 512 };
    const sh_down: q.Weight = .{ .mode = .rht4, .codes = 1, .scales = 2, .row_scales = 3, .n = 2048, .k = 512, .npad = 2048 };
    try t.expectEqual(@as(u32, 1), slices(lin_proj));
    try t.expectEqual(@as(u32, 4), slices(out_proj));
    try t.expectEqual(@as(u32, 8), slices(hc_down));
    try t.expectEqual(@as(u32, 1), slices(hc_up));
    try t.expectEqual(@as(u32, 4), slices(sh_gate));
    try t.expectEqual(@as(u32, 1), slices(sh_down));
}

test "V16.4 RHT4 BM=128 symbols, default-OFF invariance, and all-4-path weight-reuse dispatch" {
    const t = std.testing;
    const abi = @import("abi.zig");
    try t.expectEqualStrings("tf_qmmf_rht4_128_bf16", bm128EntrySymbol(.bf16, 0));
    try t.expectEqualStrings("tf_qmmf_rht4_128c_bf16", bm128EntrySymbol(.bf16, 1));
    try t.expectEqualStrings("tf_qmmf_rht4_128f_bf16", bm128EntrySymbol(.bf16, 2));
    try t.expectEqualStrings("tf_qmmf_rht4_128_f32", bm128EntrySymbol(.f32, 0));
    try t.expectEqualStrings("tf_qmmf_rht4_128c_f32", bm128EntrySymbol(.f32, 1));
    try t.expectEqualStrings("tf_qmmf_rht4_128f_f32", bm128EntrySymbol(.f32, 2));
    try t.expectEqualStrings("tf_qmmf_shared_rht4_128", shared_bm128_symbol);
    try t.expectEqualStrings("tf_qmmf_rht4_pair_128", pair_bm128_symbol);
    try t.expectEqual(@as(u32, 74752), q.sharedBytes(.rht4, 128));

    // Bucket selection: default OFF stays at 64; ON keeps 1..64 unchanged and upgrades M > 64 -> 128.
    for ([_]struct { m: usize, off: u32, on: u32 }{
        .{ .m = 1, .off = 16, .on = 16 },
        .{ .m = 16, .off = 16, .on = 16 },
        .{ .m = 17, .off = 32, .on = 32 },
        .{ .m = 48, .off = 48, .on = 48 },
        .{ .m = 64, .off = 64, .on = 64 },
        .{ .m = 65, .off = 64, .on = 128 },
        .{ .m = 86, .off = 64, .on = 128 },
        .{ .m = 128, .off = 64, .on = 128 },
        .{ .m = 192, .off = 64, .on = 128 },
    }) |c| {
        try t.expectEqual(c.off, bucketFor(c.m, false));
        try t.expectEqual(c.on, bucketFor(c.m, true));
    }

    const Trace = struct {
        var calls: usize = 0;
        var last_id: usize = 0;
        var last_gx: u32 = 0;
        var last_gz: u32 = 0;
        var last_bx: u32 = 0;
        var last_smem: u32 = 0;
        fn run(f: abi.Function, gx: c_uint, _: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, sm: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            calls += 1;
            last_id = @intFromPtr(f.?);
            last_gx = gx;
            last_gz = gz;
            last_bx = bx;
            last_smem = sm;
            return abi.success;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuLaunchKernel = Trace.run;
    var set: Set = .{
        .xform = .{ .d = &d, .handle = @ptrFromInt(10) },
        .fns = undefined,
        .shared_down = undefined,
        .pair = undefined,
        .bm128 = null,
        .x_rot = .{ .d = &d, .ptr = 0x5000, .len = max_x_rot_bytes },
    };
    for (&set.fns, 0..) |*row, oi| for (row, 0..) |*f, vi| {
        f.* = .{ .d = &d, .handle = @ptrFromInt(100 + oi * 50 + vi) };
    };
    for (&set.shared_down, 0..) |*f, i| f.* = .{ .d = &d, .handle = @ptrFromInt(300 + i) };
    for (&set.pair, 0..) |*f, i| f.* = .{ .d = &d, .handle = @ptrFromInt(400 + i) };
    const bm128: Bm128 = .{
        .fns = .{
            .{ .{ .d = &d, .handle = @ptrFromInt(600) }, .{ .d = &d, .handle = @ptrFromInt(601) }, .{ .d = &d, .handle = @ptrFromInt(602) } },
            .{ .{ .d = &d, .handle = @ptrFromInt(610) }, .{ .d = &d, .handle = @ptrFromInt(611) }, .{ .d = &d, .handle = @ptrFromInt(612) } },
        },
        .shared_down = .{ .d = &d, .handle = @ptrFromInt(620) },
        .pair = .{ .d = &d, .handle = @ptrFromInt(630) },
    };
    var lane: q.Lane = .{
        .mod = undefined,
        .fns = undefined,
        .f32_fns = undefined,
        .reduce = undefined,
        .half = undefined,
        .rht4 = set,
        .clusters = true,
    };
    const s: Stream = .{ .d = &d, .handle = null };
    const in_proj: q.Weight = .{ .mode = .rht4, .codes = 1, .scales = 2, .row_scales = 3, .n = 12352, .k = 2048, .npad = 12416 };
    const out_proj: q.Weight = .{ .mode = .rht4, .codes = 1, .scales = 2, .row_scales = 3, .n = 2048, .k = 4096, .npad = 2048 };
    const sh_gate: q.Weight = .{ .mode = .rht4, .codes = 1, .scales = 2, .row_scales = 3, .n = 512, .k = 2048, .npad = 512 };
    const sh_down: q.Weight = .{ .mode = .rht4, .codes = 1, .scales = 2, .row_scales = 3, .n = 2048, .k = 512, .npad = 2048 };

    // Default OFF (bm128 == null): M=86 stays on BM=64 (rows_t=2, block=128).
    Trace.calls = 0;
    try matmulOut(lane, s, 0x1000, in_proj.k, 86, in_proj, 0x2000, .bf16, 0);
    try t.expectEqual(@as(usize, 2), Trace.calls); // xform + gemm
    try t.expectEqual(@as(usize, 112), Trace.last_id); // plain64 bf16
    try t.expectEqual(@as(u32, 2 * 193), Trace.last_gx);
    try t.expectEqual(@as(u32, 128), Trace.last_bx);

    // Enable BM=128: M=64 still stays on BM=64 (block=128); M in 65..128 hits BM=128 (rows_t=1, block=256) on all 4 paths!
    lane.rht4.?.bm128 = bm128;
    try matmulOut(lane, s, 0x1000, in_proj.k, 64, in_proj, 0x2000, .bf16, 0);
    try t.expectEqual(@as(usize, 112), Trace.last_id);
    try t.expectEqual(@as(u32, 128), Trace.last_bx);

    // 1) matmulOut (SK=1 plain, M=86)
    try matmulOut(lane, s, 0x1000, in_proj.k, 86, in_proj, 0x2000, .bf16, 0);
    try t.expectEqual(@as(usize, 600), Trace.last_id);
    try t.expectEqual(@as(u32, 193), Trace.last_gx); // 1 * ceil(12352/64)
    try t.expectEqual(@as(u32, 256), Trace.last_bx);
    try t.expectEqual(@as(u32, 74752), Trace.last_smem);

    // 1b) matmulOut (SK=4 fused, M=91)
    try matmulOut(lane, s, 0x1000, out_proj.k, 91, out_proj, 0x2000, .bf16, 0);
    try t.expectEqual(@as(usize, 602), Trace.last_id);
    try t.expectEqual(@as(u32, 32), Trace.last_gx);
    try t.expectEqual(@as(u32, 1), Trace.last_gz);
    try t.expectEqual(@as(u32, 256), Trace.last_bx);

    // 2) matmulF32Slices (SK=4 out_proj, M=91)
    const sk_ret = try matmulF32Slices(lane, s, 0x1000, out_proj.k, 91, out_proj, 0x3000);
    try t.expectEqual(@as(u32, 4), sk_ret);
    try t.expectEqual(@as(usize, 610), Trace.last_id);
    try t.expectEqual(@as(u32, 32), Trace.last_gx); // 1 * 32
    try t.expectEqual(@as(u32, 4), Trace.last_gz);
    try t.expectEqual(@as(u32, 256), Trace.last_bx);
    try t.expectEqual(@as(u32, 74752), Trace.last_smem);

    // 3) matmulF32Strided (shared_down, M=86)
    try matmulF32Strided(lane, s, 0x1000, sh_down.k, 86, sh_down, 0x3000, 18432);
    try t.expectEqual(@as(usize, 620), Trace.last_id);
    try t.expectEqual(@as(u32, 32), Trace.last_gx); // 1 * 32
    try t.expectEqual(@as(u32, 256), Trace.last_bx);
    try t.expectEqual(@as(u32, 74752), Trace.last_smem);

    // 4) matmulPair (shared_gate + shared_up, M=127)
    try matmulPair(lane, s, 0x1000, sh_gate.k, 127, sh_gate, 0x3000, sh_gate, 0x4000);
    try t.expectEqual(@as(usize, 630), Trace.last_id);
    try t.expectEqual(@as(u32, 16), Trace.last_gx); // 2 * (1 * 8)
    try t.expectEqual(@as(u32, 256), Trace.last_bx);
    try t.expectEqual(@as(u32, 74752), Trace.last_smem);

    // 5) V16.5 QMMF_2CTA (128x32, 2 CTAs/SM): exact symbols, 70144 B SMEM, 2x grid CTAs across all 4 paths!
    try t.expectEqualStrings("tf_qmmf_rht4_128x32_bf16", bm128x32EntrySymbol(.bf16, 0));
    try t.expectEqualStrings("tf_qmmf_rht4_128x32c_bf16", bm128x32EntrySymbol(.bf16, 1));
    try t.expectEqualStrings("tf_qmmf_rht4_128x32f_bf16", bm128x32EntrySymbol(.bf16, 2));
    try t.expectEqualStrings("tf_qmmf_rht4_128x32_f32", bm128x32EntrySymbol(.f32, 0));
    try t.expectEqualStrings("tf_qmmf_rht4_128x32c_f32", bm128x32EntrySymbol(.f32, 1));
    try t.expectEqualStrings("tf_qmmf_rht4_128x32f_f32", bm128x32EntrySymbol(.f32, 2));
    try t.expectEqualStrings("tf_qmmf_shared_rht4_128x32", shared_bm128x32_symbol);
    try t.expectEqualStrings("tf_qmmf_rht4_pair_128x32", pair_bm128x32_symbol);
    try t.expectEqual(@as(u32, 70144), q.sharedBytes2Cta(.rht4));

    const bm128x32: Bm128 = .{
        .fns = .{
            .{ .{ .d = &d, .handle = @ptrFromInt(800) }, .{ .d = &d, .handle = @ptrFromInt(801) }, .{ .d = &d, .handle = @ptrFromInt(802) } },
            .{ .{ .d = &d, .handle = @ptrFromInt(810) }, .{ .d = &d, .handle = @ptrFromInt(811) }, .{ .d = &d, .handle = @ptrFromInt(812) } },
        },
        .shared_down = .{ .d = &d, .handle = @ptrFromInt(820) },
        .pair = .{ .d = &d, .handle = @ptrFromInt(830) },
    };
    lane.rht4.?.bm128x32 = bm128x32;
    // M <= 64 stays strictly off 128x32.
    try matmulOut(lane, s, 0x1000, in_proj.k, 64, in_proj, 0x2000, .bf16, 0);
    try t.expectEqual(@as(usize, 112), Trace.last_id);
    try t.expectEqual(@as(u32, 128), Trace.last_bx);
    // M=105 out_proj fused -> 64 CTAs (vs 32), 70144 B SMEM.
    try matmulOut(lane, s, 0x1000, out_proj.k, 105, out_proj, 0x2000, .bf16, 0);
    try t.expectEqual(@as(usize, 802), Trace.last_id);
    try t.expectEqual(@as(u32, 64), Trace.last_gx);
    try t.expectEqual(@as(u32, 1), Trace.last_gz);
    try t.expectEqual(@as(u32, 256), Trace.last_bx);
    try t.expectEqual(@as(u32, 70144), Trace.last_smem);
    // M=105 matmulF32Slices -> 64 CTAs x 4 SK.
    _ = try matmulF32Slices(lane, s, 0x1000, out_proj.k, 105, out_proj, 0x3000);
    try t.expectEqual(@as(usize, 810), Trace.last_id);
    try t.expectEqual(@as(u32, 64), Trace.last_gx);
    try t.expectEqual(@as(u32, 4), Trace.last_gz);
    try t.expectEqual(@as(u32, 70144), Trace.last_smem);
    // M=105 matmulF32Strided -> 64 CTAs.
    try matmulF32Strided(lane, s, 0x1000, sh_down.k, 105, sh_down, 0x3000, 18432);
    try t.expectEqual(@as(usize, 820), Trace.last_id);
    try t.expectEqual(@as(u32, 64), Trace.last_gx);
    try t.expectEqual(@as(u32, 70144), Trace.last_smem);
    // M=105 matmulPair -> 32 CTAs (2 * 16).
    try matmulPair(lane, s, 0x1000, sh_gate.k, 105, sh_gate, 0x3000, sh_gate, 0x4000);
    try t.expectEqual(@as(usize, 830), Trace.last_id);
    try t.expectEqual(@as(u32, 32), Trace.last_gx);
    try t.expectEqual(@as(u32, 70144), Trace.last_smem);
}
