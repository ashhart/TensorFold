//! Custom sm_80+/sm_120a skinny BF16 LDG.E.NA.128 warp-GEMV and fused shared-expert SwiGLU.
const std = @import("std");
const abi = @import("abi.zig");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const qmmf = @import("qmmf.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const max_m: usize = 16;
pub const max_n: usize = 1024;
pub const tile_n: usize = 8;
pub const block_threads: u32 = 128;
pub const buckets = [_]usize{ 1, 4, 8, 16 };

pub const env_skinny: [:0]const u8 = "TF_QMMF_SKINNY_NA128";
pub const env_shared_fuse: [:0]const u8 = "TF_FLASHNEXT_SHARED_FUSE";

pub const gemv_bf16_symbols = [_][2][:0]const u8{
    .{ "tf_qmmf_bf16_skinny_na128_bf16_bm1", "tf_qmmf_bf16_skinny_na128_bf16_bm1c" },
    .{ "tf_qmmf_bf16_skinny_na128_bf16_bm4", "tf_qmmf_bf16_skinny_na128_bf16_bm4c" },
    .{ "tf_qmmf_bf16_skinny_na128_bf16_bm8", "tf_qmmf_bf16_skinny_na128_bf16_bm8c" },
    .{ "tf_qmmf_bf16_skinny_na128_bf16_bm16", "tf_qmmf_bf16_skinny_na128_bf16_bm16c" },
};

pub const gemv_f32_symbols = [_][2][:0]const u8{
    .{ "tf_qmmf_bf16_skinny_na128_f32_bm1", "tf_qmmf_bf16_skinny_na128_f32_bm1c" },
    .{ "tf_qmmf_bf16_skinny_na128_f32_bm4", "tf_qmmf_bf16_skinny_na128_f32_bm4c" },
    .{ "tf_qmmf_bf16_skinny_na128_f32_bm8", "tf_qmmf_bf16_skinny_na128_f32_bm8c" },
    .{ "tf_qmmf_bf16_skinny_na128_f32_bm16", "tf_qmmf_bf16_skinny_na128_f32_bm16c" },
};

pub const reduce_bf16_symbol: [:0]const u8 = "tf_qmmf_bf16_skinny_reduce";
pub const reduce_f32_symbol: [:0]const u8 = "tf_qmmf_bf16_skinny_reduce_f32";

pub const shared_swiglu_symbols = [_][2][:0]const u8{
    .{ "tf_qmmf_shared_swiglu_bf16_bm1", "tf_qmmf_shared_swiglu_bf16_bm1c" },
    .{ "tf_qmmf_shared_swiglu_bf16_bm4", "tf_qmmf_shared_swiglu_bf16_bm4c" },
    .{ "tf_qmmf_shared_swiglu_bf16_bm8", "tf_qmmf_shared_swiglu_bf16_bm8c" },
    .{ "tf_qmmf_shared_swiglu_bf16_bm16", "tf_qmmf_shared_swiglu_bf16_bm16c" },
};

pub const shared_reduce_symbol: [:0]const u8 = "tf_qmmf_shared_swiglu_reduce";

/// Default-off switch for skinny BF16 LDG.E.NA.128 warp-GEMV dispatch (`TF_QMMF_SKINNY_NA128=1`).
pub fn enabled() !bool {
    return @import("sys").environment.read(bool, env_skinny, false);
}

/// Convenience reader for callers that already validated the environment at startup.
pub fn on() bool {
    return enabled() catch false;
}

/// Default-off switch for fused shared-expert gate+up+SwiGLU dispatch (`TF_FLASHNEXT_SHARED_FUSE=1`).
pub fn sharedFuseEnabled() !bool {
    return @import("sys").environment.read(bool, env_shared_fuse, false);
}

/// Convenience reader for Forms.resolve() after startup flashnext env validation.
pub fn sharedFuseOn() bool {
    return sharedFuseEnabled() catch false;
}

pub fn bucketIndex(m: usize) usize {
    std.debug.assert(m >= 1 and m <= max_m);
    if (m == 1) return 0;
    if (m <= 4) return 1;
    if (m <= 8) return 2;
    return 3;
}

/// Choose Split-K so ceil(N/8) * SK saturates sm_count while keeping >= 2 k64-groups per slice.
pub fn chooseSplitK(n: usize, k: usize, sm_count: usize, clusters: bool, has_part: bool) u32 {
    const n_tiles = (n + tile_n - 1) / tile_n;
    const kg = k / qmmf.group;
    const target = @max(sm_count, 1);
    const max_sk: usize = if (clusters) 8 else if (has_part) 8 else 1;
    var sk: usize = 1;
    while (sk * 2 <= max_sk and n_tiles * sk < target and kg >= sk * 4) {
        sk *= 2;
    }
    return @intCast(sk);
}

pub fn eligible(m: usize, w: qmmf.Weight, ldx: usize) bool {
    if (m == 0 or m > max_m) return false;
    if (w.mode != .bf16 or w.sk != 0 or w.n == 0 or w.n > max_n) return false;
    if (w.k == 0 or w.k % qmmf.group != 0) return false;
    if (w.npad < w.n or w.npad % 128 != 0 or w.codes == 0) return false;
    if (m > 1 and (ldx < w.k or ldx % 8 != 0)) return false;
    return true;
}

pub fn sharedSwigluEligible(m: usize, gate: qmmf.Weight, up: qmmf.Weight, ldx: usize) bool {
    if (!eligible(m, gate, ldx) or !eligible(m, up, ldx)) return false;
    return gate.n == up.n and gate.k == up.k and gate.npad == up.npad;
}

pub const Set = struct {
    mod: Module,
    gemv_bf16: [4][2]Function,
    gemv_f32: [4][2]Function,
    reduce_bf16: Function,
    reduce_f32: Function,
    shared_swiglu: [4][2]Function,
    shared_reduce: Function,
    sm_count: u32,
    clusters: bool,
    pdl: bool = false,
    enable_na128: bool = false,

    pub fn load(d: *const Driver, capability_major: u32, pdl: bool) !Set {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.qmmf_skinny_sm120);
        errdefer mod.unload();

        var s: Set = .{
            .mod = mod,
            .gemv_bf16 = undefined,
            .gemv_f32 = undefined,
            .reduce_bf16 = try mod.function(reduce_bf16_symbol),
            .reduce_f32 = try mod.function(reduce_f32_symbol),
            .shared_swiglu = undefined,
            .shared_reduce = try mod.function(shared_reduce_symbol),
            .sm_count = 170,
            .clusters = capability_major >= 9,
            .pdl = pdl,
            .enable_na128 = try enabled(),
        };
        inline for (0..4) |bi| inline for (0..2) |ci| {
            s.gemv_bf16[bi][ci] = try mod.function(gemv_bf16_symbols[bi][ci]);
            s.gemv_f32[bi][ci] = try mod.function(gemv_f32_symbols[bi][ci]);
            s.shared_swiglu[bi][ci] = try mod.function(shared_swiglu_symbols[bi][ci]);
        };

        var dev: abi.Device = 0;
        try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        var sms: c_int = 0;
        try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        s.sm_count = @intCast(@max(sms, 1));
        return s;
    }

    pub fn unload(s: *Set) void {
        s.mod.unload();
    }

    /// Partial scratch bytes needed by `matmul` on non-cluster devices, or 0 under DSMEM cluster reduction.
    pub fn partBytes(s: *const Set, m: usize, w: qmmf.Weight) usize {
        if (!eligible(m, w, w.k) or s.clusters) return 0;
        const sk = chooseSplitK(w.n, w.k, s.sm_count, false, true);
        return if (sk > 1) @as(usize, sk) * m * w.n * @sizeOf(f32) else 0;
    }

    /// Partial scratch bytes needed by `sharedSwiGLU` on non-cluster devices (2x for gate and up), or 0.
    pub fn sharedSwigluPartBytes(s: *const Set, m: usize, gate: qmmf.Weight, up: qmmf.Weight, ldx: usize) usize {
        if (!sharedSwigluEligible(m, gate, up, ldx) or s.clusters) return 0;
        const sk = chooseSplitK(gate.n, gate.k, s.sm_count, false, true);
        return if (sk > 1) @as(usize, sk) * 2 * m * gate.n * @sizeOf(f32) else 0;
    }

    pub fn matmul(s: *const Set, stream: Stream, x: u64, ldx: usize, m: usize, w: qmmf.Weight, y: u64, out: qmmf.Out, part: u64) !void {
        if (!eligible(m, w, ldx) or x % 16 != 0) return error.SkinnyNotEligible;
        const sk = chooseSplitK(w.n, w.k, s.sm_count, s.clusters, part != 0);
        const cluster = s.clusters and sk > 1;
        const reduce = !cluster and sk > 1;
        if (reduce and part == 0) return error.MissingLanePart;

        const bi = bucketIndex(m);
        const f = (if (out == .f32) s.gemv_f32 else s.gemv_bf16)[bi][@intFromBool(cluster)];
        const ldx_eff: usize = if (m == 1) w.k else ldx;
        const n_tiles: u32 = @intCast((w.n + tile_n - 1) / tile_n);

        var args: launch_.Args = .{};
        args.add(x);
        args.add(w.codes);
        args.add(w.scale);
        args.add(y);
        args.add(if (reduce) part else @as(u64, 0));
        args.add(@as(i32, @intCast(m)));
        args.add(@as(i32, @intCast(w.n)));
        args.add(@as(i32, @intCast(w.k)));
        args.add(@as(i32, @intCast(sk)));
        args.add(@as(i32, @intCast(ldx_eff)));

        try launch_.launch(f, .{
            .grid = .{ .x = n_tiles, .y = 1, .z = sk },
            .block = .{ .x = block_threads, .y = 1, .z = 1 },
            .shared = 0,
            .cluster = if (cluster) .{ .x = 1, .y = 1, .z = sk } else null,
            .pdl = s.pdl,
        }, stream, &args);

        if (reduce) {
            const total: usize = m * w.n;
            var r: launch_.Args = .{};
            r.add(part);
            r.add(y);
            r.add(@as(i64, @intCast(total)));
            r.add(@as(i32, @intCast(sk)));
            r.add(w.scale);
            try launch_.launch(if (out == .f32) s.reduce_f32 else s.reduce_bf16, .{
                .grid = .{ .x = @intCast((total + 255) / 256), .y = 1, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
                .pdl = s.pdl,
            }, stream, &r);
        }
    }

    pub fn sharedSwiGLU(
        s: *const Set,
        stream: Stream,
        x: u64,
        ldx: usize,
        m: usize,
        gate: qmmf.Weight,
        up: qmmf.Weight,
        act: u64,
        part: u64,
    ) !void {
        if (!sharedSwigluEligible(m, gate, up, ldx) or x % 16 != 0) return error.SkinnyNotEligible;
        const sk = chooseSplitK(gate.n, gate.k, s.sm_count, s.clusters, part != 0);
        const cluster = s.clusters and sk > 1;
        const reduce = !cluster and sk > 1;
        if (reduce and part == 0) return error.MissingLanePart;

        const bi = bucketIndex(m);
        const f = s.shared_swiglu[bi][@intFromBool(cluster)];
        const ldx_eff: usize = if (m == 1) gate.k else ldx;
        const n_tiles: u32 = @intCast((gate.n + tile_n - 1) / tile_n);

        var args: launch_.Args = .{};
        args.add(x);
        args.add(gate.codes);
        args.add(up.codes);
        args.add(gate.scale);
        args.add(up.scale);
        args.add(act);
        args.add(if (reduce) part else @as(u64, 0));
        args.add(@as(i32, @intCast(m)));
        args.add(@as(i32, @intCast(gate.n)));
        args.add(@as(i32, @intCast(gate.k)));
        args.add(@as(i32, @intCast(sk)));
        args.add(@as(i32, @intCast(ldx_eff)));

        try launch_.launch(f, .{
            .grid = .{ .x = n_tiles, .y = 1, .z = sk },
            .block = .{ .x = block_threads, .y = 1, .z = 1 },
            .shared = 0,
            .cluster = if (cluster) .{ .x = 1, .y = 1, .z = sk } else null,
            .pdl = s.pdl,
        }, stream, &args);

        if (reduce) {
            const total: usize = m * gate.n;
            var r: launch_.Args = .{};
            r.add(part);
            r.add(act);
            r.add(@as(i64, @intCast(total)));
            r.add(@as(i32, @intCast(sk)));
            r.add(gate.scale);
            r.add(up.scale);
            try launch_.launch(s.shared_reduce, .{
                .grid = .{ .x = @intCast((total + 255) / 256), .y = 1, .z = 1 },
                .block = .{ .x = 256, .y = 1, .z = 1 },
                .pdl = s.pdl,
            }, stream, &r);
        }
    }
};

test {
    _ = @import("qmmf_skinny_test.zig");
}
