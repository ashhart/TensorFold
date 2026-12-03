//! Volta (sm_70) MLX affine 4-bit projections on mma.m8n8k4: row-independent decode and chunk-invariant prompt.
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const memory = @import("memory.zig");
const stream_ = @import("stream.zig");
const linear = @import("qlinear.zig");

const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const DeviceBuffer = memory.DeviceBuffer;
const Stream = stream_.Stream;
const Affine4 = linear.Affine4;

fn int(v: usize) c_int {
    return @intCast(v);
}

fn u(v: usize) u32 {
    return @intCast(v);
}

/// Deterministic K-split factor: pure function of weight shape (n, k), independent of row count M.
pub fn splitK(n: usize, k: usize) usize {
    const tiles = (n + 127) / 128;
    const groups = k / 64;
    var sk: usize = 1;
    while (sk < 16 and tiles * sk * 2 <= 640 and groups % (sk * 2) == 0 and groups / (sk * 2) >= 4) : (sk *= 2) {}
    return sk;
}

/// Prompt slab height (multiple of BM = 64): saturates sm_70 SMs while bounding fixed scratch memory.
pub const prompt_slab: usize = 512;
/// Maximum decode/verify window rows supported in one graph-capturable launch.
pub const max_verify_rows: usize = 128;
/// Fragment-order threshold for decode/verify rows (128-byte coalesced k-steps).
const frag_min_rows: usize = 7;
const frag_always_k: usize = 16384;

pub const Kernels = struct {
    pack_words: Function,
    pack_scales: Function,
    prep: Function,
    prep_frag: Function,
    mt1: Function,
    mt1_frag: Function,
    mt2_frag: Function,
    mt4_frag: Function,
    reduce: Function,
    prefill: Function,
    // Fixed preallocated scratch buffers so decode/verify graphs never allocate during capture.
    xh: DeviceBuffer,
    rs: DeviceBuffer,
    xs: DeviceBuffer,
    part: DeviceBuffer,
    max_k: usize,
    max_part_elems: usize,
    sm: u32 = 70,

    /// Resolve qmm_volta.cu symbols and allocate fixed scratch sized for `max_k`.
    pub fn resolve(d: *const Driver, mod: Module, max_k: usize) !Kernels {
        const k_cap = @max(max_k, 1024);
        // Whenever splitK > 1, tiles * sk <= 640 so sk * n <= 640 * 128 = 81920 for every shape.
        const max_part: usize = max_verify_rows * 640 * 128;
        const xh_elems = prompt_slab * k_cap;
        var xh = try DeviceBuffer.alloc(d, xh_elems * 2);
        errdefer xh.free();
        var rs = try DeviceBuffer.alloc(d, prompt_slab * 4);
        errdefer rs.free();
        var xs = try DeviceBuffer.alloc(d, prompt_slab * (k_cap / 64) * 4);
        errdefer xs.free();
        var part = try DeviceBuffer.alloc(d, max_part * 4);
        errdefer part.free();
        return .{
            .pack_words = try mod.function("tf_volta_pack4_words"),
            .pack_scales = try mod.function("tf_volta_pack4_scales"),
            .prep = try mod.function("tf_volta_prep"),
            .prep_frag = try mod.function("tf_volta_prep_frag"),
            .mt1 = try mod.function("tf_volta_qmm4_mt1"),
            .mt1_frag = try mod.function("tf_volta_qmm4_mt1_frag"),
            .mt2_frag = try mod.function("tf_volta_qmm4_mt2_frag"),
            .mt4_frag = try mod.function("tf_volta_qmm4_mt4_frag"),
            .reduce = try mod.function("tf_volta_reduce"),
            .prefill = try mod.function("tf_volta_qmm4_prefill"),
            .xh = xh,
            .rs = rs,
            .xs = xs,
            .part = part,
            .max_k = k_cap,
            .max_part_elems = max_part,
        };
    }

    pub fn deinit(v: *Kernels) void {
        v.part.free();
        v.xs.free();
        v.rs.free();
        v.xh.free();
    }

    /// Repack MLX (n, k/8) words and (n, kg) scales/biases into Volta [npad/32][kg][32] layout.
    pub fn pack(v: *const Kernels, s: Stream, words: u64, scales: u64, biases: u64, q: Affine4) !void {
        const kg = q.k / 64;
        const k8 = q.k / 8;
        const w_total: usize = q.npad * k8;
        var wg: launch_.Args = .{};
        wg.add(words);
        for ([_]usize{ q.n, k8, kg, q.npad }) |val| wg.add(int(val));
        wg.add(q.w);
        try launch_.launch(v.pack_words, .{ .grid = .{ .x = u((w_total + 255) / 256) }, .block = .{ .x = 256 } }, s, &wg);
        const s_total: usize = q.npad * kg;
        for ([_]u64{ scales, biases }, [_]u64{ q.s, q.b }) |src, dst| {
            var sg: launch_.Args = .{};
            sg.add(src);
            for ([_]usize{ q.n, kg, q.npad }) |val| sg.add(int(val));
            sg.add(dst);
            try launch_.launch(v.pack_scales, .{ .grid = .{ .x = u((s_total + 255) / 256) }, .block = .{ .x = 256 } }, s, &sg);
        }
    }

    fn runPrep(v: *const Kernels, s: Stream, x: u64, rows: usize, k: usize, frag: bool, write_xs: bool) !void {
        const grid_rows = if (frag) (rows + 7) / 8 * 8 else rows;
        var g: launch_.Args = .{};
        g.add(x);
        for ([_]usize{ rows, k, k }) |val| g.add(int(val));
        g.add(v.xh.ptr);
        g.add(v.rs.ptr);
        g.add(if (write_xs) v.xs.ptr else @as(u64, 0));
        try launch_.launch(if (frag) v.prep_frag else v.prep, .{ .grid = .{ .x = u(grid_rows) }, .block = .{ .x = 256 } }, s, &g);
    }

    fn launchDecodePrepared(v: *const Kernels, s: Stream, xs: u64, q: Affine4, out: u64, rows: usize, frag: bool, f32_out: bool) !void {
        const sk = splitK(q.n, q.k);
        const gper = (q.k / 64) / sk;
        if (sk > 1 and sk * rows * q.n > v.max_part_elems) return error.SplitTooWide;
        const mt: usize = if (!frag or rows <= 8) 1 else if (rows <= 16) 2 else 4;
        const func = if (!frag) v.mt1 else if (mt == 1) v.mt1_frag else if (mt == 2) v.mt2_frag else v.mt4_frag;
        const gx = (q.n + 127) / 128;
        const gz = (rows + 8 * mt - 1) / (8 * mt);
        var g: launch_.Args = .{};
        for ([_]u64{ v.xh.ptr, v.rs.ptr, xs, q.w, q.s, q.b, out, if (sk > 1) v.part.ptr else @as(u64, 0) }) |ptr| g.add(ptr);
        for ([_]usize{ rows, q.n, q.k, gper, sk, @intFromBool(f32_out) }) |val| g.add(int(val));
        try launch_.launch(func, .{ .grid = .{ .x = u(gx), .y = u(sk), .z = u(gz) }, .block = .{ .x = 128 } }, s, &g);
        if (sk > 1) {
            const total: usize = rows * q.n;
            var rg: launch_.Args = .{};
            rg.add(v.part.ptr);
            rg.add(out);
            rg.add(@as(c_longlong, @intCast(total)));
            rg.add(int(sk));
            rg.add(int(@intFromBool(f32_out)));
            try launch_.launch(v.reduce, .{ .grid = .{ .x = u((total + 255) / 256) }, .block = .{ .x = 256 } }, s, &rg);
        }
    }

    fn decodeInto(v: *const Kernels, s: Stream, x: u64, xs_in: u64, q: Affine4, out: u64, rows: usize, f32_out: bool) !void {
        if (rows == 0 or rows > max_verify_rows) return error.WindowTooWide;
        if (q.k > v.max_k or q.k % 64 != 0) return error.InputMismatch;
        const frag = rows >= frag_min_rows or q.k >= frag_always_k;
        const xs = if (xs_in != 0) xs_in else v.xs.ptr;
        try v.runPrep(s, x, rows, q.k, frag, xs_in == 0);
        try v.launchDecodePrepared(s, xs, q, out, rows, frag, f32_out);
    }

    /// Decode or verify 1..128 rows: exact identical bits per row regardless of row count.
    pub fn decode(v: *const Kernels, s: Stream, x: u64, xs_in: u64, q: Affine4, out: u64, rows: usize) !void {
        return v.decodeInto(s, x, xs_in, q, out, rows, false);
    }

    /// Decode or verify 1..128 rows with unrounded FP32 output.
    pub fn decodeF32(v: *const Kernels, s: Stream, x: u64, xs_in: u64, q: Affine4, out: u64, rows: usize) !void {
        return v.decodeInto(s, x, xs_in, q, out, rows, true);
    }

    /// Decode or verify multiple projections sharing input `x` (prepares `x` once).
    pub fn decodeMany(v: *const Kernels, s: Stream, x: u64, xs_in: u64, outs: anytype, rows: usize) !void {
        if (rows == 0 or rows > max_verify_rows) return error.WindowTooWide;
        if (outs.len == 0) return;
        const k = outs[0].q.k;
        if (k > v.max_k or k % 64 != 0) return error.InputMismatch;
        const frag = rows >= frag_min_rows or k >= frag_always_k;
        const xs = if (xs_in != 0) xs_in else v.xs.ptr;
        try v.runPrep(s, x, rows, k, frag, xs_in == 0);
        for (outs) |o| {
            if (o.q.k != k) return error.InputMismatch;
            try v.launchDecodePrepared(s, xs, o.q, o.out, rows, frag, false);
        }
    }

    /// Prompt GEMM over arbitrary row counts in chunk-invariant 512-row slabs.
    pub fn prompt(v: *const Kernels, s: Stream, x: u64, q: Affine4, out: u64, rows: usize) !void {
        if (rows == 0) return;
        if (q.k > v.max_k or q.k % 64 != 0) return error.InputMismatch;
        var at: usize = 0;
        while (at < rows) : (at += prompt_slab) {
            const take = @min(prompt_slab, rows - at);
            try v.runPrep(s, x + at * q.k * 2, take, q.k, false, true);
            var g: launch_.Args = .{};
            for ([_]u64{ v.xh.ptr, v.rs.ptr, v.xs.ptr, q.w, q.s, q.b, out + at * q.n * 2 }) |ptr| g.add(ptr);
            for ([_]usize{ take, q.n, q.k, 0 }) |val| g.add(int(val));
            const gx = (q.n + 127) / 128;
            const gy = (take + 63) / 64;
            try launch_.launch(v.prefill, .{ .grid = .{ .x = u(gx), .y = u(gy) }, .block = .{ .x = 256 } }, s, &g);
        }
    }
};

test "Volta splitK: pure function of (n, k), power of two, leaves at least 4 groups per slice" {
    try std.testing.expectEqual(@as(usize, 16), splitK(48, 5120));
    try std.testing.expectEqual(@as(usize, 16), splitK(5120, 17408));
    try std.testing.expectEqual(@as(usize, 4), splitK(17408, 5120));
    try std.testing.expectEqual(@as(usize, 1), splitK(248320, 5120));
    try std.testing.expectEqual(@as(usize, 1), splitK(256, 256));
    try std.testing.expectEqual(@as(usize, 2), splitK(256, 512));
}
