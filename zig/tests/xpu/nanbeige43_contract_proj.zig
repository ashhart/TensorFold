//! nanbeige43.cl's projections under the contract: window kernels against float64, one-row kernels against their bits.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const kit = @import("nanbeige43_contract_kit.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const rows = core.contract.rows;
const Mutation = kit.Mutation;
const val = kit.val;
const u = kit.u;

pub const Fmt = enum { w4, w8, head };

/// A 64-deep fma chain a block, then the blocks added in order.
fn depth(s: c.Shape) usize {
    return 64 + s.k / 64 + 1;
}

/// rows: x rows; n: outputs a row; k: the input width (a multiple of 64, of 128 for int8; n of 8 for int4).
pub const Proj = struct {
    a: std.mem.Allocator,
    rig: kit.Rig,
    k: xpu.Kernel,
    base: ?xpu.Kernel = null, // the window kernel, when the test is the one-row kernel's
    m: Mutation,
    fmt: Fmt,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    x: []u16 = &.{},
    w: []u32 = &.{},
    s: []u16 = &.{},
    z: []u32 = &.{},
    bufs: [6]?*anyopaque = undefined,

    const names = [_][2][]const u8{
        .{ "xpu nanbeige43 nb_gemm_w4 (int4 g32 asymmetric)", "xpu nanbeige43 nb_mv_w4" },
        .{ "xpu nanbeige43 nb_gemm_w8 (int8 g128 symmetric)", "xpu nanbeige43 nb_mv_w8" },
        .{ "xpu nanbeige43 nb_gemm_head (bf16, bf16 logits in fp32)", "xpu nanbeige43 nb_mv_head" },
    };

    pub fn spec(fmt: Fmt, one_row: bool) c.Spec {
        // an odd call for the edges; q, k|v, o, a prompt window's gate|up, a short window's down
        const proj: []const c.Shape = &.{ .{ .rows = 37, .n = 136, .k = 256 }, .{ .rows = 130, .n = 136, .k = 256 }, .{ .rows = 1, .n = 6144, .k = 3072 }, .{ .rows = 1, .n = 1024, .k = 3072 }, .{ .rows = 1, .n = 3072, .k = 6144 }, .{ .rows = 37, .n = 10752, .k = 3072 }, .{ .rows = 13, .n = 3072, .k = 10752 } };
        // the head at 4,096 of its 166,144 rows (each output's arithmetic is the same): a decode row and a window
        const head: []const c.Shape = &.{ .{ .rows = 5, .n = 1000, .k = 3072 }, .{ .rows = 1, .n = 4096, .k = 3072 }, .{ .rows = 16, .n = 4096, .k = 3072 }, .{ .rows = 65, .n = 72, .k = 3072 } };
        var sp: c.Spec = .{
            .name = names[@backingInt(fmt)][@intFromBool(one_row)],
            .accum = .f32,
            .depth = depth,
            .ops = 2,
            .mids = 1,
            .out = if (fmt == .head) .f32 else .bf16,
            .store = if (fmt == .head) .bf16 else null,
            .tiles = .{ .{ .size = 64, .min = 1 }, .{ .size = 64, .step = 8, .min = 8 }, .{ .size = 64, .step = if (fmt == .w8) 128 else 64, .min = 64 } },
            .served = if (fmt == .head) head else proj,
        };
        if (one_row) {
            sp.replaces = "the window kernel at each row";
            // 16 outputs a work-group, 4 a sub-group; a lane takes every 16th block of 64 (k past 1,024 idles lanes)
            sp.tiles = .{ .{ .size = 1, .min = 1 }, .{ .size = 16, .step = 8, .min = 8 }, .{ .size = 1024, .step = if (fmt == .w8) 128 else 64, .min = 64 } };
        }
        return sp;
    }

    fn symbols(fmt: Fmt) [2][:0]const u8 {
        return switch (fmt) {
            .w4 => .{ "nb_gemm_w4", "nb_mv_w4" },
            .w8 => .{ "nb_gemm_w8", "nb_mv_w8" },
            .head => .{ "nb_gemm_head", "nb_mv_head" },
        };
    }

    pub fn init(a: std.mem.Allocator, dev: *kit.Dev, m: Mutation, fmt: Fmt) !Proj {
        return .{ .a = a, .rig = .{ .a = a, .dev = dev }, .k = try dev.kernel(.nanbeige43, m, symbols(fmt)[0]), .m = m, .fmt = fmt };
    }

    /// The one-row kernel against the binding's window kernel on the same inputs.
    pub fn initRow(a: std.mem.Allocator, dev: *kit.Dev, m: Mutation, fmt: Fmt) !Proj {
        var t = try init(a, dev, .none, fmt);
        errdefer t.k.deinit();
        const row = try dev.kernel(.nanbeige43, m, symbols(fmt)[1]);
        t.base = t.k;
        t.k = row;
        t.m = m;
        return t;
    }

    pub fn deinit(t: *Proj) void {
        t.free();
        t.k.deinit();
        if (t.base) |*b| b.deinit();
        t.rig.deinit();
    }

    fn free(t: *Proj) void {
        inline for (.{ "x", "w", "s", "z" }) |f| {
            t.a.free(@field(t, f));
            @field(t, f) = &.{};
        }
    }

    pub fn kernel(t: *Proj) g.Kernel {
        return kit.mark(.{ .spec = spec(t.fmt, t.base != null), .ctx = t, .vt = &vt }, t.m);
    }
    const vt = g.hooks(Proj);

    /// W[o][i] as the decompressor gives it (bf16((q - z) * scale)), in float64.
    fn weight(t: *const Proj, o: usize, i: usize) f64 {
        const kk = t.shape.k;
        return switch (t.fmt) {
            .w4 => blk: {
                const gs = kk / 32;
                const q: i32 = @intCast((t.w[o * (kk / 8) + i / 8] >> @intCast(4 * (i % 8))) & 15);
                const zp: i32 = @intCast((t.z[(o / 8) * gs + i / 32] >> @intCast(4 * (o % 8))) & 15);
                break :blk kit.bf(@as(f64, @floatFromInt(q - zp)) * val(t.s[o * gs + i / 32]));
            },
            .w8 => blk: {
                const q: i32 = @intCast((t.w[o * (kk / 4) + i / 4] >> @intCast(8 * (i % 4))) & 255);
                break :blk kit.bf(@as(f64, @floatFromInt(q - 128)) * val(t.s[o * (kk / 128) + i / 128]));
            },
            .head => val(@truncate(t.w[(o * kk + i) / 2] >> @intCast(16 * ((o * kk + i) % 2)))),
        };
    }

    pub fn prepare(t: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const kk = shape.k;
        if (shape.rows == 0 or shape.n == 0 or kk == 0 or kk % 64 != 0) return false;
        if ((t.fmt == .w4 and shape.n % 8 != 0) or (t.fmt == .w8 and kk % 128 != 0)) return false;
        t.rig.reset();
        t.free();
        t.shape = shape;
        t.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = shape.n;
        t.x = try t.a.alloc(u16, shape.rows * kk);
        const words = switch (t.fmt) {
            .w4 => n * kk / 8,
            .w8 => n * kk / 4,
            .head => n * kk / 2,
        };
        t.w = try t.a.alloc(u32, words);
        const groups: usize = switch (t.fmt) {
            .w4 => kk / 32,
            .w8 => kk / 128,
            .head => 1,
        };
        t.s = try t.a.alloc(u16, n * groups);
        t.z = try t.a.alloc(u32, if (t.fmt == .w4) n / 8 * groups else 1);
        if (fill == .stress) {
            // mirrored integer halves (x 1..255, w +-1..15, scale 1): a small exact dot, partials past fp16's range
            const h = kk / 2;
            for (0..shape.rows) |r| for (0..h) |i| {
                const v: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 255));
                t.x[r * kk + i] = c.toBf16(v);
                t.x[r * kk + h + i] = c.toBf16(v - @as(f32, if (i < 8) 1 else 0));
            };
            @memset(t.s, c.toBf16(1));
            @memset(t.z, 0x88888888);
            @memset(t.w, 0);
            for (0..n) |o| for (0..h) |i| {
                const q: u32 = 1 + rng.uintLessThan(u32, 7);
                for ([2]usize{ i, h + i }, [2]bool{ false, true }) |at, neg| switch (t.fmt) {
                    .w4 => t.w[o * (kk / 8) + at / 8] |= (if (neg) 8 - q else 8 + q) << @intCast(4 * (at % 8)),
                    .w8 => t.w[o * (kk / 4) + at / 4] |= (if (neg) 128 - q else 128 + q) << @intCast(8 * (at % 4)),
                    .head => t.w[(o * kk + at) / 2] |= @as(u32, c.toBf16(if (neg) -@as(f32, @floatFromInt(q)) else @floatFromInt(q))) << @intCast(16 * ((o * kk + at) % 2)),
                };
            };
        } else {
            kit.fill(rng, t.x, 2);
            if (t.fmt == .head) {
                for (t.w) |*v| v.* = @as(u32, c.toBf16((rng.float(f32) * 2 - 1) * 0.1)) | @as(u32, c.toBf16((rng.float(f32) * 2 - 1) * 0.1)) << 16;
            } else for (t.w) |*v| {
                v.* = rng.int(u32);
            }
            for (t.s) |*v| v.* = c.toBf16(0.002 + rng.float(f32) * 0.02);
            for (t.z) |*v| v.* = rng.int(u32);
        }
        if (fill == .nonfinite) {
            // NaN in row 0, +Inf in row 1, -Inf in row 2, both infinities in row 3
            const at = [_][2]usize{ .{ 0, kk / 3 }, .{ 1, kk / 2 }, .{ 2, kk - 1 }, .{ 3, 0 }, .{ 3, kk - 1 } };
            const vals = [_]f32{ kit.planted[0], kit.planted[1], kit.planted[2], kit.planted[1], kit.planted[2] };
            for (at, vals) |p, v| if (p[0] < shape.rows) {
                t.x[p[0] * kk + p[1]] = c.toBf16(v);
            };
        }
        t.bufs[0] = try t.rig.input(std.mem.sliceAsBytes(t.w));
        t.bufs[1] = try t.rig.input(std.mem.sliceAsBytes(t.s));
        t.bufs[2] = try t.rig.input(std.mem.sliceAsBytes(t.z));
        t.bufs[3] = try t.rig.input(std.mem.sliceAsBytes(t.x));
        const out_bytes: usize = if (t.fmt == .head) 4 else 2;
        t.bufs[4] = try t.rig.output(shape.rows * n * out_bytes);
        if (t.base != null) t.bufs[5] = try t.rig.scratch(shape.rows * n * out_bytes);
        return true;
    }

    fn launch(t: *Proj, k: xpu.Kernel, one_row: bool, y: ?*anyopaque) !void {
        const s = t.shape;
        const b = t.bufs;
        const groups: [3]u32 = if (one_row) .{ u((s.n + 15) / 16), u(s.rows), 1 } else .{ u((s.n + 63) / 64), u((s.rows + 63) / 64), 1 };
        try t.rig.launch(k, groups, .{ b[0], b[1], b[2], b[3], y, u(s.k), u(s.n), u(s.rows), u(s.n), @as(u32, 0) });
    }

    pub fn run(t: *Proj) !void {
        try t.launch(t.k, t.base != null, t.bufs[4]);
    }

    pub fn count(t: *Proj) usize {
        return t.shape.rows * t.shape.n;
    }

    /// The window kernel's bytes on the one-row kernel's inputs.
    pub fn replaced(t: *Proj) ![]const u8 {
        const base = t.base orelse return error.NotAReplacement;
        try t.launch(base, false, t.bufs[5]);
        return t.rig.bytes(t.bufs[5], t.count() * @as(usize, if (t.fmt == .head) 4 else 2));
    }

    fn terms(t: *const Proj, r: usize, o: usize, buf: []f64) void {
        const kk = t.shape.k;
        for (buf, 0..) |*v, i| v.* = val(t.x[r * kk + i]) * t.weight(o, i);
    }

    pub fn reference(t: *Proj, want: []f64, mag: []f64) !void {
        const buf = try t.a.alloc(f64, t.shape.k);
        defer t.a.free(buf);
        for (0..t.shape.rows) |r| for (0..t.shape.n) |o| {
            t.terms(r, o, buf);
            var s: f64 = 0;
            var m: f64 = 0;
            for (buf) |v| {
                s += v;
                m += @abs(v);
            }
            want[r * t.shape.n + o] = s;
            mag[r * t.shape.n + o] = m;
        };
    }

    pub fn simulate(t: *Proj, acc: c.Accum, order: g.Order, out: []f64) !void {
        const buf = try t.a.alloc(f64, t.shape.k);
        defer t.a.free(buf);
        for (0..t.shape.rows) |r| for (0..t.shape.n) |o| {
            t.terms(r, o, buf);
            out[r * t.shape.n + o] = rows.sumIn(acc, order, buf);
        };
    }
};
