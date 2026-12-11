//! Mini's raw AR under the contract: host arithmetic for the served launch, tf_ink2_loop_ar's bits for its twin.
const std = @import("std");
const core = @import("core");
const ink = @import("inkling2");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_inkling2_ops_ref.zig");
const base = @import("contract_inkling2_loop_math.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const lm = ink.loop_math_cuda;
const eps = base.eps;
const mini_h = base.mini_h;
const queryScale = base.queryScale;
const softmax = base.softmax;
const arStressSource = base.arStressSource;
const close = base.close;
const bf = base.bf;
const cudaMax = base.cudaMax;
const scale = base.scale;
const reduce = base.reduce;
const fail = base.fail;

const ar_shapes = [_]c.Shape{
    .{ .rows = 1, .n = mini_h, .k = 1 },
    .{ .rows = 16, .n = 128, .k = 3 },
    .{ .rows = 2048, .n = 128, .k = 3 },
};

/// Decode rows at Mini's width, one and three queries: the register kernel against tf_ink2_loop_ar's bytes.
const reg_shapes = [_]c.Shape{
    .{ .rows = 1, .n = mini_h, .k = 3 },
    .{ .rows = 1, .n = mini_h, .k = 1 },
    .{ .rows = 4, .n = mini_h, .k = 3 },
    .{ .rows = 16, .n = mini_h, .k = 1 },
    .{ .rows = 3, .n = 2560, .k = 2 },
    .{ .rows = 2, .n = 640, .k = 3 },
};

/// Raw AR before controllers: `nb` completed blocks plus a partial. Controls omit the second completed block.
pub const Ar = struct {
    kern: *const lm.Kernels,
    partial_bf16: bool,
    short: bool = false,
    /// Against tf_ink2_loop_ar's bytes: the served launch at Mini's width takes tf_ink2_loop_ar_reg.
    baseline: bool = false,
    nb: usize = 2,
    shape: c.Shape = undefined,
    blocks: [lm.max_blocks][]u16 = @splat(&.{}),
    partial32: []f32 = &.{},
    partial16: []u16 = &.{},
    query: []f32 = &.{},
    dev: [lm.max_blocks + 2]u64 = @splat(0), // blocks, partial, query
    out: u64 = 0,
    old: u64 = 0,

    pub fn spec(self: *const Ar) c.Spec {
        if (self.baseline) return .{
            .name = if (self.short) "control: inkling2 loop tf_ink2_loop_ar_reg omitting its second completed block" else switch (self.nb) {
                0 => "inkling2 loop tf_ink2_loop_ar_reg (no completed block, BF16 partial)",
                2 => "inkling2 loop tf_ink2_loop_ar_reg (2 completed blocks, FP32 partial)",
                5 => "inkling2 loop tf_ink2_loop_ar_reg (5 completed blocks, BF16 partial)",
                else => "inkling2 loop tf_ink2_loop_ar_reg (8 completed blocks, FP32 partial)",
            },
            .accum = .f32,
            .depth = depth,
            .out = .f32,
            .served = if (self.short) reg_shapes[0..1] else &reg_shapes,
            .replaces = "tf_ink2_loop_ar",
        };
        return .{ .name = if (self.short) "control: inkling2 loop raw AR omitting its second completed block" else if (self.partial_bf16) "inkling2 loop tf_ink2_loop_ar (BF16 partial, FP32 unnormalized output)" else "inkling2 loop tf_ink2_loop_ar (FP32 partial, FP32 unnormalized output)", .accum = .f32, .depth = depth, .out = .f32, .served = if (self.short) ar_shapes[1..2] else &ar_shapes };
    }

    fn depth(s: c.Shape) usize {
        return (s.n + 511) / 512 + 10 + 3;
    }

    pub fn control(self: *const Ar) ?g.Gate {
        return if (self.short) .shapes else null;
    }

    pub fn free(self: *Ar, a: std.mem.Allocator) void {
        for (&self.blocks) |*x| a.free(x.*);
        a.free(self.partial32);
        a.free(self.partial16);
        a.free(self.query);
        self.blocks = @splat(&.{});
        self.partial32 = &.{};
        self.partial16 = &.{};
        self.query = &.{};
    }

    pub fn prepare(self: *Ar, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, rng: std.Random) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k > lm.max_queries) return false;
        self.free(a);
        self.shape = shape;
        const nb = self.nb;
        for (self.blocks[0..nb], 0..) |*x, source| {
            x.* = try ref.bfs(a, rng, shape.rows * shape.n, -1, 1);
            if (fill == .stress) {
                for (x.*, 0..) |*v, i| v.* = c.toBf16(arStressSource(source, i % shape.n));
            }
        }
        if (self.partial_bf16) {
            self.partial16 = try ref.bfs(a, rng, shape.rows * shape.n, -1, 1);
            if (fill == .stress) {
                for (self.partial16, 0..) |*v, i| v.* = c.toBf16(arStressSource(nb, i % shape.n));
            }
            if (fill == .nonfinite and nb == 0) ref.plant(u16, self.partial16, shape.rows, shape.n, ref.asBf);
            self.dev[nb] = try ref.input(rig, self.partial16);
        } else {
            self.partial32 = try ref.f32s(a, rng, shape.rows * shape.n, -1, 1);
            if (fill == .stress) {
                for (self.partial32, 0..) |*v, i| v.* = arStressSource(nb, i % shape.n);
            }
            if (fill == .nonfinite and nb == 0) ref.plant(f32, self.partial32, shape.rows, shape.n, ref.asF32);
            self.dev[nb] = try ref.input(rig, self.partial32);
        }
        self.query = try ref.f32s(a, rng, shape.k * shape.n, -0.25, 0.25);
        if (fill == .stress) @memset(self.query, 0);
        if (fill == .nonfinite) for (self.blocks[0..nb]) |x| ref.plant(u16, x, shape.rows, shape.n, ref.asBf);
        for (self.blocks[0..nb], 0..) |x, i| self.dev[i] = try ref.input(rig, x);
        self.dev[lm.max_blocks + 1] = try ref.input(rig, self.query);
        self.out = try rig.output(self.count() * 4);
        if (self.baseline) self.old = try rig.scratch(self.count() * 4);
        return true;
    }

    fn args(self: *const Ar, out: u64, blocks: usize) lm.ArArgs {
        var m: lm.ArArgs = .{ .partial = self.dev[self.nb], .query = self.dev[lm.max_blocks + 1], .out = out, .n_blocks = @intCast(blocks), .partial_bf16 = @intFromBool(self.partial_bf16), .nq = @intCast(self.shape.k), .rows = @intCast(self.shape.rows), .c = @intCast(self.shape.n), .eps = eps };
        for (0..blocks) |j| m.blocks[j] = self.dev[j];
        return m;
    }

    pub fn run(self: *Ar, rig: *rig_.Rig) !void {
        try lm.ar(self.kern, rig.s, self.args(self.out, if (self.short) 1 else self.nb));
    }

    /// tf_ink2_loop_ar itself on the same inputs (the served launch takes the register kernel at these widths).
    pub fn replaced(self: *Ar, rig: *rig_.Rig) ![]const u8 {
        try lm.launchAr(self.kern.ar_fn, rig.s, self.args(self.old, self.nb));
        return rig.bytes(self.old, self.count() * 4);
    }

    pub fn count(self: *const Ar) usize {
        return self.shape.rows * self.shape.n * self.shape.k;
    }

    fn entry(self: *const Ar, source: usize, row: usize, col: usize) f32 {
        const at = row * self.shape.n + col;
        return if (source < self.nb) bf(self.blocks[source][at]) else if (self.partial_bf16) bf(self.partial16[at]) else self.partial32[at];
    }

    pub fn solve(self: *const Ar, a: std.mem.Allocator, s: ref.Sums, out: []ref.Iv) !void {
        const cols = self.shape.n;
        const n = self.nb + 1;
        const terms = try a.alloc(ref.Iv, cols);
        defer a.free(terms);
        const scratch = try a.alloc(f64, cols);
        defer a.free(scratch);
        for (0..self.shape.rows) |row| {
            var inv: [lm.max_blocks + 1]ref.Iv = undefined;
            for (0..n) |j| {
                for (terms, 0..) |*t, i| {
                    const x = ref.Iv.of(self.entry(j, row, i));
                    t.* = x.mul(x);
                }
                inv[j] = ref.rms(s.sum(terms, depth(self.shape), scratch), cols, eps);
            }
            for (0..self.shape.k) |q| {
                var logits: [lm.max_blocks + 1]ref.Iv = undefined;
                for (0..n) |j| {
                    for (terms, 0..) |*t, i| t.* = ref.Iv.of(self.entry(j, row, i)).mul(inv[j]).mul(ref.Iv.of(self.query[q * cols + i]));
                    logits[j] = s.sum(terms, depth(self.shape), scratch).mul(queryScale(cols));
                }
                softmax(logits[0..n]);
                for (0..cols) |i| {
                    var value = ref.Iv.of(0);
                    for (0..n) |j| {
                        const beta = ref.Iv.of(self.entry(j, row, i)).mul(inv[j]);
                        value = value.add(logits[j].mul(beta));
                    }
                    out[(q * self.shape.rows + row) * cols + i] = value;
                }
            }
        }
    }

    pub fn check(self: *const Ar, a: std.mem.Allocator, got: []const u8, msg: []u8) !?[]const u8 {
        const cols = self.shape.n;
        const sources = self.nb + 1;
        const raw = try a.alloc(f32, cols);
        defer a.free(raw);
        const beta = try a.alloc(f32, sources * cols);
        defer a.free(beta);
        var weights: [lm.max_blocks + 1]f32 = undefined;
        for (0..self.shape.rows) |row| {
            for (0..sources) |j| {
                for (raw, 0..) |*v, i| v.* = self.entry(j, row, i);
                const inv = 1.0 / @sqrt(reduce(raw, raw, 512) / @as(f32, @floatFromInt(cols)) + eps);
                for (beta[j * cols ..][0..cols], raw) |*v, x| v.* = x * inv;
            }
            for (0..self.shape.k) |q| {
                var logits: [lm.max_blocks + 1]f32 = undefined;
                var m = -std.math.inf(f32);
                for (0..sources) |j| {
                    const query = self.query[q * cols ..][0..cols];
                    logits[j] = reduce(query, beta[j * cols ..][0..cols], 512) * scale(cols);
                    m = cudaMax(m, logits[j]);
                }
                var den: f32 = 0;
                for (0..sources) |j| {
                    weights[j] = @exp(logits[j] - m);
                    den += weights[j];
                }
                for (0..sources) |j| weights[j] /= den;
                for (0..cols) |i| {
                    var want: f32 = 0;
                    for (0..sources) |j| want = @mulAdd(f32, weights[j], beta[j * cols + i], want);
                    const at = (q * self.shape.rows + row) * cols + i;
                    const value = ref.readF32(got, at);
                    if (!close(value, want)) return fail(msg, "query {d} row {d} col {d}: {e} where {e} is due", .{ q, row, i, value, want });
                }
            }
        }
        return null;
    }
};

test "AR normalizes each FP32 query term before reduction and scales after its dot" {
    const source = [_]f32{
        @bitCast(@as(u32, 0x3f800008)), @bitCast(@as(u32, 0x3f800001)),
        @bitCast(@as(u32, 0x40400001)), 0,
    };
    const query = [_]f32{
        @bitCast(@as(u32, 0x3f800010)), @bitCast(@as(u32, 0x3fffffff)),
        @bitCast(@as(u32, 0xc0000001)), 0,
    };
    const inv: f32 = @bitCast(@as(u32, 0x3f800001));
    var normalized: [4]f32 = undefined;
    for (&normalized, source) |*v, x| v.* = x * inv;
    const dot = reduce(&query, &normalized, 512);
    const old = reduce(&query, &source, 512) * inv * scale(source.len);
    const scaled = dot * scale(source.len);
    try std.testing.expectEqual(@as(u32, 0xbfbffffb), @as(u32, @bitCast(scaled)));
    try std.testing.expectEqual(@as(u32, 0xbfbffffa), @as(u32, @bitCast(old)));
}
