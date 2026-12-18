//! tf_nd_rope (q|k|v rotated at torch's three roundings, q times the Llama 4 scale) and tf_nd_rope_table's tables.
const std = @import("std");
const cuda = @import("cuda");
const gpu_check = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const common = @import("contract_nemotron_decision_common.zig");

const D = common.head_dim;
const half = D / 2;
const H = common.heads;
const KV = common.kv_heads;
const all = H + 2 * KV;
/// The release's YaRN attention factor, Llama 4 beta and original window; positions up to the window and past it.
const att: f32 = 1.2772588722239781;
const beta: f32 = 0.1;
const original: f32 = 16384;
/// Table positions the rotary fixture draws from: past the original window, so the query scale moves.
const table_rows = 40000;
/// CUDA's cosf, sinf and logf (no fast math) are within 2 fp32 ulps: the check allows 4 either side.
const trig_ulps = 4;

fn one(_: c.Shape) usize {
    return 1;
}

/// Rows a pass rotates (n: heads a row).
const rope_served = [_]c.Shape{ .{ .rows = 1, .n = all, .k = 1 }, .{ .rows = 7, .n = all, .k = 1 }, .{ .rows = 64, .n = all, .k = 1 }, .{ .rows = 600, .n = all, .k = 1 } };
/// Positions a table holds (n: its width): a short read, and the 131,072-token window.
const table_served = [_]c.Shape{ .{ .rows = 1, .n = D, .k = 1 }, .{ .rows = 4096, .n = D, .k = 1 }, .{ .rows = 131072, .n = D, .k = 1 } };

pub const Case = struct {
    pub const Which = enum { rope, table };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    k: *const common.nd.Kernels,
    which: Which,
    control: bool,
    r: usize = 0,
    qkv: []u16 = &.{},
    pos: []i32 = &.{},
    cs: []u16 = &.{},
    sn: []u16 = &.{},
    qs: []u16 = &.{},
    inv: []f32 = &.{},
    dev: [5]u64 = @splat(0),
    out: u64 = 0,
    msg: [240]u8 = undefined,

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, k: *const common.nd.Kernels, which: Which, control: bool) !Case {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .k = k, .which = which, .control = control };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn spec(self: *const Case) c.Spec {
        return switch (self.which) {
            .rope => .{
                .name = if (self.control) "control nemotron_decision tf_nd_rope omits the last row" else "nemotron_decision tf_nd_rope",
                .accum = .none,
                .depth = one,
                .out = .bf16,
                .tiles = .{ .{ .size = 1 }, .{}, .{} },
                .served = &rope_served,
            },
            .table => .{
                .name = if (self.control) "control nemotron_decision tf_nd_rope_table without the YaRN attention factor" else "nemotron_decision tf_nd_rope_table",
                .accum = .none,
                .depth = one,
                .out = .bf16,
                .tiles = .{ .{ .size = common.threads / half }, .{}, .{} },
                .served = &table_served,
            },
        };
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub fn count(self: *Case) usize {
        return switch (self.which) {
            .rope => self.r * all * D,
            .table => self.r * (2 * D + 1),
        };
    }

    fn random(rng: std.Random, out: []u16, lo: f32, hi: f32) void {
        for (out) |*v| v.* = common.gm.f32ToBf16(lo + rng.float(f32) * (hi - lo));
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const width: usize = if (self.which == .rope) all else D;
        if (shape.rows == 0 or shape.n != width) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.r = shape.rows;
        const nan = std.math.nan(f32);
        const inf = std.math.inf(f32);
        if (self.which == .table) {
            self.inv = try a.alloc(f32, half);
            for (self.inv, 0..) |*v, f| v.* = @floatCast(std.math.pow(f64, 5e6, -@as(f64, @floatFromInt(f)) / half) * (0.75 + 0.5 * rng.float(f64)));
            if (fill == .nonfinite) {
                self.inv[3] = nan;
                self.inv[5] = inf;
                self.inv[7] = -inf;
            }
            self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.inv));
            self.out = try self.rig.output(self.count() * 2);
            return true;
        }
        self.qkv = try a.alloc(u16, self.r * all * D);
        random(rng, self.qkv, -4, 4);
        self.pos = try a.alloc(i32, self.r);
        for (self.pos, 0..) |*p, i| p.* = if (i == 0) table_rows - 1 else @intCast(rng.uintLessThan(u32, table_rows));
        self.cs = try a.alloc(u16, table_rows * D);
        self.sn = try a.alloc(u16, table_rows * D);
        random(rng, self.cs, -1, 1);
        random(rng, self.sn, -1, 1);
        self.qs = try a.alloc(u16, table_rows);
        random(rng, self.qs, 1, 1.3);
        if (fill == .nonfinite) {
            // NaN, +inf and -inf in q, k and v of one row each, both infinities in a fourth row's pair
            const at = [_][2]usize{ .{ 0, 5 }, .{ 1, H * D + 70 }, .{ 2, (H + KV) * D + 3 }, .{ 3, 9 }, .{ 3, 9 + half } };
            const put = [_]f32{ nan, inf, -inf, inf, -inf };
            for (at, put) |p, v| if (p[0] < self.r) {
                self.qkv[p[0] * all * D + p[1]] = common.gm.f32ToBf16(v);
            };
        }
        for ([_][]const u8{ std.mem.sliceAsBytes(self.qkv), std.mem.sliceAsBytes(self.pos), std.mem.sliceAsBytes(self.cs), std.mem.sliceAsBytes(self.sn), std.mem.sliceAsBytes(self.qs) }, &self.dev) |b, *p| p.* = try self.rig.input(b);
        self.out = try self.rig.output(self.count() * 2);
        return true;
    }

    pub fn run(self: *Case) !void {
        switch (self.which) {
            .rope => {
                const n = self.r - @intFromBool(self.control);
                const kk = self.out + self.r * H * D * 2;
                const v = kk + self.r * KV * D * 2;
                try self.k.rope(self.rig.s, self.dev[0], self.dev[1], self.dev[2], self.dev[3], self.dev[4], self.out, kk, v, n, H, KV);
            },
            .table => {
                const sn = self.out + self.r * D * 2;
                const qs = sn + self.r * D * 2;
                try self.k.ropeTable(self.rig.s, self.dev[0], self.out, sn, qs, self.r, half, if (self.control) 1 else att, beta, original);
            },
        }
        try self.rig.s.synchronize();
    }

    /// The kernel's steps on the host: products and the sum each rounded to bf16, then q times its position's scale.
    fn rope(self: *const Case, out: []u16) void {
        const b = common.gm.f32ToBf16;
        const v = common.val;
        const r = common.rbf;
        const ks = out[self.r * H * D ..];
        const vs = ks[self.r * KV * D ..];
        for (0..self.r) |t| {
            const p: usize = @intCast(self.pos[t]);
            const qs = v(self.qs[p]);
            for (0..all) |h| {
                const src = self.qkv[(t * all + h) * D ..][0..D];
                if (h >= H + KV) {
                    @memcpy(vs[(t * KV + h - H - KV) * D ..][0..D], src);
                    continue;
                }
                const dst = if (h < H) out[(t * H + h) * D ..][0..D] else ks[(t * KV + h - H) * D ..][0..D];
                for (0..half) |i| {
                    const x = v(src[i]);
                    const y = v(src[i + half]);
                    const c0 = v(self.cs[p * D + i]);
                    const s0 = v(self.sn[p * D + i]);
                    const c1 = v(self.cs[p * D + i + half]);
                    const s1 = v(self.sn[p * D + i + half]);
                    var lo = r(r(x * c0) + r(-y * s0));
                    var hi = r(r(y * c1) + r(x * s1));
                    if (h < H) {
                        lo = r(lo * qs);
                        hi = r(hi * qs);
                    }
                    dst[i] = b(lo);
                    dst[i + half] = b(hi);
                }
            }
        }
    }

    /// The fp32 values within trig_ulps either side of float64's `x` (NaN where it is not finite).
    fn span(x: f64) [2]f32 {
        if (!std.math.isFinite(x)) return .{ std.math.nan(f32), std.math.nan(f32) };
        var lo: f32 = @floatCast(x);
        var hi = lo;
        for (0..trig_ulps) |_| {
            lo = std.math.nextAfter(f32, lo, -std.math.inf(f32));
            hi = std.math.nextAfter(f32, hi, std.math.inf(f32));
        }
        return .{ lo, hi };
    }

    /// A table value's range: CUDA's cosf or sinf of the kernel's angle times att in fp32, rounded to bf16.
    fn range(x: f64, m: f32) [2]f32 {
        const s = span(x);
        if (std.math.isNan(s[0])) return s;
        const a = common.rbf(s[0] * m);
        const b = common.rbf(s[1] * m);
        return .{ @min(a, b), @max(a, b) };
    }

    fn within(got: f32, r: [2]f32) bool {
        if (std.math.isNan(r[0])) return std.math.isNan(got);
        return got >= r[0] and got <= r[1];
    }

    /// Every table value inside the range CUDA's cosf, sinf and logf allow, and the angle exactly the kernel's.
    fn table(self: *Case, out: []const u8) ?[]const u8 {
        const sn = self.r * D;
        const qs = 2 * sn;
        for (0..self.r) |p| {
            for (0..half) |f| {
                const ang = @as(f32, @floatFromInt(p)) * self.inv[f];
                const rc = range(@cos(@as(f64, ang)), att);
                const rs = range(@sin(@as(f64, ang)), att);
                for ([_]usize{ p * D + f, p * D + half + f }) |i| {
                    const gc = c.read(.bf16, out, i);
                    const gs = c.read(.bf16, out, sn + i);
                    if (!within(@floatCast(gc), rc) or !within(@floatCast(gs), rs))
                        return std.fmt.bufPrint(&self.msg, "position {d} frequency {d}: cos {e}, sin {e} outside [{e}, {e}], [{e}, {e}]", .{ p, f, gc, gs, rc[0], rc[1], rs[0], rs[1] }) catch "table value out of range";
                }
            }
            const lg = @log(1 + @floor(@as(f64, @as(f32, @floatFromInt(p)) / original)));
            const rl = span(lg);
            const lo = common.rbf(1 + beta * rl[0]);
            const hi = common.rbf(1 + beta * rl[1]);
            const got: f32 = @floatCast(c.read(.bf16, out, qs + p));
            if (!(got >= lo and got <= hi)) return std.fmt.bufPrint(&self.msg, "position {d}: query scale {e} outside [{e}, {e}]", .{ p, got, lo, hi }) catch "query scale out of range";
        }
        return null;
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (self.which == .table) return self.table(got);
        const want = try self.arena.allocator().alloc(u16, self.count());
        self.rope(want);
        return common.same(got, std.mem.sliceAsBytes(want), .bf16, &self.msg);
    }

    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.CheckedByItsOwnSteps;
    }
};

test "the query scale's log stays inside the allowed range at the window's edges" {
    for ([_]f32{ 0, 16383, 16384, 131071 }) |p| {
        const lg = @log(1 + @floor(@as(f64, p / original)));
        const r = Case.span(lg);
        try std.testing.expect(r[0] <= r[1] and r[0] <= lg and lg <= r[1]);
    }
}
