//! GLM-5.4's loop kernels under the contract on CUDA: the second cycle's key lists, and the gate on a cycle's rows.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const loop = @import("glm_cuda").loop;
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_glm_loop_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const hidden = 6144;
const row_alone = "the same kernel, a row a launch";

fn noSums(_: c.Shape) usize {
    return 0;
}

fn gateDepth(s: c.Shape) usize {
    return ref.depth(s.n);
}

/// rows x picks x window, as a decode step, a verify window and a prompt chunk launch it.
const list_shapes = [_]c.Shape{ .{ .rows = 1, .n = 2048, .k = 128 }, .{ .rows = 8, .n = 2048, .k = 128 }, .{ .rows = 2048, .n = 2048, .k = 128 } };
const gate_shapes = [_]c.Shape{ .{ .rows = 1, .n = hidden, .k = hidden }, .{ .rows = 8, .n = hidden, .k = hidden }, .{ .rows = 2048, .n = hidden, .k = hidden } };

pub const Lists = struct {
    rig: rig_.Rig,
    ops: cuda.Module,
    picked: bool, // the first cycle chose its keys; else it attended every key
    late: bool = false, // the control: the launch reads the second key set one row late
    shape: c.Shape = undefined,
    at: usize = 0,
    shift: i64 = 0,
    picks: []i32 = &.{},
    in: [3]u64 = @splat(0), // picks, their counts, the position
    tokens: u64 = 0,
    counts: u64 = 0,
    msg: [160]u8 = undefined,

    const vt = g.hooks(Lists);

    pub fn kernel(self: *Lists) g.Kernel {
        const name = if (self.late) "control: GLM-5.4 key lists read the second key set a row late" else if (self.picked) "cuda glm tf_glm_loop_tokens after the first cycle's picks" else "cuda glm tf_glm_loop_tokens after every key";
        return .{ .spec = .{ .name = name, .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = "integers only: positions and cache rows, each list as the host writes it, alone or in its batch" }, .served = &list_shapes }, .ctx = self, .vt = &vt, .control = if (self.late) .shapes else null };
    }

    pub fn deinit(self: *Lists) void {
        self.rig.gpu.gpa.free(self.picks);
        self.picks = &.{};
        self.rig.deinit();
    }

    /// Positions from below the window up (every key), or past `n` keys (picks); a second key set before or after.
    pub fn prepare(self: *Lists, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        const a = self.rig.gpu.gpa;
        self.rig.reset();
        a.free(self.picks);
        self.picks = &.{};
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.at = if (self.picked) shape.n + 3 else (@min(shape.n, @max(shape.rows, 131)) - shape.rows);
        self.shift = if (rng.boolean()) 5_000_000 else -700_000;
        self.picks = try a.alloc(i32, shape.rows * shape.n);
        for (self.picks, 0..) |*p, i| p.* = @intCast(rng.uintLessThan(usize, self.at + i / shape.n + 1));
        const counts = try a.alloc(i32, shape.rows);
        defer a.free(counts);
        @memset(counts, @intCast(shape.n));
        const pos: i32 = @intCast(self.at);
        self.in = .{ try self.rig.input(std.mem.sliceAsBytes(self.picks)), try self.rig.input(std.mem.sliceAsBytes(counts)), try self.rig.input(std.mem.asBytes(&pos)) };
        self.tokens = try self.rig.output(shape.rows * self.width() * 4);
        self.counts = try self.rig.output(shape.rows * 4);
        return true;
    }

    fn width(self: *const Lists) usize {
        return self.shape.n + self.shape.k;
    }

    fn write(self: *Lists, first: usize, rows: usize, pos: u64, tokens: u64, counts: u64) !void {
        const l: loop.Lists = .{
            .picks = if (self.picked) self.in[0] + first * self.shape.n * 4 else 0,
            .picked = if (self.picked) self.in[1] + first * 4 else 0,
            .w = self.shape.n,
            .pos = pos,
            .shift = self.shift + @intFromBool(self.late),
            .window = self.shape.k,
            .tokens = tokens,
            .counts = counts,
        };
        try l.write(self.ops, self.rig.s, rows);
        try self.rig.s.synchronize();
    }

    pub fn run(self: *Lists) !void {
        try self.write(0, self.shape.rows, self.in[2], self.tokens, self.counts);
    }

    pub fn count(self: *Lists) usize {
        return self.shape.rows * (self.width() + 1) * 4;
    }

    pub fn reference(_: *Lists, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    /// Every entry against the host's list, the entries past it untouched, and three rows again a launch each.
    pub fn check(self: *Lists, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const w = self.width();
        const got = try a.dupe(u8, try self.rig.bytes(self.tokens, self.shape.rows * w * 4));
        defer a.free(got);
        const counts = try a.dupe(u8, try self.rig.bytes(self.counts, self.shape.rows * 4));
        defer a.free(counts);
        for (0..self.shape.rows) |r| {
            const q = self.at + r;
            const picks = if (self.picked) self.picks[r * self.shape.n ..][0..self.shape.n] else null;
            var n: i32 = 0;
            for (0..w) |i| {
                const want = ref.entry(picks, q, self.shape.k, self.shift, i);
                n += @intFromBool(want != null);
                const v = std.mem.readInt(i32, got[(r * w + i) * 4 ..][0..4], .little);
                if (v != want orelse -1) return try std.fmt.bufPrint(&self.msg, "row {d} entry {d}: {d} where the list has {?d}", .{ r, i, v, want });
            }
            const v = std.mem.readInt(i32, counts[r * 4 ..][0..4], .little);
            if (v != n) return try std.fmt.bufPrint(&self.msg, "row {d}: count {d} where {d} is due", .{ r, v, n });
        }
        for ([_]usize{ 0, self.shape.rows / 2, self.shape.rows - 1 }) |r| {
            const pos: i32 = @intCast(self.at + r);
            const alone = try self.rig.output(w * 4);
            const one = try self.rig.output(4);
            try self.write(r, 1, try self.rig.input(std.mem.asBytes(&pos)), alone, one);
            if (!std.mem.eql(u8, got[r * w * 4 ..][0 .. w * 4], try self.rig.bytes(alone, w * 4)) or
                !std.mem.eql(u8, counts[r * 4 ..][0..4], try self.rig.bytes(one, 4)))
                return try std.fmt.bufPrint(&self.msg, "row {d} alone differs from its batch", .{r});
        }
        return null;
    }
};

pub const Gate = struct {
    rig: rig_.Rig,
    ops: cuda.Module,
    alone: bool = false, // held to its own bytes a row a launch
    narrow_eps: bool = false, // the control: bf16's epsilon in the norm, not the fp32 one torch takes
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    x: []u16 = &.{}, // bf16 [rows][d]: the cycle's input
    h: []u16 = &.{}, // bf16 [rows][d]: its result
    w: []u16 = &.{}, // bf16 [d + 1]: the weights, then the bias
    gates: []ref.Gate = &.{},
    in: [3]u64 = @splat(0),
    out: u64 = 0,

    const vt = g.hooks(Gate);

    pub fn kernel(self: *Gate) g.Kernel {
        const name = if (self.narrow_eps) "control: GLM-5.4 gate with bf16's epsilon" else if (self.alone) "cuda glm tf_glm_loop_gate, each row as it is alone" else "cuda glm tf_glm_loop_gate";
        return .{
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = gateDepth,
                .out = .bf16,
                .in_place = true, // on the result rows, which `run` copies in first
                .replaces = if (self.alone) row_alone else null,
                .tiles = .{ .{}, .{ .size = ref.threads }, .{} },
                .served = &gate_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.narrow_eps) .shapes else null,
        };
    }

    fn free(self: *Gate) void {
        const a = self.rig.gpu.gpa;
        inline for (.{ "x", "h", "w", "gates" }) |name| {
            a.free(@field(self, name));
            @field(self, name) = &.{};
        }
    }

    pub fn deinit(self: *Gate) void {
        self.free();
        self.rig.deinit();
    }

    /// Rows from 1e-4 to 40 in size; non-finite: a NaN and an infinity in one row of each input; stress: ref.stress.
    pub fn prepare(self: *Gate, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const d = shape.n;
        if (shape.rows == 0 or d == 0) return false;
        const a = self.rig.gpu.gpa;
        self.rig.reset();
        self.free();
        self.shape = shape;
        self.fill = fill;
        self.x = try a.alloc(u16, shape.rows * d);
        self.h = try a.alloc(u16, shape.rows * d);
        self.w = try a.alloc(u16, d + 1);
        self.gates = try a.alloc(ref.Gate, shape.rows);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const sizes = [_]f32{ 1e-3, 1, 1e-4, 40, 0.05 };
        for (self.x, self.h, 0..) |*u, *v, i| {
            u.* = c.toBf16(sizes[i / d % sizes.len] * rng.floatNorm(f32));
            v.* = c.toBf16(sizes[i / d % sizes.len] * rng.floatNorm(f32));
        }
        for (self.w[0..d]) |*v| v.* = c.toBf16(2 * rng.floatNorm(f32) / @sqrt(@as(f32, @floatFromInt(d))));
        self.w[d] = c.toBf16(0.25);
        if (fill == .stress) ref.stress(rng, self.x, self.w[0..d], self.h, d, self.w[d], loop.gate_eps);
        if (fill == .nonfinite) {
            const nan = c.toBf16(std.math.nan(f32));
            const inf = c.toBf16(std.math.inf(f32));
            self.x[d / 3] = nan; // row 0 of 5 or more
            self.x[d + d / 2] = inf;
            self.h[2 * d + 5] = nan;
            self.h[3 * d - 1] = inf;
            self.h[3 * d] = c.toBf16(-std.math.inf(f32));
        }
        for (self.gates, 0..) |*v, r| v.* = .of(self.x[r * d ..][0..d], self.w[0..d], self.w[d], loop.gate_eps, fill == .stress);
        self.in = .{ try self.rig.input(std.mem.sliceAsBytes(self.x)), try self.rig.input(std.mem.sliceAsBytes(self.h)), try self.rig.input(std.mem.sliceAsBytes(self.w)) };
        self.out = try self.rig.output(self.h.len * 2);
        return true;
    }

    fn blend(self: *Gate, out: u64, first: usize, rows: usize) !void {
        const at = first * self.shape.n * 2;
        const d = self.rig.gpu.d;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(out + at, self.in[1] + at, rows * self.shape.n * 2, self.rig.s.handle), "cuMemcpyDtoDAsync");
        try loop.gateRowsEps(self.ops, self.rig.s, self.in[0] + at, out + at, self.in[2], self.shape.n, rows, if (self.narrow_eps) 0x1p-7 else loop.gate_eps);
    }

    pub fn run(self: *Gate) !void {
        try self.blend(self.out, 0, self.shape.rows);
        try self.rig.s.synchronize();
    }

    /// The same rows, each its own launch.
    pub fn replaced(self: *Gate) ![]const u8 {
        const out = try self.rig.scratch(self.h.len * 2);
        for (0..self.shape.rows) |r| try self.blend(out, r, 1);
        return self.rig.bytes(out, self.h.len * 2);
    }

    pub fn count(self: *Gate) usize {
        return self.h.len;
    }

    pub fn reference(self: *Gate, want: []f64, mag: []f64) !void {
        for (want, self.x, self.h, 0..) |*w, x, h, i| w.* = self.gates[i / self.shape.n].blend(x, h);
        @memset(mag, 0); // `bounds` carries the sums' errors through the sigmoid
    }

    pub fn bounds(self: *Gate, want: []const f64, _: []const f64, allow: []f64) !void {
        for (allow, want, self.x, self.h, 0..) |*l, w, x, h, i|
            l.* = if (std.math.isFinite(w)) self.gates[i / self.shape.n].allow(x, h, w) else 0;
    }

    pub fn simulate(self: *Gate, acc: c.Accum, order: g.Order, out: []f64) !void {
        const d = self.shape.n;
        for (0..self.shape.rows) |r| {
            const beta = try ref.Gate.summed(self.rig.gpu.gpa, self.x[r * d ..][0..d], self.w[0..d], self.w[d], loop.gate_eps, acc, order);
            const got: ref.Gate = .{ .beta = beta, .off = 0 };
            for (out[r * d ..][0..d], self.x[r * d ..][0..d], self.h[r * d ..][0..d]) |*o, x, h| o.* = got.blend(x, h);
        }
    }
};

/// Every registration, on the heap: the gates hold pointers to them.
pub const Set = struct {
    lists: [3]Lists,
    gates: [3]Gate,

    pub fn create(a: std.mem.Allocator, gpu: check_.Gpu, s: cuda.Stream, ops: cuda.Module, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const x = try a.create(Set);
        errdefer a.destroy(x);
        const rig: rig_.Rig = .{ .gpu = gpu, .s = s };
        x.* = .{
            .lists = .{ .{ .rig = rig, .ops = ops, .picked = true }, .{ .rig = rig, .ops = ops, .picked = false }, .{ .rig = rig, .ops = ops, .picked = true, .late = true } },
            .gates = .{ .{ .rig = rig, .ops = ops }, .{ .rig = rig, .ops = ops, .alone = true }, .{ .rig = rig, .ops = ops, .narrow_eps = true } },
        };
        for (&x.lists) |*k| try kernels.append(a, k.kernel());
        for (&x.gates) |*k| try kernels.append(a, k.kernel());
        return x;
    }

    pub fn destroy(x: *Set, a: std.mem.Allocator) void {
        for (&x.lists) |*k| k.deinit();
        for (&x.gates) |*k| k.deinit();
        a.destroy(x);
    }
};
