//! Kolibri 1.1's selection on Metal under gates 1-4: scores, top-k, lists and masks bit for bit core index_rows.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const sel = tf.sparse_rows_metal;
const rule = contract.index_rows;
const base = "core sel ";

const D = 128;
const H = 12; // Kolibri 1.1's scored heads: one group of 48 over 4 key heads
const qs = 48 * D;
const ks = 4 * D;
const sink = 8;
const local = 128;

fn none(_: c.Shape) usize {
    return 0;
}

fn bf(x: f32) u16 {
    return c.toBf16(x);
}

/// Shapes: scores (rows, keys, 128), top-k (rows, scores a row, picks), lists (rows, positions, picks).
const scores_shapes = [_]c.Shape{ .{ .rows = 1, .n = 16384, .k = D }, .{ .rows = 4, .n = 4096, .k = D }, .{ .rows = 7, .n = 2300, .k = D }, .{ .rows = 3, .n = 200, .k = D }, .{ .rows = 13, .n = 137, .k = D } };
const topk_shapes = [_]c.Shape{ .{ .rows = 1, .n = 16384, .k = 2048 }, .{ .rows = 2, .n = 2300, .k = 2048 }, .{ .rows = 3, .n = 255, .k = 64 }, .{ .rows = 7, .n = 1, .k = 1 }, .{ .rows = 13, .n = 513, .k = 15 }, .{ .rows = 65, .n = 33, .k = 2048 } };
const lists_shapes = [_]c.Shape{ .{ .rows = 1, .n = 16384, .k = 2048 }, .{ .rows = 16, .n = 4096, .k = 2048 }, .{ .rows = 9, .n = 2300, .k = 2048 }, .{ .rows = 5, .n = 300, .k = 64 } };

const Which = enum { scores, topk, lists };

pub const Sel = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    name: []const u8,
    which: Which,
    ctl: u8,
    pipes: sel.Pipes,
    shape: c.Shape = undefined,
    pos: []u32 = &.{},
    f: []f32 = &.{}, // top-k: the scores
    h: []u16 = &.{}, // scores: q rows then key rows
    top: []i32 = &.{}, // top-k: the counts; lists: the picks then the picked counts
    ins: [2]rig_.Ref = undefined,
    out: [3]rig_.Ref = undefined,
    msg: [200]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, which: Which, ctl: u8, name: []const u8) !Sel {
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .name = name, .which = which, .ctl = ctl, .pipes = try sel.Pipes.init(a, device, ctl) };
    }

    fn free(p: *Sel) void {
        p.a.free(p.pos);
        p.a.free(p.f);
        p.a.free(p.h);
        p.a.free(p.top);
        p.pos = &.{};
        p.f = &.{};
        p.h = &.{};
        p.top = &.{};
    }

    pub fn deinit(p: *Sel) void {
        p.free();
        p.pipes.deinit();
        p.rig.deinit();
    }

    pub fn kernel(p: *Sel) g.Kernel {
        const served: []const c.Shape = switch (p.which) {
            .scores => &scores_shapes,
            .topk => &topk_shapes,
            .lists => &lists_shapes,
        };
        const stated = "bits equal core index_rows' (scores: fma chains, ReLU, heads in order; top-k: ties to the lower index)";
        const spec: c.Spec = .{ .name = p.name, .accum = .none, .depth = none, .out = .raw, .nan = .{ .stated = stated }, .served = served };
        return .{ .spec = spec, .ctx = p, .vt = &vt, .control = if (p.ctl != 0) .shapes else null };
    }

    const vt = g.hooks(Sel);

    /// Rows at spread positions below n + sink + local: the last row at the end, row 1 the last every-key row.
    fn positions(p: *Sel, rng: std.Random, n: usize) !void {
        p.pos = try p.a.alloc(u32, p.shape.rows);
        for (p.pos, 0..) |*x, r| x.* = @intCast(if (r + 1 == p.pos.len) n - 1 else if (r == 1) @min(n - 1, sink + 2048 + local - 1) else rng.uintLessThan(usize, n));
    }

    pub fn prepare(p: *Sel, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        p.free();
        p.rig.reset();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x53454c);
        const rng = prng.random();
        const rows = shape.rows;
        switch (p.which) {
            .scores => {
                if (shape.k != D) return false;
                try p.positions(rng, shape.n);
                p.h = try p.a.alloc(u16, rows * qs + shape.n * ks);
                for (p.h) |*v| v.* = bf(rng.floatNorm(f32));
                if (fill == .nonfinite) {
                    p.h[5] = bf(std.math.nan(f32));
                    p.h[rows * qs + sink * ks + 3] = bf(std.math.inf(f32));
                    if (rows > 1) p.h[qs + 7] = bf(-std.math.inf(f32));
                }
                p.ins = .{ try p.rig.input(std.mem.sliceAsBytes(p.h)), try p.rig.input(std.mem.sliceAsBytes(p.pos)) };
                p.out[0] = try p.rig.output(rows * shape.n * 4);
                p.out[1] = try p.rig.output(rows * 4);
            },
            .topk => {
                p.f = try p.a.alloc(f32, rows * shape.n);
                // ties: half the values on a quarter grid
                for (p.f) |*v| v.* = if (rng.boolean()) @floor(rng.floatNorm(f32) * 4) / 4 else rng.floatNorm(f32);
                if (p.f.len > 3) {
                    p.f[0] = -0.0;
                    p.f[1] = 0.0;
                }
                if (fill == .nonfinite) for (p.f, 0..) |*v, i| if (i % 7 == 3) {
                    v.* = if (i % 3 == 0) std.math.nan(f32) else if (i % 3 == 1) std.math.inf(f32) else -std.math.inf(f32);
                };
                p.top = try p.a.alloc(i32, rows); // counts: within [0, n], past n (clamped), negative (none)
                for (p.top, 0..) |*x, r| x.* = if (r == 1) @intCast(shape.n + 9) else if (r == 2) -3 else @intCast(rng.uintAtMost(usize, shape.n));
                p.ins = .{ try p.rig.input(std.mem.sliceAsBytes(p.f)), try p.rig.input(std.mem.sliceAsBytes(p.top)) };
                p.out[0] = try p.rig.output(rows * shape.k * 4);
                p.out[1] = try p.rig.output(rows * 4);
            },
            .lists => {
                try p.positions(rng, shape.n);
                const k = shape.k;
                p.top = try p.a.alloc(i32, rows * (k + 1));
                @memset(p.top, -1);
                for (p.pos, 0..) |t, r| { // k of each row's scored range, ascending (top-k's form)
                    const range = (t + 1) -| (sink + local);
                    const take = @min(range, k);
                    // r 0 asks for a count past k: clamped
                    p.top[rows * k + r] = @intCast(if (r == 0 and take == k) k + 5 else take);
                    var have: usize = 0;
                    for (0..range) |i| if (have < take and rng.uintLessThan(usize, range - i) < take - have) {
                        p.top[r * k + have] = @intCast(i);
                        have += 1;
                    };
                }
                p.ins = .{ try p.rig.input(std.mem.sliceAsBytes(p.pos)), try p.rig.input(std.mem.sliceAsBytes(p.top)) };
                p.out[0] = try p.rig.output(rows * (sink + k + local) * 4);
                p.out[1] = try p.rig.output(rows * 4);
                p.out[2] = try p.rig.output(rows * shape.n);
            },
        }
        return true;
    }

    fn in(p: *Sel, at: usize) sel.Ref {
        return ref(p.ins[at]);
    }

    fn ref(r: rig_.Ref) sel.Ref {
        return .{ .buf = r.buf, .off = r.off };
    }

    pub fn run(p: *Sel) !void {
        const x = p.shape;
        const pass = p.rig.begin();
        switch (p.which) {
            .scores => {
                const q = p.in(0);
                const k: sel.Ref = .{ .buf = q.buf, .off = q.off + x.rows * qs * 2 };
                try p.pipes.scores(pass.e, q, k, p.in(1), ref(p.out[0]), ref(p.out[1]), x.rows, .{ .ld = @intCast(x.n), .heads = H, .qs = qs, .ks = ks, .sink = sink, .local = local, .round_q = 1, .scale = 1.0 / 12.0 });
            },
            .topk => try p.pipes.topk(pass.e, p.in(0), p.in(1), ref(p.out[0]), ref(p.out[1]), x.rows, .{ .ld = @intCast(x.n), .k = @intCast(x.k) }),
            .lists => {
                const t = p.in(1);
                const picked: sel.Ref = .{ .buf = t.buf, .off = t.off + x.rows * x.k * 4 };
                try p.pipes.lists(pass.e, p.in(0), t, picked, ref(p.out[0]), ref(p.out[1]), ref(p.out[2]), x.rows, .{ .k = @intCast(x.k), .sink = sink, .local = local, .cap = @intCast(sink + x.k + local), .keys = @intCast(x.n) });
            },
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Sel) usize {
        const x = p.shape;
        return switch (p.which) {
            .scores => x.rows * (x.n + 1) * 4,
            .topk => x.rows * (x.k + 1) * 4,
            .lists => x.rows * ((sink + x.k + local + 1) * 4 + x.n),
        };
    }

    pub fn reference(_: *Sel, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn bounds(_: *Sel, _: []const f64, _: []const f64, _: []f64) !void {}

    pub fn simulate(_: *Sel, _: c.Accum, _: g.Order, _: []f64) !void {
        return error.NoSums;
    }

    fn fail(p: *Sel, comptime fmt: []const u8, args: anytype) !?[]const u8 {
        return try std.fmt.bufPrint(&p.msg, fmt, args);
    }

    pub fn check(p: *Sel, _: g.Gate) !?[]const u8 {
        const x = p.shape;
        const got = try p.rig.outputBytes();
        const rows = x.rows;
        switch (p.which) {
            .scores => {
                const out = std.mem.bytesAsSlice(f32, got[0 .. rows * x.n * 4]);
                const counts = std.mem.bytesAsSlice(i32, got[rows * x.n * 4 ..][0 .. rows * 4]);
                const want = try p.a.alloc(f32, x.n);
                defer p.a.free(want);
                for (0..rows) |r| {
                    const n = rule.count(p.pos[r], sink, local, x.n);
                    if (counts[r] != n) return p.fail("row {d} at {d}: count {d}, {d} due", .{ r, p.pos[r], counts[r], n });
                    rule.scores(p.h[r * qs ..][0..qs], H, p.h[rows * qs ..], ks, sink, 1.0 / 12.0, .exact, want[0..n]);
                    for (out[r * x.n ..][0..n], want[0..n], 0..) |have, w, j| {
                        const same = @as(u32, @bitCast(have)) == @as(u32, @bitCast(w)) or (std.math.isNan(have) and std.math.isNan(w));
                        if (!same) return p.fail("row {d} key {d}: {e}, the host's chain gives {e}", .{ r, j, have, w });
                    }
                }
            },
            .topk => {
                const out = std.mem.bytesAsSlice(i32, got[0 .. rows * x.k * 4]);
                const picked = std.mem.bytesAsSlice(i32, got[rows * x.k * 4 ..][0 .. rows * 4]);
                const want = try p.a.alloc(i32, x.k);
                defer p.a.free(want);
                for (0..rows) |r| {
                    const n: usize = @intCast(std.math.clamp(p.top[r], 0, @as(i32, @intCast(x.n))));
                    const take = try rule.topk(p.a, p.f[r * x.n ..][0..n], x.k, .exact, want);
                    if (picked[r] != take) return p.fail("row {d}: {d} picks, {d} due", .{ r, picked[r], take });
                    for (out[r * x.k ..][0..x.k], want, 0..) |have, w, i| if (have != w) return p.fail("row {d} pick {d}: {d}, the host picks {d}", .{ r, i, have, w });
                }
            },
            .lists => {
                const cap = sink + x.k + local;
                const list = std.mem.bytesAsSlice(i32, got[0 .. rows * cap * 4]);
                const counts = std.mem.bytesAsSlice(i32, got[rows * cap * 4 ..][0 .. rows * 4]);
                const mask = got[rows * (cap + 1) * 4 ..][0 .. rows * x.n];
                const want = try p.a.alloc(i32, cap);
                defer p.a.free(want);
                for (0..rows) |r| {
                    const pk: usize = @intCast(@max(0, p.top[rows * x.k + r]));
                    const n = rule.list(p.pos[r], p.top[r * x.k ..][0..x.k], pk, x.k, sink, local, want);
                    if (counts[r] != n) return p.fail("row {d} at {d}: {d} keys, {d} due", .{ r, p.pos[r], counts[r], n });
                    for (list[r * cap ..][0..n], want[0..n], 0..) |have, w, i| if (have != w) return p.fail("row {d} slot {d}: {d}, the host lists {d}", .{ r, i, have, w });
                    var on: usize = 0;
                    for (mask[r * x.n ..][0..x.n]) |m| on += m;
                    for (want[0..n]) |w| if (mask[r * x.n + @as(usize, @intCast(w))] != 1) return p.fail("row {d}: key {d} listed, masked out", .{ r, w });
                    if (on != n) return p.fail("row {d}: {d} keys in the mask, {d} listed", .{ r, on, n });
                }
            },
        }
        return null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Sel) = .empty,

    const list = [_]struct { which: Which, ctl: u8, name: []const u8 }{
        .{ .which = .scores, .ctl = 0, .name = base ++ "tf_index_scores_rows" },
        .{ .which = .scores, .ctl = 1, .name = base ++ "control: scores with the query not rounded to NVFP4" },
        .{ .which = .scores, .ctl = 2, .name = base ++ "control: scores with heads summed last to first" },
        .{ .which = .topk, .ctl = 0, .name = base ++ "tf_topk_rows" },
        .{ .which = .topk, .ctl = 3, .name = base ++ "control: top-k ties to the higher index" },
        .{ .which = .topk, .ctl = 4, .name = base ++ "control: top-k on bf16 scores" },
        .{ .which = .lists, .ctl = 0, .name = base ++ "tf_index_lists" },
        .{ .which = .lists, .ctl = 5, .name = base ++ "control: lists one pick short" },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy(); // a later control's failure frees the probes already registered
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try a.create(Sel);
            errdefer a.destroy(p);
            p.* = try Sel.init(a, device, queue, entry.which, entry.ctl, entry.name);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};
