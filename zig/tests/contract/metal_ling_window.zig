//! Ling's window kernels under the contract: sparse attention's three steps against the kernel whose bits they
//! keep, the residual norm and the router's product against float64.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const sources = @import("ling_metal");

const LAT = 512;
const KEY = 576;
const HEADS = 64;
const QD = 192;
const BUDGET = 512;
const EPS: f32 = 1e-6;
const SCALE: f32 = 0.072;

pub const Which = enum {
    scores,
    weights,
    sums,
    norm,
    router,

    fn attends(w: Which) bool {
        return w != .norm and w != .router;
    }

    fn function(w: Which) []const u8 {
        return switch (w) {
            .scores => "tf_ling_csa_key_scores",
            .weights => "tf_ling_csa_key_weights",
            .sums => "tf_ling_csa_key_sums",
            .norm => "tf_ling_add_rms_norm",
            .router => "tf_ling_bf16_nax_ks4_f32",
        };
    }

    fn source(w: Which) []const u8 {
        return switch (w) {
            .scores, .weights, .sums => sources.csa_indexer,
            .norm => sources.bf16_proj,
            .router => sources.bf16_nax,
        };
    }

    /// The planted fault: a head's last rope dim is left out, the maximum never rises, the last key is left out, a
    /// simdgroup's squares are left out, a quarter of the inputs is left out.
    fn edit(w: Which) [2][]const u8 {
        return switch (w) {
            .scores => .{ "dot[h] = fma(qr[h].y, float(kr[t].y), dot[h]);", "" },
            .weights => .{ "(score > m ? 0x80000000u : 0u)", "0u" },
            .sums => .{ "if (b * 4u + t >= keys.count) break;", "if (b * 4u + t + 1u >= keys.count) break;" },
            .norm => .{ "for (uint i = 0u; i < 8u; ++i) total += part[i];\n    const float r = precise::rsqrt(total / float(a.D) + a.eps);\n    for (uint at = t;", "for (uint i = 0u; i < 7u; ++i) total += part[i];\n    const float r = precise::rsqrt(total / float(a.D) + a.eps);\n    for (uint at = t;" },
            .router => .{ "const float v = part[0][r][cc] + part[1][r][cc] + part[2][r][cc] + part[3][r][cc];\n        Y[ulong(m0 + r) * a.ldy + a.col_off + n0 + cc] = v;", "const float v = part[0][r][cc] + part[1][r][cc] + part[2][r][cc];\n        Y[ulong(m0 + r) * a.ldy + a.col_off + n0 + cc] = v;" },
        };
    }
};

/// The source a kernel is built from, for the limits gate.
pub fn sourceOf(function: []const u8) ?[]const u8 {
    for (std.enums.values(Which)) |w| if (std.mem.eql(u8, w.function(), function)) return w.source();
    return null;
}

fn onePerKey(s: c.Shape) usize {
    return s.k;
}

/// A thread's squares, the lanes, the simdgroups.
fn normDepth(s: c.Shape) usize {
    return s.k / 256 + 5 + 8;
}

pub fn spec(w: Which) c.Spec {
    const attend = [_]c.Shape{
        .{ .rows = 5, .n = HEADS * LAT, .k = 39 },   .{ .rows = 8, .n = HEADS * LAT, .k = 1 },    .{ .rows = 1, .n = HEADS * LAT, .k = 1022 },
        .{ .rows = 5, .n = HEADS * LAT, .k = 2051 }, .{ .rows = 2, .n = HEADS * LAT, .k = 2048 }, .{ .rows = 16, .n = HEADS * LAT, .k = 257 },
    };
    const norm = [_]c.Shape{ .{ .rows = 5, .n = 4096, .k = 4096 }, .{ .rows = 1, .n = 4096, .k = 4096 }, .{ .rows = 8, .n = 8192, .k = 8192 }, .{ .rows = 2, .n = 1000, .k = 1000 } };
    const router = [_]c.Shape{ .{ .rows = 5, .n = 512, .k = 4096 }, .{ .rows = 1, .n = 512, .k = 4096 }, .{ .rows = 8, .n = 512, .k = 256 }, .{ .rows = 17, .n = 256, .k = 512 } };
    return switch (w) {
        .scores, .weights, .sums => .{
            .name = switch (w) {
                .scores => "metal ling window tf_ling_csa_key_scores",
                .weights => "metal ling window tf_ling_csa_key_weights",
                else => "metal ling window tf_ling_csa_key_sums",
            },
            .accum = .f32,
            .depth = onePerKey,
            .ops = 2,
            .out = .f32,
            .replaces = "tf_ling_mla_sparse_attend",
            .served = &attend,
        },
        .norm => .{ .name = "metal ling window tf_ling_add_rms_norm", .accum = .f32, .depth = normDepth, .ops = 6, .mids = 1, .out = .bf16, .in_place = true, .served = &norm, .sums = .{ .f16 = 0, .bf16 = 0, .why = "the output's own BF16 rounding is wider than a sum's miss" } },
        .router => .{ .name = "metal ling window tf_ling_bf16_nax_ks4_f32", .accum = .f32, .depth = onePerKey, .out = .f32, .served = &router },
    };
}

const Row = extern struct { slot: u32, pos: u32 };
const CsaArgs = extern struct {
    mla_cache: u64,
    unused: [4]u64 = @splat(0),
    slot_keys: u32,
    max_blocks: u32 = 0,
    rows: u32,
    ratio: u32 = 4,
    budget: u32 = BUDGET,
    idx_heads: u32 = 32,
    idx_dim: u32 = 128,
    heads: u32 = HEADS,
    q_stride: u32 = HEADS * QD,
    max_scored_blocks: u32 = 0,
    k_norm_layernorm: u32 = 1,
    weighted_pooling: u32 = 1,
    k_norm_eps: f32 = 1e-6,
    mla_scale: f32 = SCALE,
};
comptime {
    if (@sizeOf(CsaArgs) != 96) @compileError("CsaArgs must stay 96 bytes, matching csa_indexer.metal");
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    which: Which,
    planted: bool,
    lib: mtl.Library,
    pipes: [4]?mtl.Pipeline = @splat(null),
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    arena: std.heap.ArenaAllocator,
    // attention: q, qlat, the keys; the norm: x, delta, w; the router: x, w
    x: []u16 = &.{},
    y: []u16 = &.{},
    w: []u16 = &.{},
    qlat: []f32 = &.{},
    rows: []Row = &.{},
    top: []u32 = &.{},
    counts: []u32 = &.{},
    slot_keys: u32 = 0,
    in: [5]rig_.Ref = undefined,
    work: rig_.Ref = undefined,
    old: rig_.Ref = undefined,
    out: [2]rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, which: Which, planted: bool) !Probe {
        const plain = which.source();
        const e = which.edit();
        if (std.mem.count(u8, plain, e[0]) != 1) return error.ControlEditMissing;
        const text = if (planted) try std.mem.replaceOwned(u8, a, plain, e[0], e[1]) else try a.dupe(u8, plain);
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        var p: Probe = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .which = which, .planted = planted, .lib = lib, .arena = .init(a) };
        errdefer p.deinit();
        const names: []const []const u8 = if (which.attends()) &.{ Which.scores.function(), Which.weights.function(), Which.sums.function(), "tf_ling_mla_sparse_attend" } else &.{which.function()};
        for (names, 0..) |n, i| p.pipes[i] = try mtl.Pipeline.init(device, lib, n, false);
        return p;
    }

    pub fn deinit(p: *Probe) void {
        p.rig.deinit();
        for (&p.pipes) |*x| if (x.*) |*pipe| pipe.deinit();
        p.lib.deinit();
        p.arena.deinit();
    }

    const vt = g.hooks(Probe);

    pub fn kernel(p: *Probe) g.Kernel {
        var k: g.Kernel = .{ .spec = spec(p.which), .ctx = p, .vt = if (p.which.attends()) &vt else &plain_vt };
        if (p.planted) {
            k.spec.name = switch (p.which) {
                .scores => "control: metal ling window csa_key_scores, a rope dim is left out",
                .weights => "control: metal ling window csa_key_weights, the maximum never rises",
                .sums => "control: metal ling window csa_key_sums, the last key is left out",
                .norm => "control: metal ling window add_rms_norm, a simdgroup's squares are left out",
                .router => "control: metal ling window bf16_nax_ks4_f32, a quarter of the inputs is left out",
            };
            k.control = .shapes;
        }
        return k;
    }

    const plain_vt = blk: {
        var v = vt;
        v.replaced = null;
        break :blk v;
    };

    fn random(rng: std.Random, a: std.mem.Allocator, n: usize) ![]u16 {
        const out = try a.alloc(u16, n);
        for (out) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        return out;
    }

    /// Whole numbers whose sums FP32 holds exactly in any order.
    fn whole(rng: std.Random, out: []u16, most: u32) void {
        for (out) |*v| v.* = c.toBf16(@floatFromInt(1 + rng.uintLessThan(u32, most)));
    }

    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0) return false;
        p.rig.reset();
        _ = p.arena.reset(.retain_capacity);
        p.shape = s;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const a = p.arena.allocator();
        const put = [_]u16{ c.toBf16(std.math.nan(f32)), c.toBf16(std.math.inf(f32)), c.toBf16(-std.math.inf(f32)) };
        switch (p.which) {
            .scores, .weights, .sums => return p.prepareAttend(a, rng, fill),
            .norm => {
                p.x = try random(rng, a, s.rows * s.k);
                p.y = try random(rng, a, s.rows * s.k);
                p.w = try random(rng, a, s.k);
                if (fill == .stress) for ([_][]u16{ p.x, p.y }) |v| whole(rng, v, 16);
                if (fill == .nonfinite) for (put[0..@min(put.len, s.rows)], 0..) |v, r| {
                    p.y[r * s.k + 77 * (r + 1)] = v;
                };
                p.in[0] = try p.rig.input(std.mem.sliceAsBytes(p.y));
                p.in[1] = try p.rig.input(std.mem.sliceAsBytes(p.w));
                for (&p.out) |*o| o.* = try p.rig.output(p.x.len * 2);
            },
            .router => {
                p.x = try random(rng, a, s.rows * s.k);
                p.w = try random(rng, a, s.n * s.k);
                if (fill == .stress) {
                    whole(rng, p.x, 64);
                    const h = s.k / 2;
                    for (0..s.rows) |r| for (0..h) |i| {
                        const v = c.fromBf16(p.x[r * s.k + i]);
                        p.x[r * s.k + h + i] = c.toBf16(@floatCast(v + @as(f64, if (i < 8) 1 else 0)));
                    };
                    for (0..s.n) |n| for (0..h) |i| {
                        const v: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 7));
                        p.w[n * s.k + i] = c.toBf16(v);
                        p.w[n * s.k + h + i] = c.toBf16(-v);
                    };
                }
                if (fill == .nonfinite) for (put[0..@min(put.len, s.rows)], 0..) |v, r| {
                    p.x[r * s.k + 77 * (r + 1)] = v;
                };
                p.in[0] = try p.rig.input(std.mem.sliceAsBytes(p.x));
                p.in[1] = try p.rig.input(std.mem.sliceAsBytes(p.w));
                p.out[0] = try p.rig.output(s.rows * s.n * 4);
            },
        }
        return true;
    }

    /// 2,048 keys or more are 512 picked blocks of 1,024 and the trailing keys; fewer are all keys.
    fn prepareAttend(p: *Probe, a: std.mem.Allocator, rng: std.Random, fill: g.Fill) !bool {
        const s = p.shape;
        const picked = s.k >= BUDGET * 4;
        const visible: u32 = @intCast(if (picked) s.k + BUDGET * 4 else s.k);
        p.slot_keys = (visible + 3) / 4 * 4 + 8;
        p.x = try random(rng, a, s.rows * HEADS * QD);
        p.w = try random(rng, a, 2 * @as(usize, p.slot_keys) * KEY);
        p.qlat = try a.alloc(f32, s.rows * HEADS * LAT);
        for (p.qlat) |*v| v.* = rng.float(f32) * 2 - 1;
        p.rows = try a.alloc(Row, s.rows);
        p.top = try a.alloc(u32, s.rows * BUDGET);
        p.counts = try a.alloc(u32, s.rows);
        for (p.rows, p.counts, 0..) |*r, *n, i| {
            r.* = .{ .slot = @intCast(i % 2), .pos = visible - 1 };
            n.* = if (picked) BUDGET else 0;
            for (p.top[i * BUDGET ..][0..BUDGET], 0..) |*b, j| b.* = @intCast(2 * j + rng.uintLessThan(usize, 2));
        }
        if (fill == .stress) { // equal scores: every weight is 1
            @memset(p.x, 0);
            @memset(p.qlat, 0);
            whole(rng, p.w, 64);
        }
        const planted = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
        if (fill == .nonfinite) for (planted[0..@min(planted.len, s.rows)], 0..) |v, r| {
            p.x[(r * HEADS + 3 + 9 * r) * QD + 128 + 63] = c.toBf16(v);
            p.qlat[(r * HEADS + 40 + r) * LAT + 100] = v;
        };
        const slices = [_][]const u8{ std.mem.sliceAsBytes(p.x), std.mem.sliceAsBytes(p.qlat), std.mem.sliceAsBytes(p.rows), std.mem.sliceAsBytes(p.top), std.mem.sliceAsBytes(p.counts) };
        for (slices, &p.in) |b, *r| r.* = try p.rig.input(b);
        p.old = try p.rig.input(std.mem.sliceAsBytes(p.w));
        p.work = try p.rig.scratch(2 * s.rows * HEADS * room * 4);
        p.out[0] = try p.rig.output(p.count() * 4);
        return true;
    }

    /// Keys between two heads' scores, `ling_csa_room`.
    const room = (BUDGET * 4 + 4 + 255) / 256 * 256;

    pub fn count(p: *Probe) usize {
        return p.shape.rows * p.shape.n * @as(usize, if (p.which == .norm) 2 else 1);
    }

    fn bind(e: mtl.ComputeEncoder, refs: []const rig_.Ref) void {
        for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    }

    fn csaArgs(p: *Probe) CsaArgs {
        return .{ .mla_cache = p.old.buf.gpuAddress() + p.old.off, .slot_keys = p.slot_keys, .rows = @intCast(p.shape.rows) };
    }

    pub fn run(p: *Probe) !void {
        const rows = p.shape.rows;
        const k: u32 = @intCast(p.shape.k);
        if (p.which == .norm) @memcpy(p.rig.bytes(p.out[0], p.x.len * 2), std.mem.sliceAsBytes(p.x));
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipes[0].?);
        switch (p.which) {
            .scores, .weights, .sums => {
                const args = p.csaArgs();
                const weights: rig_.Ref = .{ .buf = p.work.buf, .off = p.work.off + rows * HEADS * room * 4 };
                e.useResource(p.old.buf, mtl.ResourceUsage.read);
                bind(e, &.{ p.in[0], p.in[1], p.in[2], p.in[3], p.in[4], p.work });
                e.setValue(args, 6);
                e.dispatchGroups(mtl.Size.of(HEADS / 16, room / 32, rows), mtl.Size.of(256, 1, 1));
                e.setPipeline(p.pipes[1].?);
                bind(e, &.{ p.work, p.in[2], p.in[3], p.in[4], weights });
                e.setValue(args, 5);
                e.dispatchGroups(mtl.Size.of(HEADS, rows, 1), mtl.Size.of(32, 1, 1));
                e.setPipeline(p.pipes[2].?);
                bind(e, &.{ weights, p.in[2], p.in[3], p.in[4], p.out[0] });
                e.setValue(args, 5);
                e.dispatchGroups(mtl.Size.of(16, HEADS / 32, rows), mtl.Size.of(256, 1, 1));
            },
            .norm => {
                bind(e, &.{ p.out[0], p.in[0], p.in[1], p.out[1] });
                e.setValue(extern struct { D: u32, x_stride: u32, y_stride: u32, eps: f32 }{ .D = k, .x_stride = k, .y_stride = k, .eps = EPS }, 4);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .router => {
                bind(e, &.{ p.in[0], p.in[1], p.out[0] });
                const n: u32 = @intCast(p.shape.n);
                e.setValue([8]u32{ @intCast(rows), n, k, k, n, 0, 0, 0 }, 3);
                e.dispatchGroups(mtl.Size.of(n / 16, (rows + 15) / 16, 1), mtl.Size.of(128, 1, 1));
            },
        }
        try p.rig.finish(pass);
    }

    /// The one-launch kernel's bytes on the same inputs.
    pub fn replaced(p: *Probe) ![]const u8 {
        const out = try p.rig.scratch(p.count() * 4);
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipes[3].?);
        e.useResource(p.old.buf, mtl.ResourceUsage.read);
        bind(e, &.{ p.in[0], p.in[1], p.in[2], p.in[3], p.in[4], out });
        e.setValue(p.csaArgs(), 6);
        e.dispatchGroups(mtl.Size.of(HEADS / 8, p.shape.rows, 1), mtl.Size.of(256, 1, 1));
        try p.rig.finish(pass);
        return p.rig.bytes(out, p.count() * 4);
    }

    /// Row `r`'s `i`th key: the picked blocks, then the trailing keys of the cache.
    fn keyOf(p: *Probe, r: usize, i: usize) []const u16 {
        const row = p.rows[r];
        const complete = (row.pos + 1) / 4;
        const n = p.counts[r];
        const blocks = if (n > 0) n else complete;
        const block = if (i / 4 >= blocks) complete else if (n > 0) p.top[r * BUDGET + i / 4] else i / 4;
        return p.w[(row.slot * @as(usize, p.slot_keys) + block * 4 + i % 4) * KEY ..][0..KEY];
    }

    fn total(acc: c.Accum, order: ?g.Order, t: []const f64) f64 {
        if (order) |o| return contract.rows.sumIn(acc, o, t);
        var s: f64 = 0;
        for (t) |v| s += v;
        return s;
    }

    /// Float64 outputs, or those of sums in `acc` when an order is given.
    fn compute(p: *Probe, acc: c.Accum, order: ?g.Order, want: []f64, mag: ?[]f64) !void {
        const s = p.shape;
        const t = try p.a.alloc(f64, s.k);
        defer p.a.free(t);
        switch (p.which) {
            .scores, .weights, .sums => for (0..s.rows) |r| for (0..HEADS) |h| {
                if (order != null) { // gate 4's inputs: every weight is 1
                    @memset(t, 1);
                    const l = total(acc, order, t);
                    for (0..LAT) |d| {
                        for (t, 0..) |*v, i| v.* = c.fromBf16(p.keyOf(r, i)[d]);
                        want[(r * HEADS + h) * LAT + d] = total(acc, order, t) / l;
                    }
                } else p.attendOne(r, h, want[(r * HEADS + h) * LAT ..][0..LAT], mag.?[(r * HEADS + h) * LAT ..][0..LAT]);
            },
            .norm => for (0..s.rows) |r| {
                for (t, 0..) |*v, i| {
                    const sum = @as(f32, @floatCast(c.fromBf16(p.x[r * s.k + i]))) + @as(f32, @floatCast(c.fromBf16(p.y[r * s.k + i])));
                    const x = c.fromBf16(c.toBf16(sum));
                    want[r * s.k + i] = x;
                    v.* = x * x;
                }
                const scale = 1 / @sqrt(total(acc, order, t) / @as(f64, @floatFromInt(s.k)) + EPS);
                for (0..s.k) |i| want[(s.rows + r) * s.k + i] = want[r * s.k + i] * scale * c.fromBf16(p.w[i]);
            },
            .router => for (0..s.rows) |r| for (0..s.n) |n| {
                var size: f64 = 0;
                for (t, 0..) |*v, i| {
                    v.* = @as(f64, c.fromBf16(p.x[r * s.k + i])) * c.fromBf16(p.w[n * s.k + i]);
                    size += @abs(v.*);
                }
                want[r * s.n + n] = total(acc, order, t);
                if (mag) |m| m[r * s.n + n] = size;
            },
        }
        if (p.which == .norm) if (mag) |m| for (m, want) |*o, w| {
            o.* = @abs(w);
        };
    }

    fn attendOne(p: *Probe, r: usize, h: usize, o: []f64, mag: []f64) void {
        const q = p.x[(r * HEADS + h) * QD + 128 ..][0..64];
        const ql = p.qlat[(r * HEADS + h) * LAT ..][0..LAT];
        var m = -std.math.inf(f64);
        var l: f64 = 0;
        @memset(o, 0);
        @memset(mag, 0);
        for (0..p.shape.k) |i| {
            const k = p.keyOf(r, i);
            var dot: f64 = 0;
            for (ql, k[0..LAT]) |x, y| dot += @as(f64, x) * c.fromBf16(y);
            for (q, k[LAT..]) |x, y| dot += @as(f64, c.fromBf16(x)) * c.fromBf16(y);
            const s = dot * SCALE;
            const x = @exp(-@abs(m - s));
            const decay = if (m == -std.math.inf(f64)) 0 else if (s > m) x else 1;
            const w = if (s > m) 1 else x;
            l = l * decay + w;
            for (o, mag, k[0..LAT]) |*v, *z, y| {
                v.* = v.* * decay + w * c.fromBf16(y);
                z.* = z.* * decay + w * @abs(c.fromBf16(y));
            }
            m = @max(m, s);
        }
        const inv = if (l > 0) 1 / l else 0;
        for (o, mag) |*v, *z| {
            v.* *= inv;
            z.* *= inv;
        }
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        return p.compute(.none, null, want, mag);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        return p.compute(acc, order, out, null);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn collect(s: *Suite, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
        for (std.enums.values(Which)) |w| {
            if (only) |o| if (std.mem.indexOf(u8, spec(w).name, o) == null) continue;
            if (w == .router and !s.device.tensorUnits()) continue;
            for ([_]bool{ false, true }) |planted| {
                const p = try s.a.create(Probe);
                errdefer s.a.destroy(p);
                p.* = try Probe.init(s.a, s.device, s.queue, w, planted);
                errdefer p.deinit();
                try contract.register(s.a, &s.probes, kernels, p, p.kernel());
            }
        }
    }

    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
    }
};
