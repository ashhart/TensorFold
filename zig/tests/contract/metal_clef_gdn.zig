//! One production dispatch per GDN stage, checked against independent FP64 recurrences.
const std = @import("std");
const M = @import("metal");
const contract = @import("contract");
const g = contract.gates;
const c = contract.spec;
const R = @import("rig.zig");
const Op = enum { decay, prepare, pairs, solve, correct, finish, carry };
pub const ops = [_][]const u8{ "clef_gdn_decay", "clef_gdn_prepare", "clef_gdn_pairs", "clef_gdn_solve", "clef_gdn_correct", "clef_gdn_finish", "clef_gdn_carry" };
const stride = 12352;
const tail = 3 * 8192;
const state = 32 * 128 * 128;
const Row = [128]f32;
const Tile = extern struct {
    cum: [2048]f32,
    beta: [2048]f32,
    q: [2048]Row,
    k: [2048]Row,
    u: [2048]Row,
    read: [2048]Row,
    system: [2048][64]f32,
    local: [2048][64]u16,
    past: [2048][128]u16,
};
fn shape(n: usize) c.Shape {
    return .{ .rows = n, .n = 4096, .k = 128 };
}
const served = [_]c.Shape{ shape(8), shape(9), shape(17), shape(32), shape(33), shape(64) };
fn depth(s: c.Shape) usize {
    return s.k;
}
fn bits(x: f64) u16 {
    return c.toBf16(@floatCast(x));
}
fn bf(x: f64) f64 {
    return c.fromBf16(bits(x));
}
fn sig(x: f64) f64 {
    return 1 / (1 + @exp(-x));
}
const nf = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
const Sum = struct {
    acc: c.Accum = .none,
    order: g.Order = .sequential,
    fn add(s: Sum, terms: []const f64) f64 {
        if (s.acc != .none) return contract.rows.sumIn(s.acc, s.order, terms);
        var total: f64 = 0;
        for (terms) |x| total += x;
        return total;
    }
};

pub const Probe = struct {
    rig: R.Rig,
    pipe: M.Pipeline,
    op: Op,
    bad: bool,
    n: usize = 0,
    tile: R.Ref = undefined,
    before: R.Ref = undefined,
    refs: [4]R.Ref = undefined,
    dst: []f32 = undefined,
    pub fn init(a: std.mem.Allocator, device: M.Device, queue: M.Queue, pipe: M.Pipeline, op: usize, bad: bool) Probe {
        return .{ .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .op = @fromBackingInt(@intCast(op)), .bad = bad };
    }
    pub fn deinit(p: *Probe) void {
        p.rig.deinit();
    }
    const vt = g.hooks(Probe);
    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .ctx = p, .vt = &vt, .control = if (p.bad) .shapes else null, .spec = .{
            .name = ops[@backingInt(p.op)],
            .accum = .f32,
            .depth = depth,
            .out = .f32,
            .served = &served,
            .tiles = .{ .{ .size = 64 }, .{}, .{} },
            .in_place = true,
        } };
    }
    pub fn count(p: *Probe) usize {
        return switch (p.op) {
            .decay => 32 * (64 + p.n),
            .prepare => 3 * 4096 * p.n + tail,
            .pairs => 32 * p.n * (p.n + 1),
            .solve => 4 * 4096 * p.n,
            .correct => 2 * 4096 * p.n,
            .finish => 4096 * p.n,
            .carry => state,
        };
    }
    fn asTile(p: *Probe, r: R.Ref) *Tile {
        return @ptrCast(@alignCast(p.rig.bytes(r, @sizeOf(Tile)).ptr));
    }
    fn view(p: *Probe, comptime T: type, i: usize, len: usize) []T {
        return std.mem.bytesAsSlice(T, @as([]align(@alignOf(T)) u8, @alignCast(p.rig.bytes(p.refs[i], len * @sizeOf(T)))));
    }
    fn put(p: *Probe, i: usize, x: anytype) !void {
        p.refs[i] = try p.rig.input(std.mem.sliceAsBytes(x));
    }
    pub fn prepare(p: *Probe, s: c.Shape, mode: g.Fill, seed: u64) !bool {
        p.rig.reset();
        p.n = s.rows;
        const a = p.rig.a;
        const t = try a.create(Tile);
        defer a.destroy(t);
        @memset(std.mem.asBytes(t), 0);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const stress = mode == .stress;
        const nonfinite = mode == .nonfinite;
        for (0..32) |h| for (0..64) |i| {
            const r = h * 64 + i;
            t.cum[r] = if (stress) 0 else -@as(f32, @floatFromInt(@min(i + 1, p.n))) / 128;
            if (i >= p.n) continue;
            t.beta[r] = if (stress) 1 else if (h % 2 == 0) @as(f32, 0.5) else 0.75;
            for (0..128) |d| {
                t.q[r][d] = sample(rng);
                t.k[r][d] = sample(rng);
                t.u[r][d] = sample(rng);
                t.read[r][d] = sample(rng);
                t.past[r][d] = bits(sample(rng));
            }
            for (0..i + 1) |j| {
                t.system[r][j] = sample(rng) / 32;
                t.local[r][j] = bits(sample(rng));
            }
            if (stress) plant(t, r, i, p.op);
        };
        if (mode == .random and p.op == .pairs) {
            // A unit carry followed by sixteen (255/128)² products crosses the signed 32-bit alignment limit.
            for (0..2) |h| {
                const r = 64 * h;
                t.beta[r] = 1;
                @memset(&t.k[r], 0);
                t.k[r][0] = 1;
                @memset(t.k[r][16..32], 255.0 / 128.0);
                for (&t.q[r], t.k[r]) |*q, k| q.* = if (h == 0) k else -k;
            }
        }
        if (nonfinite) for (nf, 0..) |x, d| switch (p.op) {
            .pairs => t.cum[d * 64] = x,
            .solve, .correct => t.u[p.n - 1][d] = x,
            else => {},
        };
        p.before = try p.rig.input(std.mem.asBytes(t));
        p.tile = try p.rig.scratch(@sizeOf(Tile));
        switch (p.op) {
            .decay, .prepare, .finish => {
                const proj = try a.alloc(u16, p.n * stride);
                defer a.free(proj);
                for (proj) |*x| x.* = bits(sample(rng));
                if (p.op == .decay) {
                    var dt: [32]f32 = undefined;
                    var rate: [32]f32 = undefined;
                    for (0..32) |h| {
                        dt[h] = if (stress) 0.015625 else sample(rng);
                        rate[h] = if (stress) 0 else sample(rng);
                        for (0..p.n) |i| {
                            if (stress or h == 31) proj[i * stride + 12320 + h] = bits(32);
                        }
                    }
                    if (nonfinite) @memcpy(rate[0..3], &nf);
                    try p.put(1, &dt);
                    try p.put(2, &rate);
                } else if (p.op == .prepare) {
                    const w = try a.alloc(f32, 8192 * 4);
                    defer a.free(w);
                    const history = try a.alloc(u16, tail);
                    defer a.free(history);
                    for (w) |*x| x.* = sample(rng);
                    for (history) |*x| x.* = bits(sample(rng));
                    if (stress) @memset(proj, bits(129));
                    if (stress) for (0..8192) |d| {
                        @memcpy(w[4 * d ..][0..4], &[_]f32{ 129, -128, 0, 0 });
                        history[d] = bits(129);
                        history[d + 8192] = bits(130);
                        history[d + 16384] = bits(129);
                    };
                    if (nonfinite) for (nf, 0..) |x, d| {
                        proj[(p.n - 1) * stride + 4096 + d] = bits(x);
                    };
                    try p.put(1, w);
                    try p.put(2, history);
                    p.refs[3] = try p.rig.scratch(tail * 2);
                } else {
                    var gamma: [128]f32 = undefined;
                    for (&gamma) |*x| x.* = if (stress) 1 else 1 + sample(rng);
                    if (nonfinite) @memcpy(gamma[0..3], &nf);
                    try p.put(1, &gamma);
                    p.refs[2] = try p.rig.scratch(p.n * 4096 * 2);
                }
                try p.put(0, proj);
            },
            .correct, .carry => {
                const values = try a.alloc(f32, state);
                defer a.free(values);
                for (values, 0..) |*x, i| x.* = if (stress) (if (p.op == .carry) 0 else lhs(i % 128)) else sample(rng);
                if (nonfinite and p.op == .carry) @memcpy(values[0..3], &nf);
                try p.put(0, values);
                if (p.op == .carry) p.refs[1] = try p.rig.scratch(state * 4);
            },
            else => {},
        }
        p.dst = @alignCast(std.mem.bytesAsSlice(f32, p.rig.bytes(try p.rig.output(4 * p.count()), 4 * p.count())));
        return true;
    }
    fn sample(rng: std.Random) f32 {
        return @as(f32, @floatFromInt(rng.int(u4))) / 16 - 0.5;
    }
    // 129² - 128*130 = 1 in FP32, but zero if either product is reduced in FP16 or BF16.
    fn lhs(i: usize) f32 {
        return switch (i) {
            0 => 129,
            1 => 130,
            else => 0,
        };
    }
    fn rhs(i: usize) f32 {
        return switch (i) {
            0 => 129,
            1 => -128,
            else => 0,
        };
    }
    fn plant(t: *Tile, r: usize, i: usize, op: Op) void {
        for (0..128) |d| switch (op) {
            .pairs, .correct => {
                t.q[r][d] = rhs(d);
                t.k[r][d] = lhs(d);
                t.read[r][d] = rhs(d);
            },
            .carry, .finish => {
                t.k[r][d] = lhs(i);
                t.u[r][d] = rhs(i);
                t.past[r][d] = 0;
            },
            .solve => {
                t.u[r][d] = lhs(i);
                t.k[r][d] = lhs(i);
            },
            else => {},
        };
        for (0..i + 1) |j| {
            t.system[r][j] = if (i == 2) rhs(j) else 0;
            t.local[r][j] = bits(lhs(j));
        }
    }
    pub fn run(p: *Probe) !void {
        const n = p.n;
        const t = p.asTile(p.tile);
        @memcpy(std.mem.asBytes(t), std.mem.asBytes(p.asTile(p.before)));
        const dims: [3]usize = switch (p.op) {
            .decay => .{ 32, 64, 3 },
            .prepare => .{ 32 * n, 32, 4 },
            .pairs => .{ (n * n + 3) / 4, 128, 0 },
            .solve => .{ 32, 128, 0 },
            .correct => .{ 32 * n, 128, 1 },
            .finish => .{ 32 * n, 32, 3 },
            .carry => .{ 4096, 128, 2 },
        };
        const pass = p.rig.begin();
        pass.e.setPipeline(p.pipe);
        pass.e.setBuffer(p.tile.buf, p.tile.off, 0);
        const args = [_]u32{ @intCast(n), @intCast(if (n > 32) n + 64 else n) };
        pass.e.setBytes(std.mem.asBytes(&args), 1);
        for (p.refs[0..dims[2]], 2..) |r, i| pass.e.setBuffer(r.buf, r.off, i);
        pass.e.dispatchGroups(M.Size.of(dims[0] - @as(usize, @intFromBool(p.bad)), 1, 1), M.Size.of(dims[1], 1, 1));
        pass.e.barrier();
        try p.rig.finish(pass);
        var at: usize = 0;
        for (0..32) |h| for (0..n) |i| {
            const r = h * 64 + i;
            switch (p.op) {
                .decay => {
                    if (i == 0) p.field(&at, t.cum[r..][0..64]);
                    p.field(&at, t.beta[r..][0..1]);
                },
                .prepare => {
                    p.field(&at, &t.q[r]);
                    p.field(&at, &t.k[r]);
                    p.field(&at, &t.u[r]);
                },
                .pairs => {
                    p.field(&at, t.system[r][0 .. i + 1]);
                    p.field(&at, t.local[r][0 .. i + 1]);
                },
                .solve => {
                    p.field(&at, &t.u[r]);
                    p.field(&at, &t.read[r]);
                    p.field(&at, &t.q[r]);
                    p.field(&at, &t.k[r]);
                },
                .correct => {
                    p.field(&at, &t.past[r]);
                    p.field(&at, &t.u[r]);
                },
                else => {},
            }
        };
        switch (p.op) {
            .prepare => push(p.dst, &at, p.view(u16, 3, tail)),
            .finish => push(p.dst, &at, p.view(u16, 2, p.count())),
            .carry => push(p.dst, &at, p.view(f32, 1, state)),
            else => {},
        }
        std.debug.assert(at == p.count());
        if (!std.mem.eql(u8, std.mem.asBytes(t), std.mem.asBytes(p.asTile(p.before)))) return error.ChangedInactiveTileBytes;
    }
    // Restore exactly the declared output spans after collecting them, leaving any stray writes visible.
    fn field(p: *Probe, at: *usize, v: anytype) void {
        push(p.dst, at, v);
        const b = std.mem.sliceAsBytes(v);
        const off = @intFromPtr(b.ptr) - @intFromPtr(p.asTile(p.tile));
        @memcpy(b, p.rig.bytes(p.before, @sizeOf(Tile))[off..][0..b.len]);
    }
    fn push(dst: []f32, at: *usize, v: anytype) void {
        for (v) |x| {
            dst[at.*] = if (@TypeOf(x) == u16) c.fromBf16(x) else x;
            at.* += 1;
        }
    }
    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        p.evaluate(.{}, want, mag);
        if (p.op != .finish) for (want, mag) |v, *m| {
            m.* = @abs(v);
        };
    }
    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        p.evaluate(.{ .acc = acc, .order = order }, out, null);
    }
    pub fn bounds(p: *Probe, want: []const f64, mag: []const f64, allow: []f64) !void {
        // Inputs to the contractions are dyadic. Only the scan, solve, reciprocal roots and exp round in FP32.
        const u = c.unit(.f32);
        for (want, mag, allow, 0..) |w, m, *lim, j| {
            const stored = switch (p.op) {
                .pairs => blk: {
                    const k = j % (p.n * (p.n + 1));
                    var i: usize = 1;
                    while (i * (i + 1) <= k) i += 1;
                    break :blk k >= i * i;
                },
                .solve => j % 512 >= 128,
                .finish => true,
                else => false,
            };
            const quantization = if (stored) @abs(w) * c.unit(.bf16) else 0;
            lim.* = quantization + switch (p.op) {
                .solve => c.gamma(@floatFromInt(p.n + 1), u) * (1 + m),
                .decay => c.gamma(20, u) * m,
                .prepare, .pairs => c.gamma(16, u) * m,
                .carry => c.gamma(6, u) * (1 + m),
                .correct => 0,
                .finish => m * (1 + c.unit(.bf16)) + c.gamma(6, u) * @abs(w),
            };
        }
    }
    fn prior(p: *Probe, r: usize, col: usize) f64 {
        return c.fromBf16(if (r < 3) p.view(u16, 2, tail)[r * 8192 + col] else p.view(u16, 0, p.n * stride)[(r - 3) * stride + col]);
    }
    fn conv(p: *Probe, sum: Sum, i: usize, col: usize) f64 {
        const w = p.view(f32, 1, 8192 * 4);
        var terms: [4]f64 = undefined;
        for (&terms, 0..) |*v, j| v.* = p.prior(i + j, col) * w[4 * col + j];
        const x = bf(sum.add(&terms));
        return bf(x * sig(x));
    }
    fn evaluate(p: *Probe, sum: Sum, out: []f64, spread: ?[]f64) void {
        const t = p.asTile(p.before);
        const n = p.n;
        var at: usize = 0;
        for (0..32) |h| {
            const base = h * 64;
            var u: [64][128]f64 = undefined;
            var read: [64][128]f64 = undefined;
            var terms: [128]f64 = undefined;
            if (p.op == .decay) {
                const dt = p.view(f32, 1, 32)[h];
                const rate: f64 = p.view(f32, 2, 32)[h];
                const proj = p.view(u16, 0, n * stride);
                for (0..n) |i| {
                    const x = @as(f64, c.fromBf16(proj[i * stride + 12320 + h])) + dt;
                    terms[i] = -@exp(rate) * (if (x > 20) x else @log(1 + @exp(x)));
                    out[at + 64 + i] = bf(sig(c.fromBf16(proj[i * stride + 12288 + h])));
                }
                for (0..64) |i| out[at + i] = sum.add(terms[0..@min(n, i + 1)]);
                at += 64 + n;
                continue;
            }
            if (p.op == .carry) {
                const prev = p.view(f32, 0, state);
                const decay = @exp(@as(f64, t.cum[base + 63]));
                for (0..128) |v| for (0..128) |d| {
                    for (0..n) |i| terms[i] = bf(t.k[base + i][d]) * bf(t.u[base + i][v]);
                    out[at] = prev[at] * decay + bf(sum.add(terms[0..n]));
                    at += 1;
                };
                continue;
            }
            for (0..n) |i| {
                const r = base + i;
                switch (p.op) {
                    .prepare => {
                        for (0..2) |kind| {
                            for (0..128) |d| {
                                const v = p.conv(sum, i, kind * 2048 + (h / 2) * 128 + d);
                                out[at + d] = v;
                                terms[d] = v * v;
                            }
                            const divisor = @sqrt((sum.add(&terms) + 1e-6) * (if (kind == 0) @as(f64, 128) else 1));
                            for (out[at..][0..128]) |*x| x.* /= divisor;
                            at += 128;
                        }
                        for (0..128) |d| out[at + d] = p.conv(sum, i, 4096 + h * 128 + d) * t.beta[r];
                        at += 128;
                    },
                    .pairs => {
                        for (0..i + 1) |j| {
                            const col = base + j;
                            const scale = @exp(@as(f64, t.cum[r]) - t.cum[col]);
                            for (0..128) |d| terms[d] = bf(@as(f64, t.k[r][d]) * t.beta[r]) * bf(t.k[col][d]);
                            out[at + j] = bf(sum.add(&terms)) * scale;
                            for (0..128) |d| terms[d] = bf(t.q[r][d]) * bf(t.k[col][d]);
                            out[at + i + 1 + j] = bf(sum.add(&terms)) * scale;
                        }
                        at += 2 * (i + 1);
                    },
                    .solve => {
                        const left = @exp(@as(f64, t.cum[r]));
                        const right = @exp(@as(f64, t.cum[base + 63]) - t.cum[r]);
                        for (0..128) |d| {
                            for (0..i) |j| terms[j] = t.system[r][j] * u[j][d];
                            u[i][d] = t.u[r][d] - sum.add(terms[0..i]);
                            for (0..i) |j| terms[j] = t.system[r][j] * read[j][d];
                            read[i][d] = @as(f64, t.k[r][d]) * t.beta[r] * left - sum.add(terms[0..i]);
                            out[at + d] = u[i][d];
                            out[at + 128 + d] = read[i][d];
                            out[at + 256 + d] = t.q[r][d] * left;
                            out[at + 384 + d] = t.k[r][d] * right;
                        }
                        at += 512;
                    },
                    .correct => {
                        const prev = p.view(f32, 0, state);
                        for (0..128) |v| {
                            const s = prev[(h * 128 + v) * 128 ..][0..128];
                            for (0..128) |d| terms[d] = bf(t.q[r][d]) * bf(s[d]);
                            out[at + v] = bf(sum.add(&terms));
                            for (0..128) |d| terms[d] = bf(t.read[r][d]) * bf(s[d]);
                            out[at + 128 + v] = bf(t.u[r][v] - bf(sum.add(&terms)));
                        }
                        at += 256;
                    },
                    .finish => {
                        var y: [128]f64 = undefined;
                        const gamma = p.view(f32, 1, 128);
                        const proj = p.view(u16, 0, n * stride);
                        for (&y, 0..) |*x, d| {
                            for (0..i + 1) |j| terms[j] = @as(f64, c.fromBf16(t.local[r][j])) * bf(t.u[base + j][d]);
                            x.* = bf(c.fromBf16(t.past[r][d]) + bf(sum.add(terms[0 .. i + 1])));
                        }
                        for (y, 0..) |v, d| terms[d] = v * v;
                        const denom = @sqrt(sum.add(&terms) / 128 + 1e-6);
                        for (y, 0..) |v, d| {
                            const col = h * 128 + d;
                            const index = i * 4096 + col;
                            const gate = sig(c.fromBf16(proj[i * stride + 8192 + col]));
                            const z = v / denom;
                            out[index] = bf(gamma[d] * bf(z)) * gate;
                            // Four local FMAs, five shuffle adds, epsilon, rsqrt and multiply may straddle a BF16 tie.
                            if (spread) |m| {
                                const delta = c.gamma(12, c.unit(.f32)) * @abs(z);
                                const lo = bf(gamma[d] * bf(z - delta)) * gate;
                                const hi = bf(gamma[d] * bf(z + delta)) * gate;
                                m[index] = @max(@abs(out[index] - lo), @abs(out[index] - hi));
                            }
                        }
                        at += 128;
                    },
                    else => unreachable,
                }
            }
        }
        if (p.op == .prepare) for (0..tail) |i| {
            out[at] = p.prior(n + i / 8192, i % 8192);
            at += 1;
        };
        std.debug.assert(at == out.len);
    }
};
