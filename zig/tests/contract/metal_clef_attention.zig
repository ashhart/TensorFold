//! Clef-2 QSA. Check all produced values, including cached prefixes, partial blocks and untouched score slots.
const std = @import("std");
const M = @import("metal");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const R = @import("rig.zig");
const Op = enum { prep, pool, scores, sdpa };
pub const ops = [_][]const u8{ "clef_qsa_prep", "clef_qsa_pool", "clef_qsa_scores", "clef_qsa_sdpa" };
const nf = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
const sentinel = -32;
fn shape(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}
const prep_cases = [_]c.Shape{ shape(8, 5760, 256), shape(1, 5760, 256), shape(7, 5760, 256), shape(9, 5760, 256), shape(64, 5760, 256) };
const pool_cases = [_]c.Shape{ shape(8, 128, 128), shape(1, 128, 128), shape(16, 128, 128) };
const score_cases = [_]c.Shape{ shape(8, 520, 128), shape(1, 2048, 128), shape(9, 520, 128) };
const attention_cases = [_]c.Shape{ shape(8, 4096, 256), shape(1, 4096, 256), shape(3, 4096, 256), shape(9, 4096, 256), shape(64, 4096, 256) };
fn depth(s: c.Shape) usize {
    return s.k;
}
fn bits(v: f64) u16 {
    return c.toBf16(@floatCast(v));
}
fn bf(v: f64) f64 {
    return c.fromBf16(bits(v));
}
fn f(i: usize) f64 {
    return @floatFromInt(i);
}
const Sum = struct {
    acc: c.Accum = .none,
    order: g.Order = .sequential,
    fn add(s: Sum, terms: []const f64) f64 {
        if (s.acc != .none) return contract.rows.sumIn(s.acc, s.order, terms);
        var total: f64 = 0;
        for (terms) |v| total += v;
        return total;
    }
};

pub const Probe = struct {
    rig: R.Rig,
    pipe: M.Pipeline,
    op: Op,
    bad: bool,
    refs: [10]R.Ref = undefined,
    n: usize = 0,
    start: usize = 0,
    stride: usize = 0,
    vision: bool = false,
    gated: bool = false,
    pos: [64 * 3]i32 = undefined,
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
            .out = if (p.op == .scores) .f32 else .bf16,
            .served = switch (p.op) {
                .prep => &prep_cases,
                .pool => &pool_cases,
                .scores => &score_cases,
                .sdpa => &attention_cases,
            },
        } };
    }
    fn live(p: *Probe) usize {
        return p.start + if (p.op == .pool) p.n * 4 else p.n;
    }
    pub fn count(p: *Probe) usize {
        return switch (p.op) {
            .prep => p.n * (4096 + 512) + p.live() * (512 + 512 + 128),
            .pool => p.live() / 4 * 128,
            .scores => p.n * p.stride,
            .sdpa => p.n * 4096,
        };
    }
    fn view(p: *Probe, comptime T: type, i: usize, len: usize) []T {
        return @alignCast(std.mem.bytesAsSlice(T, p.rig.bytes(p.refs[i], len * @sizeOf(T))));
    }
    fn put(p: *Probe, i: usize, x: anytype) !void {
        p.refs[i] = try p.rig.input(std.mem.sliceAsBytes(x));
    }
    fn output(p: *Probe, comptime T: type, i: usize, len: usize) !void {
        p.refs[i] = try p.rig.output(len * @sizeOf(T));
        @memset(p.view(T, i, len), if (T == f32) sentinel else bits(sentinel));
    }
    fn data(p: *Probe, rng: std.Random, i: usize, len: usize) ![]u16 {
        const tmp = try p.rig.a.alloc(u16, len);
        defer p.rig.a.free(tmp);
        for (tmp) |*v| v.* = bits((f(rng.int(u4)) - 8) / 16);
        try p.put(i, tmp);
        return p.view(u16, i, len);
    }
    pub fn prepare(p: *Probe, s: c.Shape, mode: g.Fill, seed: u64) !bool {
        p.rig.reset();
        p.n = s.rows;
        const n = p.n;
        p.stride = s.n;
        p.vision = n == 9 or n == 16;
        p.gated = n != 3;
        p.start = switch (p.op) {
            .prep => if (n == 9) 4 else 0,
            .pool => if (n == 16) 12 else 0,
            .scores => switch (n) {
                1 => 8191,
                9 => 2047,
                else => 2051,
            },
            .sdpa => switch (n) {
                8 => 123,
                3 => 8189,
                9 => 2047,
                else => 0,
            },
        };
        const live_rows = p.live();
        const stress = mode == .stress;
        const nonfinite = mode == .nonfinite;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        switch (p.op) {
            .prep, .pool => {
                const prep = p.op == .prep;
                const x = try p.data(rng, 0, if (prep) n * 9856 else live_rows * 128);
                var rope: [35]f32 = undefined;
                for (&rope, 0..) |*v, j| v.* = @floatCast(f(j + 1) / 256);
                for (&p.pos, 0..) |*v, j| v.* = @intCast(3 + j * 2);
                if (stress and prep) rope[3] = std.math.pi / 4.0;
                try p.put(if (prep) 4 else 2, &rope);
                for (1..if (prep) @as(usize, 4) else 2) |i| {
                    var weights: [256]f32 = undefined;
                    for (&weights, 0..) |*v, j| v.* = @floatCast(0.5 + f((j + i) % 8) / 16);
                    if (stress and prep and i == 1) {
                        weights[0] = 0.75;
                        weights[32] = 0.75;
                    }
                    try p.put(i, weights[0..if (prep and i != 3) @as(usize, 256) else 128]);
                }
                if (prep) {
                    if (stress) {
                        // The two squares overflow FP16. BF16 summation cancels the rotated residual at position 1.
                        @memset(x, bits(32));
                        @memset(x[9856..][0..256], 0);
                        x[9856] = bits(182);
                        x[9856 + 32] = bits(181);
                    }
                    if (nonfinite) for (nf, 0..) |v, i| {
                        x[8704 + i] = bits(v);
                        x[(i + 1) * 9856 + i] = bits(v);
                    };
                    try p.output(u16, 5, n * 4096);
                    try p.output(u16, 6, live_rows * 512);
                    try p.output(u16, 7, live_rows * 512);
                    try p.output(u16, 8, n * 512);
                    try p.output(u16, 9, live_rows * 128);
                } else {
                    if (stress) for (x, 0..) |*v, i| {
                        v.* = bits(([_]f64{ 16384, 1, -16384, 0 })[i / 128 % 4]);
                    };
                    if (nonfinite) for (nf, 0..) |v, i| {
                        x[i * 512 + i] = bits(v);
                    };
                    try p.output(u16, 3, live_rows / 4 * 128);
                }
            },
            .scores => {
                const q = try p.data(rng, 0, n * 512);
                const pool = try p.data(rng, 1, live_rows / 4 * 128);
                if (stress) {
                    for (q, 0..) |*v, i| v.* = bits(switch (i % 128) {
                        0 => 129,
                        1 => -128,
                        else => 0,
                    });
                    for (pool, 0..) |*v, i| v.* = bits(switch (i % 128) {
                        0 => 129,
                        1 => 130,
                        else => 0,
                    });
                }
                if (nonfinite) {
                    for (nf, 0..) |v, i| q[i * 512] = bits(v);
                    for (0..live_rows / 4) |i| pool[i * 128] = bits(1);
                }
                try p.output(f32, 2, n * s.n);
            },
            .sdpa => {
                const q = try p.data(rng, 0, n * 4096);
                const k = try p.data(rng, 1, live_rows * 512);
                const v = try p.data(rng, 2, live_rows * 512);
                for (v) |*x| x.* = bits(c.fromBf16(x.*) + 0.5625);
                // Omitted blocks have a conspicuous value so a leaked key cannot hide in a rounded average.
                if (n == 9) @memset(v[1024 * 512 ..][0 .. 4 * 512], bits(64));
                const ids = try p.rig.a.alloc(i32, n * 2048);
                defer p.rig.a.free(ids);
                for (0..n) |r| {
                    const complete = (p.start + r + 1) / 4;
                    for (0..2048) |i| {
                        const skip = if (n == 9 and i < 1024) 0 else (complete -| 512) * 4;
                        ids[r * 2048 + i] = @intCast(skip + i);
                    }
                }
                try p.put(3, ids);
                const proj = try p.data(rng, 4, n * 9856);
                if (stress) {
                    @memset(q, 0);
                    @memset(k, 0);
                    @memset(proj, 0);
                    for (v, 0..) |*x, i| x.* = bits(([_]f64{ 16384, 1, -16384, 0 })[i / 512]);
                }
                if (nonfinite) for (nf, 0..) |x, i| {
                    proj[256 + i] = bits(x);
                };
                try p.output(u16, 5, n * 4096);
            },
        }
        return true;
    }
    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        pass.e.setPipeline(p.pipe);
        const dims: [4]usize = switch (p.op) {
            .prep => .{ 10, 22, p.n, 256 },
            .pool => .{ 4, p.n, 1, 128 },
            .scores => .{ 3, (p.live() / 4 + 255) / 256, p.n, 256 },
            .sdpa => .{ 6, 16, p.n, 256 },
        };
        for (p.refs[0..dims[0]], 0..) |r, i| pass.e.setBuffer(r.buf, r.off, i);
        const args = [_]u32{ @intCast(p.start), @intCast(if (p.op == .pool) p.n * 4 else p.n), @intCast(p.stride), 2048, @intFromBool(p.vision), @intFromBool(p.gated), @intCast(p.live()) };
        pass.e.setBytes(std.mem.asBytes(&args), dims[0]);
        if (p.op == .prep or p.op == .pool) pass.e.setBytes(std.mem.sliceAsBytes(p.pos[0 .. 3 * p.n]), dims[0] + 1);
        pass.e.dispatchGroups(M.Size.of(dims[1] - @as(usize, @intFromBool(p.bad)), dims[2], 1), M.Size.of(dims[3], 1, 1));
        pass.e.barrier();
        try p.rig.finish(pass);
    }
    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        p.evaluate(.{}, want);
        for (want, mag) |x, *m| m.* = @abs(x);
    }
    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        p.evaluate(.{ .acc = acc, .order = order }, out);
    }
    pub fn bounds(p: *Probe, want: []const f64, mag: []const f64, allow: []f64) !void {
        for (want, mag, allow) |w, m, *lim| {
            lim.* = if (w == sentinel) 0 else switch (p.op) {
                .scores => c.gamma(2, c.unit(.f32)) * m,
                .prep, .pool => c.unit(.bf16) * m,
                .sdpa => c.gamma(2, c.unit(.bf16)) * m,
            };
        }
    }
    fn rotate(p: *Probe, sum: Sum, x: []const f64, weight: usize, r: usize, pos: usize, out: []f64) void {
        const w = p.view(f32, weight, x.len);
        const rope = p.view(f32, if (p.op == .prep) 4 else 2, 35);
        var sq: [256]f64 = undefined;
        for (x, 0..) |v, d| sq[d] = v * v;
        const rms = @sqrt(sum.add(sq[0..x.len]) / f(x.len) + 1e-6);
        for (x, 0..) |v, d| out[d] = bf(v * w[d] / rms);
        for (0..32) |d| {
            const angle = (if (p.vision) @as(f64, @floatFromInt(p.pos[r * 3 + d % 3])) else f(pos)) * rope[d + 3];
            const co = bf(@cos(angle));
            const si = bf(@sin(angle));
            const a = out[d];
            const b = out[d + 32];
            out[d] = bf(bf(a * co) - bf(b * si));
            out[d + 32] = bf(bf(b * co) + bf(a * si));
        }
    }
    fn evaluate(p: *Probe, sum: Sum, out: []f64) void {
        @memset(out, sentinel);
        const end = p.live();
        for (0..p.n) |r| switch (p.op) {
            .prep => {
                const proj = p.view(u16, 0, p.n * 9856)[r * 9856 ..][0..9856];
                const pos = p.start + r;
                const k = p.n * 4096;
                const v = k + end * 512;
                const iq = v + end * 512;
                const ik = iq + p.n * 512;
                var x: [256]f64 = undefined;
                for (0..16) |h| {
                    for (&x, 0..) |*a, d| a.* = c.fromBf16(proj[h * 512 + d]);
                    p.rotate(sum, &x, 1, r, pos, out[r * 4096 + h * 256 ..]);
                }
                for (0..2) |h| {
                    for (&x, 0..) |*a, d| a.* = c.fromBf16(proj[8192 + h * 256 + d]);
                    p.rotate(sum, &x, 2, r, pos, out[k + pos * 512 + h * 256 ..]);
                }
                for (0..4) |h| {
                    for (x[0..128], 0..) |*a, d| a.* = c.fromBf16(proj[9216 + h * 128 + d]);
                    p.rotate(sum, x[0..128], 3, r, pos, out[iq + r * 512 + h * 128 ..]);
                }
                for (0..512) |d| out[v + pos * 512 + d] = c.fromBf16(proj[8704 + d]);
                for (0..128) |d| out[ik + pos * 128 + d] = c.fromBf16(proj[9728 + d]);
            },
            .pool => {
                const pos = p.start + r * 4;
                const src = p.view(u16, 0, end * 128)[pos * 128 ..];
                var x: [128]f64 = undefined;
                for (&x, 0..) |*v, d| {
                    var terms: [4]f64 = undefined;
                    for (&terms, 0..) |*a, j| a.* = c.fromBf16(src[j * 128 + d]);
                    v.* = bf(sum.add(&terms) / 4);
                }
                p.rotate(sum, &x, 1, r, pos, out[pos * 32 ..]);
            },
            .scores => {
                const q = p.view(u16, 0, p.n * 512)[r * 512 ..];
                const pool = p.view(u16, 1, end / 4 * 128);
                const complete = (p.start + r + 1) / 4;
                if (complete <= 512) continue;
                for (0..complete) |block| {
                    var heads: [4]f64 = undefined;
                    for (&heads, 0..) |*x, h| {
                        var terms: [128]f64 = undefined;
                        for (&terms, 0..) |*t, d| t.* = @as(f64, c.fromBf16(q[h * 128 + d])) * c.fromBf16(pool[block * 128 + d]);
                        x.* = @max(0, bf(sum.add(&terms)));
                    }
                    out[r * p.stride + block] = sum.add(&heads) / @sqrt(128.0);
                }
            },
            .sdpa => for (0..16) |h| p.attend(sum, r, h, out[(r * 16 + h) * 256 ..][0..256]),
        };
    }
    fn attend(p: *Probe, sum: Sum, r: usize, h: usize, out: []f64) void {
        const q = p.view(u16, 0, p.n * 4096)[(r * 16 + h) * 256 ..];
        const k = p.view(u16, 1, p.live() * 512);
        const values = p.view(u16, 2, p.live() * 512);
        const proj = p.view(u16, 4, p.n * 9856);
        const end = p.start + r + 1;
        const first = if (p.n == 9) 0 else (end / 4 -| 512) * 4;
        const gap = if (p.n == 9) (end / 4 -| 512) * 4 else 0;
        const kv = (h / 8) * 256;
        var top: f64 = -std.math.inf(f64);
        var total: f64 = 0;
        @memset(out, 0);
        var j = first;
        while (j < end) {
            const n = @min(end - j, 128 - j % 128);
            var weights: [128]f64 = undefined;
            var terms: [256]f64 = undefined;
            var high = top;
            for (0..n) |i| {
                if (j + i >= 1024 and j + i < 1024 + gap) {
                    weights[i] = -std.math.inf(f64);
                    continue;
                }
                for (&terms, 0..) |*x, d| x.* = @as(f64, c.fromBf16(q[d])) * c.fromBf16(k[(j + i) * 512 + kv + d]);
                weights[i] = sum.add(&terms) / 16;
                high = @max(high, weights[i]);
            }
            const scale = @exp(top - high);
            for (weights[0..n]) |*x| x.* = @exp(x.* - high);
            total = total * scale + sum.add(weights[0..n]);
            for (out, 0..) |*v, d| {
                for (0..n) |i| terms[i] = bf(weights[i]) * c.fromBf16(values[(j + i) * 512 + kv + d]);
                v.* = v.* * scale + sum.add(terms[0..n]);
            }
            top = high;
            j += n;
        }
        for (out, 0..) |*v, d| {
            const gate: f64 = c.fromBf16(proj[r * 9856 + h * 512 + 256 + d]);
            // Leave the normalized value unrounded. The bound covers its BF16 store and the final gated store.
            v.* = (v.* / total) * (if (p.gated) bf(1 / (1 + @exp(-gate))) else 1);
        }
    }
};
