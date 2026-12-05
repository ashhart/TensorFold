//! Flash Next 35B embedding and PLE kernels: 8b/g64 lookups, PLE gate, and conv.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const src = @import("metal_flashnext_35b_source.zig");
const P = @import("metal_flashnext_35b_probe.zig");
const er = @import("metal_flashnext_35b_err.zig");
const lk = @import("metal_flashnext_35b_lookup.zig");
const c = contract.spec;
const g = contract.gates;
const E = er.E;

fn none(_: c.Shape) usize {
    return 0;
}

const Which = enum { embed, ple };

/// qa_embed_rows (a token row onto the 4 streams) and qa_ple_lookup (16 head rows from 8 tables): bf16(bf16(s q) + b).
pub fn Lookup(comptime which: Which) type {
    const ple = which == .ple;
    const dims: usize = if (ple) 128 else 2048;
    const copies: usize = if (ple) 16 else 4;
    const tables: usize = if (ple) 8 else 1;
    const per: usize = if (ple) 8 else 40;
    const file = if (ple) "qa_ple_lookup_c9861329fad34fa4.metal" else "qa_embed_rows_ff07df15b2c8240b.metal";
    const served = [_]c.Shape{ .{ .rows = 1, .n = copies * dims, .k = dims }, .{ .rows = 4, .n = copies * dims, .k = dims }, .{ .rows = 16, .n = copies * dims, .k = dims } };
    return struct {
        const Self = @This();
        pub const parts = [_]u8{0};
        pub const gate: g.Gate = .shapes;
        /// Gates 1 and 3 compare output words byte for byte with `check`, not within the float64 allowance.
        pub const exact = true;
        a: std.mem.Allocator,
        rig: P.Rig,
        pipe: mtl.Pipeline,
        rows: usize = 0,
        ids: []u32 = &.{},
        codes: []u8 = &.{},
        scales: []u16 = &.{},
        biases: []u16 = &.{},
        err: []f64 = &.{},
        ids_ref: P.Ref = undefined,
        w: [tables]P.Ref = undefined,
        s: [tables]P.Ref = undefined,
        b: [tables]P.Ref = undefined,
        out: P.Ref = undefined,

        pub fn spec(_: u8, control: bool) c.Spec {
            const base = if (ple) "metal flashnext 35b qa_ple_lookup 8b/g64, 128 dims, 16 heads, 8 tables" else "metal flashnext 35b qa_embed_rows 8b/g64, 2048 dims over 4 streams";
            return .{ .name = if (control) "control: " ++ base ++ ", the recorded 6-bit width left in" else base, .accum = .none, .depth = none, .out = .bf16, .served = &served };
        }

        pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
            const text = try src.role(a, file);
            defer a.free(text);
            const edit: ?P.Edit = if (control) .{ .from = "constexpr int BITS = 8;", .to = "constexpr int BITS = 6;" } else null;
            return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, try src.kernelName(text), edit) };
        }

        fn free(p: *Self) void {
            p.a.free(p.ids);
            p.a.free(p.codes);
            p.a.free(p.scales);
            p.a.free(p.biases);
            p.a.free(p.err);
            p.ids = &.{};
            p.codes = &.{};
            p.scales = &.{};
            p.biases = &.{};
            p.err = &.{};
        }

        pub fn deinit(p: *Self) void {
            p.free();
            p.rig.deinit();
            p.pipe.deinit();
        }

        pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.rows > 16 or shape.n != copies * dims) return false;
            p.rig.reset();
            p.free();
            p.rows = shape.rows;
            const lines = tables * per;
            p.ids = try p.a.alloc(u32, p.rows * (if (ple) 16 else 1));
            p.codes = try p.a.alloc(u8, lines * dims);
            p.scales = try p.a.alloc(u16, lines * dims / 64);
            p.biases = try p.a.alloc(u16, lines * dims / 64);
            p.err = try p.a.alloc(f64, p.count());
            var prng = P.rngOf(seed);
            const rng = prng.random();
            for (p.codes) |*q| q.* = rng.int(u8);
            for (p.scales) |*s| s.* = c.toBf16(rng.float(f32) * 0.02 + 0.001);
            for (p.biases) |*b| b.* = c.toBf16((rng.float(f32) - 0.66) * 0.15);
            for (p.ids) |*i| i.* = rng.uintLessThan(u32, @intCast(lines));
            if (fill == .nonfinite) {
                // the first rows read table rows holding a NaN scale, an infinite bias, a negative one
                for ([_]u32{ 3, 5, 7 }, 0..) |row, k| p.ids[k * (if (ple) 16 else 1)] = row;
                p.scales[3 * dims / 64 + 1] = P.nan16;
                p.biases[5 * dims / 64] = P.inf16;
                p.biases[7 * dims / 64 + dims / 64 - 1] = P.ninf16;
            }
            try p.bind();
            return true;
        }

        fn bind(p: *Self) !void {
            p.ids_ref = try p.rig.input(P.bytesOf(p.ids));
            const stride = per * dims;
            for (0..tables) |t| {
                p.w[t] = try p.rig.input(p.codes[t * stride ..][0..stride]);
                p.s[t] = try p.rig.input(P.bytesOf(p.scales[t * stride / 64 ..][0 .. stride / 64]));
                p.b[t] = try p.rig.input(P.bytesOf(p.biases[t * stride / 64 ..][0 .. stride / 64]));
            }
            p.out = try p.rig.output(p.count() * 2);
        }

        pub fn run(p: *Self) !void {
            var args: [3 * tables + 3]P.Arg = undefined;
            var n: usize = 0;
            args[n] = P.buf(p.ids_ref);
            n += 1;
            const starts = [8]u32{ 0, per, 2 * per, 3 * per, 4 * per, 5 * per, 6 * per, 7 * per };
            if (ple) {
                args[n] = P.val(&starts);
                n += 1;
            }
            for (0..tables) |t| for ([_]P.Ref{ p.w[t], p.s[t], p.b[t] }) |r| {
                args[n] = P.buf(r);
                n += 1;
            };
            args[n] = P.buf(p.out);
            n += 1;
            try P.launch(&p.rig, p.pipe, args[0..n], if (ple) .{ 128, 16, p.rows } else .{ 2048, p.rows, 1 }, if (ple) .{ 128, 1, 1 } else .{ 256, 1, 1 });
        }

        pub fn count(p: *const Self) usize {
            return p.rows * copies * dims;
        }

        pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
            for (want, mag, p.err, 0..) |*w, *m, *e, i| {
                const row = i / dims;
                const d = i % dims;
                const id = p.ids[if (ple) row else row / copies];
                const at = id * dims;
                const sb = id * (dims / 64) + d / 64;
                const v = E.bits(p.scales[sb]).mul(E.of(@floatFromInt(p.codes[at + d]))).bf().add(E.bits(p.biases[sb])).bf();
                w.* = v.v;
                e.* = v.e;
                m.* = 0;
            }
        }

        pub fn bounds(p: *Self, _: []const f64, _: []const f64, allow: []f64) !void {
            @memcpy(allow, p.err);
        }

        pub fn check(p: *Self, _: g.Gate) !?[]const u8 {
            const t: lk.Table = .{ .ids = p.ids, .codes = p.codes, .scales = p.scales, .biases = p.biases, .dims = dims, .copies = copies, .ple = ple };
            return lk.mismatch(t, try p.rig.outputBytes(), p.count());
        }
    };
}

fn depth21(_: c.Shape) usize {
    return 21;
}

fn depth4(_: c.Shape) usize {
    return 4;
}

const fp32_sums: c.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "bf16-rounded steps follow the sums: they stay inside the derived bound, margins are not proved" };

/// q4_ple_gate: key/query norms, dot, signed-root value gate, and norm per (stream, row).
pub const PleGate = struct {
    const Self = @This();
    const S = 4;
    const D = 2048;
    const W = S * D;
    const served = [_]c.Shape{ .{ .rows = 1, .n = 2 * W, .k = D }, .{ .rows = 4, .n = 2 * W, .k = D }, .{ .rows = 16, .n = 2 * W, .k = D } };
    pub const parts = [_]u8{0};
    pub const gate: g.Gate = .shapes;
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    rows: usize = 0,
    kv: []u16 = &.{},
    h: []u16 = &.{},
    w: []f32 = &.{},
    err: []f64 = &.{},
    eps: [1]f32 = .{1e-6},
    refs: [8]P.Ref = undefined,

    pub fn spec(_: u8, control: bool) c.Spec {
        const base = "metal flashnext 35b q4_ple_gate, 4 streams of 2048";
        return .{ .name = if (control) "control: " ++ base ++ ", hidden width 1792" else base, .accum = .f32, .depth = depth21, .out = .bf16, .served = &served, .sums = fp32_sums };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
        const text = try src.role(a, "q4_ple_gate_6b4b48a5b2338042.metal");
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "constexpr int D = 2048;", .to = "constexpr int D = 1792;" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, try src.kernelName(text), edit) };
    }

    fn free(p: *Self) void {
        for ([_]*[]u16{ &p.kv, &p.h }) |x| p.a.free(x.*);
        p.a.free(p.w);
        p.a.free(p.err);
        p.kv = &.{};
        p.h = &.{};
        p.w = &.{};
        p.err = &.{};
    }

    pub fn deinit(p: *Self) void {
        p.free();
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.k != D) return false;
        p.rig.reset();
        p.free();
        p.rows = shape.rows;
        p.kv = try p.a.alloc(u16, p.rows * (W + D));
        p.h = try p.a.alloc(u16, p.rows * W);
        p.w = try p.a.alloc(f32, 3 * W);
        p.err = try p.a.alloc(f64, p.count());
        var prng = P.rngOf(seed);
        const rng = prng.random();
        // keys positive and queries signed by stream: the dot never cancels, so its bound stays tight in both signs
        P.fillBf16(rng, p.kv, 2);
        for (0..p.rows) |r| for (0..S) |s| for (0..D) |d| {
            const sign: f32 = if (s < 2) 1 else -1;
            p.kv[r * (W + D) + s * D + d] = c.toBf16(0.25 + 1.75 * rng.float(f32));
            p.h[r * W + s * D + d] = c.toBf16(sign * (0.25 + 1.75 * rng.float(f32)));
        };
        for (p.w) |*x| x.* = 0.5 + rng.float(f32);
        // non-finite values ride the value row, which every stream shares: a key or query that is NaN meets metal::sign
        if (fill == .nonfinite) for ([_]u16{ P.nan16, P.inf16, P.ninf16 }, 0..) |v, r| {
            p.kv[r * (W + D) + W + 5 + 100 * r] = v;
        };
        p.refs[0] = try p.rig.input(P.bytesOf(p.kv));
        p.refs[1] = try p.rig.input(P.bytesOf(p.h));
        for (0..3) |i| p.refs[2 + i] = try p.rig.input(P.bytesOf(p.w[i * W ..][0..W]));
        p.refs[5] = try p.rig.output(p.rows * W * 2);
        p.refs[6] = try p.rig.output(p.rows * W * 2);
        return true;
    }

    pub fn run(p: *Self) !void {
        const r = p.refs;
        try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]), P.buf(r[3]), P.buf(r[4]), P.val(&p.eps), P.buf(r[5]), P.buf(r[6]) }, .{ S * 256, p.rows, 1 }, .{ 256, 1, 1 });
    }

    pub fn count(p: *const Self) usize {
        return 2 * p.rows * W;
    }

    fn sumSq(m: er.Mode, x: []const E, t: []E, sc: []f64) E {
        for (x, t[0..x.len]) |v, *o| o.* = v.mul(v);
        return er.sum(m, t[0..x.len], 21, sc);
    }

    fn norm(m: er.Mode, x: []const E, t: []E, sc: []f64, eps: f64) E {
        return sumSq(m, x, t, sc).scale(1.0 / @as(f64, D)).add(E.of(eps)).r32(1).rsqrtFrom(eps);
    }

    fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) void {
        var k: [D]E = undefined;
        var q: [D]E = undefined;
        var v: [D]E = undefined;
        var t: [D]E = undefined;
        var sc: [D]f64 = undefined;
        const eps: f64 = p.eps[0];
        for (0..p.rows) |r| for (0..S) |s| {
            for (0..D) |d| {
                k[d] = er.at(p.kv, r * (W + D) + s * D + d);
                q[d] = er.at(p.h, r * W + s * D + d);
                v[d] = er.at(p.kv, r * (W + D) + W + d);
            }
            const rk = norm(m, &k, &t, &sc, eps);
            const rq = norm(m, &q, &t, &sc, eps);
            for (0..D) |d| {
                const kn = k[d].mul(rk).r32(1).mul(E.of(p.w[s * D + d])).r32(1).bf();
                const qn = q[d].mul(rq).r32(1).mul(E.of(p.w[W + s * D + d])).r32(1).bf();
                t[d] = kn.mul(qn).bf();
            }
            const g1 = er.sum(m, &t, 21, &sc).bf().div(E.of(@sqrt(@as(f64, D))).bf()).r32(3).bf();
            const root = (E{ .v = @max(@abs(g1.v), 1e-6), .e = g1.e }).sqrt().bf();
            const sig = (E{ .v = std.math.sign(g1.v) * root.v, .e = root.e }).bf().sig().bf();
            for (0..D) |d| v[d] = sig.mul(v[d]).bf();
            const rc = norm(m, &v, &t, &sc, eps);
            for (0..D) |d| {
                const at = r * W + s * D + d;
                const normed = v[d].mul(rc).r32(1).mul(E.of(p.w[2 * W + s * D + d])).r32(1).bf();
                out[at] = v[d].v;
                out[p.rows * W + at] = normed.v;
                if (errs) |e| {
                    e[at] = v[d].e;
                    e[p.rows * W + at] = normed.e;
                }
            }
        };
    }

    pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
        p.compute(.{}, want, p.err);
        @memset(mag, 0);
    }

    pub fn bounds(p: *Self, _: []const f64, _: []const f64, allow: []f64) !void {
        @memcpy(allow, p.err);
    }

    pub fn simulate(p: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
        p.compute(.{ .acc = acc, .order = order }, out, null);
    }
};

/// q4_ple_conv: the dilated 4-tap depthwise conv of the normed rows, SiLU, and the residual adds, per (channel, row).
pub const PleConv = struct {
    const Self = @This();
    const W = 8192;
    const DIL = 3;
    const served = [_]c.Shape{ .{ .rows = 1, .n = W, .k = 4 }, .{ .rows = 4, .n = W, .k = 4 }, .{ .rows = 16, .n = W, .k = 4 } };
    pub const parts = [_]u8{0};
    pub const gate: g.Gate = .shapes;
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    rows: usize = 0,
    cin: []u16 = &.{},
    cw: []f32 = &.{},
    gated: []u16 = &.{},
    h: []u16 = &.{},
    err: []f64 = &.{},
    refs: [5]P.Ref = undefined,

    pub fn spec(_: u8, control: bool) c.Spec {
        const base = "metal flashnext 35b q4_ple_conv, 8192 channels, 4 taps";
        return .{ .name = if (control) "control: " ++ base ++ ", dilation 2" else base, .accum = .f32, .depth = depth4, .out = .bf16, .served = &served, .sums = fp32_sums };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
        const text = try src.role(a, "q4_ple_conv_f30f7bbf4be76b4e.metal");
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "constexpr int DIL = 3;", .to = "constexpr int DIL = 2;" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, try src.kernelName(text), edit) };
    }

    fn free(p: *Self) void {
        for ([_]*[]u16{ &p.cin, &p.gated, &p.h }) |x| {
            p.a.free(x.*);
            x.* = &.{};
        }
        p.a.free(p.cw);
        p.a.free(p.err);
        p.cw = &.{};
        p.err = &.{};
    }

    pub fn deinit(p: *Self) void {
        p.free();
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n != W) return false;
        p.rig.reset();
        p.free();
        p.rows = shape.rows;
        p.cin = try p.a.alloc(u16, (p.rows + 3 * DIL) * W);
        p.cw = try p.a.alloc(f32, W * 4);
        p.gated = try p.a.alloc(u16, p.rows * W);
        p.h = try p.a.alloc(u16, p.rows * W);
        p.err = try p.a.alloc(f64, p.count());
        var prng = P.rngOf(seed);
        const rng = prng.random();
        P.fillBf16(rng, p.cin, 3);
        P.fillF32(rng, p.cw, 0.6);
        P.fillBf16(rng, p.gated, 2);
        P.fillBf16(rng, p.h, 2);
        if (fill == .nonfinite) {
            p.cin[2 * W + 5] = P.nan16;
            p.cw[17 * 4 + 2] = std.math.inf(f32);
            p.h[1 * W + 9] = P.nan16;
            p.gated[3 * W + 11] = P.inf16;
        }
        p.refs[0] = try p.rig.input(P.bytesOf(p.cin));
        p.refs[1] = try p.rig.input(P.bytesOf(p.cw));
        p.refs[2] = try p.rig.input(P.bytesOf(p.gated));
        p.refs[3] = try p.rig.input(P.bytesOf(p.h));
        p.refs[4] = try p.rig.output(p.count() * 2);
        return true;
    }

    pub fn run(p: *Self) !void {
        const r = p.refs;
        try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]), P.buf(r[3]), P.buf(r[4]) }, .{ W, p.rows, 1 }, .{ 256, 1, 1 });
    }

    pub fn count(p: *const Self) usize {
        return p.rows * W;
    }

    fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) void {
        var t: [4]E = undefined;
        var sc: [4]f64 = undefined;
        for (0..p.rows) |r| for (0..W) |ch| {
            for (&t, 0..) |*x, j| x.* = E.of(p.cw[ch * 4 + j]).mul(er.at(p.cin, (r + DIL * j) * W + ch));
            const y = er.sum(m, &t, 4, &sc).bf();
            const silu = y.mul(y.sig().bf()).bf();
            const at = r * W + ch;
            const o = er.at(p.h, at).add(er.at(p.gated, at).add(silu).bf()).bf();
            out[at] = o.v;
            if (errs) |e| e[at] = o.e;
        };
    }

    pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
        p.compute(.{}, want, p.err);
        @memset(mag, 0);
    }

    pub fn bounds(p: *Self, _: []const f64, _: []const f64, allow: []f64) !void {
        @memcpy(allow, p.err);
    }

    pub fn simulate(p: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
        p.compute(.{ .acc = acc, .order = order }, out, null);
    }
};
