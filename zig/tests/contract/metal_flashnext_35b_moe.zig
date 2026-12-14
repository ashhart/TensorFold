//! The 35B router rows and the routed and shared experts' gate/up and down kernels (8-bit weights in groups of 64).
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const src = @import("metal_flashnext_35b_source.zig");
const P = @import("metal_flashnext_35b_probe.zig");
const er = @import("metal_flashnext_35b_err.zig");
const quant = @import("metal_flashnext_35b_quant.zig");
const c = contract.spec;
const g = contract.gates;
const E = er.E;

pub const K = 2048;
pub const NE = 256;
pub const NL = 257;
pub const TOPK = 8;
pub const SLOTS = TOPK + 1;
const N = 512;
const NI = 512;
/// Experts whose weights the fixtures hold: the logits keep every pick among them.
const NSUB = 16;

fn none(_: c.Shape) usize {
    return 0;
}

fn depth95(_: c.Shape) usize {
    return 95;
}

fn depth64(_: c.Shape) usize {
    return 64;
}

fn depth8(_: c.Shape) usize {
    return TOPK;
}

const fp32_sums: c.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "bf16-rounded steps follow the sums: they stay inside the derived bound, margins are not proved" };

/// The simdgroup top-k: round k takes the largest logit, the lowest id among equals; picked entries are then -inf.
pub fn topk(logits: []const f32, ids: *[TOPK]u32, picked: *[TOPK]f32) void {
    var v: [NE]f32 = undefined;
    @memcpy(&v, logits[0..NE]);
    for (0..TOPK) |round| {
        var best = -std.math.inf(f32);
        var bid: usize = NE;
        for (v, 0..) |x, e| if (x > best or (x == best and e < bid)) {
            best = x;
            bid = e;
        };
        picked[round] = best;
        ids[round] = @intCast(bid);
        v[bid] = -std.math.inf(f32);
    }
}

/// The picks' softmax weights, bf16-rounded: exp(logit - the largest) over their sum, the sum in `m`'s order.
pub fn weights(m: er.Mode, picked: *const [TOPK]f32, out: *[TOPK]E) void {
    var ex: [TOPK]E = undefined;
    var sc: [TOPK]f64 = undefined;
    for (&ex, picked) |*x, p| x.* = E.of(p).sub(E.of(picked[0])).r32(1).exp();
    const total = er.sum(m, &ex, TOPK, &sc);
    for (out, ex) |*o, x| o.* = x.div(total).r32(3).bf();
}

pub const Dot = enum { decode, prompt };

/// q4_router_float and pf_router: fp32 logits of 257 router rows over hidden width 2048.
pub fn Router(comptime kind: Dot) type {
    const file = "q4_router_float_68e59b1069c61a07.metal";
    const served = [_]c.Shape{ .{ .rows = 1, .n = NL, .k = K }, .{ .rows = 4, .n = NL, .k = K }, .{ .rows = 16, .n = NL, .k = K } };
    return struct {
        const Self = @This();
        pub const parts = [_]u8{0};
        pub const gate: g.Gate = .shapes;
        a: std.mem.Allocator,
        rig: P.Rig,
        pipe: mtl.Pipeline,
        rows: usize = 0,
        x: []u16 = &.{},
        w: []u16 = &.{},
        rows_arg: [1]i32 = .{0},
        refs: [3]P.Ref = undefined,

        pub fn spec(_: u8, control: bool) c.Spec {
            const base = if (kind == .decode) "metal flashnext 35b q4_router_float, 257 router rows over 2048" else "metal flashnext 35b pf_router, 257 router rows over 2048";
            return .{ .name = if (control) "control: " ++ base ++ ", 256 rows counted" else base, .accum = .f32, .depth = depth95, .out = .f32, .served = &served };
        }

        pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
            const text = if (kind == .decode) try src.role(a, file) else try src.prompt(a);
            defer a.free(text);
            const name = if (kind == .decode) try src.kernelName(text) else "pf_router";
            const edit: ?P.Edit = if (!control) null else if (kind == .decode) .{ .from = "constexpr int NE = 257;", .to = "constexpr int NE = 256;" } else .{ .from = "NL = 257;", .to = "NL = 256;", .within = "pf_router(" };
            return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, name, edit) };
        }

        fn free(p: *Self) void {
            p.a.free(p.x);
            p.a.free(p.w);
            p.x = &.{};
            p.w = &.{};
        }

        pub fn deinit(p: *Self) void {
            p.free();
            p.rig.deinit();
            p.pipe.deinit();
        }

        /// Stress inputs: small positive integers exact in fp32 where fp16/bf16 sums miss.
        pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.rows > 16 or shape.n != NL) return false;
            p.rig.reset();
            p.free();
            p.rows = shape.rows;
            p.rows_arg[0] = @intCast(p.rows);
            p.x = try p.a.alloc(u16, p.rows * K);
            p.w = try p.a.alloc(u16, NL * K);
            var prng = P.rngOf(seed);
            const rng = prng.random();
            if (fill == .stress) {
                for ([_][]u16{ p.x, p.w }) |s| for (s) |*v| {
                    v.* = c.toBf16(@floatFromInt(1 + rng.uintLessThan(u32, 15)));
                };
            } else {
                P.fillBf16(rng, p.x, 2);
                P.fillBf16(rng, p.w, 0.5);
            }
            if (fill == .nonfinite) {
                p.x[1 * K + 9] = P.nan16;
                p.w[5 * K + 17] = P.inf16;
            }
            p.refs[0] = try p.rig.input(P.bytesOf(p.x));
            p.refs[1] = try p.rig.input(P.bytesOf(p.w));
            p.refs[2] = try p.rig.output(p.count() * 4);
            return true;
        }

        pub fn run(p: *Self) !void {
            const r = p.refs;
            if (kind == .decode) {
                const geo = src.grid(file, false, p.rows);
                try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.val(&p.rows_arg), P.buf(r[2]) }, geo[0], geo[1]);
            } else {
                try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]) }, .{ 33 * 256, p.rows, 1 }, .{ 256, 1, 1 });
            }
        }

        pub fn count(p: *const Self) usize {
            return p.rows * NL;
        }

        pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
            for (want, mag, 0..) |*w, *m, i| {
                const r = i / NL;
                const e = i % NL;
                var s: f64 = 0;
                var a: f64 = 0;
                for (0..K) |k| {
                    const t = @as(f64, c.fromBf16(p.x[r * K + k])) * c.fromBf16(p.w[e * K + k]);
                    s += t;
                    a += @abs(t);
                }
                w.* = s;
                m.* = a;
            }
        }

        pub fn simulate(p: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
            var t: [K]f64 = undefined;
            for (out, 0..) |*o, i| {
                for (&t, 0..) |*x, k| x.* = @as(f64, c.fromBf16(p.x[(i / NL) * K + k])) * c.fromBf16(p.w[(i % NL) * K + k]);
                o.* = (er.Mode{ .acc = acc, .order = order }).sum(&t);
            }
        }
    };
}

pub const Out = enum { act, pick, wts };

/// qa_expert_gateup: per (row, slot) expert pick, weights, and bf16(silu(gate) * up) activations.
pub fn GateUp(comptime which: Out) type {
    const file = "qa_expert_gateup_fd30a642315017a8.metal";
    const names = [_][]const u8{ "metal flashnext 35b qa_expert_gateup 8b/g64, activations", "metal flashnext 35b qa_expert_gateup 8b/g64, picks", "metal flashnext 35b qa_expert_gateup 8b/g64, pick weights" };
    const faults = [_][]const u8{ ", the recorded 6-bit width left in", ", every pick off by one", ", weights not normalized" };
    const served = [_]c.Shape{ .{ .rows = 1, .n = N, .k = K }, .{ .rows = 4, .n = N, .k = K }, .{ .rows = 16, .n = N, .k = K } };
    const idx = @backingInt(which);
    return struct {
        const Self = @This();
        pub const parts = [_]u8{0};
        pub const gate: g.Gate = .shapes;
        pub const exact = which == .pick;
        a: std.mem.Allocator,
        rig: P.Rig,
        pipe: mtl.Pipeline,
        rows: usize = 0,
        x: []u16 = &.{},
        logits: []f32 = &.{},
        gw: quant.Table = .{},
        uw: quant.Table = .{},
        sg: quant.Table = .{},
        su: quant.Table = .{},
        ids: [16][TOPK]u32 = undefined,
        picked: [16][TOPK]f32 = undefined,
        err: []f64 = &.{},
        refs: [17]P.Ref = undefined,

        pub fn spec(_: u8, control: bool) c.Spec {
            return .{
                .name = if (control) "control: " ++ names[idx] ++ faults[idx] else names[idx],
                .accum = if (which == .pick) .none else .f32,
                .depth = switch (which) {
                    .act => depth64,
                    .pick => none,
                    .wts => depth8,
                },
                .out = switch (which) {
                    .act => .bf16,
                    .pick => .raw,
                    .wts => .f32,
                },
                .store = if (which == .wts) .bf16 else null,
                .nan = if (which == .pick) .{ .stated = "a NaN logit is never picked, and the lowest id wins among equal logits" } else .propagate,
                .served = &served,
                .sums = fp32_sums,
            };
        }

        pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
            const text = try src.role(a, file);
            defer a.free(text);
            const edit: ?P.Edit = if (!control) null else switch (which) {
                .act => .{ .from = "constexpr int WB = 8;", .to = "constexpr int WB = 6;" },
                .pick => .{ .from = "PICK[r * TOPK + slot] = uint32_t(e);", .to = "PICK[r * TOPK + slot] = uint32_t(e) + 1u;" },
                .wts => .{ .from = "float(bfloat(ex[kk] / total))", .to = "float(bfloat(ex[kk] / (total + 1.0f)))" },
            };
            return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, try src.kernelName(text), edit) };
        }

        fn free(p: *Self) void {
            p.a.free(p.x);
            p.a.free(p.logits);
            p.a.free(p.err);
            for ([_]*quant.Table{ &p.gw, &p.uw, &p.sg, &p.su }) |t| t.free(p.a);
            p.x = &.{};
            p.logits = &.{};
            p.err = &.{};
        }

        pub fn deinit(p: *Self) void {
            p.free();
            p.rig.deinit();
            p.pipe.deinit();
        }

        pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.rows > 16 or shape.k != K) return false;
            p.rig.reset();
            p.free();
            p.rows = shape.rows;
            var prng = P.rngOf(seed);
            const rng = prng.random();
            p.x = try p.a.alloc(u16, p.rows * K);
            p.logits = try p.a.alloc(f32, p.rows * NL);
            p.err = try p.a.alloc(f64, p.count());
            p.gw = try quant.Table.make(p.a, rng, NSUB * N, K);
            p.uw = try quant.Table.make(p.a, rng, NSUB * N, K);
            p.sg = try quant.Table.make(p.a, rng, N, K);
            p.su = try quant.Table.make(p.a, rng, N, K);
            P.fillBf16(rng, p.x, 2);
            for (0..p.rows) |r| for (0..NL) |e| {
                p.logits[r * NL + e] = if (e < NSUB) 1 + 4 * rng.float(f32) else -3 - 4 * rng.float(f32);
            };
            if (fill == .nonfinite) {
                // a NaN input row, NaN scales and biases in expert 0 and the shared rows, a NaN logit no round can take
                p.x[1 * K + 7] = P.nan16;
                p.gw.scales[3 * (K / 64) + 2] = P.nan16;
                p.uw.biases[(1 * N + 5) * (K / 64)] = P.nan16;
                p.sg.scales[9 * (K / 64) + 1] = P.nan16;
                p.logits[2 * NL + 3] = std.math.nan(f32);
                // an infinite logit takes the first round and leaves its row's weights NaN
                p.logits[1 * NL + 3] = std.math.inf(f32);
            }
            for (0..p.rows) |r| topk(p.logits[r * NL ..], &p.ids[r], &p.picked[r]);
            p.refs[0] = try p.rig.input(P.bytesOf(p.x));
            p.refs[1] = try p.rig.input(P.bytesOf(p.logits));
            const ts = [_]*quant.Table{ &p.gw, &p.uw, &p.sg, &p.su };
            for ([_]usize{ 0, 1, 2, 3 }, [_]usize{ 2, 5, 8, 11 }) |t, at| {
                p.refs[at] = try p.rig.input(ts[t].codes);
                p.refs[at + 1] = try p.rig.input(P.bytesOf(ts[t].scales));
                p.refs[at + 2] = try p.rig.input(P.bytesOf(ts[t].biases));
            }
            p.refs[14] = try P.outOrScratch(&p.rig, p.rows * SLOTS * N * 2, which == .act);
            p.refs[15] = try P.outOrScratch(&p.rig, p.rows * TOPK * 4, which == .pick);
            p.refs[16] = try P.outOrScratch(&p.rig, p.rows * TOPK * 4, which == .wts);
            return true;
        }

        pub fn run(p: *Self) !void {
            const r = p.refs;
            var args: [17]P.Arg = undefined;
            for (&args, r) |*a, ref| a.* = P.buf(ref);
            const geo = src.grid(file, false, p.rows);
            try P.launch(&p.rig, p.pipe, &args, geo[0], geo[1]);
        }

        pub fn count(p: *const Self) usize {
            return switch (which) {
                .act => p.rows * SLOTS * N,
                .pick => p.rows * TOPK * 4,
                .wts => p.rows * TOPK,
            };
        }

        fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) void {
            var scratch: [2 * K]f64 = undefined;
            switch (which) {
                .act => for (0..p.rows) |r| for (0..SLOTS) |slot| for (0..N) |n| {
                    const shared = slot == TOPK;
                    const row = if (shared) n else p.ids[r][slot] * N + n;
                    const gt = (if (shared) p.sg else p.gw).dot(m, row, p.x[r * K ..][0..K], &scratch).bf();
                    const up = (if (shared) p.su else p.uw).dot(m, row, p.x[r * K ..][0..K], &scratch).bf();
                    const act = gt.silu().bf().mul(up).r32(1).bf();
                    const at = (r * SLOTS + slot) * N + n;
                    out[at] = act.v;
                    if (errs) |e| e[at] = act.e;
                },
                .pick => for (0..p.rows) |r| for (p.ids[r], 0..) |id, kk| {
                    for (0..4) |b| out[(r * TOPK + kk) * 4 + b] = @floatFromInt((id >> @intCast(8 * b)) & 0xff);
                },
                .wts => for (0..p.rows) |r| {
                    var w: [TOPK]E = undefined;
                    weights(m, &p.picked[r], &w);
                    for (w, 0..) |x, kk| {
                        out[r * TOPK + kk] = x.v;
                        if (errs) |e| e[r * TOPK + kk] = x.e;
                    }
                },
            }
        }

        pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
            p.compute(.{}, want, if (which == .pick) null else p.err);
            @memset(mag, 0);
        }

        pub fn bounds(p: *Self, _: []const f64, _: []const f64, allow: []f64) !void {
            @memcpy(allow, p.err);
        }

        pub fn simulate(p: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
            p.compute(.{ .acc = acc, .order = order }, out, null);
        }

        /// The picks are integers: every byte of them must equal the rule's.
        pub fn check(p: *Self, _: g.Gate) !?[]const u8 {
            if (!exact) unreachable;
            const want = try p.a.alloc(f64, p.count());
            defer p.a.free(want);
            p.compute(.{}, want, null);
            const got = try p.rig.outputBytes();
            for (want, 0..) |w, i| if (c.read(.raw, got, i) != w) return "a pick differs from the largest-logit, lowest-id rule";
            return null;
        }
    };
}

/// qa_expert_down_y: each (row, slot)'s down projection of its activations, 8 output dims a simdgroup.
pub const DownY = struct {
    const Self = @This();
    const file = "qa_expert_down_y_346a3e7c6008e1ac.metal";
    const served = [_]c.Shape{ .{ .rows = 1, .n = K, .k = NI }, .{ .rows = 4, .n = K, .k = NI }, .{ .rows = 16, .n = K, .k = NI } };
    pub const parts = [_]u8{0};
    pub const gate: g.Gate = .shapes;
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    rows: usize = 0,
    act: []u16 = &.{},
    pick: []u32 = &.{},
    dw: quant.Table = .{},
    sd: quant.Table = .{},
    err: []f64 = &.{},
    rows_arg: [1]i32 = .{0},
    refs: [10]P.Ref = undefined,

    pub fn spec(_: u8, control: bool) c.Spec {
        const base = "metal flashnext 35b qa_expert_down_y 8b/g64, 2048 dims per slot";
        return .{ .name = if (control) "control: " ++ base ++ ", the recorded 6-bit width left in" else base, .accum = .f32, .depth = depth64, .out = .bf16, .served = &served, .sums = fp32_sums };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
        const text = try src.role(a, file);
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "constexpr int WB = 8;", .to = "constexpr int WB = 6;" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, try src.kernelName(text), edit) };
    }

    fn free(p: *Self) void {
        p.a.free(p.act);
        p.a.free(p.pick);
        p.a.free(p.err);
        p.dw.free(p.a);
        p.sd.free(p.a);
        p.act = &.{};
        p.pick = &.{};
        p.err = &.{};
    }

    pub fn deinit(p: *Self) void {
        p.free();
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.k != NI) return false;
        p.rig.reset();
        p.free();
        p.rows = shape.rows;
        p.rows_arg[0] = @intCast(p.rows);
        var prng = P.rngOf(seed);
        const rng = prng.random();
        p.act = try p.a.alloc(u16, p.rows * SLOTS * NI);
        p.pick = try p.a.alloc(u32, p.rows * TOPK);
        p.err = try p.a.alloc(f64, p.count());
        p.dw = try quant.Table.make(p.a, rng, NSUB * K, NI);
        p.sd = try quant.Table.make(p.a, rng, K, NI);
        P.fillBf16(rng, p.act, 2);
        for (p.pick) |*x| x.* = rng.uintLessThan(u32, NSUB);
        if (fill == .nonfinite) {
            p.act[(2 * SLOTS + 1) * NI + 7] = P.nan16;
            p.dw.scales[5 * (NI / 64) + 1] = P.nan16;
            p.sd.biases[9 * (NI / 64)] = P.nan16;
        }
        p.refs[0] = try p.rig.input(P.bytesOf(p.act));
        p.refs[1] = try p.rig.input(P.bytesOf(p.pick));
        const ts = [_]*quant.Table{ &p.dw, &p.sd };
        for ([_]usize{ 0, 1 }, [_]usize{ 2, 5 }) |t, at| {
            p.refs[at] = try p.rig.input(ts[t].codes);
            p.refs[at + 1] = try p.rig.input(P.bytesOf(ts[t].scales));
            p.refs[at + 2] = try p.rig.input(P.bytesOf(ts[t].biases));
        }
        p.refs[9] = try p.rig.output(p.count() * 2);
        return true;
    }

    pub fn run(p: *Self) !void {
        const r = p.refs;
        const geo = src.grid(file, false, p.rows);
        try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]), P.buf(r[3]), P.buf(r[4]), P.buf(r[5]), P.buf(r[6]), P.buf(r[7]), P.val(&p.rows_arg), P.buf(r[9]) }, geo[0], geo[1]);
    }

    pub fn count(p: *const Self) usize {
        return p.rows * SLOTS * K;
    }

    fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) void {
        var scratch: [2 * NI]f64 = undefined;
        for (0..p.rows) |r| for (0..SLOTS) |slot| for (0..K) |d| {
            const shared = slot == TOPK;
            const row = if (shared) d else p.pick[r * TOPK + slot] * K + d;
            const y = (if (shared) p.sd else p.dw).dot(m, row, p.act[(r * SLOTS + slot) * NI ..][0..NI], &scratch).bf();
            out[(r * SLOTS + slot) * K + d] = y.v;
            if (errs) |e| e[(r * SLOTS + slot) * K + d] = y.e;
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
