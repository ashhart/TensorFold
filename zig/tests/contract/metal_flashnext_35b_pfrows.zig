//! 35B prompt chunk row kernels: expert gather/scatter and hyper-connection normed/act/mix.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const src = @import("metal_flashnext_35b_source.zig");
const P = @import("metal_flashnext_35b_probe.zig");
const er = @import("metal_flashnext_35b_err.zig");
const moe = @import("metal_flashnext_35b_moe.zig");
const c = contract.spec;
const g = contract.gates;
const E = er.E;

const K = moe.K;
const TOPK = moe.TOPK;
const SLOTS = moe.SLOTS;
const S = 4;
const W = S * K;
const NT = K / 256;
const LOW = 256;
const ND = LOW + S;

fn none(_: c.Shape) usize {
    return 0;
}

fn depth8(_: c.Shape) usize {
    return 8;
}

const fp32_sums: c.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "bf16-rounded steps follow the sums: they stay inside the derived bound, margins are not proved" };

/// pf_gather_rows: slot s takes its pair's token row, 8 values a thread: exact copies.
pub const Gather = struct {
    const Self = @This();
    const served = [_]c.Shape{ .{ .rows = 1, .n = K, .k = TOPK }, .{ .rows = 4, .n = K, .k = TOPK }, .{ .rows = 16, .n = K, .k = TOPK } };
    pub const parts = [_]u8{0};
    pub const gate: g.Gate = .shapes;
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    rows: usize = 0,
    x: []u16 = &.{},
    row_of: []i32 = &.{},
    refs: [3]P.Ref = undefined,

    pub fn spec(_: u8, control: bool) c.Spec {
        const base = "metal flashnext 35b pf_gather_rows, 2048 values a slot";
        return .{ .name = if (control) "control: " ++ base ++ ", one value of each eight copied" else base, .accum = .none, .depth = none, .out = .bf16, .served = &served };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
        const text = try src.prompt(a);
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "XS[size_t(slot) * K + c + i]", .to = "XS[size_t(slot) * K + c]" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, "pf_gather_rows", edit) };
    }

    fn free(p: *Self) void {
        p.a.free(p.x);
        p.a.free(p.row_of);
        p.x = &.{};
        p.row_of = &.{};
    }

    pub fn deinit(p: *Self) void {
        p.free();
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n != K) return false;
        p.rig.reset();
        p.free();
        p.rows = shape.rows;
        p.x = try p.a.alloc(u16, p.rows * K);
        p.row_of = try p.a.alloc(i32, p.rows * TOPK);
        var prng = P.rngOf(seed);
        const rng = prng.random();
        P.fillBf16(rng, p.x, 4);
        for (p.row_of) |*x| x.* = rng.intRangeLessThan(i32, 0, @intCast(p.rows * TOPK));
        if (fill == .nonfinite) {
            p.x[1 * K + 5] = P.nan16;
            p.x[2 * K + 1000] = P.inf16;
            p.x[3 * K + 7] = P.ninf16;
        }
        p.refs[0] = try p.rig.input(P.bytesOf(p.x));
        p.refs[1] = try p.rig.input(P.bytesOf(p.row_of));
        p.refs[2] = try p.rig.output(p.count() * 2);
        return true;
    }

    pub fn run(p: *Self) !void {
        const r = p.refs;
        try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]) }, .{ K / 8, p.rows * TOPK, 1 }, .{ 64, 1, 1 });
    }

    pub fn count(p: *const Self) usize {
        return p.rows * TOPK * K;
    }

    pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
        for (p.row_of, 0..) |pair, slot| {
            const row: usize = @intCast(@divTrunc(pair, TOPK));
            for (0..K) |i| want[slot * K + i] = c.fromBf16(p.x[row * K + i]);
        }
        @memset(mag, 0);
    }

    pub fn bounds(_: *Self, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0);
    }
};

/// pf_scatter_y: scatters routed down output into combine layout; shared slot untouched.
pub const Scatter = struct {
    const Self = @This();
    const served = [_]c.Shape{ .{ .rows = 1, .n = K, .k = TOPK }, .{ .rows = 4, .n = K, .k = TOPK }, .{ .rows = 16, .n = K, .k = TOPK } };
    pub const parts = [_]u8{0};
    pub const gate: g.Gate = .shapes;
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    rows: usize = 0,
    ds: []u16 = &.{},
    row_of: []i32 = &.{},
    before: []u16 = &.{},
    refs: [3]P.Ref = undefined,

    pub fn spec(_: u8, control: bool) c.Spec {
        const base = "metal flashnext 35b pf_scatter_y, 2048 values a slot";
        return .{ .name = if (control) "control: " ++ base ++ ", one value of each eight written" else base, .accum = .none, .depth = none, .out = .bf16, .served = &served };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
        const text = try src.prompt(a);
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "YD[(size_t(row) * SLOTS + k) * D + c + i]", .to = "YD[(size_t(row) * SLOTS + k) * D + c]" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, "pf_scatter_y", edit) };
    }

    fn free(p: *Self) void {
        p.a.free(p.ds);
        p.a.free(p.row_of);
        p.a.free(p.before);
        p.ds = &.{};
        p.row_of = &.{};
        p.before = &.{};
    }

    pub fn deinit(p: *Self) void {
        p.free();
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n != K) return false;
        p.rig.reset();
        p.free();
        p.rows = shape.rows;
        const pairs = p.rows * TOPK;
        p.ds = try p.a.alloc(u16, pairs * K);
        p.row_of = try p.a.alloc(i32, pairs);
        p.before = try p.a.alloc(u16, p.rows * SLOTS * K);
        var prng = P.rngOf(seed);
        const rng = prng.random();
        P.fillBf16(rng, p.ds, 4);
        P.fillBf16(rng, p.before, 4);
        for (p.row_of, 0..) |*x, i| x.* = @intCast(i);
        rng.shuffle(i32, p.row_of);
        if (fill == .nonfinite) {
            p.ds[1 * K + 5] = P.nan16;
            p.ds[2 * K + 1000] = P.inf16;
            p.ds[3 * K + 7] = P.ninf16;
        }
        p.refs[0] = try p.rig.input(P.bytesOf(p.ds));
        p.refs[1] = try p.rig.input(P.bytesOf(p.row_of));
        p.refs[2] = try p.rig.output(p.count() * 2);
        return true;
    }

    pub fn run(p: *Self) !void {
        const r = p.refs;
        @memcpy(p.rig.bytes(r[2], p.before.len * 2), P.bytesOf(p.before));
        try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]) }, .{ K / 8, p.rows * TOPK, 1 }, .{ 64, 1, 1 });
    }

    pub fn count(p: *const Self) usize {
        return p.rows * SLOTS * K;
    }

    pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
        for (p.before, want) |v, *w| w.* = c.fromBf16(v);
        for (p.row_of, 0..) |pair, slot| {
            const row: usize = @intCast(@divTrunc(pair, TOPK));
            const k: usize = @intCast(@mod(pair, TOPK));
            for (0..K) |i| want[(row * SLOTS + k) * K + i] = c.fromBf16(p.ds[slot * K + i]);
        }
        @memset(mag, 0);
    }

    pub fn bounds(_: *Self, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0);
    }
};

/// The stream's inverse RMS from its 8 partial sums of squares, as stream_rinv takes it.
fn rinv(m: er.Mode, ssp: []const f32, eps: f64, r: usize, s: usize) E {
    var t: [NT]E = undefined;
    var sc: [NT]f64 = undefined;
    for (&t, 0..) |*x, j| x.* = E.of(ssp[(r * NT + j) * S + s]);
    return er.sum(m, &t, NT, &sc).scale(1.0 / @as(f64, K)).add(E.of(eps)).r32(1).rsqrtFrom(eps);
}

/// pf_hc_normed: bf16((h rinv(stream)) scale) per element of a row's 4 streams.
pub const HcNormed = struct {
    const Self = @This();
    const served = [_]c.Shape{ .{ .rows = 1, .n = W, .k = NT }, .{ .rows = 4, .n = W, .k = NT }, .{ .rows = 16, .n = W, .k = NT } };
    pub const parts = [_]u8{0};
    pub const gate: g.Gate = .shapes;
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    rows: usize = 0,
    hn: []u16 = &.{},
    ssp: []f32 = &.{},
    nw: []f32 = &.{},
    err: []f64 = &.{},
    eps: [1]f32 = .{1e-6},
    refs: [5]P.Ref = undefined,

    pub fn spec(_: u8, control: bool) c.Spec {
        const base = "metal flashnext 35b pf_hc_normed, 4 streams of 2048";
        return .{ .name = if (control) "control: " ++ base ++ ", hidden width 1792" else base, .accum = .f32, .depth = depth8, .out = .bf16, .served = &served, .sums = fp32_sums };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
        const text = try src.prompt(a);
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "D = 2048,", .to = "D = 1792,", .within = "pf_hc_normed(" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, "pf_hc_normed", edit) };
    }

    fn free(p: *Self) void {
        p.a.free(p.hn);
        p.a.free(p.ssp);
        p.a.free(p.nw);
        p.a.free(p.err);
        p.hn = &.{};
        p.ssp = &.{};
        p.nw = &.{};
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
        p.hn = try p.a.alloc(u16, p.rows * W);
        p.ssp = try p.a.alloc(f32, p.rows * NT * S);
        p.nw = try p.a.alloc(f32, W);
        p.err = try p.a.alloc(f64, p.count());
        var prng = P.rngOf(seed);
        const rng = prng.random();
        P.fillBf16(rng, p.hn, 4);
        for (p.ssp) |*x| x.* = 256 * (0.5 + 3 * rng.float(f32));
        for (p.nw) |*x| x.* = 0.5 + rng.float(f32);
        if (fill == .nonfinite) {
            p.hn[1 * W + 5] = P.nan16;
            p.hn[2 * W + 3000] = P.inf16;
            p.nw[77] = std.math.inf(f32);
            p.ssp[3 * NT * S + 2 * S + 1] = std.math.nan(f32);
        }
        p.refs[0] = try p.rig.input(P.bytesOf(p.hn));
        p.refs[1] = try p.rig.input(P.bytesOf(p.ssp));
        p.refs[2] = try p.rig.input(P.bytesOf(p.nw));
        p.refs[3] = try p.rig.input(P.bytesOf(&p.eps));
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
        for (0..p.rows) |r| for (0..S) |s| {
            const inv = rinv(m, p.ssp, p.eps[0], r, s);
            for (0..K) |d| {
                const at = r * W + s * K + d;
                const o = er.at(p.hn, at).mul(inv).r32(1).mul(E.of(p.nw[s * K + d])).r32(1).bf();
                out[at] = o.v;
                if (errs) |e| e[at] = o.e;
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

/// pf_hc_act: the down outputs divided by 4, then SiLU (the first 256) or twice the sigmoid (the 4 inject gates).
pub const HcAct = struct {
    const Self = @This();
    const served = [_]c.Shape{ .{ .rows = 1, .n = ND, .k = 1 }, .{ .rows = 4, .n = ND, .k = 1 }, .{ .rows = 16, .n = ND, .k = 1 } };
    pub const parts = [_]u8{0};
    pub const gate: g.Gate = .shapes;
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    rows: usize = 0,
    dn: []u16 = &.{},
    err: []f64 = &.{},
    nd: [1]i32 = .{ND},
    refs: [3]P.Ref = undefined,

    pub fn spec(_: u8, control: bool) c.Spec {
        const base = "metal flashnext 35b pf_hc_act, 256 activations and 4 inject gates";
        return .{ .name = if (control) "control: " ++ base ++ ", divided by 2" else base, .accum = .none, .depth = none, .out = .bf16, .served = &served };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
        const text = try src.prompt(a);
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "/ float(S)", .to = "* 0.5f", .within = "pf_hc_act(" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, "pf_hc_act", edit) };
    }

    pub fn deinit(p: *Self) void {
        p.a.free(p.dn);
        p.a.free(p.err);
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n != ND) return false;
        p.rig.reset();
        p.a.free(p.dn);
        p.a.free(p.err);
        p.rows = shape.rows;
        p.dn = try p.a.alloc(u16, p.rows * ND);
        p.err = try p.a.alloc(f64, p.count());
        var prng = P.rngOf(seed);
        const rng = prng.random();
        P.fillBf16(rng, p.dn, 6);
        if (fill == .nonfinite) {
            p.dn[1 * ND + 7] = P.nan16;
            p.dn[1 * ND + 258] = P.nan16;
            p.dn[2 * ND + 10] = P.inf16;
        }
        p.refs[0] = try p.rig.input(P.bytesOf(p.dn));
        p.refs[1] = try P.outOrScratch(&p.rig, p.rows * LOW * 2, true);
        p.refs[2] = try P.outOrScratch(&p.rig, p.rows * S * 2, true);
        return true;
    }

    pub fn run(p: *Self) !void {
        const r = p.refs;
        try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.val(&p.nd), P.buf(r[1]), P.buf(r[2]) }, .{ ND, p.rows, 1 }, .{ 256, 1, 1 });
    }

    pub fn count(p: *const Self) usize {
        return p.rows * ND;
    }

    pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
        for (0..p.rows) |r| for (0..ND) |cc| {
            const v4 = er.at(p.dn, r * ND + cc).scale(0.25);
            const at = if (cc < LOW) r * LOW + cc else p.rows * LOW + r * S + cc - LOW;
            const o = if (cc < LOW) v4.silu().bf() else v4.sig().bf().scale(2);
            want[at] = o.v;
            p.err[at] = o.e;
        };
        @memset(mag, 0);
    }

    pub fn bounds(p: *Self, _: []const f64, _: []const f64, allow: []f64) !void {
        @memcpy(allow, p.err);
    }
};

/// pf_hc_mix: the mean over the 4 streams of bf16(sigmoid(up) normed).
pub const HcMix = struct {
    const Self = @This();
    const served = [_]c.Shape{ .{ .rows = 1, .n = K, .k = S }, .{ .rows = 4, .n = K, .k = S }, .{ .rows = 16, .n = K, .k = S } };
    pub const parts = [_]u8{0};
    pub const gate: g.Gate = .shapes;
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    rows: usize = 0,
    up: []u16 = &.{},
    normed: []u16 = &.{},
    err: []f64 = &.{},
    refs: [3]P.Ref = undefined,

    pub fn spec(_: u8, control: bool) c.Spec {
        const base = "metal flashnext 35b pf_hc_mix, mean of 4 streams of 2048";
        return .{ .name = if (control) "control: " ++ base ++ ", hidden width 1792" else base, .accum = .f32, .depth = depth4, .out = .bf16, .served = &served, .sums = fp32_sums };
    }

    fn depth4(_: c.Shape) usize {
        return S;
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
        const text = try src.prompt(a);
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "D = 2048,", .to = "D = 1792,", .within = "pf_hc_mix(" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, "pf_hc_mix", edit) };
    }

    fn free(p: *Self) void {
        p.a.free(p.up);
        p.a.free(p.normed);
        p.a.free(p.err);
        p.up = &.{};
        p.normed = &.{};
        p.err = &.{};
    }

    pub fn deinit(p: *Self) void {
        p.free();
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16 or shape.n != K) return false;
        p.rig.reset();
        p.free();
        p.rows = shape.rows;
        p.up = try p.a.alloc(u16, p.rows * W);
        p.normed = try p.a.alloc(u16, p.rows * W);
        p.err = try p.a.alloc(f64, p.count());
        var prng = P.rngOf(seed);
        const rng = prng.random();
        P.fillBf16(rng, p.up, 4);
        P.fillBf16(rng, p.normed, 4);
        if (fill == .nonfinite) {
            p.up[1 * W + 5] = P.nan16;
            p.normed[2 * W + K + 9] = P.inf16;
        }
        p.refs[0] = try p.rig.input(P.bytesOf(p.up));
        p.refs[1] = try p.rig.input(P.bytesOf(p.normed));
        p.refs[2] = try p.rig.output(p.count() * 2);
        return true;
    }

    pub fn run(p: *Self) !void {
        const r = p.refs;
        try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]) }, .{ K, p.rows, 1 }, .{ 256, 1, 1 });
    }

    pub fn count(p: *const Self) usize {
        return p.rows * K;
    }

    fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) void {
        var t: [S]E = undefined;
        var sc: [S]f64 = undefined;
        for (0..p.rows) |r| for (0..K) |d| {
            for (&t, 0..) |*x, s| x.* = er.at(p.up, r * W + s * K + d).sig().bf().mul(er.at(p.normed, r * W + s * K + d)).r32(1).bf();
            const o = er.sum(m, &t, S, &sc).scale(0.25).bf();
            out[r * K + d] = o.v;
            if (errs) |e| e[r * K + d] = o.e;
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
