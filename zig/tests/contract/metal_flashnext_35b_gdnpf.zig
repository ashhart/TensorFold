//! The 35B DeltaNet prompt chunk in three launches (pf_gdn_pre, pf_gdn_scan and its two row layouts, pf_gdn_post).
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const src = @import("metal_flashnext_35b_source.zig");
const P = @import("metal_flashnext_35b_probe.zig");
const er = @import("metal_flashnext_35b_err.zig");
const gdn = @import("metal_flashnext_35b_gdn.zig");
const c = contract.spec;
const g = contract.gates;
const E = er.E;
const NK = gdn.NK;
const NV = gdn.NV;
const DK = gdn.DK;
const DV = gdn.DV;
const C = gdn.C;
const PW = gdn.PW;

fn depth9(_: c.Shape) usize {
    return 9;
}

fn none(_: c.Shape) usize {
    return 0;
}

const lanes = [_]c.Shape{ .{ .rows = 1, .n = NV * DV, .k = 4 }, .{ .rows = 5, .n = NV * DV, .k = 4 }, .{ .rows = 16, .n = NV * DV, .k = 4 } };
const sums: c.Sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "a recurrence of 128-wide dots and bf16 steps: inside the derived bound, margins are not proved" };
var mk_zero: [4]i32 = .{ 0, 0, 0, 0 };

/// A chunk's conv, norms and gates: part 0 the fp32 q, k, v, gates and betas, part 1 the last row's conv window.
pub const Pre = struct {
    const Self = @This();
    pub const parts = [_]u8{ 0, 1 };
    pub const gate: g.Gate = .shapes;
    const names = [_][]const u8{ "metal flashnext 35b pf_gdn_pre, 32 value heads, q k v gates", "metal flashnext 35b pf_gdn_pre, 32 value heads, conv window" };
    const control_names = [_][]const u8{ "control: " ++ names[0] ++ ", 24 heads", "control: " ++ names[1] ++ ", 24 heads" };
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    part: u8,
    fix: gdn.Fix = .{},
    err: []f64 = &.{},
    rows_arg: [1]i32 = .{0},
    refs: [14]P.Ref = undefined,

    pub fn spec(part: u8, control: bool) c.Spec {
        return .{ .name = if (control) control_names[part] else names[part], .accum = if (part == 1) .none else .f32, .depth = if (part == 1) none else depth9, .out = if (part == 1) .bf16 else .f32, .served = &lanes, .sums = sums };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, part: u8, control: bool) !Self {
        const text = try src.prompt(a);
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "NV = 32,", .to = "NV = 24,", .within = "pf_gdn_pre(" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, "pf_gdn_pre", edit), .part = part };
    }

    pub fn deinit(p: *Self) void {
        p.fix.free(p.a);
        p.a.free(p.err);
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16) return false;
        p.rig.reset();
        p.fix.free(p.a);
        p.a.free(p.err);
        p.rows_arg[0] = @intCast(shape.rows);
        p.fix = try gdn.Fix.make(p.a, shape.rows, fill, seed);
        const f = p.fix;
        const r = shape.rows;
        p.err = try p.a.alloc(f64, p.count());
        const ins = [_][]const u8{ P.bytesOf(f.p), P.bytesOf(f.cs), P.bytesOf(f.cw), P.bytesOf(f.alog), P.bytesOf(f.dt) };
        for (ins, 0..) |bytes, i| p.refs[i] = try p.rig.input(bytes);
        const widths = [_]usize{ r * NK * DK, r * NK * DK, r * NV * DV, r * NV, r * NV };
        for (widths, 0..) |n, i| p.refs[6 + i] = try P.outOrScratch(&p.rig, n * 4, p.part == 0);
        p.refs[11] = try P.outOrScratch(&p.rig, 3 * C * 2, p.part == 1);
        p.refs[13] = try p.rig.scratch(4 * 3 * C * 2);
        return true;
    }

    pub fn run(p: *Self) !void {
        const r = p.refs;
        try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]), P.buf(r[3]), P.buf(r[4]), P.val(&p.rows_arg), P.buf(r[6]), P.buf(r[7]), P.buf(r[8]), P.buf(r[9]), P.buf(r[10]), P.buf(r[11]), P.val(&mk_zero), P.buf(r[13]) }, .{ (2 * NK + NV) * 128, p.fix.rows, 1 }, .{ 128, 1, 1 });
    }

    pub fn count(p: *const Self) usize {
        const r = p.fix.rows;
        return if (p.part == 1) 3 * C else r * (2 * NK * DK + NV * DV + 2 * NV);
    }

    fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) void {
        const f = p.fix;
        const r_n = f.rows;
        if (p.part == 1) {
            if (errs) |e| @memset(e, 0);
            for (0..3) |j| for (0..C) |ch| {
                out[j * C + ch] = f.window(r_n - 1, j, ch);
            };
            return;
        }
        var x: [DK]E = undefined;
        for (0..r_n) |r| {
            for (0..2 * NK + NV) |grp| {
                if (grp >= 2 * NK) {
                    const hv = grp - 2 * NK;
                    for (0..DV) |d| {
                        const v = f.act(m, r, 2 * NK * DK + hv * DV + d);
                        const at = r_n * 2 * NK * DK + (r * NV + hv) * DV + d;
                        out[at] = v.v;
                        if (errs) |e| e[at] = v.e;
                    }
                    const gb = f.gates(r, hv);
                    const base = r_n * (2 * NK * DK + NV * DV);
                    out[base + r * NV + hv] = gb[0].v;
                    out[base + r_n * NV + r * NV + hv] = gb[1].v;
                    if (errs) |e| {
                        e[base + r * NV + hv] = gb[0].e;
                        e[base + r_n * NV + r * NV + hv] = gb[1].e;
                    }
                    continue;
                }
                const isq = grp < NK;
                const hk = if (isq) grp else grp - NK;
                for (&x, 0..) |*v, d| v.* = f.act(m, r, grp * DK + d);
                const inv = gdn.Fix.scaleOf(m, &x, isq);
                for (x, 0..) |v, d| {
                    const o = v.mul(inv).r32(1);
                    const at = (if (isq) 0 else r_n * NK * DK) + (r * NK + hk) * DK + d;
                    out[at] = o.v;
                    if (errs) |e| e[at] = o.e;
                }
            }
        }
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

pub const Scan = enum { rows32, rows4, rows8 };

/// The recurrence over a chunk's rows: part 0 the bf16-valued outputs, part 1 the final state.
pub fn Recurrence(comptime kind: Scan) type {
    const fun = switch (kind) {
        .rows32 => "pf_gdn_scan",
        .rows4 => "pf_gdn_scan4",
        .rows8 => "pf_gdn_scan8",
    };
    const names = [_][]const u8{ "metal flashnext 35b " ++ fun ++ ", 32 value heads, outputs", "metal flashnext 35b " ++ fun ++ ", 32 value heads, final state" };
    const control_names = [_][]const u8{ "control: " ++ names[0] ++ ", 24 heads", "control: " ++ names[1] ++ ", 24 heads" };
    return struct {
        const Self = @This();
        pub const parts = [_]u8{ 0, 1 };
        pub const gate: g.Gate = .shapes;
        a: std.mem.Allocator,
        rig: P.Rig,
        pipe: mtl.Pipeline,
        part: u8,
        rows: usize = 0,
        q: []f32 = &.{},
        k: []f32 = &.{},
        v: []f32 = &.{},
        gate_: []f32 = &.{},
        beta: []f32 = &.{},
        sin: []f32 = &.{},
        err: []f64 = &.{},
        rows_arg: [1]i32 = .{0},
        refs: [11]P.Ref = undefined,

        pub fn spec(part: u8, control: bool) c.Spec {
            return .{ .name = if (control) control_names[part] else names[part], .accum = .f32, .depth = depth9, .out = .f32, .store = if (part == 0) .bf16 else null, .served = if (part == 1) lanes[0..2] else &lanes, .sums = sums };
        }

        pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, part: u8, control: bool) !Self {
            const text = try src.prompt(a);
            defer a.free(text);
            const edit: ?P.Edit = if (control) .{ .from = "NV = 32,", .to = "NV = 24,", .within = fun ++ "(" } else null;
            return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, fun, edit), .part = part };
        }

        fn free(p: *Self) void {
            for ([_]*[]f32{ &p.q, &p.k, &p.v, &p.gate_, &p.beta, &p.sin }) |x| {
                p.a.free(x.*);
                x.* = &.{};
            }
            p.a.free(p.err);
            p.err = &.{};
        }

        pub fn deinit(p: *Self) void {
            p.free();
            p.rig.deinit();
            p.pipe.deinit();
        }

        pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.rows > 16) return false;
            p.rig.reset();
            p.free();
            p.rows = shape.rows;
            p.rows_arg[0] = @intCast(p.rows);
            const r = p.rows;
            p.q = try p.a.alloc(f32, r * NK * DK);
            p.k = try p.a.alloc(f32, r * NK * DK);
            p.v = try p.a.alloc(f32, r * NV * DV);
            p.gate_ = try p.a.alloc(f32, r * NV);
            p.beta = try p.a.alloc(f32, r * NV);
            p.sin = try p.a.alloc(f32, NV * DV * DK);
            p.err = try p.a.alloc(f64, p.count());
            var prng = P.rngOf(seed);
            const rng = prng.random();
            P.fillF32(rng, p.q, 0.15);
            P.fillF32(rng, p.k, 0.15);
            P.fillF32(rng, p.v, 1);
            for (p.gate_) |*x| x.* = 0.5 + 0.5 * rng.float(f32);
            for (p.beta) |*x| x.* = rng.float(f32);
            P.fillF32(rng, p.sin, 0.5);
            if (fill == .nonfinite) {
                p.v[1 * NV * DV + 5 * DV + 3] = std.math.nan(f32);
                p.sin[9 * DV * DK + 17 * DK + 40] = std.math.nan(f32);
            }
            const ins = [_][]const u8{ P.bytesOf(p.q), P.bytesOf(p.k), P.bytesOf(p.v), P.bytesOf(p.gate_), P.bytesOf(p.beta), P.bytesOf(p.sin) };
            for (ins, 0..) |bytes, i| p.refs[i] = try p.rig.input(bytes);
            p.refs[7] = try P.outOrScratch(&p.rig, r * NV * DV * 4, p.part == 0);
            p.refs[8] = try P.outOrScratch(&p.rig, NV * DV * DK * 4, p.part == 1);
            p.refs[10] = try p.rig.scratch(4 * NV * DV * DK * 4);
            return true;
        }

        pub fn run(p: *Self) !void {
            const r = p.refs;
            const grid: [3]usize = switch (kind) {
                .rows32 => .{ NV * 4 * 1024, 1, 1 },
                .rows4 => .{ NV * 4 * 256, 1, 1 },
                .rows8 => .{ NV * 2 * 256, 1, 1 },
            };
            try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]), P.buf(r[3]), P.buf(r[4]), P.buf(r[5]), P.val(&p.rows_arg), P.buf(r[7]), P.buf(r[8]), P.val(&mk_zero), P.buf(r[10]) }, grid, .{ if (kind == .rows32) 1024 else 256, 1, 1 });
        }

        pub fn count(p: *const Self) usize {
            return if (p.part == 0) p.rows * NV * DV else NV * DV * DK;
        }

        fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) !void {
            const state = try p.a.alloc(E, DV * DK);
            defer p.a.free(state);
            var q: [DK]E = undefined;
            var k: [DK]E = undefined;
            var v: [DV]E = undefined;
            var ys: [DV]E = undefined;
            for (0..NV) |hv| {
                const hk = hv / (NV / NK);
                for (state, 0..) |*s, i| s.* = E.of(p.sin[hv * DV * DK + i]);
                for (0..p.rows) |r| {
                    for (0..DK) |d| {
                        q[d] = E.of(p.q[(r * NK + hk) * DK + d]);
                        k[d] = E.of(p.k[(r * NK + hk) * DK + d]);
                        v[d] = E.of(p.v[(r * NV + hv) * DV + d]);
                    }
                    gdn.recur(m, state, &q, &k, &v, E.of(p.gate_[r * NV + hv]), E.of(p.beta[r * NV + hv]), &ys);
                    if (p.part != 0) continue;
                    for (ys, 0..) |y, d| {
                        out[(r * NV + hv) * DV + d] = y.v;
                        if (errs) |e| e[(r * NV + hv) * DV + d] = y.e;
                    }
                }
                if (p.part == 1) for (state, 0..) |s, i| {
                    out[hv * DV * DK + i] = s.v;
                    if (errs) |e| e[hv * DV * DK + i] = s.e;
                };
            }
        }

        pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
            try p.compute(.{}, want, p.err);
            @memset(mag, 0);
        }

        pub fn bounds(p: *Self, _: []const f64, _: []const f64, allow: []f64) !void {
            @memcpy(allow, p.err);
        }

        pub fn simulate(p: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
            try p.compute(.{ .acc = acc, .order = order }, out, null);
        }
    };
}

/// The gated RMS norm of a chunk's outputs, a (head, row) group each.
pub const Post = struct {
    const Self = @This();
    pub const parts = [_]u8{0};
    pub const gate: g.Gate = .shapes;
    a: std.mem.Allocator,
    rig: P.Rig,
    pipe: mtl.Pipeline,
    rows: usize = 0,
    ys: []f32 = &.{},
    p: []u16 = &.{},
    nw: []u16 = &.{},
    err: []f64 = &.{},
    eps: [1]f32 = .{1e-6},
    refs: [5]P.Ref = undefined,

    pub fn spec(_: u8, control: bool) c.Spec {
        const base = "metal flashnext 35b pf_gdn_post, 32 value heads";
        return .{ .name = if (control) "control: " ++ base ++ ", 24 heads" else base, .accum = .f32, .depth = depth9, .out = .bf16, .served = &lanes, .sums = sums };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, _: u8, control: bool) !Self {
        const text = try src.prompt(a);
        defer a.free(text);
        const edit: ?P.Edit = if (control) .{ .from = "NV = 32,", .to = "NV = 24,", .within = "pf_gdn_post(" } else null;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, "pf_gdn_post", edit) };
    }

    pub fn deinit(p: *Self) void {
        p.a.free(p.ys);
        p.a.free(p.p);
        p.a.free(p.nw);
        p.a.free(p.err);
        p.rig.deinit();
        p.pipe.deinit();
    }

    pub fn prepare(p: *Self, shape: c.Shape, fill: P.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 16) return false;
        p.rig.reset();
        p.a.free(p.ys);
        p.a.free(p.p);
        p.a.free(p.nw);
        p.a.free(p.err);
        p.rows = shape.rows;
        p.ys = try p.a.alloc(f32, p.rows * NV * DV);
        p.p = try p.a.alloc(u16, p.rows * PW);
        p.nw = try p.a.alloc(u16, DV);
        p.err = try p.a.alloc(f64, p.count());
        var prng = P.rngOf(seed);
        const rng = prng.random();
        for (p.ys) |*y| y.* = @floatCast(er.bf16((rng.float(f32) * 2 - 1) * 3));
        P.fillBf16(rng, p.p, 2);
        for (p.nw) |*x| x.* = c.toBf16(0.5 + rng.float(f32));
        if (fill == .nonfinite) {
            p.ys[1 * NV * DV + 5 * DV + 3] = std.math.nan(f32);
            p.p[2 * PW + C + 7 * DV + 9] = P.nan16;
        }
        p.refs[0] = try p.rig.input(P.bytesOf(p.ys));
        p.refs[1] = try p.rig.input(P.bytesOf(p.p));
        p.refs[2] = try p.rig.input(P.bytesOf(p.nw));
        p.refs[3] = try p.rig.input(P.bytesOf(&p.eps));
        p.refs[4] = try p.rig.output(p.count() * 2);
        return true;
    }

    pub fn run(p: *Self) !void {
        const r = p.refs;
        try P.launch(&p.rig, p.pipe, &.{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]), P.buf(r[3]), P.buf(r[4]) }, .{ NV * 128, p.rows, 1 }, .{ 128, 1, 1 });
    }

    pub fn count(p: *const Self) usize {
        return p.rows * NV * DV;
    }

    fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) void {
        var ys: [DV]E = undefined;
        for (0..p.rows) |r| for (0..NV) |hv| {
            for (&ys, 0..) |*y, d| y.* = E.of(p.ys[(r * NV + hv) * DV + d]);
            const red = gdn.redOf(m, &ys);
            for (ys, 0..) |y, d| {
                const o = gdn.outOf(y, red, p.nw[d], p.p[r * PW + C + hv * DV + d]);
                out[(r * NV + hv) * DV + d] = o.v;
                if (errs) |e| e[(r * NV + hv) * DV + d] = o.e;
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
