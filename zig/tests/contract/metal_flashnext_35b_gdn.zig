//! The 35B DeltaNet decode kernels (q4_gdn_step and fz_gdn at NV=32): conv, norms, gates, state.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const src = @import("metal_flashnext_35b_source.zig");
const P = @import("metal_flashnext_35b_probe.zig");
const er = @import("metal_flashnext_35b_err.zig");
const c = contract.spec;
const g = contract.gates;
const E = er.E;

pub const NK = 16;
pub const NV = 32;
pub const DK = 128;
pub const DV = 128;
pub const C = 2 * NK * DK + NV * DV;
pub const PW = C + NV * DV + 2 * NV;
const eps: f64 = @as(f32, 1e-6);

/// One row's update of a head's state ([DV][DK], in place) by q, k, v, gate and beta; ys are bf16.
pub fn recur(m: er.Mode, state: []E, q: []const E, k: []const E, v: []const E, gate: E, beta: E, ys: []E) void {
    var t: [DK]E = undefined;
    var sc: [DK]f64 = undefined;
    for (0..DV) |dv| {
        const row = state[dv * DK ..][0..DK];
        for (row, k, &t) |*s, kk, *x| {
            s.* = s.mul(gate).r32(1);
            x.* = s.mul(kk).r32(1);
        }
        const delta = v[dv].sub(er.sum(m, &t, 9, &sc)).mul(beta).r32(2);
        for (row, k, q, &t) |*s, kk, qq, *x| {
            s.* = s.add(kk.mul(delta).r32(1)).r32(1);
            x.* = s.mul(qq).r32(1);
        }
        ys[dv] = er.sum(m, &t, 9, &sc).bf();
    }
}

/// The gated RMS norm's scale over a head's bf16 outputs.
pub fn redOf(m: er.Mode, ys: []const E) E {
    var t: [DV]E = undefined;
    var sc: [DV]f64 = undefined;
    for (ys, &t) |y, *x| x.* = y.mul(y);
    return er.sum(m, &t, 9, &sc).scale(1.0 / @as(f64, DV)).add(E.of(eps)).r32(1).rsqrtFrom(eps);
}

/// mx.fast.rms_norm's bf16(w bf16(y red)) times sigmoid(z), rounded to bf16.
pub fn outOf(y: E, red: E, nw: u16, z: u16) E {
    return E.bits(nw).mul(y.mul(red).r32(1).bf()).bf().mul(E.bits(z).sig()).r32(1).bf();
}

/// The window's host inputs: P rows [qkv | z | b | a], the conv state, conv taps, A_log, dt bias, norm weight, state.
pub const Fix = struct {
    rows: usize = 0,
    p: []u16 = &.{},
    cs: []u16 = &.{},
    cw: []u16 = &.{},
    alog: []u16 = &.{},
    dt: []u16 = &.{},
    nw: []u16 = &.{},
    sin: []f32 = &.{},

    pub fn make(a: std.mem.Allocator, rows: usize, fill: P.Fill, seed: u64) !Fix {
        var f: Fix = .{ .rows = rows };
        f.p = try a.alloc(u16, rows * PW);
        f.cs = try a.alloc(u16, 3 * C);
        f.cw = try a.alloc(u16, C * 4);
        f.alog = try a.alloc(u16, NV);
        f.dt = try a.alloc(u16, NV);
        f.nw = try a.alloc(u16, DV);
        f.sin = try a.alloc(f32, NV * DV * DK);
        var prng = P.rngOf(seed);
        const rng = prng.random();
        P.fillBf16(rng, f.p, 2);
        P.fillBf16(rng, f.cs, 2);
        P.fillBf16(rng, f.cw, 1);
        P.fillBf16(rng, f.alog, 1);
        P.fillBf16(rng, f.dt, 1);
        for (f.nw) |*x| x.* = c.toBf16(0.5 + rng.float(f32));
        P.fillF32(rng, f.sin, 0.5);
        if (fill == .nonfinite) {
            // NaN into head 5's v channel at the conv's first rows, its z at row 1 (head 7), an infinite beta input
            f.cs[1 * C + 2 * NK * DK + 5 * DV + 3] = P.nan16;
            f.p[1 * PW + C + 7 * DV + 9] = P.nan16;
            f.p[2 * PW + C + NV * DV + 3] = P.inf16;
            // and into the last row's conv input, which the chunk's last window carries
            f.p[(rows - 1) * PW + 100] = P.nan16;
        }
        return f;
    }

    pub fn free(f: *Fix, a: std.mem.Allocator) void {
        for ([_]*[]u16{ &f.p, &f.cs, &f.cw, &f.alog, &f.dt, &f.nw }) |x| a.free(x.*);
        a.free(f.sin);
        f.* = .{};
    }

    /// The conv input of channel `ch` at row `r`, tap `tap`: the conv state's rows, then the window's.
    fn tap(f: Fix, r: usize, j: usize, ch: usize) E {
        const at = r + j;
        return if (at < 3) er.at(f.cs, at * C + ch) else er.at(f.p, (at - 3) * PW + ch);
    }

    pub fn act(f: Fix, m: er.Mode, r: usize, ch: usize) E {
        var t: [4]E = undefined;
        var sc: [4]f64 = undefined;
        for (&t, 0..) |*x, j| x.* = er.at(f.cw, ch * 4 + j).mul(f.tap(r, j, ch));
        return er.sum(m, &t, 4, &sc).silu().bf();
    }

    /// An L2 norm's scale over a head's 128 activations: rsqrt(sum + 1e-6), q also times 128^-1/2.
    pub fn scaleOf(m: er.Mode, x: []const E, isq: bool) E {
        var t: [DK]E = undefined;
        var sc: [DK]f64 = undefined;
        for (x, &t) |v, *o| o.* = v.mul(v);
        const inv = er.sum(m, &t, 9, &sc).add(E.of(1e-6)).r32(1).rsqrtFrom(1e-6);
        return if (isq) inv.mul(E{ .v = 1.0 / @sqrt(@as(f64, DK)), .e = 4 * 0x1p-23 / @sqrt(@as(f64, DK)) }).r32(1) else inv;
    }

    pub fn gates(f: Fix, r: usize, hv: usize) [2]E {
        const b = er.at(f.p, r * PW + C + NV * DV + hv);
        const a = er.at(f.p, r * PW + C + NV * DV + NV + hv);
        const decay = er.at(f.alog, hv).exp().r32(1).mul(a.add(er.at(f.dt, hv)).r32(1).softplus()).r32(1).neg().exp();
        return .{ decay, b.sig().bf() };
    }

    /// Value head `hv` over every row from its stored state: the head's outputs (part 0) or each row's state (part 1).
    pub fn head(f: Fix, m: er.Mode, hv: usize, state: []E, part: u8, out: []f64, errs: ?[]f64) void {
        const hk = hv / (NV / NK);
        for (state, 0..) |*s, i| s.* = E.of(f.sin[hv * DV * DK + i]);
        var q: [DK]E = undefined;
        var k: [DK]E = undefined;
        var v: [DV]E = undefined;
        var ys: [DV]E = undefined;
        for (0..f.rows) |r| {
            for (0..DK) |j| {
                q[j] = f.act(m, r, hk * DK + j);
                k[j] = f.act(m, r, NK * DK + hk * DK + j);
                v[j] = f.act(m, r, 2 * NK * DK + hv * DV + j);
            }
            const iq = scaleOf(m, &q, true);
            const ik = scaleOf(m, &k, false);
            for (&q, &k) |*x, *y| {
                x.* = x.mul(iq).r32(1);
                y.* = y.mul(ik).r32(1);
            }
            const gb = f.gates(r, hv);
            recur(m, state, &q, &k, &v, gb[0], gb[1], &ys);
            if (part == 1) {
                for (state, 0..) |s, i| {
                    const at = (r * NV + hv) * DV * DK + i;
                    out[at] = s.v;
                    if (errs) |e| e[at] = s.e;
                }
            } else {
                const red = redOf(m, &ys);
                for (0..DV) |d| {
                    const o = outOf(ys[d], red, f.nw[d], f.p[r * PW + C + hv * DV + d]);
                    out[(r * NV + hv) * DV + d] = o.v;
                    if (errs) |e| e[(r * NV + hv) * DV + d] = o.e;
                }
            }
        }
    }

    /// Row `r`'s conv window after it, tap `j` of channel `ch`: an exact copy.
    pub fn window(f: Fix, r: usize, j: usize, ch: usize) f64 {
        return f.tap(r + 1, j, ch).v;
    }
};

pub const Kind = enum { step, fz };

fn none(_: c.Shape) usize {
    return 0;
}

fn depth9(_: c.Shape) usize {
    return 9;
}

/// A window step on 35B, outputs apart: part 0 gated outputs, 1 every row's state, 2 conv windows.
pub fn Step(comptime kind: Kind) type {
    const base = if (kind == .step) "metal flashnext 35b q4_gdn_step, 32 value heads" else "metal flashnext 35b fz_gdn, 32 value heads";
    const tags = [_][]const u8{ ", outputs", ", every row's state", ", conv windows" };
    const names = [_][]const u8{ base ++ tags[0], base ++ tags[1], base ++ tags[2] };
    const control_names = [_][]const u8{ "control: " ++ names[0] ++ ", 24 heads", "control: " ++ names[1] ++ ", 24 heads", "control: " ++ names[2] ++ ", 24 heads" };
    const lanes = [_]c.Shape{ .{ .rows = 1, .n = NV * DV, .k = 4 }, .{ .rows = 5, .n = NV * DV, .k = 4 }, .{ .rows = 16, .n = NV * DV, .k = 4 } };
    return struct {
        const Self = @This();
        pub const parts = [_]u8{ 0, 1, 2 };
        pub const gate: g.Gate = .shapes;
        a: std.mem.Allocator,
        rig: P.Rig,
        pipe: mtl.Pipeline,
        part: u8,
        control: bool,
        fix: Fix = .{},
        err: []f64 = &.{},
        eps: [1]f32 = .{1e-6},
        rows_arg: [1]i32 = .{0},
        h0: [1]u32 = .{0},
        refs: [12]P.Ref = undefined,

        pub fn spec(part: u8, control: bool) c.Spec {
            return .{
                .name = if (control) control_names[part] else names[part],
                .accum = if (part == 2) .none else .f32,
                .depth = if (part == 2) none else depth9,
                .out = if (part == 1) .f32 else .bf16,
                .served = if (part == 1) lanes[0..2] else &lanes,
                .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "a recurrence of 128-wide dots and bf16 steps: inside the derived bound, margins are not proved" },
            };
        }

        pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, part: u8, control: bool) !Self {
            const text = if (kind == .step) try src.role(a, "q4_gdn_step_af87f500308a9afb.metal") else try src.gdn(a);
            defer a.free(text);
            const name = if (kind == .step) try src.kernelName(text) else "fz_gdn";
            const edit: ?P.Edit = if (!control) null else if (kind == .step) .{ .from = "constexpr int NV = 32;", .to = "constexpr int NV = 24;" } else .{ .from = "GDN_NV = 32,", .to = "GDN_NV = 24," };
            return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try P.pipeline(a, device, text, name, edit), .part = part, .control = control };
        }

        fn free(p: *Self) void {
            p.fix.free(p.a);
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
            p.rows_arg[0] = @intCast(shape.rows);
            p.fix = try Fix.make(p.a, shape.rows, fill, seed);
            p.err = try p.a.alloc(f64, p.count());
            const f = p.fix;
            const ins = [_][]const u8{ P.bytesOf(f.p), P.bytesOf(f.cs), P.bytesOf(f.sin), P.bytesOf(f.cw), P.bytesOf(f.alog), P.bytesOf(f.dt), P.bytesOf(f.nw) };
            for (ins, 0..) |bytes, i| p.refs[i] = try p.rig.input(bytes);
            p.refs[9] = try P.outOrScratch(&p.rig, shape.rows * NV * DV * 2, p.part == 0);
            p.refs[10] = try P.outOrScratch(&p.rig, shape.rows * 3 * C * 2, p.part == 2);
            p.refs[11] = try P.outOrScratch(&p.rig, shape.rows * NV * DV * DK * 4, p.part == 1);
            return true;
        }

        pub fn run(p: *Self) !void {
            const r = p.refs;
            var args: [13]P.Arg = .{ P.buf(r[0]), P.buf(r[1]), P.buf(r[2]), P.buf(r[3]), P.buf(r[4]), P.buf(r[5]), P.buf(r[6]), P.val(&p.eps), P.val(&p.rows_arg), P.buf(r[9]), P.buf(r[10]), P.buf(r[11]), P.val(&p.h0) };
            const geo = if (kind == .step) src.grid("q4_gdn_step_af87f500308a9afb.metal", false, p.fix.rows) else [2][3]usize{ .{ NV * 1024, 1, 1 }, .{ 1024, 1, 1 } };
            try P.launch(&p.rig, p.pipe, args[0..if (kind == .step) 12 else 13], geo[0], geo[1]);
        }

        pub fn count(p: *const Self) usize {
            return switch (p.part) {
                0 => p.fix.rows * NV * DV,
                1 => p.fix.rows * NV * DV * DK,
                else => p.fix.rows * 3 * C,
            };
        }

        fn compute(p: *const Self, m: er.Mode, out: []f64, errs: ?[]f64) !void {
            if (p.part == 2) {
                if (errs) |e| @memset(e, 0);
                for (0..p.fix.rows) |r| for (0..3) |j| for (0..C) |ch| {
                    out[(r * 3 + j) * C + ch] = p.fix.window(r, j, ch);
                };
                return;
            }
            const state = try p.a.alloc(E, DV * DK);
            defer p.a.free(state);
            for (0..NV) |hv| p.fix.head(m, hv, state, p.part, out, errs);
        }

        pub fn reference(p: *Self, want: []f64, mag: []f64) !void {
            try p.compute(.{}, want, p.err);
            @memset(mag, 0);
        }

        pub fn bounds(p: *Self, want: []const f64, _: []const f64, allow: []f64) !void {
            @memcpy(allow, p.err);
            for (allow, 0..) |l, i| if (!std.math.isFinite(l) or l < 0) {
                std.debug.print("BAD allow[{d}] = {e} want {e} rows {d} part {d}\n", .{ i, l, want[i], p.fix.rows, p.part });
                break;
            };
        }

        pub fn simulate(p: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
            try p.compute(.{ .acc = acc, .order = order }, out, null);
        }
    };
}
