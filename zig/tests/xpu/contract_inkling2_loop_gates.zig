//! Inkling 2's XPU loop under the contract: the gates' down projection and their output against host models.
const std = @import("std");
const core = @import("core");
const k_ = @import("contract_inkling2_loop_case.zig");
const Case = k_.Case;
const Ptr = k_.Ptr;
const L = k_.L;
const c = k_.c;
const Xl = @import("inkling2_xpu").loop;
const dpas = core.xe2_dpas;

const rank = Xl.rank;
/// Gates in the weights of a case: two layers of `per_layer`.
const total = 2 * Xl.per_layer;
/// ink2_gate_down: sub-groups, each with its own chain of 32-input steps dealt round to them.
const chains = 12;

/// A shape's k: gates, the first gate, and whether each gate has its own mixed rows (else one set for all).
const Code = struct { nz: u32, g0: u32, stacked: bool };
const codes = [_]Code{
    .{ .nz = 3, .g0 = 0, .stacked = false }, // a sliding layer's three gates on one mixed row set
    .{ .nz = 3, .g0 = 0, .stacked = true }, // a global layer's three gates on a row set each
    .{ .nz = 1, .g0 = 3, .stacked = false }, // the mlp gate
    .{ .nz = 2, .g0 = 5, .stacked = true }, // two gates of the second layer
};

fn shp(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

/// Mini's width and the tiny checkpoint's, rows from one to the prompt kernel's 33 and over, tile edges among them.
const mini = Xl.max_hidden; // Mini's width: the widest the kernels hold

const shapes = [_]c.Shape{
    shp(1, mini, 0), shp(8, mini, 1), shp(13, mini, 2), shp(33, mini, 3), shp(17, mini, 1), shp(40, mini, 0),
    shp(5, 256, 0),  shp(16, 256, 3), shp(17, 256, 1),  shp(9, 256, 2),   shp(34, 256, 0),
};

fn code(s: *const Case) Code {
    return codes[s.shape.k];
}

fn nanBf() u16 {
    return c.toBf16(std.math.nan(f32));
}

/// bf16 values: normal, with subnormals and zeros among them, or (stress) over a wide range of exponents.
pub fn fillBf(rng: std.Random, v: []u16, scale: f64, stress: bool) void {
    for (v) |*x| {
        var f = scale * rng.floatNorm(f64);
        if (stress) f *= std.math.pow(f64, 2, @floatFromInt(rng.intRangeAtMost(i32, -18, 18)));
        x.* = Case.bits(f);
        switch (rng.uintLessThan(u32, 40)) {
            0 => x.* = @intCast(1 + rng.uintLessThan(u32, 127)), // a subnormal
            1 => x.* = @intCast(0x8000 | (1 + rng.uintLessThan(u32, 127))),
            2 => x.* = if (rng.boolean()) 0 else 0x8000,
            else => {},
        }
    }
}

pub fn fillF32(rng: std.Random, v: []f32, scale: f64, stress: bool) void {
    for (v) |*x| {
        var f = scale * rng.floatNorm(f64);
        if (stress) f *= std.math.pow(f64, 2, @floatFromInt(rng.intRangeAtMost(i32, -18, 18)));
        x.* = @floatCast(f);
        if (rng.uintLessThan(u32, 50) == 0) x.* = if (rng.boolean()) 0 else -0.0;
    }
}

/// 1 / rms values: any positive number.
fn fillRinv(rng: std.Random, v: []f32, stress: bool) void {
    for (v) |*x| {
        x.* = @floatCast(0.7 + 0.6 * rng.float(f64));
        if (stress) x.* *= @floatCast(std.math.pow(f64, 2, @floatFromInt(rng.intRangeAtMost(i32, -10, 10))));
    }
}

fn wide(a: std.mem.Allocator, v: []const u16) ![]u32 {
    const w = try a.alloc(u32, v.len);
    for (v, w) |x, *o| o.* = x;
    return w;
}

pub const down = struct {
    pub fn served() []const c.Shape {
        return &shapes;
    }

    // host and device slots: 0 h, 1 rh, 2 m, 3 rm, 4 D; output 0: gout bf16 [nz][rows][rank]
    pub fn prepare(s: *Case) !bool {
        if (s.shape.k >= codes.len) return false;
        const cd = code(s);
        const R = s.shape.rows;
        const C = s.shape.n;
        const nh: usize = if (cd.stacked) cd.nz else 1;
        const np: usize = cd.g0 + cd.nz;
        const rng = s.rand();
        const stress = s.fill == .stress;
        const h = try s.keep(f32, nh * R * C);
        const rh = try s.keep(f32, nh * R);
        const m = try s.keep(f32, np * R * C);
        const rm = try s.keep(f32, np * R);
        const d = try s.keep(u16, total * rank * 2 * C);
        fillF32(rng, h, 1, stress);
        fillF32(rng, m, 1, stress);
        fillRinv(rng, rh, stress);
        fillRinv(rng, rm, stress);
        fillBf(rng, d, 1 / @sqrt(@as(f64, @floatFromInt(2 * C))), stress);
        if (s.fill == .nonfinite) {
            h[3] = std.math.nan(f32);
            m[cd.g0 * R * C + C - 1] = std.math.inf(f32);
            rm[cd.g0 * R + R - 1] = std.math.inf(f32);
            d[(cd.g0 * rank + 2) * 2 * C + 11] = c.toBf16(-std.math.inf(f32));
            d[(cd.g0 * rank + 5) * 2 * C + C + 3] = nanBf();
            if (R > 1) rh[1] = std.math.nan(f32);
        }
        try s.upload(0, h);
        try s.upload(1, rh);
        try s.upload(2, m);
        try s.upload(3, rm);
        try s.upload(4, d);
        try s.output(.bf16, cd.nz * R * rank);
        return true;
    }

    fn spec(s: *const Case, cd: Code, dst: Ptr) Xl.GateDown {
        const R: u32 = @intCast(s.shape.rows);
        return .{
            .rows = R,
            .gates = cd.nz,
            .g0 = cd.g0,
            .h = s.in[0],
            .h_stride = if (cd.stacked) @as(i64, R) * @as(i64, @intCast(s.shape.n)) else 0,
            .rh = s.in[1],
            .rh_stride = if (cd.stacked) R else 0,
            .m = s.in[2],
            .rm = s.in[3],
            .d = s.in[4],
            .gout = dst,
        };
    }

    pub fn launch(s: *Case, k: *const L.Kernels, dst: [3]Ptr, _: k_.Path) !void {
        try L.gateDown(k, s.stream(), spec(s, code(s), dst[0]));
    }

    pub fn other(_: *Case, _: [3]Ptr) !void {
        return error.NoOtherPath;
    }

    /// Each row on its own launch, its rows of h and m and its 1 / rms values as one-row buffers.
    pub fn apart(s: *Case) !void {
        const cd = code(s);
        const R = s.shape.rows;
        const C = s.shape.n;
        const a = s.rig.a;
        const nh: usize = if (cd.stacked) cd.nz else 1;
        const np: usize = cd.g0 + cd.nz;
        const h = std.mem.bytesAsSlice(f32, s.host[0]);
        const rh = std.mem.bytesAsSlice(f32, s.host[1]);
        const m = std.mem.bytesAsSlice(f32, s.host[2]);
        const rm = std.mem.bytesAsSlice(f32, s.host[3]);
        try s.cat.resize(a, cd.nz * R * rank * 2);
        @memset(s.cat.items, 0xff);
        const one = try s.rig.scratch(cd.nz * rank * 2);
        const h1 = try a.alloc(f32, nh * C);
        defer a.free(h1);
        const rh1 = try a.alloc(f32, nh);
        defer a.free(rh1);
        const m1 = try a.alloc(f32, np * C);
        defer a.free(m1);
        const rm1 = try a.alloc(f32, np);
        defer a.free(rm1);
        for (0..R) |r| {
            for (0..nh) |z| {
                @memcpy(h1[z * C ..][0..C], h[(z * R + r) * C ..][0..C]);
                rh1[z] = rh[z * R + r];
            }
            for (0..np) |z| {
                @memcpy(m1[z * C ..][0..C], m[(z * R + r) * C ..][0..C]);
                rm1[z] = rm[z * R + r];
            }
            var one_row = s.*; // the same weights, one row's inputs
            one_row.shape.rows = 1;
            one_row.in[0] = try s.rig.input(std.mem.sliceAsBytes(h1));
            one_row.in[1] = try s.rig.input(std.mem.sliceAsBytes(rh1));
            one_row.in[2] = try s.rig.input(std.mem.sliceAsBytes(m1));
            one_row.in[3] = try s.rig.input(std.mem.sliceAsBytes(rm1));
            try s.parasite(&s.kern);
            try L.gateDown(&s.kern, s.stream(), spec(&one_row, cd, one));
            const got = try s.rig.bytes(one, cd.nz * rank * 2);
            for (0..cd.nz) |z| @memcpy(s.cat.items[(z * R + r) * rank * 2 ..][0 .. rank * 2], got[z * rank * 2 ..][0 .. rank * 2]);
        }
    }

    /// One output: the card's DPAS chains of each sub-group's steps, from +0, the twelve added in order, bf16 by RNE.
    fn modeled(w: []const u32, x: []const u32) !u16 {
        var wa: [2 * Xl.max_hidden]u32 = undefined;
        var xa: [2 * Xl.max_hidden]u32 = undefined;
        var s: f32 = 0;
        for (0..chains) |sg| {
            var n: usize = 0;
            var k0 = sg * 32;
            while (k0 < w.len) : (k0 += chains * 32) {
                @memcpy(wa[n..][0..32], w[k0..][0..32]);
                @memcpy(xa[n..][0..32], x[k0..][0..32]);
                n += 32;
            }
            const part: f32 = if (n == 0) 0 else try dpas.dot(.bf16, wa[0..n], xa[0..n], 0.0);
            s = if (sg == 0) part else s + part;
        }
        return Case.toBf(s);
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const cd = code(s);
        const R = s.shape.rows;
        const C = s.shape.n;
        const K = 2 * C;
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const h = std.mem.bytesAsSlice(f32, s.host[0]);
        const rh = std.mem.bytesAsSlice(f32, s.host[1]);
        const m = std.mem.bytesAsSlice(f32, s.host[2]);
        const rm = std.mem.bytesAsSlice(f32, s.host[3]);
        const d32 = try wide(a, std.mem.bytesAsSlice(u16, s.host[4]));
        defer a.free(d32);
        const x = try a.alloc(u32, K);
        defer a.free(x);
        const want = try a.alloc(f64, cd.nz * R * rank);
        defer a.free(want);
        for (0..cd.nz) |z| for (0..R) |r| {
            const hz: usize = if (cd.stacked) z else 0;
            const gi = cd.g0 + z;
            for (0..C) |i| x[i] = Case.toBf(h[(hz * R + r) * C + i] * rh[hz * R + r]);
            for (0..C) |i| x[C + i] = Case.toBf(m[(gi * R + r) * C + i] * rm[gi * R + r]);
            for (0..rank) |j| want[(z * R + r) * rank + j] = Case.bf32(try modeled(d32[(gi * rank + j) * K ..][0..K], x));
        };
        return s.exact(out, 0, want, "gate down");
    }
};

pub const up = struct {
    pub fn served() []const c.Shape {
        return &shapes;
    }

    // host and device slots: 0 gin, 1 forget, 2 gain, 3 h, 4 m; output 0: out f32 [nz][rows][C]
    pub fn prepare(s: *Case) !bool {
        if (s.shape.k >= codes.len) return false;
        const cd = code(s);
        const R = s.shape.rows;
        const C = s.shape.n;
        const nh: usize = if (cd.stacked) cd.nz else 1;
        const np: usize = cd.g0 + cd.nz;
        const rng = s.rand();
        const stress = s.fill == .stress;
        const gin = try s.keep(u16, cd.nz * R * rank);
        const f = try s.keep(u16, total * C * rank);
        const gn = try s.keep(u16, total * C * rank);
        const h = try s.keep(f32, nh * R * C);
        const m = try s.keep(f32, np * R * C);
        fillBf(rng, gin, 1, stress);
        fillBf(rng, f, 0.125, stress);
        fillBf(rng, gn, 0.125, stress);
        fillF32(rng, h, 1, stress);
        fillF32(rng, m, 1, stress);
        if (s.fill == .nonfinite) {
            h[3] = std.math.nan(f32);
            m[cd.g0 * R * C + 1] = std.math.inf(f32);
            gin[(cd.nz * R - 1) * rank + 2] = c.toBf16(std.math.inf(f32));
            f[(cd.g0 * C + 4) * rank + 9] = c.toBf16(std.math.inf(f32));
            gn[(cd.g0 * C + 6) * rank + 40] = nanBf();
        }
        try s.upload(0, gin);
        try s.upload(1, f);
        try s.upload(2, gn);
        try s.upload(3, h);
        try s.upload(4, m);
        try s.output(.f32, cd.nz * R * C);
        return true;
    }

    fn spec(s: *const Case, cd: Code, dst: Ptr, path: k_.Path) Xl.GateUp {
        const R: u32 = @intCast(s.shape.rows);
        return .{
            .rows = R,
            .gates = cd.nz,
            .g0 = cd.g0,
            .gin = s.in[0],
            .forget = s.in[1],
            .gain = s.in[2],
            .h = s.in[3],
            .h_stride = if (cd.stacked) @as(i64, R) * @as(i64, @intCast(s.shape.n)) else 0,
            .m = s.in[4],
            .out = dst,
            .path = path,
        };
    }

    pub fn launch(s: *Case, k: *const L.Kernels, dst: [3]Ptr, path: k_.Path) !void {
        try L.gateUp(k, s.stream(), spec(s, code(s), dst[0], path));
    }

    /// The other kernel on the same rows: the prompt one where the product ran the decode one, and the reverse.
    pub fn other(s: *Case, dst: [3]Ptr) !void {
        const u = spec(s, code(s), dst[0], s.o.path);
        try L.gateUp(&s.kern, s.stream(), spec(s, code(s), dst[0], if (L.prompt(u)) .decode else .prompt));
    }

    /// Each row on its own launch of the same kernel, its gate inputs and rows as one-row buffers.
    pub fn apart(s: *Case) !void {
        const cd = code(s);
        const R = s.shape.rows;
        const C = s.shape.n;
        const a = s.rig.a;
        const nh: usize = if (cd.stacked) cd.nz else 1;
        const np: usize = cd.g0 + cd.nz;
        const gin = std.mem.bytesAsSlice(u16, s.host[0]);
        const h = std.mem.bytesAsSlice(f32, s.host[3]);
        const m = std.mem.bytesAsSlice(f32, s.host[4]);
        try s.cat.resize(a, cd.nz * R * C * 4);
        @memset(s.cat.items, 0xff);
        const one = try s.rig.scratch(cd.nz * C * 4);
        const g1 = try a.alloc(u16, cd.nz * rank);
        defer a.free(g1);
        const h1 = try a.alloc(f32, nh * C);
        defer a.free(h1);
        const m1 = try a.alloc(f32, np * C);
        defer a.free(m1);
        for (0..R) |r| {
            for (0..cd.nz) |z| @memcpy(g1[z * rank ..][0..rank], gin[(z * R + r) * rank ..][0..rank]);
            for (0..nh) |z| @memcpy(h1[z * C ..][0..C], h[(z * R + r) * C ..][0..C]);
            for (0..np) |z| @memcpy(m1[z * C ..][0..C], m[(z * R + r) * C ..][0..C]);
            var one_row = s.*;
            one_row.shape.rows = 1;
            one_row.in[0] = try s.rig.input(std.mem.sliceAsBytes(g1));
            one_row.in[3] = try s.rig.input(std.mem.sliceAsBytes(h1));
            one_row.in[4] = try s.rig.input(std.mem.sliceAsBytes(m1));
            try s.parasite(&s.kern);
            try L.gateUp(&s.kern, s.stream(), spec(&one_row, cd, one, s.o.path));
            const got = try s.rig.bytes(one, cd.nz * C * 4);
            for (0..cd.nz) |z| @memcpy(s.cat.items[(z * R + r) * C * 4 ..][0 .. C * 4], got[z * C * 4 ..][0 .. C * 4]);
        }
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const cd = code(s);
        const R = s.shape.rows;
        const C = s.shape.n;
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const gin = try wide(a, std.mem.bytesAsSlice(u16, s.host[0]));
        defer a.free(gin);
        const f = try wide(a, std.mem.bytesAsSlice(u16, s.host[1]));
        defer a.free(f);
        const gn = try wide(a, std.mem.bytesAsSlice(u16, s.host[2]));
        defer a.free(gn);
        const h = std.mem.bytesAsSlice(f32, s.host[3]);
        const m = std.mem.bytesAsSlice(f32, s.host[4]);
        const n = cd.nz * R * C;
        // the two sums of every output, then the card's tanh of each: the vector one on the prompt path
        const sums = try a.alloc(f32, 2 * n);
        defer a.free(sums);
        const th = try a.alloc(f32, 2 * n);
        defer a.free(th);
        for (0..cd.nz) |z| for (0..R) |r| for (0..C) |ch| {
            const gi = cd.g0 + z;
            const x = gin[(z * R + r) * rank ..][0..rank];
            const i = (z * R + r) * C + ch;
            sums[i] = try dpas.dot(.bf16, f[(gi * C + ch) * rank ..][0..rank], x, 0.0);
            sums[n + i] = try dpas.dot(.bf16, gn[(gi * C + ch) * rank ..][0..rank], x, 0.0);
        };
        const u = spec(s, cd, null, s.o.path);
        try s.card(if (L.prompt(u)) .tanh4 else .tanh, sums, th);
        const want = try a.alloc(f64, n);
        defer a.free(want);
        for (0..cd.nz) |z| for (0..R) |r| for (0..C) |ch| {
            const hz: usize = if (cd.stacked) z else 0;
            const i = (z * R + r) * C + ch;
            const hv = h[(hz * R + r) * C + ch];
            const mv = m[((cd.g0 + z) * R + r) * C + ch];
            want[i] = (1.0 - th[i]) * hv + th[n + i] * mv;
        };
        return s.exact(out, 0, want, "gate output");
    }
};
