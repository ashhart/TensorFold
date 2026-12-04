//! Inkling 2's XPU DSpark kernels under the contract: the tap mix, the residual norm and the block's embedding.
const std = @import("std");
const k_ = @import("contract_inkling2_dspark_case.zig");
const Case = k_.Case;
const Ptr = k_.Ptr;
const D = k_.D;
const c = k_.c;
const Xd = @import("inkling2_xpu").dspark;

const C = 2304;
const per = 9; // columns of a row a work-item holds
const eps: f32 = 1e-6;

fn shp(rows: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = C, .k = k };
}

/// The norms of a batch of rows: sums of squares as a work-group adds them, then the card's rsqrt of mean + eps.
fn invOf(s: *Case, v: []const f32, rows: usize, inv: []f32) !void {
    const arg = try s.rig.a.alloc(f32, rows);
    defer s.rig.a.free(arg);
    var items: [256]f32 = undefined;
    const fc: f32 = @floatFromInt(C);
    for (0..rows) |r| {
        for (&items, 0..) |*it, l| {
            var a: f32 = 0;
            for (0..per) |i| a += v[r * C + l + 256 * i] * v[r * C + l + 256 * i];
            it.* = a;
        }
        arg[r] = k_.wgSum(&items) / fc + eps;
    }
    try s.card(.rsqrt, arg, inv);
}

pub const mix = struct {
    const shapes = [_]c.Shape{ shp(1, 0), shp(2, 1), shp(5, 0), shp(8, 1), shp(32, 0), shp(13, 1) };

    pub fn served() []const c.Shape {
        return &shapes;
    }

    // slots: 0 taps bf16 [4][stride][C], 1 alpha f32 [4], 2 w bf16 [C]; output 0 bf16 [rows][C]; k pads the stride
    fn stride(s: *const Case) usize {
        return s.shape.rows + 3 * s.shape.k;
    }

    pub fn prepare(s: *Case) !bool {
        const R = s.shape.rows;
        const rng = s.rand();
        const stress = s.fill == .stress;
        const taps = try s.keep(u16, 4 * stride(s) * C);
        const alpha = try s.keep(f32, 4);
        const w = try s.keep(u16, C);
        k_.fillBf(rng, taps, 1, stress);
        k_.fillBf(rng, w, 1, stress);
        var z: f32 = 0;
        for (alpha) |*a| {
            a.* = Case.bf32(Case.toBf(@floatCast(0.1 + rng.float(f64))));
            z += a.*;
        }
        for (alpha) |*a| a.* = Case.bf32(Case.toBf(a.* / z));
        if (s.fill == .nonfinite) {
            taps[5] = Case.toBf(std.math.nan(f32));
            taps[(stride(s) + R - 1) * C + 7] = Case.toBf(std.math.inf(f32));
            w[3] = Case.toBf(-std.math.inf(f32));
        }
        try s.upload(0, taps);
        try s.upload(1, alpha);
        try s.upload(2, w);
        try s.output(.bf16, R * C);
        return true;
    }

    pub fn launch(s: *Case, k: *const D.Kernels, dst: [5]Ptr) !void {
        try D.mix(k, s.stream(), .{ .rows = @intCast(s.shape.rows), .taps = s.in[0], .tap_stride = @intCast(stride(s)), .alpha = s.in[1], .w = s.in[2], .out = dst[0] });
    }

    pub fn apart(s: *Case) !void {
        const R = s.shape.rows;
        s.cat.clearRetainingCapacity();
        const one = try s.rig.scratch(C * 2);
        for (0..R) |r| {
            try s.parasite(&s.kern);
            try D.mix(&s.kern, s.stream(), .{ .rows = 1, .taps = Xd.at(s.in[0], r * C * 2), .tap_stride = @intCast(stride(s)), .alpha = s.in[1], .w = s.in[2], .out = one });
            try s.cat.appendSlice(s.rig.a, try s.rig.bytes(one, C * 2));
        }
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const R = s.shape.rows;
        const taps = std.mem.bytesAsSlice(u16, s.host[0]);
        const alpha = std.mem.bytesAsSlice(f32, s.host[1]);
        const w = std.mem.bytesAsSlice(u16, s.host[2]);
        const a = s.rig.a;
        const m = try a.alloc(f32, R * C);
        defer a.free(m);
        for (0..R) |r| for (0..C) |i| {
            var v = Case.bf32(taps[r * C + i]) * alpha[0];
            for (1..4) |t| v += Case.bf32(taps[(t * stride(s) + r) * C + i]) * alpha[t];
            m[r * C + i] = v;
        };
        const inv = try a.alloc(f32, R);
        defer a.free(inv);
        try invOf(s, m, R, inv);
        const want = try a.alloc(f64, R * C);
        defer a.free(want);
        for (0..R) |r| for (0..C) |i| {
            want[r * C + i] = Case.bf(Case.toBf(m[r * C + i] * inv[r] * Case.bf32(w[i])));
        };
        return s.exact(try s.rig.outputBytes(), 0, want, "mix");
    }
};

pub const addnorm = struct {
    const shapes = [_]c.Shape{ shp(1, 1), shp(8, 1), shp(8, 0), shp(3, 0), shp(32, 1), shp(5, 1) };

    pub fn served() []const c.Shape {
        return &shapes;
    }

    // slots: 0 x bf16 [rows][C], 1 w bf16 [C]; outputs: 0 resid bf16 (updated in place), 1 a bf16; k: 1 adds x to resid
    pub fn prepare(s: *Case) !bool {
        const R = s.shape.rows;
        const rng = s.rand();
        const stress = s.fill == .stress;
        const x = try s.keep(u16, R * C);
        const r0 = try s.keep(u16, R * C);
        const w = try s.keep(u16, C);
        k_.fillBf(rng, x, 1, stress);
        k_.fillBf(rng, r0, 1, stress);
        k_.fillBf(rng, w, 1, stress);
        if (s.fill == .nonfinite) {
            x[9] = Case.toBf(std.math.nan(f32));
            r0[C + 4] = Case.toBf(std.math.inf(f32));
            if (R > 2) x[2 * C + 1] = Case.toBf(std.math.inf(f32));
        }
        try s.upload(0, x);
        try s.upload(1, w);
        try s.inplace(u16, r0);
        try s.output(.bf16, R * C);
        return true;
    }

    pub fn launch(s: *Case, k: *const D.Kernels, dst: [5]Ptr) !void {
        try D.addnorm(k, s.stream(), .{ .rows = @intCast(s.shape.rows), .x = s.in[0], .resid = dst[0], .w = s.in[1], .out = dst[1], .add = s.shape.k == 1 });
    }

    pub fn apart(s: *Case) !void {
        const R = s.shape.rows;
        s.cat.clearRetainingCapacity();
        const r1 = try s.rig.scratch(C * 2);
        const a1 = try s.rig.scratch(C * 2);
        var resid: std.ArrayList(u8) = .empty;
        defer resid.deinit(s.rig.a);
        var norm: std.ArrayList(u8) = .empty;
        defer norm.deinit(s.rig.a);
        for (0..R) |r| {
            try s.rig.put(r1, s.init_bytes[0][r * C * 2 ..][0 .. C * 2]);
            try s.parasite(&s.kern);
            try D.addnorm(&s.kern, s.stream(), .{ .rows = 1, .x = Xd.at(s.in[0], r * C * 2), .resid = r1, .w = s.in[1], .out = a1, .add = s.shape.k == 1 });
            try resid.appendSlice(s.rig.a, try s.rig.bytes(r1, C * 2));
            try norm.appendSlice(s.rig.a, try s.rig.bytes(a1, C * 2));
        }
        try s.cat.appendSlice(s.rig.a, resid.items);
        try s.cat.appendSlice(s.rig.a, norm.items);
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const R = s.shape.rows;
        const x = std.mem.bytesAsSlice(u16, s.host[0]);
        const r0 = std.mem.bytesAsSlice(u16, s.host[1]);
        const w = std.mem.bytesAsSlice(u16, s.host[2]);
        const a = s.rig.a;
        const b = try a.alloc(u16, R * C);
        defer a.free(b);
        const v = try a.alloc(f32, R * C);
        defer a.free(v);
        for (b, v, 0..) |*o, *f, i| {
            o.* = if (s.shape.k == 1) Case.toBf(Case.bf32(x[i]) + Case.bf32(r0[i])) else x[i];
            f.* = Case.bf32(o.*);
        }
        const inv = try a.alloc(f32, R);
        defer a.free(inv);
        try invOf(s, v, R, inv);
        const want = try a.alloc(f64, R * C);
        defer a.free(want);
        for (0..R * C) |i| want[i] = Case.bf(b[i]);
        const out = try s.rig.outputBytes();
        if (s.exact(out, 0, want, "resid")) |e| return e;
        for (0..R) |r| for (0..C) |i| {
            want[r * C + i] = Case.bf(Case.toBf(v[r * C + i] * inv[r] * Case.bf32(w[i])));
        };
        return s.exact(out, 1, want, "norm");
    }
};

pub const embed = struct {
    const table_rows = 40;
    const shapes = [_]c.Shape{ shp(8, 0), shp(8, 7), shp(8, 39) };

    pub fn served() []const c.Shape {
        return &shapes;
    }

    // slots: 0 token i32 [1], 1 table bf16 [40][C], 2 norm weight, 3 mask embedding; output 0 bf16 [8][C]; k: the token
    pub fn prepare(s: *Case) !bool {
        const rng = s.rand();
        const stress = s.fill == .stress;
        const tok = try s.keep(i32, 1);
        const table = try s.keep(u16, table_rows * C);
        const nw = try s.keep(u16, C);
        const mask = try s.keep(u16, C);
        tok[0] = @intCast(s.shape.k);
        k_.fillBf(rng, table, 1, stress);
        k_.fillBf(rng, nw, 1, stress);
        k_.fillBf(rng, mask, 1, stress);
        if (s.fill == .nonfinite) {
            table[s.shape.k * C + 11] = Case.toBf(std.math.nan(f32));
            mask[5] = Case.toBf(std.math.inf(f32));
        }
        try s.upload(0, tok);
        try s.upload(1, table);
        try s.upload(2, nw);
        try s.upload(3, mask);
        try s.output(.bf16, 8 * C);
        return true;
    }

    pub fn launch(s: *Case, k: *const D.Kernels, dst: [5]Ptr) !void {
        try D.embed(k, s.stream(), .{ .tok = s.in[0], .table = s.in[1], .norm = s.in[2], .mask = s.in[3], .out = dst[0] });
    }

    pub fn apart(_: *Case) !void {
        return error.NotServed;
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const a = s.rig.a;
        const table = std.mem.bytesAsSlice(u16, s.host[1]);
        const nw = std.mem.bytesAsSlice(u16, s.host[2]);
        const mask = std.mem.bytesAsSlice(u16, s.host[3]);
        const e = table[s.shape.k * C ..][0..C];
        const v = try a.alloc(f32, C);
        defer a.free(v);
        for (v, e) |*f, h| f.* = Case.bf32(h);
        var inv: [1]f32 = undefined;
        try invOf(s, v, 1, &inv);
        const want = try a.alloc(f64, 8 * C);
        defer a.free(want);
        for (0..C) |i| want[i] = Case.bf(Case.toBf(Case.bf32(nw[i]) * (v[i] * inv[0])));
        for (1..8) |r| for (0..C) |i| {
            want[r * C + i] = Case.bf(mask[i]);
        };
        return s.exact(try s.rig.outputBytes(), 0, want, "embed");
    }
};
