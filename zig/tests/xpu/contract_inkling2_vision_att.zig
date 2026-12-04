//! Inkling 2's XPU image tower under the contract: the rotary prep of q, k, v and the attention (scores, softmax.
const std = @import("std");
const k_ = @import("contract_inkling2_vision_case.zig");
const ops_k = @import("contract_inkling2_vision_ops.zig");
const Case = k_.Case;
const Ptr = k_.Ptr;
const c = k_.c;
const Xv = @import("inkling2_xpu").vision;

fn shp(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

fn nan16() u16 {
    return c.toBf16(std.math.nan(f32));
}

fn inf16() u16 {
    return c.toBf16(std.math.inf(f32));
}

fn fmax(a: f32, b: f32) f32 {
    if (std.math.isNan(a)) return b;
    if (std.math.isNan(b)) return a;
    return if (a > b) a else b;
}

/// `p` moved back `bytes`: an output a launch indexes from row q0 on, allocated from that row.
fn back(p: Ptr, bytes: usize) Ptr {
    return @ptrFromInt(@intFromPtr(p) -% bytes);
}

// ---- XPU-VIT-ROPE: shape = sequence rows, 0, 0 (width, heads and head dim come from the geometry) ----

const rope_mini = [_]c.Shape{ shp(97, 0, 0), shp(5, 0, 0), shp(1, 0, 0) };
const rope_tiny = [_]c.Shape{ shp(25, 0, 0), shp(7, 0, 0) };

pub const rope = struct {
    pub fn served(tiny: bool) []const c.Shape {
        return if (tiny) &rope_tiny else &rope_mini;
    }

    pub fn prepare(s: *Case) !bool {
        const S = s.shape.rows;
        const H = s.geo.hidden;
        const dim = s.geo.headDim();
        const rng = s.rand();
        const acc = try s.keep(f32, S * 3 * H);
        const bias = [3][]u16{ try s.keep(u16, H), try s.keep(u16, H), try s.keep(u16, H) };
        const cs = try s.keep(f32, S * dim);
        const sn = try s.keep(f32, S * dim);
        for (acc) |*v| v.* = @floatCast(2.0 * rng.floatNorm(f64));
        for (bias) |b| for (b) |*v| {
            v.* = Case.bits(0.5 * rng.floatNorm(f64));
        };
        for (0..S) |r| for (0..dim / 2) |p| {
            const ang: f32 = @floatCast(8.0 * rng.float(f64) - 4.0);
            const co: f32 = if (r == 0) 1 else @cos(ang);
            const si: f32 = if (r == 0) 0 else @sin(ang); // row 0 is the class row: (0, 0) turns by nothing
            cs[r * dim + 2 * p] = co;
            cs[r * dim + 2 * p + 1] = co;
            sn[r * dim + 2 * p] = si;
            sn[r * dim + 2 * p + 1] = si;
        };
        if (s.fill == .nonfinite) {
            acc[3] = std.math.nan(f32);
            acc[H + 5] = std.math.inf(f32);
            cs[dim + 1] = std.math.inf(f32);
        }
        try s.upload(0, acc);
        for (bias, 0..) |b, i| try s.upload(1 + i, b);
        try s.upload(4, cs);
        try s.upload(5, sn);
        for (0..3) |_| try s.output(.bf16, s.geo.heads * S * dim);
        return true;
    }

    fn go(s: *Case, dst: [4]Ptr, m: usize, r0: usize) !void {
        const H = s.geo.hidden;
        const acc = Xv.at(s.in[0], r0 * 3 * H * 4);
        try k_.V.qkv(&s.kern, s.stream(), acc, .{ s.in[1], s.in[2], s.in[3] }, s.in[4], s.in[5], .{ dst[0], dst[1], dst[2] }, @intCast(s.shape.rows), @intCast(m), @intCast(r0), s.geo);
    }

    pub fn launch(s: *Case, dst: [4]Ptr) !void {
        try go(s, dst, s.shape.rows, 0);
    }

    /// The rows in chunks of 3 from their own first row: a row's bits do not depend on the launch it is in.
    pub fn apart(s: *Case) !void {
        for (s.alt[0..3], s.len[0..3]) |p, l| try s.poison(p, l);
        var r0: usize = 0;
        while (r0 < s.shape.rows) : (r0 += 3) try go(s, s.alt, @min(3, s.shape.rows - r0), r0);
        try s.gatherAlt();
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const S = s.shape.rows;
        const H = s.geo.hidden;
        const dim = s.geo.headDim();
        const out = try s.rig.outputBytes();
        const acc = std.mem.bytesAsSlice(f32, s.host[0]);
        const bias = [3][]const u16{ std.mem.bytesAsSlice(u16, s.host[1]), std.mem.bytesAsSlice(u16, s.host[2]), std.mem.bytesAsSlice(u16, s.host[3]) };
        const cs = std.mem.bytesAsSlice(f32, s.host[4]);
        const sn = std.mem.bytesAsSlice(f32, s.host[5]);
        const want = try s.rig.a.alloc(f64, s.geo.heads * S * dim);
        defer s.rig.a.free(want);
        for (0..3) |which| {
            for (0..S) |r| for (0..H) |col| {
                const h = col / dim;
                const d = col % dim;
                const v = Case.bfr(acc[r * 3 * H + which * H + col] + Case.bf32(bias[which][col]));
                var o = v;
                if (which < 2) {
                    const e = d ^ 1;
                    const partner = Case.bfr(acc[r * 3 * H + which * H + h * dim + e] + Case.bf32(bias[which][h * dim + e]));
                    const sign: f32 = if (d & 1 == 1) 1.0 else -1.0;
                    o = v * cs[r * dim + d] + (sign * partner) * sn[r * dim + d];
                }
                want[(h * S + r) * dim + d] = Case.bf32(Case.toBf(o));
            };
            if (s.exact(out, which, want, "qkv")) |m| return m;
        }
        return null;
    }
};

// ---- XPU-VIT-ATT: shape = queries in the chunk, sequence rows, first query ----

const att_mini = [_]c.Shape{ shp(97, 97, 0), shp(25, 25, 0), shp(70, 321, 130), shp(5, 1025, 100), shp(1, 1, 0) };
const att_tiny = [_]c.Shape{ shp(25, 25, 0), shp(40, 97, 30), shp(3, 300, 50) };

pub const att = struct {
    pub fn served(tiny: bool) []const c.Shape {
        return if (tiny) &att_tiny else &att_mini;
    }

    pub fn prepare(s: *Case) !bool {
        const S = s.shape.n;
        const qn = s.shape.rows;
        const q0 = s.shape.k;
        if (qn == 0 or q0 + qn > S) return false;
        const dim = s.geo.headDim();
        const H = s.geo.hidden;
        const rng = s.rand();
        const n = s.geo.heads * S * dim;
        const q = try s.keep(u16, n);
        const k = try s.keep(u16, n);
        const v = try s.keep(u16, n);
        for (q) |*x| x.* = Case.bits(0.6 * rng.floatNorm(f64));
        for (k) |*x| x.* = Case.bits(0.6 * rng.floatNorm(f64));
        for (v) |*x| x.* = Case.bits(rng.floatNorm(f64));
        if (s.fill == .nonfinite) {
            q[q0 * dim + 3] = nan16();
            if (S > 2) k[2 * dim + 1] = inf16();
            if (S > 3) v[3 * dim + 5] = inf16();
        }
        try s.upload(0, q);
        try s.upload(1, k);
        try s.upload(2, v);
        s.in[3] = try s.rig.scratch(s.geo.heads * qn * S * 2);
        try s.output(.bf16, qn * H);
        return true;
    }

    fn go(s: *Case, dst: Ptr, qn: usize, q0: usize) !void {
        const H = s.geo.hidden;
        const base = s.shape.k;
        try k_.V.attend(&s.kern, s.stream(), s.in[0], s.in[1], s.in[2], s.in[3], back(dst, base * H * 2), @intCast(s.shape.n), @intCast(qn), @intCast(q0), s.geo);
    }

    pub fn launch(s: *Case, dst: [4]Ptr) !void {
        try go(s, dst[0], s.shape.rows, s.shape.k);
    }

    /// Each query alone: a row's bits do not depend on the queries beside it.
    pub fn apart(s: *Case) !void {
        try s.poison(s.alt[0], s.len[0]);
        for (0..s.shape.rows) |i| try go(s, s.alt[0], 1, s.shape.k + i);
        try s.gatherAlt();
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const S = s.shape.n;
        const qn = s.shape.rows;
        const q0 = s.shape.k;
        const heads = s.geo.heads;
        const dim = s.geo.headDim();
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const q = std.mem.bytesAsSlice(u16, s.host[0]);
        const k = std.mem.bytesAsSlice(u16, s.host[1]);
        const v = std.mem.bytesAsSlice(u16, s.host[2]);
        const scale = s.geo.scale();
        const sc = try a.alloc(f32, heads * qn * S);
        defer a.free(sc);
        const args = try a.alloc(f32, heads * qn * S);
        defer a.free(args);
        const mx = try a.alloc(f32, heads * qn);
        defer a.free(mx);
        for (0..heads) |h| for (0..qn) |i| {
            const row = sc[(h * qn + i) * S ..][0..S];
            var m: f32 = -std.math.inf(f32);
            for (row, 0..) |*o, j| {
                var acc: f32 = 0;
                for (0..dim) |d| acc = @mulAdd(f32, Case.bf32(q[(h * S + q0 + i) * dim + d]), Case.bf32(k[(h * S + j) * dim + d]), acc);
                o.* = Case.bf32(Case.toBf(Case.bfr(acc) * scale));
                m = fmax(m, o.*);
            }
            mx[h * qn + i] = m;
            for (row, args[(h * qn + i) * S ..][0..S]) |x, *o| o.* = x - m;
        };
        const e = try cardExp(s, args);
        defer a.free(e);
        const want = try a.alloc(f64, qn * s.geo.hidden);
        defer a.free(want);
        for (0..heads) |h| for (0..qn) |i| {
            const ex = e[(h * qn + i) * S ..][0..S];
            const inv = 1.0 / ops_k.rowSum(ex);
            const p = sc[(h * qn + i) * S ..][0..S];
            for (p, ex) |*o, x| o.* = Case.bf32(Case.toBf(x * inv));
            for (0..dim) |d| {
                var acc: f32 = 0;
                for (0..S) |j| acc = @mulAdd(f32, p[j], Case.bf32(v[(h * S + j) * dim + d]), acc);
                want[i * s.geo.hidden + h * dim + d] = Case.bf32(Case.toBf(acc));
            }
        };
        return s.exact(out, 0, want, "attention");
    }

    fn cardExp(s: *Case, in: []const f32) ![]f32 {
        const o = try s.rig.a.alloc(f32, in.len);
        try k_.probe.runIn(&s.rig, .vit_probe, .exp, in, o);
        return o;
    }
};
