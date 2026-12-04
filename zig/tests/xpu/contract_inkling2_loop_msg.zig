//! Inkling 2's XPU loop under the contract: the cross-pass message against its host model, bit for bit.
const std = @import("std");
const k_ = @import("contract_inkling2_loop_case.zig");
const gates_k = @import("contract_inkling2_loop_gates.zig");
const Case = k_.Case;
const Ptr = k_.Ptr;
const L = k_.L;
const c = k_.c;
const Xl = @import("inkling2_xpu").loop;

const eps: f32 = 1e-6;

/// A shape's k: stored blocks (the states are those and the last pass), layers, and the first layer.
pub fn code(blocks: usize, layers: usize, l0: usize) usize {
    return blocks | (layers << 4) | (l0 << 8);
}

fn shp(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const mini = Xl.max_hidden; // Mini's width: the widest the kernels hold

const shapes = [_]c.Shape{
    shp(1, mini, code(0, 12, 0)), shp(8, mini, code(1, 3, 9)), shp(13, mini, code(8, 2, 5)), shp(5, mini, code(3, 1, 11)),
    shp(40, mini, code(2, 1, 3)), shp(5, 256, code(4, 12, 0)), shp(17, 256, code(8, 3, 2)),  shp(9, 256, code(0, 2, 1)),
};

const Dims = struct { blocks: usize, layers: usize, l0: usize };

fn dims(s: *const Case) Dims {
    const k = s.shape.k;
    return .{ .blocks = k & 15, .layers = (k >> 4) & 15, .l0 = k >> 8 };
}

/// A work-group's sum of `x * y` (or `x * x`): items chain in order, sub-groups reduce, partials add in order.
fn groupSum(x: []const f32, y: ?[]const f32) f32 {
    var total: f32 = 0;
    for (0..16) |sg| {
        var lanes: [16]f32 = undefined;
        for (&lanes, 0..) |*l, lane| {
            var a: f32 = 0;
            var col = sg * 16 + lane;
            while (col < x.len) : (col += 256) a += x[col] * (if (y) |q| q[col] else x[col]);
            l.* = a;
        }
        total += Case.reduce16(lanes);
    }
    return total;
}

pub const msg = struct {
    pub fn served() []const c.Shape {
        return &shapes;
    }

    // host and device slots: 0 blocks, 1 last, 2 qa, 3 qb; outputs: 0 messages f32 [layers * 4][rows][C], 1 their 1/rms
    pub fn prepare(s: *Case) !bool {
        const d = dims(s);
        const R = s.shape.rows;
        const C = s.shape.n;
        if (d.blocks + 1 > Xl.max_states or d.layers == 0) return false;
        const rng = s.rand();
        const stress = s.fill == .stress;
        const blocks = try s.keep(u16, @max(d.blocks, 1) * R * C);
        const last = try s.keep(u16, R * C);
        const qa = try s.keep(f32, 2 * (d.l0 + d.layers) * C);
        const qb = try s.keep(f32, 2 * (d.l0 + d.layers) * C);
        gates_k.fillBf(rng, blocks, 1, stress);
        gates_k.fillBf(rng, last, 1, stress);
        gates_k.fillF32(rng, qa, 0.5, stress);
        gates_k.fillF32(rng, qb, 0.5, stress);
        if (s.fill == .nonfinite) {
            last[3] = c.toBf16(std.math.nan(f32));
            if (d.blocks > 0) blocks[(if (R > 1) C else 0) + 2] = c.toBf16(std.math.inf(f32));
            qa[2 * d.l0 * C + 7] = std.math.inf(f32);
            if (R > 2) last[2 * C + 1] = c.toBf16(-std.math.inf(f32));
        }
        try s.upload(0, blocks);
        try s.upload(1, last);
        try s.upload(2, qa);
        try s.upload(3, qb);
        try s.output(.f32, d.layers * 4 * R * C);
        try s.output(.f32, d.layers * 4 * R);
        return true;
    }

    fn spec(s: *const Case, d: Dims, dst: [3]Ptr) Xl.Message {
        return .{
            .rows = @intCast(s.shape.rows),
            .layers = @intCast(d.layers),
            .l0 = @intCast(d.l0),
            .blocks = @intCast(d.blocks),
            .states = s.in[0],
            .last = s.in[1],
            .qa = s.in[2],
            .qb = s.in[3],
            .out = dst[0],
            .rinv = dst[1],
        };
    }

    pub fn launch(s: *Case, k: *const L.Kernels, dst: [3]Ptr, _: k_.Path) !void {
        try L.message(k, s.stream(), spec(s, dims(s), dst));
    }

    /// Each layer on its own launch: its four messages and 1 / rms values land where the whole call's do.
    pub fn other(s: *Case, dst: [3]Ptr) !void {
        const d = dims(s);
        const R = s.shape.rows;
        const C = s.shape.n;
        for (0..d.layers) |i| {
            var one = d;
            one.layers = 1;
            one.l0 = d.l0 + i;
            try L.message(&s.kern, s.stream(), spec(s, one, .{ Xl.at(dst[0], i * 4 * R * C * 4), Xl.at(dst[1], i * 4 * R * 4), null }));
        }
    }

    /// Each row on its own launch, its states as one-row buffers.
    pub fn apart(s: *Case) !void {
        const d = dims(s);
        const R = s.shape.rows;
        const C = s.shape.n;
        const a = s.rig.a;
        const blocks = std.mem.bytesAsSlice(u16, s.host[0]);
        const last = std.mem.bytesAsSlice(u16, s.host[1]);
        const nm = d.layers * 4;
        const rinv_at = nm * R * C * 4;
        try s.cat.resize(a, rinv_at + nm * R * 4);
        @memset(s.cat.items, 0xff);
        const out1 = try s.rig.scratch(nm * C * 4);
        const rinv1 = try s.rig.scratch(nm * 4);
        const b1 = try a.alloc(u16, @max(d.blocks, 1) * C);
        defer a.free(b1);
        for (0..R) |r| {
            for (0..d.blocks) |j| @memcpy(b1[j * C ..][0..C], blocks[(j * R + r) * C ..][0..C]);
            var one_row = s.*;
            one_row.shape.rows = 1;
            one_row.in[0] = try s.rig.input(std.mem.sliceAsBytes(b1));
            one_row.in[1] = try s.rig.input(std.mem.sliceAsBytes(last[r * C ..][0..C]));
            try s.parasite(&s.kern);
            try L.message(&s.kern, s.stream(), spec(&one_row, d, .{ out1, rinv1, null }));
            const got = try s.rig.bytes(out1, nm * C * 4);
            for (0..nm) |o| @memcpy(s.cat.items[(o * R + r) * C * 4 ..][0 .. C * 4], got[o * C * 4 ..][0 .. C * 4]);
            const gi = try s.rig.bytes(rinv1, nm * 4);
            for (0..nm) |o| @memcpy(s.cat.items[rinv_at + (o * R + r) * 4 ..][0..4], gi[o * 4 ..][0..4]);
        }
    }

    fn state(s: *const Case, d: Dims, r: usize, j: usize, i: usize) f32 {
        const blocks = std.mem.bytesAsSlice(u16, s.host[0]);
        const last = std.mem.bytesAsSlice(u16, s.host[1]);
        const R = s.shape.rows;
        const C = s.shape.n;
        return Case.bf32(if (j < d.blocks) blocks[(j * R + r) * C + i] else last[r * C + i]);
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const d = dims(s);
        const R = s.shape.rows;
        const C = s.shape.n;
        const n = d.blocks + 1;
        const nm = d.layers * 4;
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const qa = std.mem.bytesAsSlice(f32, s.host[2]);
        const qb = std.mem.bytesAsSlice(f32, s.host[3]);
        const fc: f32 = @floatFromInt(C);
        const xs = try a.alloc(f32, n * C); // one row's states, each as the kernels read it
        defer a.free(xs);
        const xr = try a.alloc(f32, C);
        defer a.free(xr);
        var rs_c: [1]f32 = undefined;
        try s.card(.rsqrt, &.{fc}, &rs_c); // the score's rsqrt(C), the card's
        // phase one: each state's norm, one rsqrt of the card's an argument
        const arg = try a.alloc(f32, R * n);
        defer a.free(arg);
        const rr = try a.alloc(f32, R * n);
        defer a.free(rr);
        for (0..R) |r| for (0..n) |j| {
            for (xs[0..C], 0..) |*v, i| v.* = state(s, d, r, j, i);
            arg[r * n + j] = groupSum(xs[0..C], null) / fc + eps;
        };
        try s.card(.rsqrt, arg, rr);
        // phase two: the scores of each message, and the exp of each score less the largest
        const ea = try a.alloc(f32, R * nm * n);
        defer a.free(ea);
        const ex = try a.alloc(f32, R * nm * n);
        defer a.free(ex);
        for (0..R) |r| for (0..nm) |o| {
            const qp = query(qa, qb, d.l0 + o / 4, o % 4, C);
            var sc: [Xl.max_states]f32 = undefined;
            var mx: f32 = -std.math.inf(f32);
            for (0..n) |j| {
                for (xs[0..C], 0..) |*v, i| v.* = state(s, d, r, j, i);
                sc[j] = groupSum(xs[0..C], qp) * rr[r * n + j] * rs_c[0];
                mx = @max(mx, sc[j]);
            }
            for (0..n) |j| ea[(r * nm + o) * n + j] = sc[j] - mx;
        };
        try s.card(.exp, ea, ex);
        // phase three: the weights, the messages in state order, and the norm of each
        const want = try a.alloc(f64, nm * R * C);
        defer a.free(want);
        const rarg = try a.alloc(f32, nm * R);
        defer a.free(rarg);
        const rinv = try a.alloc(f32, nm * R);
        defer a.free(rinv);
        for (0..R) |r| for (0..nm) |o| {
            var t: f32 = 0;
            for (ex[(r * nm + o) * n ..][0..n]) |e| t += e;
            var w: [Xl.max_states]f32 = undefined;
            for (0..n) |j| w[j] = ex[(r * nm + o) * n + j] / t;
            for (0..C) |i| {
                var x: f32 = 0;
                for (0..n) |j| x += w[j] * (state(s, d, r, j, i) * rr[r * n + j]);
                xr[i] = x;
                want[(o * R + r) * C + i] = x;
            }
            rarg[o * R + r] = groupSum(xr, null) / fc + eps;
        };
        try s.card(.rsqrt, rarg, rinv);
        if (s.exact(out, 0, want, "message")) |why| return why;
        const wr = try a.alloc(f64, nm * R);
        defer a.free(wr);
        for (wr, rinv) |*w, v| w.* = v;
        return s.exact(out, 1, wr, "1 / rms");
    }

    /// The checkpoint's rows of a message kind: qa holds query and mlp, qb key and value, a pair a layer.
    fn query(qa: []const f32, qb: []const f32, layer: usize, q: usize, C: usize) []const f32 {
        return switch (q) {
            0 => qa[2 * layer * C ..][0..C],
            1 => qb[2 * layer * C ..][0..C],
            2 => qb[(2 * layer + 1) * C ..][0..C],
            else => qa[(2 * layer + 1) * C ..][0..C],
        };
    }
};
