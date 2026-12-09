//! Inkling 2's block attention-residual mix under the contract: tf_ink2_mix_rows against float64, tf_ink2_mix its twin.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_inkling2_ops_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Iv = ref.Iv;
const Sums = ref.Sums;
const ops = ref.ops;
const small_hidden = ref.hidden;
const mini_hidden = 2304;
/// The widest row tf_ink2_mix_reg takes (ops.mix_reg_width); one column block wider goes to tf_ink2_mix.
const reg_widest = ops.mix_reg_width;

/// The mixes: attention's (q, k, v queries), the MLP's (fp32 residual), layer 0's, a message role's (fp32, no query).
pub const Form = enum { attn, mlp, first, message };

/// The served kernel, or the control: tf_ink2_mix_rows told one completed block fewer than its rows hold.
pub const Fault = enum { none, short };

fn nq(f: Form) usize {
    return if (f == .attn) 3 else 1;
}

/// A thread's columns 512 apart, then the block's two shuffle stages.
fn depth(s: c.Shape) usize {
    return ref.blockDepth(s.n, 512);
}

/// 9..16 rows x 2..9 sources x Mini's and the widest register width: 128 calls, each its own seed.
const probe_shapes = blk: {
    var out: [128]c.Shape = undefined;
    for (0..8) |r| for (0..8) |k| for (0..2) |w| {
        out[(r * 8 + k) * 2 + w] = .{ .rows = 9 + r, .n = if (w == 0) mini_hidden else reg_widest, .k = 2 + k };
    };
    break :blk out;
};

pub const probe_name = "inkling2 ops tf_ink2_mix_reg attention, 128 seeded decode calls (bf16 order probe)";
/// The probe's call 6 (9x2304, 4 blocks): its inputs flip a bf16 output when the per-thread column order reverses.
fn witnessSeed() u64 {
    return std.hash.Wyhash.hash(0x6b63, probe_name) + 6; // gates.runAll's seed for the probe, plus the call's index
}
const witness_shape = [_]c.Shape{.{ .rows = 9, .n = mini_hidden, .k = 5 }};

/// Exhaustive spec label per mix Form so adding a Form variant cannot out-of-bounds index a name table.
fn mixName(f: Form, narrow: bool, reg: bool) []const u8 {
    if (reg) return switch (f) {
        .attn => "inkling2 ops tf_ink2_mix_reg attention (3 queries, bf16 stream)",
        .mlp => "inkling2 ops tf_ink2_mix_reg MLP (1 query, fp32 residual)",
        .first => "inkling2 ops tf_ink2_mix_reg layer 0 (no query)",
        .message => "inkling2 ops tf_ink2_mix_reg message role (fp32 state, no query)",
    };
    return if (narrow) switch (f) {
        .attn => "inkling2 ops tf_ink2_mix attention (3 queries, bf16 stream)",
        .mlp => "inkling2 ops tf_ink2_mix MLP (1 query, fp32 residual)",
        .first => "inkling2 ops tf_ink2_mix layer 0 (no query)",
        .message => "inkling2 ops tf_ink2_mix message role (fp32 state, no query)",
    } else switch (f) {
        .attn => "inkling2 ops tf_ink2_mix_rows attention (3 queries, bf16 stream)",
        .mlp => "inkling2 ops tf_ink2_mix_rows MLP (1 query, fp32 residual)",
        .first => "inkling2 ops tf_ink2_mix_rows layer 0 (no query)",
        .message => "inkling2 ops tf_ink2_mix_rows message role (fp32 state, no query)",
    };
}

/// Rows x hidden x blocks (completed blocks + the partial): mix_rows takes calls of more than 16 rows, mix the rest.
pub fn mixSpec(f: Form, narrow: bool, reg: bool, fault: Fault, probe: bool, witness: bool) c.Spec {
    const wide = &[_]c.Shape{ .{ .rows = 17, .n = small_hidden, .k = 9 }, .{ .rows = 64, .n = small_hidden, .k = 5 }, .{ .rows = 2048, .n = small_hidden, .k = 9 }, .{ .rows = 128, .n = small_hidden, .k = 1 }, .{ .rows = 32, .n = small_hidden, .k = 2 }, .{ .rows = 17, .n = mini_hidden, .k = 5 }, .{ .rows = 64, .n = mini_hidden, .k = 3 }, .{ .rows = 2048, .n = mini_hidden, .k = 5 }, .{ .rows = 128, .n = mini_hidden, .k = 1 }, .{ .rows = 32, .n = mini_hidden, .k = 2 } };
    const decode = &[_]c.Shape{ .{ .rows = 1, .n = small_hidden, .k = 9 }, .{ .rows = 16, .n = small_hidden, .k = 9 }, .{ .rows = 8, .n = small_hidden, .k = 5 }, .{ .rows = 2, .n = small_hidden, .k = 1 }, .{ .rows = 4, .n = small_hidden, .k = 2 }, .{ .rows = 1, .n = mini_hidden, .k = 5 }, .{ .rows = 16, .n = mini_hidden, .k = 5 }, .{ .rows = 8, .n = mini_hidden, .k = 3 }, .{ .rows = 2, .n = mini_hidden, .k = 1 }, .{ .rows = 4, .n = mini_hidden, .k = 2 } };
    const one = &[_]c.Shape{ .{ .rows = 17, .n = small_hidden, .k = 1 }, .{ .rows = 2048, .n = small_hidden, .k = 1 }, .{ .rows = 64, .n = small_hidden, .k = 1 }, .{ .rows = 17, .n = mini_hidden, .k = 1 }, .{ .rows = 2048, .n = mini_hidden, .k = 1 }, .{ .rows = 64, .n = mini_hidden, .k = 1 } };
    const one_decode = &[_]c.Shape{ .{ .rows = 1, .n = small_hidden, .k = 1 }, .{ .rows = 16, .n = small_hidden, .k = 1 }, .{ .rows = 5, .n = small_hidden, .k = 1 }, .{ .rows = 1, .n = mini_hidden, .k = 1 }, .{ .rows = 16, .n = mini_hidden, .k = 1 }, .{ .rows = 5, .n = mini_hidden, .k = 1 } };
    // tf_ink2_mix_reg: Mini's decode rows (at most ink.ops.mix_reg_width columns), up to 8 completed blocks
    const reg_decode = &[_]c.Shape{ .{ .rows = 1, .n = mini_hidden, .k = 9 }, .{ .rows = 4, .n = mini_hidden, .k = 5 }, .{ .rows = 16, .n = mini_hidden, .k = 9 }, .{ .rows = 8, .n = mini_hidden, .k = 3 }, .{ .rows = 2, .n = mini_hidden, .k = 1 }, .{ .rows = 1, .n = mini_hidden, .k = 2 }, .{ .rows = 3, .n = reg_widest, .k = 9 }, .{ .rows = 1, .n = reg_widest, .k = 1 } };
    const reg_one = &[_]c.Shape{ .{ .rows = 1, .n = mini_hidden, .k = 1 }, .{ .rows = 16, .n = mini_hidden, .k = 1 }, .{ .rows = 5, .n = mini_hidden, .k = 1 }, .{ .rows = 2, .n = reg_widest, .k = 1 } };
    var s: c.Spec = .{
        .name = mixName(f, narrow, reg),
        .accum = .f32,
        .depth = depth,
        .out = .bf16,
        .served = if (f == .first) (if (narrow) one_decode else one) else if (narrow) decode else wide,
    };
    if (reg) s.served = if (f == .first) reg_one else reg_decode;
    if (probe) {
        s.name = probe_name;
        s.served = &probe_shapes;
    }
    if (witness) {
        s.name = "inkling2 ops tf_ink2_mix_reg attention, the order probe's call 6 pinned (9x2304x5)";
        s.served = &witness_shape;
    }
    if (narrow or reg) s.replaces = "tf_ink2_mix_rows";
    if (fault == .short) {
        s.name = if (reg) "control: inkling2 ops tf_ink2_mix_reg MLP told one completed block fewer" else "control: inkling2 ops tf_ink2_mix_rows MLP told one completed block fewer";
        s.served = if (reg) reg_decode[0..2] else wide[0..2];
    }
    return s;
}

/// One mix launch: blocks and partial uploaded, nq outputs of [rows][hidden].
pub const Mix = struct {
    kern: *const ops.Kernels,
    form: Form,
    narrow: bool = false,
    /// tf_ink2_mix_reg (Mini's decode width), against tf_ink2_mix_rows' bytes like the narrow mix
    reg: bool = false,
    /// Many seeded calls: an order change flips about one bf16 output in 10^6 (a reversed RMS sum: 25 of 200 calls)
    probe: bool = false,
    /// The probe's red call under a reversed order, its inputs pinned (witnessSeed) whatever the sweep becomes
    witness: bool = false,
    fault: Fault = .none,
    shape: c.Shape = undefined,
    blocks: []u16 = &.{}, // [n_blocks][rows][C]
    part: []f32 = &.{}, // [rows][C], bf16 values when the form's partial is bf16
    query: []f32 = &.{}, // [nq][C]
    norm: []u16 = &.{}, // [nq][C]
    args: ops.MixArgs = undefined,
    base: u64 = 0,

    pub const sums = {};

    pub fn spec(self: *const Mix) c.Spec {
        return mixSpec(self.form, self.narrow, self.reg, self.fault, self.probe, self.witness);
    }

    pub fn control(self: *const Mix) ?g.Gate {
        return if (self.fault == .none) null else .shapes;
    }

    pub fn free(self: *Mix, a: std.mem.Allocator) void {
        a.free(self.blocks);
        a.free(self.part);
        a.free(self.query);
        a.free(self.norm);
        self.blocks = &.{};
        self.part = &.{};
        self.query = &.{};
        self.norm = &.{};
    }

    fn bf16Part(self: *const Mix) bool {
        return self.form != .mlp and self.form != .message;
    }

    fn queried(self: *const Mix) bool {
        return self.form != .first and self.form != .message;
    }

    /// Values in [-2, 2) with one in 61 eight times larger, queries in [-1, 1); stress: integers in [-16, 16].
    pub fn prepare(self: *Mix, a: std.mem.Allocator, rig: *rig_.Rig, shape: c.Shape, fill: g.Fill, seeded: std.Random) !bool {
        var pinned = std.Random.DefaultPrng.init(witnessSeed());
        const rng = if (self.witness) pinned.random() else seeded;
        if (shape.rows == 0 or (shape.n != small_hidden and shape.n != mini_hidden and shape.n != reg_widest) or shape.k < 1 or shape.k > ops.max_blocks + 1) return false;
        self.free(a);
        self.shape = shape;
        const C = self.shape.n;
        const rows = self.shape.rows;
        const nb = shape.k - 1;
        const q = nq(self.form);
        const stress = fill == .stress;
        self.blocks = try a.alloc(u16, nb * rows * C);
        for (self.blocks, 0..) |*v, i| v.* = c.toBf16(if (stress) ref.int(rng, -16, 16) else (rng.float(f32) * 4 - 2) * (if (i % 61 == 5) @as(f32, 8) else 1));
        self.part = try a.alloc(f32, rows * C);
        for (self.part, 0..) |*v, i| {
            v.* = if (stress) ref.int(rng, -16, 16) else (rng.float(f32) * 4 - 2) * (if (i % 53 == 1) @as(f32, 8) else 1);
            if (self.bf16Part()) v.* = c.fromBf16(c.toBf16(v.*));
        }
        self.query = try a.alloc(f32, q * C);
        for (self.query) |*v| v.* = if (stress) ref.int(rng, -4, 4) else rng.float(f32) * 2 - 1;
        self.norm = try ref.bfs(a, rng, q * C, 0.5, 1.5);
        if (fill == .nonfinite) {
            // row 0: a NaN in the last block (none: in the partial); rows 1-3: NaN, +Inf, -Inf in the partial
            if (nb > 0) ref.plant(u16, self.blocks[(nb - 1) * rows * C ..][0 .. rows * C], 1, C, ref.asBf);
            if (nb == 0) ref.plant(f32, self.part, 1, C, ref.asF32);
            if (rows > 1) ref.plant(f32, self.part[C..], @min(rows - 1, 3), C, ref.asF32);
        }
        var m: ops.MixArgs = .{ .partial = 0, .query = 0, .out = 0, .n_blocks = @intCast(nb), .partial_bf16 = @intFromBool(self.bf16Part()), .nq = @intCast(q), .rows = @intCast(rows), .c = @intCast(C), .eps = ref.eps };
        for (0..nb) |j| m.blocks[j] = try ref.input(rig, self.blocks[j * rows * C ..][0 .. rows * C]);
        if (self.bf16Part()) {
            const h = try a.alloc(u16, rows * C);
            defer a.free(h);
            for (h, self.part) |*d, v| d.* = c.toBf16(v);
            m.partial = try ref.input(rig, h);
        } else m.partial = try ref.input(rig, self.part);
        if (self.queried()) m.query = try ref.input(rig, self.query);
        for (0..q) |j| m.norm[j] = try ref.input(rig, self.norm[j * C ..][0..C]);
        m.out = try rig.output(q * rows * C * 2);
        if (self.narrow or self.reg) self.base = try rig.scratch(q * rows * C * 2);
        self.args = m;
        return true;
    }

    fn launch(f: cuda.Function, m: ops.MixArgs, s: cuda.Stream) !void {
        var a: cuda.Args = .{};
        a.add(m);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(m.rows) }, .block = .{ .x = 512 } }, s, &a);
    }

    pub fn run(self: *Mix, rig: *rig_.Rig) !void {
        var m = self.args;
        if (self.fault == .short) m.n_blocks -= 1;
        try launch(if (self.reg) self.kern.mix_reg else if (self.narrow) self.kern.mix else self.kern.mix_rows, m, rig.s);
    }

    /// tf_ink2_mix_rows on the same inputs.
    pub fn replaced(self: *Mix, rig: *rig_.Rig) ![]const u8 {
        var m = self.args;
        m.out = self.base;
        try launch(self.kern.mix_rows, m, rig.s);
        return rig.bytes(self.base, self.count() * 2);
    }

    pub fn count(self: *const Mix) usize {
        const C = self.shape.n;
        return nq(self.form) * self.shape.rows * C;
    }

    fn at(self: *const Mix, j: usize, r: usize, col: usize) f64 {
        const C = self.shape.n;
        const nb = self.shape.k - 1;
        return if (j < nb) ref.bf(self.blocks[(j * self.shape.rows + r) * C + col]) else self.part[r * C + col];
    }

    /// Each row as the kernels compute it: every block's RMS and query dots, a softmax a query, the mix, its norm.
    pub fn solve(self: *const Mix, a: std.mem.Allocator, s: Sums, out: []Iv) !void {
        const C = self.shape.n;
        const rows = self.shape.rows;
        const n = self.shape.k;
        const q = nq(self.form);
        const terms = try a.alloc(Iv, C);
        defer a.free(terms);
        const scratch = try a.alloc(f64, C);
        defer a.free(scratch);
        const h = try a.alloc(Iv, q * C);
        defer a.free(h);
        const d = depth(self.shape);
        const root = Iv.of(@as(f64, @floatFromInt(C))).rsqrt();
        for (0..rows) |r| {
            var rr: [ops.max_blocks + 1]Iv = undefined;
            var w: [ops.max_queries][ops.max_blocks + 1]Iv = undefined;
            if (self.queried()) {
                for (0..n) |j| {
                    for (terms, 0..) |*t, col| t.* = Iv.of(self.at(j, r, col)).mul(Iv.of(self.at(j, r, col)));
                    rr[j] = ref.rms(s.sum(terms, d, scratch), C, 1e-6);
                    for (0..q) |qi| {
                        for (terms, 0..) |*t, col| t.* = Iv.of(self.at(j, r, col)).mul(rr[j]).mul(Iv.of(self.query[qi * C + col]));
                        w[qi][j] = s.sum(terms, d, scratch).mul(root);
                    }
                }
                for (0..q) |qi| softmax(w[qi][0..n]);
            }
            for (0..q) |qi| {
                const hq = h[qi * C ..][0..C];
                for (hq, 0..) |*v, col| {
                    if (!self.queried()) {
                        v.* = Iv.of(self.at(n - 1, r, col));
                        continue;
                    }
                    var acc = Iv.of(0);
                    for (0..n) |j| acc = acc.add(w[qi][j].mul(Iv.of(self.at(j, r, col)).mul(rr[j])));
                    v.* = acc;
                }
                const st: Sums = if (!self.queried()) s else ref.later(s);
                for (terms, hq) |*t, v| t.* = ref.sq(v).mul(Iv.of(1));
                const rq = ref.rms(st.sum(terms, d, scratch), C, ref.eps);
                for (out[(qi * rows + r) * C ..][0..C], hq, self.norm[qi * C ..][0..C]) |*o, v, nw| o.* = Iv.of(ref.bf(nw)).mul(v.mul(rq)).bf();
            }
        }
    }
};

/// The kernels' softmax over a query's block logits: fmaxf's maximum, expf of each less it, a sum in order, a division.
fn softmax(l: []Iv) void {
    var m = l[0];
    for (l[1..]) |v| m = .{ .m = @max(m.m, v.m), .lo = @max(m.lo, v.lo), .hi = @max(m.hi, v.hi) };
    var e: [ops.max_blocks + 1]Iv = undefined;
    var t = Iv.of(0);
    for (l, 0..) |v, j| {
        e[j] = v.sub(m).exp();
        t = t.add(e[j]);
    }
    for (l, 0..) |*v, j| v.* = e[j].div(t);
}

test "mix normalizes each FP32 query term before reduction and scales after its dot" {
    const source = [_]f32{
        @bitCast(@as(u32, 0x3f800008)), @bitCast(@as(u32, 0x3f800001)),
        @bitCast(@as(u32, 0x40400001)), 0,
    };
    const query = [_]f32{
        @bitCast(@as(u32, 0x3f800010)), @bitCast(@as(u32, 0x3fffffff)),
        @bitCast(@as(u32, 0xc0000001)), 0,
    };
    const inv: f32 = @bitCast(@as(u32, 0x3f800001));
    var dot: f32 = 0;
    var raw_dot: f32 = 0;
    for (source, query) |x, q| {
        dot = @mulAdd(f32, q, x * inv, dot);
        raw_dot = @mulAdd(f32, q, x, raw_dot);
    }
    const inverse_root_h: f32 = 0.5;
    const scaled = dot * inverse_root_h;
    const old = raw_dot * inv * inverse_root_h;
    try std.testing.expectEqual(@as(u32, 0xbfbffffb), @as(u32, @bitCast(scaled)));
    try std.testing.expectEqual(@as(u32, 0xbfbffffa), @as(u32, @bitCast(old)));
}

test "mixSpec: covers every Form across mix_rows, mix and mix_reg without bounds traps" {
    for ([_]Form{ .attn, .mlp, .first, .message }) |form| {
        for ([_]bool{ false, true }) |narrow| {
            const s = mixSpec(form, narrow, false, .none, false, false);
            try std.testing.expect(s.name.len > 0);
        }
        const rs = mixSpec(form, false, true, .none, false, false);
        try std.testing.expect(rs.name.len > 0);
    }
}
