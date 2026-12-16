//! EXL3's routed expert-stack kernels and its fp16 plain linear under the contract on HIP, each against float64.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const dense = @import("contract_exl3.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const fmt = core.exl3_format;
const exl3 = hip.launches.exl3;

/// The stack's experts, and each pair's id five a cycle: three experts, then one past the stack and one negative.
const experts = 3;
const cycle = [_]i32{ 2, 0, 1, experts, -1 };
/// Routed rot_in's pairs an input row: a top-2 route reads each token twice.
const x_div = 2;

pub const Kind = enum { rot, linear, plain };

/// What a registration launches; a control plants one fault in its kind's call and must go red at gate 3.
pub const Reg = struct { kind: Kind, halves: u32 = 8, control: bool = false };

/// Routed rot_in, the routed linear at every width (fp32 out), the plain linear, then a control of each kind.
pub const registrations = blk: {
    var list: [exl3.widths.len + 5]Reg = undefined;
    list[0] = .{ .kind = .rot };
    for (exl3.widths, 1..) |h, i| list[i] = .{ .kind = .linear, .halves = h };
    list[exl3.widths.len + 1] = .{ .kind = .plain };
    list[exl3.widths.len + 2] = .{ .kind = .rot, .control = true };
    list[exl3.widths.len + 3] = .{ .kind = .linear, .control = true };
    list[exl3.widths.len + 4] = .{ .kind = .plain, .control = true };
    break :blk list;
};

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

// rows are pairs: a 2048 -> 512 expert gate at 16 pairs, its 512 -> 2048 down at 8, one block at 5 and at 1
const linear_shapes = [_]c.Shape{ sh(16, 512, 2048), sh(8, 2048, 512), sh(5, 128, 512), sh(1, 256, 128) };
// rot_in: n is a row's width, as in the dense registration
const rot_shapes = [_]c.Shape{ sh(16, 2048, 128), sh(8, 512, 128), sh(5, 128, 128) };
// a router's 128 outputs over 2048 at 5 rows and 1, and 17 x 1000 for partial workgroups and lanes
const plain_shapes = [_]c.Shape{ sh(5, 128, 2048), sh(1, 128, 2048), sh(3, 17, 1000) };

/// A lane's FMA chain over every 32nd term, then five butterflies.
fn plainDepth(s: c.Shape) usize {
    return (s.k + 31) / 32 + 5;
}

fn name(r: Reg) []const u8 {
    if (r.control) return switch (r.kind) {
        .rot => "control: tf_exl3_rot_in_routed reads each pair's expert id one pair late",
        .linear => "control: tf_exl3_linear_routed reads its xh rows one pair late",
        .plain => "control: tf_exl3_plain reads its input rows one row late",
    };
    switch (r.kind) {
        .rot => return "hip exl3 tf_exl3_rot_in_routed (bf16 rows to fp16 by expert, two pairs a row, ids past it zero)",
        .plain => return "hip exl3 tf_exl3_plain (fp16 weights over bf16 rows, fp32 out)",
        .linear => {},
    }
    inline for (exl3.widths) |h| if (h == r.halves) {
        return std.fmt.comptimePrint("hip exl3 tf_exl3_linear_routed_k{d} ({d}-bit stack of 3, ids past it zero)", .{ h, h / 2 });
    };
    unreachable;
}

pub fn spec(r: Reg) c.Spec {
    if (r.kind == .plain) return .{
        .name = name(r),
        .accum = .f32,
        .depth = plainDepth,
        .out = .f32,
        .tiles = .{ .{}, .{ .size = 8 }, .{ .size = 32 } },
        .served = &plain_shapes,
    };
    var s = dense.spec(.{ .rot = r.kind == .rot, .halves = r.halves });
    s.name = name(r);
    s.served = if (r.kind == .rot) &rot_shapes else &linear_shapes;
    s.tiles[0] = .{ .size = cycle.len };
    return s;
}

pub const Case = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    reg: Reg,
    shape: c.Shape = undefined,
    /// rot: bf16 input rows; linear: a pair's fp16 xh row; plain: bf16 rows
    x: []u16 = &.{},
    /// rot: suh [experts, k]; linear: svh [experts, n]; plain: the fp16 weight [n, k]
    scale: []u16 = &.{},
    /// the linear's stack: each expert's trellis in the checkpoint's layout, back to back
    trellis: []i16 = &.{},
    ids: []i32 = &.{},
    dx: u64 = 0,
    dscale: u64 = 0,
    dt: u64 = 0,
    dids: u64 = 0,
    out: u64 = 0,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, reg: Reg) Case {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .reg = reg };
    }

    pub fn deinit(self: *Case) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Case) void {
        self.rig.a.free(self.x);
        self.rig.a.free(self.scale);
        self.rig.a.free(self.trellis);
        self.rig.a.free(self.ids);
        self.x = &.{};
        self.scale = &.{};
        self.trellis = &.{};
        self.ids = &.{};
    }

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.reg), .ctx = self, .vt = &vt, .control = if (self.reg.control) .shapes else null };
    }

    const vt = g.hooks(Case);

    fn random16(rng: std.Random, out: []u16) void {
        for (out) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
    }

    /// The reduction length: rot_in's row width, else K.
    fn width(self: *const Case, s: c.Shape) usize {
        return if (self.reg.kind == .rot) s.n else s.k;
    }

    /// The input row pair (or row) p reads.
    fn rowOf(self: *const Case, p: usize) usize {
        return if (self.reg.kind == .rot) p / x_div else p;
    }

    /// Random inputs; non-finite: NaN in pair 1's row, infinities in pair 2's, NaN behind pair 3's id past the stack.
    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const k = self.width(shape);
        const ok = switch (self.reg.kind) {
            .rot => exl3.fits(shape.rows, k, 128),
            .linear => exl3.fits(shape.rows, k, shape.n),
            .plain => exl3.plainFits(shape.rows, shape.n, k),
        };
        if (!ok) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.a;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const pairs = shape.rows;
        // a control reads one id or one row past the call's own, so those inputs carry one more
        const extra: usize = @intFromBool(self.reg.control);
        self.x = try a.alloc(u16, (self.rowOf(pairs - 1) + 1 + extra) * k);
        switch (self.reg.kind) {
            .rot, .plain => {
                for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
                self.scale = try a.alloc(u16, if (self.reg.kind == .rot) experts * k else shape.n * k);
                random16(rng, self.scale);
                // stress: rot_in's inputs to 64 (as the dense one's); the plain's k equal terms of 4096 x -0.6513671875
                if (fill == .stress and self.reg.kind == .rot) for (self.x) |*v| {
                    v.* = c.toBf16(c.fromBf16(v.*) * 64);
                };
                if (fill == .stress and self.reg.kind == .plain) {
                    @memset(self.x, c.toBf16(@as(f32, 4096)));
                    @memset(self.scale, @bitCast(@as(f16, -0.6513671875)));
                }
            },
            .linear => {
                const w = fmt.Width{ .halves = @intCast(self.reg.halves) };
                self.trellis = try a.alloc(i16, experts * (k / 16) * (shape.n / 16) * w.tileWords());
                self.scale = try a.alloc(u16, experts * shape.n);
                random16(rng, self.x);
                random16(rng, self.scale);
                rng.bytes(std.mem.sliceAsBytes(self.trellis));
                // stress: the dense linear's, in every expert: all-ones states, svh 1, xh 4096
                if (fill == .stress) {
                    @memset(self.trellis, @bitCast(@as(u16, 0xffff)));
                    @memset(self.scale, 0x3c00);
                    @memset(self.x, @bitCast(@as(f16, 4096)));
                }
                self.dt = try self.rig.input(std.mem.sliceAsBytes(self.trellis));
            },
        }
        const half_in = self.reg.kind == .linear;
        if (fill == .nonfinite and pairs > 3) {
            const nan: u16 = if (half_in) 0x7e00 else 0x7fc0;
            const inf: u16 = if (half_in) 0x7c00 else 0x7f80;
            self.x[self.rowOf(1) * k + 3] = nan;
            self.x[self.rowOf(2) * k + 5] = inf;
            self.x[self.rowOf(2) * k + 9] = inf | 0x8000;
            if (half_in) self.x[3 * k + 7] = nan; // pair 3's id is past the stack: its row must still be zeros
        }
        if (self.reg.kind != .plain) {
            self.ids = try a.alloc(i32, pairs + extra);
            for (self.ids, 0..) |*v, p| v.* = cycle[p % cycle.len];
            self.dids = try self.rig.input(std.mem.sliceAsBytes(self.ids));
        }
        self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.dscale = try self.rig.input(std.mem.sliceAsBytes(self.scale));
        self.out = try self.rig.output(self.count() * @as(usize, if (self.reg.kind == .rot) 2 else 4));
        return true;
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn run(self: *Case) !void {
        const s = self.rig.s.handle;
        const pairs = self.shape.rows;
        const n = self.shape.n;
        const k = self.shape.k;
        const fault: u64 = @intFromBool(self.reg.control);
        switch (self.reg.kind) {
            .rot => {
                const r: exl3.Route = .{ .ids = self.dids + fault * 4, .experts = experts, .pairs = pairs };
                try exl3.rotInRouted(self.l, self.dx, 2, x_div, self.dscale, r, self.out, n, s);
            },
            .linear => {
                const r: exl3.Route = .{ .ids = self.dids, .experts = experts, .pairs = pairs };
                try exl3.linearRouted(self.l, self.dx + fault * k * 2, self.dt, self.reg.halves, self.dscale, r, self.out, 0, n, k, n, s);
            },
            .plain => try exl3.plain(self.l, self.dx + fault * k * 2, 2, self.dscale, self.out, 0, pairs, n, k, s),
        }
        try self.rig.s.synchronize();
    }

    /// Each expert's pairs through the dense registration's float64 reference on its own rows; other pairs zero.
    fn outputs(self: *Case, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        if (self.reg.kind == .plain) return self.plainOutputs(want, mag, acc, order);
        const a = self.rig.a;
        const pairs = self.shape.rows;
        const n = self.shape.n;
        const k = self.width(self.shape);
        const rot = self.reg.kind == .rot;
        @memset(want[0 .. pairs * n], 0);
        if (mag) |m| @memset(m[0 .. pairs * n], 0);
        const members = try a.alloc(usize, pairs);
        defer a.free(members);
        const sub_x = try a.alloc(u16, pairs * k);
        defer a.free(sub_x);
        const sub_want = try a.alloc(f64, pairs * n);
        defer a.free(sub_want);
        const sub_mag = try a.alloc(f64, pairs * n);
        defer a.free(sub_mag);
        const per = if (rot) k else n;
        const words = self.trellis.len / experts;
        for (0..experts) |e| {
            var m: usize = 0;
            for (self.ids[0..pairs], 0..) |id, p| if (id == @as(i32, @intCast(e))) {
                members[m] = p;
                m += 1;
            };
            if (m == 0) continue;
            for (members[0..m], 0..) |p, i| @memcpy(sub_x[i * k ..][0..k], self.x[self.rowOf(p) * k ..][0..k]);
            var d = dense.Case.init(a, self.rig.r, self.rig.s, self.l, .{ .rot = rot, .halves = self.reg.halves });
            d.shape = if (rot) sh(m, k, 128) else sh(m, n, k);
            d.x = sub_x[0 .. m * k];
            d.scale = self.scale[e * per ..][0..per];
            if (!rot) d.trellis = self.trellis[e * words ..][0..words];
            try d.outputs(sub_want[0 .. m * n], if (mag != null) sub_mag[0 .. m * n] else null, acc, order);
            for (members[0..m], 0..) |p, i| {
                @memcpy(want[p * n ..][0..n], sub_want[i * n ..][0..n]);
                if (mag) |mm| @memcpy(mm[p * n ..][0..n], sub_mag[i * n ..][0..n]);
            }
        }
    }

    /// y[r][j] = the sum over K of x[r][q] w[j][q], each product exact in float64.
    fn plainOutputs(self: *Case, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const rows = self.shape.rows;
        const n = self.shape.n;
        const k = self.shape.k;
        const t = try self.rig.a.alloc(f64, k);
        defer self.rig.a.free(t);
        for (0..rows) |r| for (0..n) |j| {
            var abs: f64 = 0;
            for (t, 0..) |*e, q| {
                e.* = c.fromBf16(self.x[r * k + q]) * @as(f64, @as(f16, @bitCast(self.scale[j * k + q])));
                abs += @abs(e.*);
            }
            want[r * n + j] = if (acc) |ac| contract.rows.sumIn(ac, order, t) else sequential(t);
            if (mag) |m| m[r * n + j] = abs;
        };
    }

    fn sequential(t: []const f64) f64 {
        var s: f64 = 0;
        for (t) |v| s += v;
        return s;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        return self.outputs(want, mag, null, .sequential);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(out, null, acc, order);
    }
};

// every id kind meets the nonfinite gate's rows, and the stress sums (K terms of 4096 x -0.6513671875) are fp32-exact
comptime {
    var most: usize = 0;
    for (linear_shapes ++ plain_shapes) |s| most = @max(most, s.k);
    if (most * 2668 >= 1 << 24) @compileError("the routed and plain stress sums are not exact in fp32");
    if (cycle.len != 5 or cycle[3] != experts or cycle[4] >= 0) @compileError("the id cycle misses an id kind");
}
