//! Inkling 2's HIP dense projections (zig/kernels/hip/inkling2/dense.hip) under the contract at both checkpoints.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const K = @import("inkling2_dense_hip");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const ref = @import("contract_inkling2_dense_ref.zig");
const bf = @import("bf16_round");

const c = core.contract.spec;
const g = core.contract.gates;

/// The `inkling2_dense` contract entry (contract_families.zig): every call at both geometries, then the controls.
pub fn run(a: std.mem.Allocator, _: std.Io, profile: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var k = try K.Kernels.load(&r, hip.kernels.images[@backingInt(hip.kernels.Group.inkling2_dense)]);
    defer k.unload();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try a.create(Set);
    defer a.destroy(set);
    set.* = .{};
    defer set.deinit(a);
    try set.init(a, &r, s, &k, profile, &list);
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x6473, &t);
    return t;
}

/// A call the engine makes: a sliding or a global layer's attention projections, wo, or the router's scores.
pub const Kind = enum { local, global, wo, router };

/// One segment's input (0 u_q, 1 u_k, 2 u_v; wo and the router read input 0), width and output type.
const Def = struct { name: []const u8, input: usize, n: usize, out: K.Out };

/// A call's inputs, depth and segments in launch order.
pub const Layout = struct {
    inputs: usize,
    k: usize,
    defs: [K.max_segments]Def = undefined,
    count: usize = 0,

    fn add(l: *Layout, name: []const u8, input: usize, n: usize, out: K.Out) void {
        l.defs[l.count] = .{ .name = name, .input = input, .n = n, .out = out };
        l.count += 1;
    }

    pub fn segs(l: *const Layout) []const Def {
        return l.defs[0..l.count];
    }

    pub fn columns(l: *const Layout) usize {
        var n: usize = 0;
        for (l.segs()) |d| n += d.n;
        return n;
    }
};

/// The engine's calls (loop_round.zig): q, k, v, rel, gate, sink and taps from three inputs; wo; the router.
pub fn layout(geo: K.Geometry, kind: Kind) Layout {
    const h: usize = geo.hidden;
    switch (kind) {
        .local, .global => {
            const w = geo.attention(kind == .global);
            var l: Layout = .{ .inputs = 3, .k = h };
            for ([_][]const u8{ "q", "k", "v", "rel", "gate", "sink" }, [_]usize{ 0, 1, 2, 0, 0, 0 }, [_]u32{ w.q, w.kv, w.kv, w.rel, w.q, w.sink }) |name, in, n| l.add(name, in, n, .bf16);
            if (kind == .global) {
                l.add("k taps", 1, w.taps, .bf16);
                l.add("v taps", 2, w.taps, .bf16);
            }
            return l;
        },
        .wo => {
            var l: Layout = .{ .inputs = 1, .k = geo.woDepth(false) };
            l.add("wo", 0, h, .bf16);
            return l;
        },
        .router => {
            var l: Layout = .{ .inputs = 1, .k = h };
            l.add("router", 0, geo.experts, .f32);
            return l;
        },
    }
}

fn size(o: K.Out) usize {
    return if (o == .f32) 4 else 2;
}

/// A geometry's and call's shared weights [n][k] a segment, the cell columns in each, and their transposes.
pub const Weights = struct {
    w: [K.max_segments][]u16 = @splat(&.{}),
    wt: [K.max_segments][]f32 = @splat(&.{}),

    pub fn make(a: std.mem.Allocator, l: Layout, seed: u64) !Weights {
        var x: Weights = .{};
        errdefer x.deinit(a);
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        for (l.segs(), 0..) |d, i| {
            x.w[i] = try a.alloc(u16, d.n * l.k);
            x.wt[i] = try a.alloc(f32, d.n * l.k);
            for (x.w[i], 0..) |*v, e| v.* = if (e % 61 == 7) 0x8000 else bf.bits(r.floatNorm(f32));
            ref.cellColumns(x.w[i], l.k);
            ref.transpose(x.wt[i], x.w[i], d.n, l.k);
        }
        return x;
    }

    pub fn deinit(x: *Weights, a: std.mem.Allocator) void {
        for (x.w, x.wt) |w, t| {
            a.free(w);
            a.free(t);
        }
        x.* = .{};
    }
};

const geo_names = [ref.geometries.len][]const u8{ "Mini", "tiny-inkling2-mini" };

fn sh(l: Layout, rows: usize) c.Shape {
    return .{ .rows = rows, .n = l.columns(), .k = l.k };
}

const full_rows = [_]usize{ 1, 4, 8, 16, 64, 128, 2048 };
const smoke_rows = [_]usize{ 1, 4, 16, 64 };

fn shapesOf(comptime rows: []const usize) [ref.geometries.len][4][rows.len]c.Shape {
    var out: [ref.geometries.len][4][rows.len]c.Shape = undefined;
    for (ref.geometries, &out) |geo, *per| for (per, 0..) |*list, kind| {
        for (list, rows) |*x, n| x.* = sh(layout(geo, @fromBackingInt(@intCast(kind))), n);
    };
    return out;
}

const full = shapesOf(&full_rows);
const smoke = shapesOf(&smoke_rows);

/// The row the invariance cell runs alone, against the same row of the 64-row call.
const solo_row = 37;
const solo_rows = 64;

const nan_rule = "each output is NaN where the host model's is, and every other output has its bits";

fn label(geo: usize, kind: Kind, which: K.Plant) []const u8 {
    const served = [2][4][]const u8{
        .{
            "inkling2_dense hip tf_ink2_dense (Mini's sliding layer: q, k, v, rel, gate and sink, 8,600 columns over 2,304)",
            "inkling2_dense hip tf_ink2_dense (Mini's global layer: q, k, v, rel, gate, sink and both taps, 8,664 columns over 2,304)",
            "inkling2_dense hip tf_ink2_dense (Mini's wo: 2,304 columns over 3,072)",
            "inkling2_dense hip tf_ink2_dense (Mini's router: 128 f32 scores over 2,304)",
        },
        .{
            "inkling2_dense hip tf_ink2_dense (tiny-inkling2-mini's sliding layer: q, k, v, rel, gate and sink, 1,604 columns over 256)",
            "inkling2_dense hip tf_ink2_dense (tiny-inkling2-mini's global layer: q, k, v, rel, gate, sink and both taps, 1,620 columns over 256)",
            "inkling2_dense hip tf_ink2_dense (tiny-inkling2-mini's wo: 256 columns over 512)",
            "inkling2_dense hip tf_ink2_dense (tiny-inkling2-mini's router: 16 f32 scores over 256)",
        },
    };
    const controls = [2][7][]const u8{
        .{
            "control: inkling2_dense hip dense at Mini's global layer with W32 lanes for HIP-DOT-Q4's chains",
            "control: inkling2_dense hip dense at Mini's global layer as one serial fmaf chain",
            "control: inkling2_dense hip dense at Mini's global layer with each chain a contiguous quarter",
            "control: inkling2_dense hip dense at Mini's global layer joined ((c0 + c1) + c2) + c3",
            "control: inkling2_dense hip dense at Mini's global layer with each product rounded before its add",
            "control: inkling2_dense hip dense at Mini's global layer reading x one row late",
            "control: inkling2_dense hip dense at Mini's global layer writing q and k into each other's output",
        },
        .{
            "control: inkling2_dense hip dense at tiny-inkling2-mini's global layer with W32 lanes for HIP-DOT-Q4's chains",
            "control: inkling2_dense hip dense at tiny-inkling2-mini's global layer as one serial fmaf chain",
            "control: inkling2_dense hip dense at tiny-inkling2-mini's global layer with each chain a contiguous quarter",
            "control: inkling2_dense hip dense at tiny-inkling2-mini's global layer joined ((c0 + c1) + c2) + c3",
            "control: inkling2_dense hip dense at tiny-inkling2-mini's global layer with each product rounded before its add",
            "control: inkling2_dense hip dense at tiny-inkling2-mini's global layer reading x one row late",
            "control: inkling2_dense hip dense at tiny-inkling2-mini's global layer writing q and k into each other's output",
        },
    };
    if (which == .served) return served[geo][@backingInt(kind)];
    return controls[geo][@backingInt(which) - 1];
}

/// The longest chain of roundings: a chain's k / 4 steps, then the join's two adds.
fn depth(s: c.Shape) usize {
    return s.k / K.chains + 2;
}

/// One registration: a call at a geometry through the served kernel or a control, with the buffers it owns.
pub const Dense = struct {
    rig: Rig,
    k: *const K.Kernels,
    geo: usize,
    kind: Kind,
    which: K.Plant = .served,
    profile: Profile = .full,
    shared: *const Weights,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    x: [3][]u16 = @splat(&.{}),
    xf: [3][]f32 = @splat(&.{}),
    own: Weights = .{},
    want: []u8 = &.{},
    dev: struct { x: [3]u64 = @splat(0), w: [K.max_segments]u64 = @splat(0), out: [K.max_segments]u64 = @splat(0) } = .{},
    msg: [240]u8 = undefined,

    pub fn deinit(self: *Dense) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Dense) void {
        const a = self.rig.a;
        for (self.x, self.xf) |x, f| {
            a.free(x);
            a.free(f);
        }
        self.own.deinit(a);
        a.free(self.want);
        self.x = @splat(&.{});
        self.xf = @splat(&.{});
        self.want = &.{};
    }

    fn lay(self: *const Dense) Layout {
        return layout(ref.geometries[self.geo], self.kind);
    }

    pub fn kernel(self: *Dense) g.Kernel {
        const kind = @backingInt(self.kind);
        const served = if (self.profile == .full) &full[self.geo][kind] else &smoke[self.geo][kind];
        const out: c.Elem = if (self.kind == .router) .f32 else .bf16;
        const s: c.Spec = .{ .name = label(self.geo, self.kind, self.which), .accum = .f32, .depth = depth, .out = out, .served = served, .nan = .{ .stated = nan_rule } };
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.which == .served) null else .shapes };
    }

    const vt = g.hooks(Dense);

    fn weights(self: *const Dense) *const Weights {
        return if (self.fill == .stress) &self.own else self.shared;
    }

    pub fn count(self: *const Dense) usize {
        return self.shape.rows * self.lay().columns();
    }

    pub fn prepare(self: *Dense, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const l = self.lay();
        if (shape.rows == 0 or shape.rows > K.max_rows or shape.n != l.columns() or shape.k != l.k) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.fill = fill;
        const a = self.rig.a;
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        for (0..l.inputs) |i| {
            self.x[i] = try a.alloc(u16, shape.rows * l.k);
            self.xf[i] = try a.alloc(f32, shape.rows * l.k);
        }
        if (fill == .stress) {
            for (l.segs(), 0..) |d, i| {
                self.own.w[i] = try a.alloc(u16, d.n * l.k);
                self.own.wt[i] = try a.alloc(f32, d.n * l.k);
            }
            for (0..l.inputs) |i| ref.signs(r, self.x[i]);
            for (0..l.count) |i| ref.signs(r, self.own.w[i]);
            ref.plant(self.own.w[0][0..l.k], self.x[l.defs[0].input][0..l.k]); // the first segment's column 0 at row 0
            for (l.segs(), 0..) |d, i| ref.transpose(self.own.wt[i], self.own.w[i], d.n, l.k);
        } else for (0..l.inputs) |i| make(self, r, i);
        for (0..l.inputs) |i| ref.widen(self.xf[i], self.x[i]);
        const d = &self.dev;
        for (0..l.inputs) |i| d.x[i] = try self.rig.input(std.mem.sliceAsBytes(self.x[i]));
        for (0..l.count) |i| d.w[i] = try self.rig.input(std.mem.sliceAsBytes(self.weights().w[i]));
        for (l.segs(), 0..) |def, i| d.out[i] = try self.rig.output(shape.rows * def.n * size(def.out));
        return true;
    }

    fn segments(self: *const Dense, row: usize, out: [K.max_segments]u64) [K.max_segments]K.Segment {
        const l = self.lay();
        var s: [K.max_segments]K.Segment = undefined;
        for (l.segs(), 0..) |d, i| s[i] = .of(self.dev.x[d.input] + 2 * row * l.k, self.dev.w[i], out[i], @intCast(d.n), d.out);
        return s;
    }

    pub fn run(self: *Dense) !void {
        const l = self.lay();
        const segs = self.segments(0, self.dev.out);
        try K.denseAs(self.k, self.rig.s, self.which, .{ .segments = segs[0..l.count], .rows = @intCast(self.shape.rows), .k = @intCast(l.k) });
        try self.rig.s.synchronize();
    }

    fn hostSegs(self: *const Dense, out: *[K.max_segments]ref.Seg) []const ref.Seg {
        const l = self.lay();
        for (l.segs(), 0..) |d, i| out[i] = .{ .x = self.xf[d.input], .wt = self.weights().wt[i], .n = d.n, .out = d.out };
        return out[0..l.count];
    }

    fn expected(self: *Dense) ![]const u8 {
        const l = self.lay();
        var total: usize = 0;
        for (l.segs()) |d| total += self.shape.rows * d.n * size(d.out);
        if (self.want.len == total) return self.want;
        self.want = try self.rig.a.alloc(u8, total);
        var hs: [K.max_segments]ref.Seg = undefined;
        try ref.outputs(.{ .segs = self.hostSegs(&hs), .rows = self.shape.rows, .k = l.k }, self.want);
        return self.want;
    }

    fn value(o: K.Out, bytes: []const u8, i: usize) f64 {
        if (o == .f32) return @as(f32, @bitCast(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little)));
        return bf.value(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little));
    }

    pub fn reference(self: *Dense, out: []f64, mag: []f64) !void {
        const want = try self.expected();
        var at: usize = 0;
        var i: usize = 0;
        for (self.lay().segs()) |d| {
            for (0..self.shape.rows * d.n) |e| {
                out[i] = value(d.out, want[at..], e);
                mag[i] = @abs(out[i]);
                i += 1;
            }
            at += self.shape.rows * d.n * size(d.out);
        }
    }

    /// Gate 4: every output with its sums in `acc` and `order` (the stress rows make fp32 exact in any order).
    pub fn simulate(self: *Dense, acc: c.Accum, order: g.Order, out: []f64) !void {
        const l = self.lay();
        const terms = try self.rig.a.alloc(f64, l.k);
        defer self.rig.a.free(terms);
        var i: usize = 0;
        for (l.segs(), 0..) |d, s| for (0..self.shape.rows) |t| for (0..d.n) |col| {
            out[i] = ref.simulate(acc, order, self.xf[d.input][t * l.k ..][0..l.k], self.weights().wt[s], d.n, col, terms);
            i += 1;
        };
    }

    /// The first output whose bits differ from the host model's (NaN as a class) in `got` at segment s, or null.
    fn differs(self: *Dense, got: []const u8, want: []const u8, d: Def, rows: usize, row0: usize) ?[]const u8 {
        for (0..rows * d.n) |e| {
            const same = if (d.out == .f32)
                ref.same32(@bitCast(std.mem.readInt(u32, got[4 * e ..][0..4], .little)), @bitCast(std.mem.readInt(u32, want[4 * e ..][0..4], .little)))
            else
                ref.same16(std.mem.readInt(u16, got[2 * e ..][0..2], .little), std.mem.readInt(u16, want[2 * e ..][0..2], .little));
            if (!same) {
                const fmt = "at {d} rows, {s} row {d} column {d} is {e} where HIP-DOT-Q4 gives {e}";
                const args = .{ self.shape.rows, d.name, row0 + e / d.n, e % d.n, value(d.out, got, e), value(d.out, want, e) };
                return std.fmt.bufPrint(&self.msg, fmt, args) catch "an output differs";
            }
        }
        return null;
    }

    /// Every output's bits against the host model's; at 64 rows, row 37 alone against its row of the call.
    pub fn check(self: *Dense, at: g.Gate) !?[]const u8 {
        const l = self.lay();
        const want = try self.expected();
        const got = try self.rig.outputBytes();
        var off: usize = 0;
        var nans: usize = 0;
        for (l.segs()) |d| {
            const len = self.shape.rows * d.n * size(d.out);
            if (self.differs(got[off..][0..len], want[off..][0..len], d, self.shape.rows, 0)) |why| return why;
            for (0..self.shape.rows * d.n) |e| nans += @intFromBool(std.math.isNan(value(d.out, want[off..], e)));
            off += len;
        }
        if (at == .nonfinite and (nans == 0 or nans == self.count())) return "the planted values give no mix of NaN and finite outputs: no proof";
        if (at == .shapes and self.shape.rows == solo_rows) return self.solo();
        return null;
    }

    /// The invariance cell: row 37 as a one-row call writes the bytes it has inside the 64-row call.
    fn solo(self: *Dense) !?[]const u8 {
        const l = self.lay();
        var outs: [K.max_segments]u64 = @splat(0);
        for (l.segs(), 0..) |d, i| outs[i] = try self.rig.scratch(d.n * size(d.out));
        const segs = self.segments(solo_row, outs);
        try K.denseAs(self.k, self.rig.s, self.which, .{ .segments = segs[0..l.count], .rows = 1, .k = @intCast(l.k) });
        try self.rig.s.synchronize();
        const call = try self.rig.a.dupe(u8, try self.rig.outputBytes());
        defer self.rig.a.free(call);
        var off: usize = 0;
        for (l.segs(), 0..) |d, i| {
            const row = d.n * size(d.out);
            const alone = try self.rig.bytes(outs[i], row);
            if (!std.mem.eql(u8, alone, call[off + solo_row * row ..][0..row])) {
                const fmt = "the invariance cell: {s} row {d} alone differs from its row of the {d}-row call at byte {d}";
                return std.fmt.bufPrint(&self.msg, fmt, .{ d.name, solo_row, solo_rows, std.mem.indexOfDiff(u8, alone, call[off + solo_row * row ..][0..row]).? }) catch "the invariance cell differs";
            }
            off += self.shape.rows * row;
        }
        return null;
    }
};

/// One input's rows: random bf16 (some -0, some large), the last row the cell row; gate 1's NaN and infinities.
fn make(m: *Dense, r: std.Random, input: usize) void {
    const k = m.lay().k;
    const rows = m.shape.rows;
    const x = m.x[input];
    for (x, 0..) |*v, i| {
        const big: f32 = if (i % 97 == 0) 40 else 3;
        v.* = if (i % 89 == 5) 0x8000 else bf.bits(r.floatNorm(f32) * big);
    }
    ref.cellRow(x[(rows - 1) * k ..][0..k]);
    if (m.fill == .nonfinite) {
        x[1 * k + 5 + input] = bf.bits(std.math.nan(f32)); // row 1: every output NaN
        x[2 * k + 7] = bf.bits(std.math.inf(f32)); // row 2: an infinite input
        x[3 * k + 9] = bf.bits(-std.math.inf(f32));
    }
}

/// Every registration, each with its own buffers: the served calls first, then the controls at each global layer.
pub const Set = struct {
    weights: [ref.geometries.len][4]Weights = @splat(@splat(.{})),
    served: [ref.geometries.len][4]Dense = undefined,
    controls: [ref.geometries.len][7]Dense = undefined,
    made: bool = false,

    pub fn init(set: *Set, a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, k: *const K.Kernels, profile: Profile, list: *std.ArrayList(g.Kernel)) !void {
        for (&set.weights, ref.geometries, 0..) |*row, geo, gi| for (row, 0..) |*w, kind| {
            w.* = try Weights.make(a, layout(geo, @fromBackingInt(@intCast(kind))), 0x7764 + 16 * gi + kind);
        };
        for (&set.served, 0..) |*row, gi| for (row, 0..) |*x, kind| {
            x.* = .{ .rig = .{ .a = a, .r = r, .s = s }, .k = k, .geo = gi, .kind = @fromBackingInt(@intCast(kind)), .profile = profile, .shared = &set.weights[gi][kind] };
        };
        for (&set.controls, 0..) |*row, gi| for (row, 0..) |*x, i| {
            const kind = @backingInt(Kind.global);
            x.* = .{ .rig = .{ .a = a, .r = r, .s = s }, .k = k, .geo = gi, .kind = .global, .which = @fromBackingInt(@intCast(i + 1)), .profile = profile, .shared = &set.weights[gi][kind] };
        };
        set.made = true;
        for (&set.served) |*row| for (row) |*x| try list.append(a, x.kernel());
        for (&set.controls) |*row| for (row) |*x| try list.append(a, x.kernel());
    }

    pub fn deinit(set: *Set, a: std.mem.Allocator) void {
        for (&set.weights) |*row| for (row) |*w| w.deinit(a);
        if (!set.made) return;
        for (&set.served) |*row| for (row) |*x| x.deinit();
        for (&set.controls) |*row| for (row) |*x| x.deinit();
        set.made = false;
    }
};

test {
    _ = @import("contract_inkling2_dense_ref.zig");
}
