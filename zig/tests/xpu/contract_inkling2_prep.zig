//! Inkling 2's XPU attention inputs under the contract: ink2_prep (q, rel, k, v rows) and ink2_rel_table.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const X = @import("inkling2_xpu");
const rig_ = @import("contract_rig.zig");
const shim = @import("contract_inkling2_dev.zig");
const fill_ = @import("contract_inkling2_fill.zig");
const exact = @import("contract_inkling2_prep_exact.zig");
const probe = @import("contract_probe.zig");

const contract = core;
const ref = contract.inkling2_attn_ref;
const c = contract.spec;
const g = contract.gates;
const D = ref.D;
const heads = fill_.heads;
const kv = fill_.kv;
const R = ref.d_rel;
const A = X.Attention(shim);
const Ptr = X.Ptr;
const geometry: X.Geometry = .{ .heads = heads, .kv_heads = kv, .extent = ref.extent };

fn sh(rows: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = heads * D, .k = k };
}

const prep_shapes = [_]c.Shape{ sh(16, 300000), sh(600, 2048), sh(1, 1048576), sh(128, 1048576), sh(7, 8192), sh(4, 8193), sh(2, 8194) };
const apart_shapes = [_]c.Shape{ sh(16, 300000), sh(128, 1048576), sh(9, 20000) };
const nan_rule = "a NaN in a q, k or rel head stays NaN and leaves the head's other values unclipped (fminf drops the NaN " ++
    "norm, where transformers' clamp gives NaN); an infinity makes its head 0 and itself NaN; a non-finite v row is stored as " ++
    "zeros and makes its key row NaN, so a masked key never meets a NaN value";

fn depthPrep(_: c.Shape) usize {
    return 4 + 5; // a lane's four squares, then the wave's five butterfly adds
}

const prep_names = [2][3][]const u8{
    .{
        "inkling2 xpu attn ink2_prep sliding (q, rel, k, v rows into the 3,072-slot ring)",
        "inkling2 xpu attn ink2_prep sliding against the frozen ink-xpu-baseline kernel",
        "inkling2 xpu attn ink2_prep sliding: three streams' rows and caches in one launch",
    },
    .{
        "inkling2 xpu attn ink2_prep global (q, rel scaled by tau; k, v into a 4,096-slot ring)",
        "inkling2 xpu attn ink2_prep global against the frozen ink-xpu-baseline kernel",
        "inkling2 xpu attn ink2_prep global: three streams' rows and caches in one launch",
    },
};

/// rows x 24 heads x 128 (q); k: the first stream's context, so global rows meet tau (floor 8,192) at 1M positions.
pub fn prepSpec(global: bool, mode: Mode) c.Spec {
    const why = "a head's sum of squares only scales it: a bf16 sum's error stays under the bf16 output's rounding";
    const name = prep_names[@intFromBool(global)][@backingInt(mode)];
    var s: c.Spec = .{ .name = name, .accum = .f32, .depth = depthPrep, .ops = 16, .out = .bf16, .served = &prep_shapes, .nan = .{ .stated = nan_rule }, .sums = .{ .f16 = 100, .bf16 = 0, .why = why } };
    switch (mode) {
        .reference => {},
        .frozen => s.replaces = "ink-xpu-baseline's ink2_prep, frozen in contract_inkling2_upstream.cl",
        .apart => {
            s.served = &apart_shapes;
            s.replaces = "ink2_prep one stream at a time, at each stream's row and cache offsets";
        },
    }
    return s;
}

/// The prep and table registrations: float64 against the plan, the frozen kernel's bytes, each stream alone.
pub const Plant = enum { none, rsqrt, sqrt };

pub const registrations = [_]struct { global: bool, mode: Mode, plant: Plant = .none }{
    .{ .global = false, .mode = .reference },
    .{ .global = true, .mode = .reference },
    .{ .global = false, .mode = .frozen },
    .{ .global = true, .mode = .frozen },
    .{ .global = true, .mode = .apart },
    // the same fixture with one builtin of the kernel swapped: the old windows let each one by
    .{ .global = false, .mode = .reference, .plant = .rsqrt },
    .{ .global = false, .mode = .reference, .plant = .sqrt },
};

/// What `replaced` runs: nothing (float64 decides), the frozen baseline kernel, or each stream alone through the plan.
pub const Mode = enum { reference, frozen, apart };

/// ink2_prep as the forward calls it: raw projections in, prepared q and rel out, k and v into the rows' slots.
pub const Prep = struct {
    rig: rig_.Rig,
    kern: A.Kernels,
    up: xpu.Kernel,
    global: bool,
    mode: Mode,
    plant: Plant = .none,
    ctl: ?xpu.Kernel = null, // a planted build of ink2_prep
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    lay: fill_.Layout = undefined,
    raw: [4][]u16 = .{ &.{}, &.{}, &.{}, &.{} }, // q [rows][24][128], k, v [rows][8][128], rel [rows][24][16]
    scales: [2][]u16 = .{ &.{}, &.{} }, // q_scale [24][128], rel_scale [24][16]
    pos: []usize = &.{},
    stream: []usize = &.{},
    zeros: []u8 = &.{},
    pos_in: Ptr = null, // the rows' positions, their segment index, the segments (a control's faulted copy)
    seg_of: Ptr = null,
    segs: Ptr = null,
    seg_zero: Ptr = null, // a stream alone: every row in its segment 0
    base: Ptr = null,
    alone: [3]Ptr = @splat(null), // each stream's segment from row 0
    in: [6]Ptr = @splat(null),
    out: [4]Ptr = @splat(null), // q, rel, kc, vc
    msg: [160]u8 = undefined,

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, global: bool, mode: Mode, plant: Plant) !Prep {
        var kern = try A.Kernels.load(&dev.ctx, rig_.blob(.inkling2), geometry);
        errdefer kern.unload();
        const up = try dev.kernel(.inkling2_upstream, "ink2_prep", .{ 16, 1, 1 });
        const ctl: ?xpu.Kernel = switch (plant) {
            .none => null,
            .rsqrt => try dev.kernel(.prep_rsqrt, "ink2_prep", .{ 16, 1, 1 }),
            .sqrt => try dev.kernel(.prep_sqrt, "ink2_prep", .{ 16, 1, 1 }),
        };
        return .{ .rig = .{ .a = a, .dev = dev }, .kern = kern, .up = up, .global = global, .mode = mode, .plant = plant, .ctl = ctl };
    }

    pub fn deinit(self: *Prep) void {
        self.free();
        self.rig.deinit();
        if (self.ctl) |*k| k.deinit();
        self.up.deinit();
        self.kern.unload();
    }

    fn free(self: *Prep) void {
        const a = self.rig.a;
        for (&self.raw) |*x| a.free(x.*);
        for (&self.scales) |*x| a.free(x.*);
        self.raw = .{ &.{}, &.{}, &.{}, &.{} };
        self.scales = .{ &.{}, &.{} };
        inline for (.{ "pos", "stream", "zeros" }) |f| {
            a.free(@field(self, f));
            @field(self, f) = &.{};
        }
    }

    pub fn kernel(self: *Prep) g.Kernel {
        var spec = prepSpec(self.global, self.mode);
        if (self.plant != .none) spec.name = if (self.plant == .rsqrt) "inkling2 xpu attn ink2_prep sliding with 1 / native sqrt for rsqrt in the value norm" else "inkling2 xpu attn ink2_prep sliding with the native sqrt in the clip";
        return .{ .spec = spec, .ctx = self, .vt = &vt, .control = if (self.plant != .none) .shapes else null };
    }

    const vt = g.hooks(Prep);

    pub fn sizes(self: *const Prep) [4]usize {
        const rows = self.shape.rows;
        const cache = self.lay.streams * kv * @as(usize, self.lay.layer.ring) * D;
        return .{ rows * heads * D, rows * heads * R, cache, cache };
    }

    pub fn count(self: *const Prep) usize {
        const s = self.sizes();
        return s[0] + s[1] + s[2] + s[3];
    }

    /// Projections as N(0, 3) (most heads clip), scales in [0.5, 3); stress: integers to 256, every partial sum exact.
    pub fn prepare(self: *Prep, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.n != heads * D or shape.rows == 0 or shape.k < shape.rows) return false;
        if (self.mode == .apart and shape.rows < 3) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.fill = fill;
        const a = self.rig.a;
        const rows = shape.rows;
        const layer: X.Layer = if (self.global) X.Layer.global(fill_.global_ring) else X.Layer.sliding(1024, 2048);
        const streams: usize = if (self.mode == .apart) 3 else if (rows >= 2 and rows <= 128) 2 else 1;
        self.lay = fill_.Layout.of(layer, rows, shape.k, streams);
        self.pos = try a.alloc(usize, rows);
        self.stream = try a.alloc(usize, rows);
        const pos32 = try a.alloc(i32, 2 * rows);
        defer a.free(pos32);
        for (0..rows) |r| {
            self.stream[r] = self.lay.streamOf(r);
            self.pos[r] = self.lay.posOf(r);
            pos32[r] = @intCast(self.pos[r]);
            pos32[rows + r] = @intCast(self.stream[r]);
        }
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const lens = [4]usize{ rows * heads * D, rows * kv * D, rows * kv * D, rows * heads * R };
        for (&self.raw, lens, 0..) |*x, n, w| {
            x.* = try a.alloc(u16, n);
            for (x.*, 0..) |*v, i| v.* = ref.bits(switch (fill) {
                .stress => @floatFromInt(if (i % 64 == w) @as(i32, 256) else @as(i32, @intCast(rng.uintLessThan(u32, 511))) - 255),
                else => rng.floatNorm(f64) * 3,
            });
        }
        for (&self.scales, [2]usize{ heads * D, heads * R }) |*x, n| {
            x.* = try a.alloc(u16, n);
            for (x.*) |*v| v.* = ref.bits(if (fill == .stress) 1 else 0.5 + 2.5 * rng.float(f64));
        }
        if (fill == .nonfinite) {
            const nan = c.toBf16(std.math.nan(f32));
            const inf = c.toBf16(std.math.inf(f32));
            self.raw[0][(0 * heads + 1) * D + 3] = nan;
            if (rows > 1) self.raw[1][(1 * kv + 0) * D + 5] = inf;
            if (rows > 2) self.raw[2][(2 * kv + 1) * D + 0] = inf | 0x8000;
            if (rows > 2) self.raw[2][(2 * kv + 1) * D + 1] = inf;
            if (rows > 3) self.raw[3][(3 * heads + 0) * R + 2] = nan;
        }
        const segs = self.lay.segs;
        self.pos_in = try self.rig.input(std.mem.sliceAsBytes(pos32[0..rows]));
        self.seg_of = try self.rig.input(std.mem.sliceAsBytes(pos32[rows..]));
        self.segs = try self.rig.input(std.mem.sliceAsBytes(segs[0..streams]));
        for (self.raw, 0..) |x, i| self.in[i] = try self.rig.input(std.mem.sliceAsBytes(x));
        for (self.scales, 0..) |x, i| self.in[4 + i] = try self.rig.input(std.mem.sliceAsBytes(x));
        const sz = self.sizes();
        for (&self.out, sz) |*o, n| o.* = try self.rig.output(n * 2);
        self.zeros = try a.alloc(u8, sz[2] * 2);
        @memset(self.zeros, 0);
        self.base = try self.rig.scratch(self.count() * 2);
        if (self.mode == .apart) {
            @memset(pos32[rows..], 0);
            self.seg_zero = try self.rig.input(std.mem.sliceAsBytes(pos32[rows..]));
            for (self.lay.segs, &self.alone) |s, *x| {
                var one = s;
                one.row0 = 0;
                x.* = try self.rig.input(std.mem.asBytes(&one));
            }
        }
        return true;
    }

    fn config() X.Prep {
        const alpha: f32 = @floatCast(ref.alpha);
        return .{ .qk_clip = @floatCast(ref.qk_clip), .rel_clip = @floatCast(ref.rel_clip), .floor = @floatCast(fill_.floor_pos), .alpha = alpha, .eps = @floatCast(ref.eps) };
    }

    /// The plan's prep over `kern`'s kernels: rows of one call, or one stream alone at its row offsets.
    fn launch(self: *Prep, kern: *const A.Kernels, r: X.Rows, raw: [4]Ptr, q: Ptr, rel: Ptr, kvs: X.Cache) !void {
        try A.prep(kern, self.rig.dev.s, r, self.lay.layer, config(), raw, self.in[4..6].*, q, rel, kvs);
    }

    fn rowSet(self: *const Prep) X.Rows {
        return .{ .rows = @intCast(self.shape.rows), .pos = self.pos_in, .seg_of = self.seg_of, .segs = self.segs, .tiles = null, .n_tiles = 0, .last_pos = @intCast(self.shape.k - 1), .streams = @intCast(self.lay.streams), .row0 = 0 };
    }

    pub fn run(self: *Prep) !void {
        try self.rig.put(self.out[2], self.zeros); // slots no row writes stay 0, so a stray write shows
        try self.rig.put(self.out[3], self.zeros);
        var kern = self.kern;
        if (self.ctl) |k| kern.prep = k;
        try self.launch(&kern, self.rowSet(), self.in[0..4].*, self.out[0], self.out[1], .{ .k = self.out[2], .v = self.out[3] });
        try self.rig.dev.s.synchronize();
    }

    /// The baseline's outputs where `base` holds them, in the order outputBytes gathers them.
    fn placed(self: *const Prep) [4]Ptr {
        const sz = self.sizes();
        return .{ self.base, X.at(self.base, sz[0] * 2), X.at(self.base, (sz[0] + sz[1]) * 2), X.at(self.base, (sz[0] + sz[1] + sz[2]) * 2) };
    }

    /// The frozen ink2_prep on the same rows, or each stream alone through the plan at its row offsets.
    pub fn replaced(self: *Prep) ![]const u8 {
        const to = self.placed();
        try self.rig.put(to[2], self.zeros);
        try self.rig.put(to[3], self.zeros);
        if (self.mode == .frozen) {
            var frozen = self.kern;
            frozen.prep = self.up;
            try self.launch(&frozen, self.rowSet(), self.in[0..4].*, to[0], to[1], .{ .k = to[2], .v = to[3] });
        } else for (self.lay.segs, self.alone) |s, one| {
            const r0: usize = @intCast(s.row0);
            const r: X.Rows = .{ .rows = @intCast(s.n), .pos = X.at(self.pos_in, r0 * 4), .seg_of = self.seg_zero, .segs = one, .tiles = null, .n_tiles = 0, .last_pos = @intCast(s.p0 + s.n - 1), .streams = 1, .row0 = 0 };
            const raw = [4]Ptr{ X.at(self.in[0], r0 * heads * D * 2), X.at(self.in[1], r0 * kv * D * 2), X.at(self.in[2], r0 * kv * D * 2), X.at(self.in[3], r0 * heads * R * 2) };
            try self.launch(&self.kern, r, raw, X.at(to[0], r0 * heads * D * 2), X.at(to[1], r0 * heads * R * 2), .{ .k = to[2], .v = to[3] });
        }
        try self.rig.dev.s.synchronize();
        return self.rig.bytes(self.base, self.count() * 2);
    }

    /// Gate 4 and the shapes' reference: every output as the card makes it (the replay's sums when `sim` is given).
    fn exactOutputs(self: *Prep, ex: []f64, sim: ?exact.Sim) !void {
        try exact.outputs(self, config(), ex, sim);
    }

    pub fn reference(self: *Prep, want: []f64, mag: []f64) !void {
        try self.exactOutputs(want, null);
        for (mag, want) |*m, w| m.* = @abs(w);
    }

    /// No window: the outputs are the card's arithmetic, so the bound is 0.
    pub fn bounds(_: *Prep, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0);
    }

    pub fn intervals(self: *Prep, low: []f64, high: []f64) !void {
        try self.exactOutputs(low, null);
        @memcpy(high, low);
    }

    pub fn simulate(self: *Prep, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.exactOutputs(out, .{ .acc = acc, .order = order });
    }

    /// The stated rule: every output is the card's arithmetic run on the host, the NaN rule included.
    pub fn check(self: *Prep, at: g.Gate) !?[]const u8 {
        const out = try self.rig.outputBytes();
        const ex = try self.rig.a.alloc(f64, self.count());
        defer self.rig.a.free(ex);
        try self.exactOutputs(ex, null);
        var planted: usize = 0;
        for (ex, 0..) |e, i| {
            const got = c.read(.bf16, out, i);
            if (!std.math.isFinite(e)) planted += 1;
            if (std.math.isNan(e) and std.math.isNan(got)) continue;
            if (got != e or std.math.signbit(got) != std.math.signbit(e))
                return std.fmt.bufPrint(&self.msg, "output {d} is {e} where the card's arithmetic on the host gives {e}", .{ i, got, e }) catch "an output differs";
        }
        if (at == .nonfinite and planted == 0) return "the planted values give no non-finite output: no proof";
        return null;
    }
};

const table_shapes = [_]c.Shape{ .{ .rows = 16, .n = heads * ref.extent, .k = R }, .{ .rows = 2048, .n = heads * ref.extent, .k = R }, .{ .rows = 1, .n = heads * ref.extent, .k = R }, .{ .rows = 128, .n = heads * ref.extent, .k = R } };

fn depthTable(_: c.Shape) usize {
    return R; // a product and an add a rel value, in tap order
}

pub fn tableSpec(frozen: bool) c.Spec {
    const name = if (frozen) "inkling2 xpu attn ink2_rel_table against the frozen ink-xpu-baseline kernel" else "inkling2 xpu attn ink2_rel_table (bf16 bias of each (row, head) at distances 0..1023)";
    const base = "ink-xpu-baseline's ink2_rel_table, frozen in contract_inkling2_upstream.cl";
    return .{ .name = name, .accum = .f32, .depth = depthTable, .out = .bf16, .served = &table_shapes, .replaces = if (frozen) base else null };
}

/// ink2_rel_table: tab[rh][d] = bf16(sum_j rel[rh][j] proj[j][d]), proj the layer's rel_logits_proj [16][1024].
pub const Table = struct {
    rig: rig_.Rig,
    kern: A.Kernels,
    up: xpu.Kernel,
    frozen: bool = false, // replaces the baseline kernel, else the host model decides
    tamper: bool = false, // a control: one output one bf16 step off, as a one-ulp regression would leave it
    shape: c.Shape = undefined,
    rel: []u16 = &.{},
    proj: []u16 = &.{},
    in: [2]Ptr = @splat(null), // rel, proj
    out: Ptr = null,
    base: Ptr = null,

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, frozen: bool, tamper: bool) !Table {
        var kern = try A.Kernels.load(&dev.ctx, rig_.blob(.inkling2), geometry);
        errdefer kern.unload();
        const up = try dev.kernel(.inkling2_upstream, "ink2_rel_table", .{ 256, 1, 1 });
        return .{ .rig = .{ .a = a, .dev = dev }, .kern = kern, .up = up, .frozen = frozen, .tamper = tamper };
    }

    pub fn deinit(self: *Table) void {
        const a = self.rig.a;
        a.free(self.rel);
        a.free(self.proj);
        self.rig.deinit();
        self.up.deinit();
        self.kern.unload();
    }

    pub fn kernel(self: *Table) g.Kernel {
        var spec = tableSpec(self.frozen);
        if (self.tamper) spec.name = "inkling2 xpu attn ink2_rel_table with one output a bf16 step off";
        return .{ .spec = spec, .ctx = self, .vt = &vt, .control = if (self.tamper) .shapes else null };
    }

    const vt = g.hooks(Table);

    pub fn count(self: *const Table) usize {
        return self.shape.rows * heads * ref.extent;
    }

    /// rel as prep leaves it (clipped to 8), proj N(0, 0.5); stress: 512 x odd mirrored a step along, proj 1 or 2.
    pub fn prepare(self: *Table, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.n != heads * ref.extent or shape.k != R or shape.rows == 0) return false;
        const a = self.rig.a;
        a.free(self.rel);
        a.free(self.proj);
        self.rel = &.{};
        self.proj = &.{};
        self.rig.reset();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = shape.rows * heads;
        self.rel = try a.alloc(u16, n * R);
        self.proj = try a.alloc(u16, R * ref.extent);
        for (self.proj, 0..) |*p, i| p.* = ref.bits(if (fill == .stress) projStress(i / ref.extent, i % ref.extent) else rng.floatNorm(f64) * 0.5);
        var x: [R]f64 = undefined;
        for (0..n) |rh| {
            for (&x, 0..) |*v, j| v.* = if (fill == .stress) relStress(rh, j) else rng.floatNorm(f64);
            const f = if (fill == .stress) 1 else ref.clipFactor(&x, ref.rel_clip);
            for (self.rel[rh * R ..][0..R], x) |*o, v| o.* = ref.bits(v * f);
        }
        if (fill == .nonfinite) {
            self.rel[0 * R + 3] = c.toBf16(std.math.nan(f32));
            self.rel[1 * R + 5] = c.toBf16(std.math.inf(f32));
            self.rel[2 * R + 0] = c.toBf16(std.math.inf(f32));
            self.rel[2 * R + 1] = c.toBf16(-std.math.inf(f32));
        }
        self.in[0] = try self.rig.input(std.mem.sliceAsBytes(self.rel));
        self.in[1] = try self.rig.input(std.mem.sliceAsBytes(self.proj));
        self.out = try self.rig.output(self.count() * 2);
        self.base = try self.rig.scratch(self.count() * 2);
        return true;
    }

    fn projStress(j: usize, d: usize) f64 {
        const jj = if (j >= 8) (j - 8 + 1) % 8 else j;
        return @floatFromInt(1 + (jj * 7 + d) % 2);
    }

    fn relStress(rh: usize, j: usize) f64 {
        if (j < 8) return 512 * @as(f64, @floatFromInt(2 * ((rh * 5 + j * 3) % 64) + 1));
        return -relStress(rh, (j - 8 + 1) % 8) + @as(f64, if (j == 8) 512 else 0);
    }

    fn launch(self: *Table, kern: *const A.Kernels, out: Ptr) !void {
        const r: X.Rows = .{ .rows = @intCast(self.shape.rows), .pos = null, .seg_of = null, .segs = null, .tiles = null, .n_tiles = 0, .last_pos = 0, .streams = 1, .row0 = 0 };
        try A.relTable(kern, self.rig.dev.s, r, self.in[0], self.in[1], out);
        try self.rig.dev.s.synchronize();
    }

    pub fn run(self: *Table) !void {
        try self.launch(&self.kern, self.out);
        if (self.tamper) {
            const first = std.mem.readInt(u16, (try self.rig.bytes(self.out, 2))[0..2], .little);
            var bits: [2]u8 = undefined;
            std.mem.writeInt(u16, &bits, first +% 1, .little);
            try self.rig.put(self.out, &bits);
        }
    }

    /// The frozen ink2_rel_table on the true proj.
    pub fn replaced(self: *Table) ![]const u8 {
        var frozen = self.kern;
        frozen.rel_table = self.up;
        try self.launch(&frozen, self.base);
        return self.rig.bytes(self.base, self.count() * 2);
    }

    fn terms(self: *const Table, o: usize, t: *[R]f64) void {
        const rh = o / ref.extent;
        const d = o % ref.extent;
        for (t, 0..) |*v, j| v.* = ref.bf(self.rel[rh * R + j]) * ref.bf(self.proj[j * ref.extent + d]); // exact in fp32
    }

    /// One output as the kernel makes it: 16 exact products added in tap order in fp32, then one bf16 rounding.
    fn exactAt(self: *const Table, o: usize, acc: ?c.Accum, order: g.Order) f64 {
        var t: [R]f64 = undefined;
        self.terms(o, &t);
        const sum: f32 = if (acc) |k| @floatCast(contract.rows.sumIn(k, order, &t)) else blk: {
            var s: f32 = 0;
            for (t) |v| s += @floatCast(v);
            break :blk s;
        };
        return probe.bf32(probe.toBf(sum));
    }

    pub fn reference(self: *Table, want: []f64, mag: []f64) !void {
        for (want, mag, 0..) |*w, *m, o| {
            w.* = self.exactAt(o, null, .sequential);
            m.* = @abs(w.*);
        }
    }

    /// No window: the kernel's arithmetic is fp32 products and sums in tap order, nothing the host cannot reproduce.
    pub fn bounds(_: *Table, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0);
    }

    pub fn simulate(self: *Table, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (out, 0..) |*v, o| v.* = self.exactAt(o, acc, order);
    }
};
