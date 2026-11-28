//! Inkling 2's HIP logits (zig/kernels/hip/inkling2/logits.hip) under the contract at both checkpoints.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const K = @import("inkling2_logits_hip");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const ref = @import("contract_inkling2_logits_ref.zig");
const q4 = @import("contract_inkling2_dense_ref.zig");
const bf = @import("bf16_round");

const c = core.contract.spec;
const g = core.contract.gates;
const threads = core.contract.reference_threads;

/// The `inkling2_logits` contract entry (contract_families.zig): each kernel at both geometries, then the controls.
pub fn run(a: std.mem.Allocator, _: std.Io, profile: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var k = try K.Kernels.load(&r, hip.kernels.images[@backingInt(hip.kernels.Group.inkling2_logits)]);
    defer k.unload();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try a.create(Set);
    defer a.destroy(set);
    set.* = .{};
    defer set.deinit(a);
    try set.init(a, &r, s, &k, profile, &list);
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x6c67, &t);
    return t;
}

const geo_names = [ref.geometries.len][]const u8{ "Mini", "tiny-inkling2-mini" };

/// Rows ahead of a call's first row in its x buffer, NaN, so an unembed that ignores head0 reads them.
const head0 = 2;

const nan_rule = "each output is NaN where the host model's is, and every other output has its bits";

/// A checkpoint's unembed weights [unpadded][hidden]: bf16 noise (some -0), the cell columns first.
pub const Weights = struct {
    w: []u16 = &.{},

    pub fn make(a: std.mem.Allocator, geo: K.Geometry, seed: u64) !Weights {
        const w = try a.alloc(u16, @as(usize, geo.unpadded) * geo.hidden);
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        for (w, 0..) |*v, e| v.* = if (e % 61 == 7) 0x8000 else bf.bits(r.floatNorm(f32));
        ref.cellColumns(w, geo.hidden);
        return .{ .w = w };
    }

    pub fn deinit(x: *Weights, a: std.mem.Allocator) void {
        a.free(x.w);
        x.* = .{};
    }
};

const full_rows = [_]usize{ 1, 2, 4, 8, 16, 17, 128 };
const smoke_rows = [_]usize{ 1, 4, 16 };

fn unembedShapes(comptime rows: []const usize) [ref.geometries.len][rows.len]c.Shape {
    var out: [ref.geometries.len][rows.len]c.Shape = undefined;
    for (ref.geometries, &out) |geo, *list| for (list, rows) |*x, n| {
        x.* = .{ .rows = n, .n = geo.unpadded, .k = geo.hidden };
    };
    return out;
}

const unembed_full = unembedShapes(&full_rows);
const unembed_smoke = unembedShapes(&smoke_rows);

fn unembedLabel(geo: usize, which: K.Plant) []const u8 {
    const served = [2][]const u8{
        "inkling2_logits hip tf_ink2_logits (Mini's unembed: 200,058 capped logits over 2,304)",
        "inkling2_logits hip tf_ink2_logits (tiny-inkling2-mini's unembed: 200,058 capped logits over 256)",
    };
    const controls = [2][4][]const u8{
        .{
            "control: inkling2_logits hip logits at Mini with the device's tanhf for ztanh",
            "control: inkling2_logits hip logits at Mini with the cap applied before the bf16 round",
            "control: inkling2_logits hip logits at Mini dividing as x * (1 / cap)",
            "control: inkling2_logits hip logits at Mini with W32 lanes for HIP-DOT-Q4's chains",
        },
        .{
            "control: inkling2_logits hip logits at tiny-inkling2-mini with the device's tanhf for ztanh",
            "control: inkling2_logits hip logits at tiny-inkling2-mini with the cap applied before the bf16 round",
            "control: inkling2_logits hip logits at tiny-inkling2-mini dividing as x * (1 / cap)",
            "control: inkling2_logits hip logits at tiny-inkling2-mini with W32 lanes for HIP-DOT-Q4's chains",
        },
    };
    if (which == .served) return served[geo];
    return controls[geo][@backingInt(which) - 1];
}

/// The longest chain of roundings in a logit's dot: a chain's k / 4 steps, then the join's two adds.
fn dotDepth(s: c.Shape) usize {
    return s.k / @import("inkling2_dense_hip").chains + 2;
}

fn none(_: c.Shape) usize {
    return 0;
}

fn ints(v: f32) u32 {
    return @bitCast(v);
}

/// One unembed registration: a geometry through the served kernel or a control, with the buffers it owns.
pub const Unembed = struct {
    rig: Rig,
    k: *const K.Kernels,
    geo: usize,
    which: K.Plant = .served,
    profile: Profile = .full,
    shared: *const Weights,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    x: []u16 = &.{},
    xf: []f32 = &.{},
    own: []u16 = &.{},
    want: []f32 = &.{},
    dev: struct { x: u64 = 0, w: u64 = 0, out: u64 = 0 } = .{},
    msg: [240]u8 = undefined,

    pub fn deinit(self: *Unembed) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Unembed) void {
        const a = self.rig.a;
        a.free(self.x);
        a.free(self.xf);
        a.free(self.own);
        a.free(self.want);
        self.x = &.{};
        self.xf = &.{};
        self.own = &.{};
        self.want = &.{};
    }

    fn geometry(self: *const Unembed) K.Geometry {
        return ref.geometries[self.geo];
    }

    pub fn kernel(self: *Unembed) g.Kernel {
        const served = if (self.profile == .full) &unembed_full[self.geo] else &unembed_smoke[self.geo];
        const s: c.Spec = .{
            .name = unembedLabel(self.geo, self.which),
            .accum = .f32,
            .depth = dotDepth,
            .out = .f32,
            .served = served,
            .nan = .{ .stated = nan_rule },
            .tiles = .{ .{}, .{ .size = 256 }, .{} },
        };
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.which == .served) null else .shapes };
    }

    const vt = g.hooks(Unembed);

    /// The weights the call reads: its first shape.n columns of the shared ones, or gate 4's own.
    fn weights(self: *const Unembed) []const u16 {
        if (self.fill == .stress) return self.own;
        return self.shared.w[0 .. self.shape.n * self.shape.k];
    }

    pub fn count(self: *const Unembed) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn prepare(self: *Unembed, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const geo = self.geometry();
        if (shape.rows == 0 or shape.rows > K.max_rows or shape.n == 0 or shape.n > geo.unpadded or shape.k != geo.hidden) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.fill = fill;
        const a = self.rig.a;
        const k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        self.x = try a.alloc(u16, shape.rows * k);
        self.xf = try a.alloc(f32, shape.rows * k);
        if (fill == .stress) {
            self.own = try a.alloc(u16, shape.n * k);
            q4.signs(r, self.x);
            q4.signs(r, self.own);
            q4.plant(self.own[0..k], self.x[0..k]); // column 0 against row 0
        } else make(self, r);
        q4.widen(self.xf, self.x);
        const junk = try a.alloc(u16, (head0 + shape.rows) * k);
        defer a.free(junk);
        @memset(junk[0 .. head0 * k], 0x7fc1);
        @memcpy(junk[head0 * k ..], self.x);
        self.dev.x = try self.rig.input(std.mem.sliceAsBytes(junk));
        self.dev.w = try self.rig.input(std.mem.sliceAsBytes(self.weights()));
        self.dev.out = try self.rig.output(shape.rows * shape.n * 4);
        return true;
    }

    pub fn run(self: *Unembed) !void {
        const s = self.shape;
        const call: K.Call = .{ .x = self.dev.x, .head0 = head0, .rows = @intCast(s.rows), .w = self.dev.w, .n = @intCast(s.n), .k = @intCast(s.k), .cap = self.geometry().cap, .out = self.dev.out };
        try K.logitsAs(self.k, self.rig.s, self.which, call);
        try self.rig.s.synchronize();
    }

    fn expected(self: *Unembed) ![]const f32 {
        if (self.want.len == self.count()) return self.want;
        self.want = try self.rig.a.alloc(f32, self.count());
        const s = self.shape;
        try ref.logits(self.rig.a, .{ .x = self.x, .w = self.weights(), .rows = s.rows, .n = s.n, .k = s.k, .cap = self.geometry().cap }, self.want);
        return self.want;
    }

    pub fn reference(self: *Unembed, out: []f64, mag: []f64) !void {
        for (try self.expected(), out, mag) |w, *o, *m| {
            o.* = w;
            m.* = @abs(o.*);
        }
    }

    const SimJob = struct {
        u: *const Unembed,
        acc: c.Accum,
        order: g.Order,
        lo: usize,
        hi: usize,
        out: []f64,
        terms: []f64,

        pub fn run(j: *SimJob) void {
            const s = j.u.shape;
            const w = j.u.weights();
            for (j.lo..j.hi) |col| for (0..s.rows) |r| {
                j.out[r * s.n + col] = ref.simulate(j.acc, j.order, j.u.xf[r * s.k ..][0..s.k], w[col * s.k ..][0..s.k], j.u.geometry().cap, j.terms);
            };
        }
    };

    /// Gate 4: every logit with its dot's sums in `acc` and `order` (the stress rows make fp32 exact in any order).
    pub fn simulate(self: *Unembed, acc: c.Accum, order: g.Order, out: []f64) !void {
        const n = threads.count(threads.maximum, self.shape.n);
        const terms = try self.rig.a.alloc(f64, n * self.shape.k);
        defer self.rig.a.free(terms);
        var jobs: [threads.maximum]SimJob = undefined;
        for (jobs[0..n], 0..) |*j, i| {
            const at = self.shape.k * i;
            j.* = .{ .u = self, .acc = acc, .order = order, .lo = self.shape.n * i / n, .hi = self.shape.n * (i + 1) / n, .out = out, .terms = terms[at .. at + self.shape.k] };
        }
        threads.run(SimJob, jobs[0..n], .normal);
    }

    /// Every logit's bits against the host model's, NaN as a class.
    pub fn check(self: *Unembed, at: g.Gate) !?[]const u8 {
        const want = try self.expected();
        const got = try self.rig.outputBytes();
        var nans: usize = 0;
        for (want, 0..) |w, i| {
            const v: f32 = @bitCast(std.mem.readInt(u32, got[4 * i ..][0..4], .little));
            if (!q4.same32(v, w)) {
                const fmt = "at {d} rows, row {d} column {d} is {e} (0x{x}) where HIP-DOT-Q4 and HIP-SOFTCAP-Z give {e} (0x{x})";
                const args = .{ self.shape.rows, i / self.shape.n, i % self.shape.n, v, ints(v), w, ints(w) };
                return std.fmt.bufPrint(&self.msg, fmt, args) catch "a logit differs";
            }
            nans += @intFromBool(std.math.isNan(w));
        }
        if (at == .nonfinite and (nans == 0 or nans == want.len)) return "the planted values give no mix of NaN and finite logits: no proof";
        return null;
    }
};

/// The unembed's x rows: random bf16 (some -0, some large), the last row the cell row; gate 1's NaN and infinities.
fn make(m: *Unembed, r: std.Random) void {
    const k = m.shape.k;
    const rows = m.shape.rows;
    for (m.x, 0..) |*v, i| {
        const big: f32 = if (i % 97 == 0) 40 else 3;
        v.* = if (i % 89 == 5) 0x8000 else bf.bits(r.floatNorm(f32) * big);
    }
    ref.cellRow(m.x[(rows - 1) * k ..][0..k]);
    if (m.fill == .nonfinite) {
        m.x[1 * k + 5] = bf.bits(std.math.nan(f32)); // row 1: every logit NaN
        m.x[2 * k + 7] = bf.bits(std.math.inf(f32)); // row 2: an infinite input, capped to 30 or NaN against a zero
        m.x[3 * k + 9] = bf.bits(-std.math.inf(f32));
    }
}

const pick_base = 5;
/// Columns past n in each pick and bf16 rows' x row, NaN, so a kernel reading past n picks or rounds them.
const pick_pad = 64;

const pick_rule = "HIP-TOP1: a NaN ahead of every value, then the larger value, then the lower id";
const pick_full = [_]c.Shape{
    .{ .rows = 1, .n = 200058, .k = 0 },
    .{ .rows = 4, .n = 200058, .k = 0 },
    .{ .rows = 16, .n = 200058, .k = 0 },
    .{ .rows = 128, .n = 200058, .k = 0 },
};
const pick_smoke = pick_full[0..2];

fn pickLabel(which: K.PickPlant) []const u8 {
    return switch (which) {
        .served => "inkling2_logits hip tf_ink2_top1 (greedy picks over 200,058 logits, a NaN first, then the larger, then the lower id)",
        .high_id => "control: inkling2_logits hip top1 with ties going to the higher id",
        .nan_last => "control: inkling2_logits hip top1 comparing a NaN as the hardware does, so never first",
    };
}

/// One greedy pick registration: rows of eighths with ties, a NaN row, a signed-zero row and an all -inf row.
pub const Pick = struct {
    rig: Rig,
    k: *const K.Kernels,
    which: K.PickPlant = .served,
    profile: Profile = .full,
    shape: c.Shape = undefined,
    x: []f32 = &.{},
    dev: struct { x: u64 = 0, val: u64 = 0, id: u64 = 0 } = .{},
    msg: [200]u8 = undefined,

    pub fn deinit(self: *Pick) void {
        self.rig.a.free(self.x);
        self.rig.deinit();
    }

    pub fn kernel(self: *Pick) g.Kernel {
        const s: c.Spec = .{
            .name = pickLabel(self.which),
            .accum = .none,
            .depth = none,
            .out = .raw,
            .served = if (self.profile == .full) &pick_full else pick_smoke,
            .nan = .{ .stated = pick_rule },
            .tiles = .{ .{}, .{ .size = K.pick_threads }, .{} },
        };
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.which == .served) null else .shapes };
    }

    const vt = g.hooks(Pick);

    fn stride(self: *const Pick) usize {
        return self.shape.n + pick_pad;
    }

    pub fn count(self: *const Pick) usize {
        return self.shape.rows * 8;
    }

    pub fn prepare(self: *Pick, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > K.max_rows or shape.n == 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.a;
        a.free(self.x);
        const n = shape.n;
        const w = n + pick_pad;
        self.x = try a.alloc(f32, shape.rows * w);
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        for (self.x) |*v| v.* = @as(f32, @floatFromInt(r.uintLessThan(u32, 256))) / 8 - 16;
        const rows = shape.rows;
        if (rows >= 2) { // the last row: two NaNs, the lower id first
            const row = self.x[(rows - 1) * w ..];
            row[n * 2 / 3] = std.math.nan(f32);
            row[n / 4] = -std.math.nan(f32);
        }
        if (rows >= 3) { // row 1: all negative but -0 and +0, equal, so the lower id
            const row = self.x[w..][0..n];
            for (row) |*v| v.* = -@abs(v.*) - 0.125;
            row[n / 5] = -0.0;
            row[n / 2] = 0;
        }
        if (rows >= 4) @memset(self.x[2 * w ..][0..n], -std.math.inf(f32)); // row 2: all -inf, so column 0
        if (fill == .nonfinite) {
            self.x[n / 7] = std.math.inf(f32);
            if (n > 1) self.x[n - 1] = -std.math.inf(f32);
        }
        for (0..rows) |row| @memset(self.x[row * w + n ..][0..pick_pad], std.math.nan(f32));
        self.dev.x = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.dev.val = try self.rig.output(rows * 4);
        self.dev.id = try self.rig.output(rows * 4);
        return true;
    }

    pub fn run(self: *Pick) !void {
        const s = self.shape;
        try K.top1As(self.k, self.rig.s, self.which, .{ .x = self.dev.x, .stride = @intCast(self.stride()), .n = @intCast(s.n), .rows = @intCast(s.rows), .base = pick_base, .val = self.dev.val, .id = self.dev.id });
        try self.rig.s.synchronize();
    }

    pub fn reference(_: *Pick, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    /// Each row's id against HIP-TOP1 over its first n columns plus the base, and its value's bits (NaN as a class).
    pub fn check(self: *Pick, _: g.Gate) !?[]const u8 {
        const s = self.shape;
        const got = try self.rig.bytes(self.dev.id, s.rows * 4);
        const ids = try self.rig.a.dupe(u8, got);
        defer self.rig.a.free(ids);
        const vals = try self.rig.bytes(self.dev.val, s.rows * 4);
        for (0..s.rows) |r| {
            const row = self.x[r * self.stride() ..][0..s.n];
            const at = ref.top1(.top1, row);
            const id = std.mem.readInt(i32, ids[4 * r ..][0..4], .little);
            const v: f32 = @bitCast(std.mem.readInt(u32, vals[4 * r ..][0..4], .little));
            if (id != @as(i32, @intCast(at + pick_base)) or !q4.same32(v, row[at])) {
                const fmt = "row {d} of {d} picks id {d} ({e}) where HIP-TOP1 picks {d} ({e})";
                return std.fmt.bufPrint(&self.msg, fmt, .{ r, s.rows, id, v, at + pick_base, row[at] }) catch "a pick differs";
            }
        }
        return null;
    }
};

const rows_rule = "every NaN rounds to 0x7fc0, every padded column is -inf, and the out row outside the window is untouched";
const rows_full = [_]c.Shape{
    .{ .rows = 1, .n = 200058, .k = 0 },
    .{ .rows = 4, .n = 200058, .k = 0 },
    .{ .rows = 128, .n = 200058, .k = 0 },
};
const rows_smoke = rows_full[0..2];
/// The drawer's rows: vocab_size wide, at a nonzero column, inside a wider out row.
const rows_col0 = 16;
const rows_padding = 201024 - 200058;
const rows_tail = 32;

fn rowsLabel(which: K.RowsPlant) []const u8 {
    return switch (which) {
        .served => "inkling2_logits hip tf_ink2_tobf (bf16 rows of 200,058 logits padded to 201,024 with -inf)",
        .truncate => "control: inkling2_logits hip tobf truncating instead of rounding to nearest even",
    };
}

/// One bf16 rows registration: fp32 bit patterns of every class, exact bf16 ties among them.
pub const Bf16Rows = struct {
    rig: Rig,
    k: *const K.Kernels,
    which: K.RowsPlant = .served,
    profile: Profile = .full,
    shape: c.Shape = undefined,
    x: []f32 = &.{},
    dev: struct { x: u64 = 0, out: u64 = 0 } = .{},
    msg: [200]u8 = undefined,

    pub fn deinit(self: *Bf16Rows) void {
        self.rig.a.free(self.x);
        self.rig.deinit();
    }

    pub fn kernel(self: *Bf16Rows) g.Kernel {
        const s: c.Spec = .{
            .name = rowsLabel(self.which),
            .accum = .none,
            .depth = none,
            .out = .raw,
            .served = if (self.profile == .full) &rows_full else rows_smoke,
            .nan = .{ .stated = rows_rule },
            .tiles = .{ .{}, .{ .size = K.bf16_threads }, .{} },
        };
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.which == .served) null else .shapes };
    }

    const vt = g.hooks(Bf16Rows);

    fn stride(self: *const Bf16Rows) usize {
        return self.shape.n + pick_pad;
    }

    fn width(self: *const Bf16Rows) usize {
        return self.shape.n + rows_padding;
    }

    fn outStride(self: *const Bf16Rows) usize {
        return rows_col0 + self.width() + rows_tail;
    }

    pub fn count(self: *const Bf16Rows) usize {
        return self.shape.rows * self.outStride();
    }

    pub fn prepare(self: *Bf16Rows, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > K.max_rows or shape.n == 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.a;
        a.free(self.x);
        self.x = try a.alloc(f32, shape.rows * self.stride());
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        for (self.x, 0..) |*v, i| {
            const bits = r.int(u32);
            // every 7th an exact tie between two bf16 values, every 13th a NaN with a payload
            v.* = @bitCast(if (i % 7 == 3) (bits & 0xffff0000) | 0x8000 else if (i % 13 == 5) bits | 0x7f800001 else bits);
        }
        if (fill == .nonfinite) for (self.x, 0..) |*v, i| {
            if (i % 5 == 0) v.* = if (i % 2 == 0) std.math.inf(f32) else -std.math.inf(f32);
        };
        for (0..shape.rows) |row| @memset(self.x[row * self.stride() + shape.n ..][0..pick_pad], std.math.nan(f32));
        self.dev.x = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.dev.out = try self.rig.output(self.count() * 2);
        return true;
    }

    pub fn run(self: *Bf16Rows) !void {
        const s = self.shape;
        const call: K.Bf16Rows = .{ .x = self.dev.x, .stride = @intCast(self.stride()), .n = @intCast(s.n), .rows = @intCast(s.rows), .out = self.dev.out, .out_stride = @intCast(self.outStride()), .col0 = rows_col0, .width = @intCast(self.width()) };
        try K.tobfAs(self.k, self.rig.s, self.which, call);
        try self.rig.s.synchronize();
    }

    pub fn reference(_: *Bf16Rows, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    /// Each out element's bits: the rounded logit, -inf past n, the poison outside [col0, col0 + width).
    pub fn check(self: *Bf16Rows, _: g.Gate) !?[]const u8 {
        const s = self.shape;
        const got = try self.rig.outputBytes();
        for (0..s.rows) |r| for (0..self.outStride()) |j| {
            const at = r * self.outStride() + j;
            const v = std.mem.readInt(u16, got[2 * at ..][0..2], .little);
            const want: u16 = if (j < rows_col0 or j >= rows_col0 + self.width()) 0xffff else if (j - rows_col0 < s.n) ref.bf16Of(.rne, self.x[r * self.stride() + j - rows_col0]) else ref.padded;
            if (v != want) {
                const fmt = "row {d} out column {d} is 0x{x:0>4} where the rule gives 0x{x:0>4}";
                return std.fmt.bufPrint(&self.msg, fmt, .{ r, j, v, want }) catch "a bf16 differs";
            }
        };
        return null;
    }
};

/// Every registration, each with its own buffers: the served kernels first, then the controls.
pub const Set = struct {
    weights: [ref.geometries.len]Weights = @splat(.{}),
    unembed: [ref.geometries.len]Unembed = undefined,
    unembed_controls: [ref.geometries.len][4]Unembed = undefined,
    pick: [3]Pick = undefined,
    rows: [2]Bf16Rows = undefined,
    made: bool = false,

    pub fn init(set: *Set, a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, k: *const K.Kernels, profile: Profile, list: *std.ArrayList(g.Kernel)) !void {
        for (&set.weights, ref.geometries, 0..) |*w, geo, gi| w.* = try Weights.make(a, geo, 0x756e + gi);
        const rig: Rig = .{ .a = a, .r = r, .s = s };
        for (&set.unembed, 0..) |*x, gi| x.* = .{ .rig = rig, .k = k, .geo = gi, .profile = profile, .shared = &set.weights[gi] };
        for (&set.unembed_controls, 0..) |*row, gi| for (row, 0..) |*x, i| {
            x.* = .{ .rig = rig, .k = k, .geo = gi, .which = @fromBackingInt(@intCast(i + 1)), .profile = profile, .shared = &set.weights[gi] };
        };
        for (&set.pick, 0..) |*x, i| x.* = .{ .rig = rig, .k = k, .which = @fromBackingInt(@intCast(i)), .profile = profile };
        for (&set.rows, 0..) |*x, i| x.* = .{ .rig = rig, .k = k, .which = @fromBackingInt(@intCast(i)), .profile = profile };
        set.made = true;
        for (&set.unembed) |*x| try list.append(a, x.kernel());
        try list.append(a, set.pick[0].kernel());
        try list.append(a, set.rows[0].kernel());
        for (&set.unembed_controls) |*row| for (row) |*x| try list.append(a, x.kernel());
        for (set.pick[1..]) |*x| try list.append(a, x.kernel());
        try list.append(a, set.rows[1].kernel());
    }

    pub fn deinit(set: *Set, a: std.mem.Allocator) void {
        for (&set.weights) |*w| w.deinit(a);
        if (!set.made) return;
        for (&set.unembed) |*x| x.deinit();
        for (&set.unembed_controls) |*row| for (row) |*x| x.deinit();
        for (&set.pick) |*x| x.deinit();
        for (&set.rows) |*x| x.deinit();
        set.made = false;
    }
};

test {
    _ = @import("contract_inkling2_logits_ref.zig");
}
