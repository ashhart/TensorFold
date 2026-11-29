//! Inkling 2's HIP norm group (zig/kernels/hip/inkling2/norms.hip) under the contract: its norms and residuals.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const K = @import("inkling2_norms_hip");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const ref = @import("contract_inkling2_norms_ref.zig");
const w32 = @import("contract_inkling2_norms_w32.zig");
const bf = @import("bf16_round");

const c = core.contract.spec;
const g = core.contract.gates;

/// The `inkling2_norms` contract entry (contract_families.zig): every call at each geometry, then the controls.
pub fn run(a: std.mem.Allocator, _: std.Io, profile: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var k = try K.Kernels.load(&r, hip.kernels.images[@backingInt(hip.kernels.Group.inkling2_norms)]);
    defer k.unload();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try a.create(Set);
    defer a.destroy(set);
    set.* = .{};
    defer set.deinit();
    try set.init(a, &r, s, &k, profile, &list);
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x6e72, &t);
    return t;
}

const plans = @import("contract_inkling2_norms_plan.zig");
const Kind = plans.Kind;
const geos = plans.geos;
const plan = plans.plan;

const nan_rule = "each output is NaN where the host model's is, and every other output has its bits";
const bf16_why = "the bf16 output's rounding hides bf16 sums of squares; fp16 overflowing on the stress rows' squares is shown";
const eps_why = "a nondefault eps, its stress rows' mean + eps exactly 1; the checkpoints' registrations show the margins";

/// The longest chain of roundings: rho's W32 sum, the logits' and the shares' chains.
fn depth(s: c.Shape) usize {
    return 2 * w32.depthW32(s.k) + s.n + 2;
}

/// Rows of the embedding's table: the probe row first, then the nonfinite rows' and random ones.
const table_rows = 37;
/// The row the invariance cell runs alone, against its row of the 64-row call.
const solo_row = 37;
const solo_rows = 64;

pub const Case = struct {
    rig: Rig,
    k: *const K.Kernels,
    name: []const u8,
    geo: usize,
    kind: Kind,
    which: K.Plant = .served,
    profile: Profile = .full,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    /// bf16 sources [rows][hidden] (the embedding's table [table_rows][hidden] at 0), an f32 partial, the f32 views.
    bank: [K.max_sources][]u16 = @splat(&.{}),
    part32: []f32 = &.{},
    xf: [K.max_sources][]f32 = @splat(&.{}),
    query: []f32 = &.{},
    norms: [K.max_queries][]u16 = @splat(&.{}),
    ids: []i32 = &.{},
    want: []align(4) u8 = &.{},
    dev: struct { src: [K.max_sources]u64 = @splat(0), query: u64 = 0, norms: [K.max_queries]u64 = @splat(0), ids: u64 = 0, out: u64 = 0 } = .{},
    msg: [240]u8 = undefined,

    pub fn deinit(self: *Case) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Case) void {
        const a = self.rig.a;
        for (&self.bank, &self.xf) |*b, *x| {
            a.free(b.*);
            a.free(x.*);
            b.* = &.{};
            x.* = &.{};
        }
        for (&self.norms) |*w| {
            a.free(w.*);
            w.* = &.{};
        }
        a.free(self.part32);
        a.free(self.query);
        a.free(self.ids);
        a.free(self.want);
        self.part32 = &.{};
        self.query = &.{};
        self.ids = &.{};
        self.want = &.{};
    }

    fn geometry(self: *const Case) K.Geometry {
        return geos[self.geo];
    }

    fn hidden(self: *const Case) usize {
        return self.geometry().hidden;
    }

    fn eps(self: *const Case) f32 {
        return self.geometry().eps;
    }

    fn sources(self: *const Case) usize {
        return if (self.kind.single()) 1 else self.shape.n;
    }

    fn outSize(self: *const Case) usize {
        return if (self.kind.kernel() == .ar) 4 else 2;
    }

    pub fn kernel(self: *Case) g.Kernel {
        const single = self.kind.single();
        const ar = self.kind.kernel() == .ar;
        const sums: c.Sums = if (self.eps() != ref.eps) .{ .f16 = 0, .bf16 = 0, .why = eps_why } else if (ar) .{} else .{ .f16 = 100, .bf16 = 0, .why = bf16_why };
        const s: c.Spec = .{
            .name = self.name,
            .accum = .f32,
            .depth = depth,
            .ops = if (single) 8 else 24,
            .out = if (ar) .f32 else .bf16,
            .served = plans.shapesOf(self.profile, self.geo, single),
            .nan = .{ .stated = nan_rule },
            .sums = sums,
        };
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.which == .served) null else .shapes };
    }

    const vt = g.hooks(Case);

    pub fn count(self: *const Case) usize {
        return self.kind.queries() * self.shape.rows * self.hidden();
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const H = self.hidden();
        const single = self.kind.single();
        if (shape.rows == 0 or shape.rows > K.max_rows or shape.k != H) return false;
        if (if (single) shape.n != 1 else shape.n == 0 or shape.n > K.max_sources) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        if (self.kind == .embed) try self.makeEmbed(r) else try self.makeSources(r);
        try self.upload();
        return true;
    }

    /// Each source's rows (an f32 partial last), the queries and norms, the cells, and gate 1's and gate 4's fills.
    fn makeSources(self: *Case, r: std.Random) !void {
        const a = self.rig.a;
        const H = self.hidden();
        const rows = self.shape.rows;
        const n = self.sources();
        const nq = self.kind.queries();
        for (0..n) |j| {
            const f32_src = j == n - 1 and self.kind.f32Partial();
            self.xf[j] = try a.alloc(f32, rows * H);
            if (f32_src) self.part32 = try a.alloc(f32, rows * H) else self.bank[j] = try a.alloc(u16, rows * H);
        }
        self.query = try a.alloc(f32, nq * H);
        for (0..nq) |q| self.norms[q] = try a.alloc(u16, H);
        for (0..nq) |q| for (self.norms[q]) |*v| {
            v.* = bf.bits(1 + r.floatNorm(f32) * 0.25);
        };
        if (self.fill == .stress) {
            self.stress(r);
        } else {
            for (self.query) |*v| v.* = r.floatNorm(f32);
            for (0..n) |j| self.randomSource(r, j);
            if (self.kind.single()) try self.probeCell(r) else self.cells();
            if (self.fill == .nonfinite) self.plantNonfinite();
        }
        for (0..n) |j| self.widen(j);
    }

    fn randomSource(self: *Case, r: std.Random, j: usize) void {
        const f32_src = j == self.sources() - 1 and self.kind.f32Partial();
        if (f32_src) {
            for (self.part32, 0..) |*v, e| v.* = if (e % 89 == 5) -0.0 else r.floatNorm(f32) * 2;
        } else for (self.bank[j], 0..) |*v, e| {
            const big: f32 = if (e % 97 == 0) 40 else 3;
            v.* = if (e % 89 == 5) 0x8000 else bf.bits(r.floatNorm(f32) * big);
        }
    }

    /// Sets source j's row t to bf16 bits, through its f32 partial when it has one.
    fn setRow(self: *Case, j: usize, t: usize, row: []const u16) void {
        const H = self.hidden();
        if (j == self.sources() - 1 and self.kind.f32Partial()) {
            for (self.part32[t * H ..][0..H], row) |*v, b| v.* = bf.value(b);
        } else @memcpy(self.bank[j][t * H ..][0..H], row);
    }

    fn widen(self: *Case, j: usize) void {
        if (j == self.sources() - 1 and self.kind.f32Partial()) {
            @memcpy(self.xf[j], self.part32);
        } else for (self.xf[j], self.bank[j]) |*d, s| {
            d.* = bf.value(s);
        }
    }

    /// From two rows on, the last row: banks of +-1,024 and query 2's dot cell; from three, the rho cell before it.
    fn cells(self: *Case) void {
        const H = self.hidden();
        const rows = self.shape.rows;
        const a = self.rig.a;
        const row = a.alloc(u16, H) catch unreachable;
        defer a.free(row);
        if (self.kind.queries() == 3) w32.dotCell(self.query[2 * H ..][0..H]);
        if (rows >= 2) for (0..self.sources()) |j| {
            for (row, 0..) |*v, e| v.* = bf.bits(if (j > 0 and (e *% 2654435761 +% j) >> 13 & 1 != 0) -1024 else 1024);
            if (j > 0) for ([4]usize{ 0, 8, 16, 24 }) |e| {
                row[e] = bf.bits(-1024);
            };
            self.setRow(j, rows - 1, row);
        };
        if (rows >= 3) {
            w32.rhoCellBank(row);
            self.setRow(0, rows - 2, row);
        }
    }

    /// Query 0's norms: from two rows on, the last row is the probe's rho cell with a probe weight in its norm.
    fn probeCell(self: *Case, r: std.Random) !void {
        if (self.shape.rows < 2 or self.fill != .random) return;
        const H = self.hidden();
        const a = self.rig.a;
        const row = try a.alloc(u16, H);
        defer a.free(row);
        ref.rhoProbeBank(r, row);
        self.setRow(0, self.shape.rows - 1, row);
        try self.plantProbe(row);
    }

    /// A probe weight in query 0's norm where the row's W32 and serial inverses round apart (at the checkpoints' eps).
    fn plantProbe(self: *Case, row: []const u16) !void {
        if (self.eps() != ref.eps) return; // the eps cell proves the eps, not the order
        const a = self.rig.a;
        const x = try a.alloc(f32, row.len);
        defer a.free(x);
        for (x, row) |*v, b| v.* = bf.value(b);
        const inv = ref.rho(.w32, x, self.eps());
        _ = ref.plantProbe(x, inv, ref.rho(.serial, x, self.eps()), self.norms[0], 1) orelse return error.NoProbeWeight;
    }

    fn plantNonfinite(self: *Case) void {
        const H = self.hidden();
        const n = self.sources();
        const nan = std.math.nan(f32);
        const inf = std.math.inf(f32);
        self.put(0, 1 * H + 5, nan); // row 1: every output NaN
        self.put(n - 1, 2 * H + 7, inf); // row 2: an infinite source
        self.put(0, 3 * H + 9, -inf);
    }

    fn put(self: *Case, j: usize, at: usize, v: f32) void {
        if (j == self.sources() - 1 and self.kind.f32Partial()) self.part32[at] = v else self.bank[j][at] = bf.bits(v);
    }

    /// Gate 4: every fp32 sum exact in any order (two-term dots and shares); fp16 squares overflow at 1e-6.
    fn stress(self: *Case, r: std.Random) void {
        const a = self.rig.a;
        const H = self.hidden();
        const n = self.sources();
        const nq = self.kind.queries();
        const quarter = self.eps() != ref.eps;
        const x = a.alloc(f64, H) catch unreachable;
        defer a.free(x);
        for (0..nq) |q| ref.stressQuery(self.query[q * H ..][0..H], q);
        for (0..self.shape.rows) |t| for (0..n) |j| {
            if (quarter) {
                ref.stressQuarter(r, x);
                if (self.kind.kernel() == .mix) ref.stressLevel(x, nq);
            } else if (self.kind.kernel() == .mix and !self.kind.single()) {
                ref.stressBank(r, x);
                ref.stressLevel(x, nq);
            } else ref.stressRow(r, x);
            for (x, 0..) |v, e| self.put(j, t * H + e, @floatCast(v));
        };
    }

    /// The embedding's table (the probe row at 0, gate 1's NaN and infinite rows at 1 and 2) and each row's id.
    fn makeEmbed(self: *Case, r: std.Random) !void {
        const a = self.rig.a;
        const H = self.hidden();
        const rows = self.shape.rows;
        self.bank[0] = try a.alloc(u16, table_rows * H);
        self.ids = try a.alloc(i32, rows);
        self.norms[0] = try a.alloc(u16, H);
        self.query = try a.alloc(f32, 0);
        for (self.norms[0]) |*v| v.* = bf.bits(1 + r.floatNorm(f32) * 0.25);
        for (self.ids) |*id| id.* = @intCast(3 + r.uintLessThan(u32, table_rows - 3));
        if (self.fill == .stress) {
            const x = try a.alloc(f64, H);
            defer a.free(x);
            for (0..table_rows) |t| {
                if (self.eps() != ref.eps) ref.stressQuarter(r, x) else ref.stressRow(r, x);
                for (self.bank[0][t * H ..][0..H], x) |*b, v| b.* = bf.bits(@floatCast(v));
            }
            return;
        }
        for (self.bank[0], 0..) |*v, e| {
            const big: f32 = if (e % 97 == 0) 40 else 3;
            v.* = if (e % 89 == 5) 0x8000 else bf.bits(r.floatNorm(f32) * big);
        }
        ref.rhoProbeBank(r, self.bank[0][0..H]);
        try self.plantProbe(self.bank[0][0..H]);
        if (rows >= 2 and self.fill == .random) self.ids[rows - 1] = 0;
        self.ids[0] = self.ids[@min(rows - 1, 3)]; // a repeated token
        if (self.fill == .nonfinite) {
            self.bank[0][1 * H + 5] = bf.bits(std.math.nan(f32));
            self.bank[0][2 * H + 7] = bf.bits(std.math.inf(f32));
            self.ids[1] = 1;
            self.ids[2] = 2;
        }
    }

    fn upload(self: *Case) !void {
        const d = &self.dev;
        d.* = .{};
        const n = self.sources();
        for (0..n) |j| {
            d.src[j] = if (self.bank[j].len > 0) try self.rig.input(std.mem.sliceAsBytes(self.bank[j])) else try self.rig.input(std.mem.sliceAsBytes(self.part32));
        }
        if (self.kind == .embed) {
            d.ids = try self.rig.input(std.mem.sliceAsBytes(self.ids));
        } else if (!self.kind.single()) d.query = try self.rig.input(std.mem.sliceAsBytes(self.query));
        for (0..self.kind.queries()) |q| d.norms[q] = try self.rig.input(std.mem.sliceAsBytes(self.norms[q]));
        d.out = try self.rig.output(self.count() * self.outSize());
    }

    /// The call from `row` on, `rows` of it, into `out`: the blocks, then the partial, at that row.
    fn launch(self: *const Case, row: usize, rows: usize, out: u64) !void {
        const H = self.hidden();
        const n = self.sources();
        const d = self.dev;
        const s = self.rig.s;
        if (self.kind == .embed) {
            try K.embedAs(self.k, s, self.which, .{ .ids = d.ids + 4 * row, .table = d.src[0], .weight = d.norms[0], .out = out, .rows = @intCast(rows), .hidden = @intCast(H), .eps = self.eps() });
            return s.synchronize();
        }
        var blocks: [K.max_blocks]u64 = undefined;
        for (blocks[0 .. n - 1], d.src[0 .. n - 1]) |*b, x| b.* = x + 2 * row * H;
        const bf16_partial = !self.kind.f32Partial();
        const m: K.Mix = .{
            .blocks = blocks[0 .. n - 1],
            .partial = d.src[n - 1] + row * H * @as(usize, if (bf16_partial) 2 else 4),
            .partial_bf16 = bf16_partial,
            .query = d.query,
            .norms = d.norms,
            .out = out,
            .nq = @intCast(self.kind.queries()),
            .rows = @intCast(rows),
            .hidden = @intCast(H),
            .eps = self.eps(),
        };
        if (self.kind.kernel() == .ar) try K.arAs(self.k, s, self.which, m) else try K.mixAs(self.k, s, self.which, m);
        try s.synchronize();
    }

    pub fn run(self: *Case) !void {
        try self.launch(0, self.shape.rows, self.dev.out);
    }

    fn hostCall(self: *const Case, srcs: *[K.max_sources][]const f32, nrm: *[K.max_queries][]const u16) ref.Call {
        const n = self.sources();
        for (srcs[0..n], self.xf[0..n]) |*d, s| d.* = s;
        for (nrm[0..self.kind.queries()], self.norms[0..self.kind.queries()]) |*d, s| d.* = s;
        return .{
            .sources = srcs[0..n],
            .query = if (self.kind.single()) null else self.query,
            .nq = self.kind.queries(),
            .rows = self.shape.rows,
            .hidden = self.hidden(),
            .eps = self.eps(),
            .norms = if (self.kind.kernel() == .ar) null else nrm[0..self.kind.queries()],
        };
    }

    fn expected(self: *Case) ![]const u8 {
        const len = self.count() * self.outSize();
        if (self.want.len == len) return self.want;
        self.want = try self.rig.a.alignedAlloc(u8, .of(f32), len);
        var srcs: [K.max_sources][]const f32 = undefined;
        var nrm: [K.max_queries][]const u16 = undefined;
        switch (self.kind.kernel()) {
            .embed => ref.embed(.{}, self.ids, self.bank[0], self.norms[0], self.eps(), std.mem.bytesAsSlice(u16, self.want)),
            .ar => try ref.ar(.{}, self.hostCall(&srcs, &nrm), std.mem.bytesAsSlice(f32, self.want)),
            .mix => try ref.mix(.{}, self.hostCall(&srcs, &nrm), std.mem.bytesAsSlice(u16, self.want)),
        }
        return self.want;
    }

    fn value(self: *const Case, bytes: []const u8, i: usize) f64 {
        if (self.outSize() == 4) return @as(f32, @bitCast(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little)));
        return bf.value(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little));
    }

    pub fn reference(self: *Case, out: []f64, mag: []f64) !void {
        const want = try self.expected();
        for (out, mag, 0..) |*o, *m, i| {
            o.* = self.value(want, i);
            m.* = @abs(o.*);
        }
    }

    /// Gate 4: every output with each sum in `acc` and `order` (the stress rows make fp32 exact in any order).
    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = self.rig.a;
        const H = self.hidden();
        const n = self.sources();
        const rows = self.shape.rows;
        const terms = try a.alloc(f64, H);
        defer a.free(terms);
        const x = try a.alloc(f64, n * H);
        defer a.free(x);
        const z = try a.alloc(f32, n * H);
        defer a.free(z);
        const h = try a.alloc(f64, H);
        defer a.free(h);
        var xs: [K.max_sources][]const f64 = undefined;
        for (0..rows) |t| {
            for (0..n) |j| {
                const row = x[j * H ..][0..H];
                if (self.kind == .embed) {
                    const id: usize = @intCast(self.ids[t]);
                    for (row, self.bank[0][id * H ..][0..H]) |*v, b| v.* = bf.value(b);
                } else for (row, self.xf[j][t * H ..][0..H]) |*v, s| {
                    v.* = s;
                }
                xs[j] = row;
            }
            for (0..self.kind.queries()) |q| {
                const o = out[(q * rows + t) * H ..][0..H];
                const query = self.query[@min(q * H, self.query.len)..];
                switch (self.kind.kernel()) {
                    .embed => ref.simNorm(acc, order, xs[0], self.norms[0], self.eps(), o, terms),
                    .ar => ref.simResidual(acc, order, xs[0..n], query[0..H], self.eps(), z, o, terms),
                    .mix => if (self.kind.single())
                        ref.simNorm(acc, order, xs[0], self.norms[0], self.eps(), o, terms)
                    else
                        ref.simMix(acc, order, xs[0..n], query[0..H], self.norms[q], self.eps(), z, h, o, terms),
                }
            }
        }
    }

    /// Every output's bits against the host model's, NaN as a class; at 64 rows, row 37 alone against its call row.
    pub fn check(self: *Case, at: g.Gate) !?[]const u8 {
        const want = try self.expected();
        const got = try self.rig.outputBytes();
        if (self.differs(got, want, 0, self.shape.rows)) |why| return why;
        var nans: usize = 0;
        for (0..self.count()) |i| nans += @intFromBool(std.math.isNan(self.value(want, i)));
        if (at == .nonfinite and (nans == 0 or nans == self.count())) return "the planted values give no mix of NaN and finite outputs: no proof";
        if (at == .shapes and self.shape.rows == solo_rows) return self.solo(got);
        return null;
    }

    fn differs(self: *Case, got: []const u8, want: []const u8, row0: usize, rows: usize) ?[]const u8 {
        const H = self.hidden();
        for (0..self.kind.queries() * rows * H) |i| {
            const gv = self.value(got, i);
            const wv = self.value(want, i);
            const same = if (self.outSize() == 4)
                ref.same32(@floatCast(gv), @floatCast(wv))
            else
                std.mem.readInt(u16, got[2 * i ..][0..2], .little) == std.mem.readInt(u16, want[2 * i ..][0..2], .little);
            if (!same) {
                const fmt = "at {d} rows x {d} sources, query {d} row {d} column {d} is {e} where the baselines give {e}";
                const args = .{ self.shape.rows, self.sources(), i / (rows * H), row0 + i / H % rows, i % H, gv, wv };
                return std.fmt.bufPrint(&self.msg, fmt, args) catch "an output differs";
            }
        }
        return null;
    }

    /// The invariance cell: row 37 as a one-row call writes the bytes it has inside the 64-row call.
    fn solo(self: *Case, call: []const u8) !?[]const u8 {
        const H = self.hidden();
        const row = H * self.outSize();
        const nq = self.kind.queries();
        const whole = try self.rig.a.dupe(u8, call);
        defer self.rig.a.free(whole);
        const out = try self.rig.scratch(nq * row);
        try self.launch(solo_row, 1, out);
        const alone = try self.rig.bytes(out, nq * row);
        for (0..nq) |q| {
            const in_call = whole[(q * solo_rows + solo_row) * row ..][0..row];
            if (!std.mem.eql(u8, alone[q * row ..][0..row], in_call)) {
                const fmt = "the invariance cell: query {d} row {d} alone differs from its row of the {d}-row call at byte {d}";
                return std.fmt.bufPrint(&self.msg, fmt, .{ q, solo_row, solo_rows, std.mem.indexOfDiff(u8, alone[q * row ..][0..row], in_call).? }) catch "the invariance cell differs";
            }
        }
        return null;
    }
};

/// Every registration, each with its own buffers, in `plan` order.
pub const Set = struct {
    cases: [plan.len]Case = undefined,
    made: bool = false,

    pub fn init(set: *Set, a: std.mem.Allocator, r: *const hip.Runtime, s: hip.Stream, k: *const K.Kernels, profile: Profile, list: *std.ArrayList(g.Kernel)) !void {
        inline for (plan, 0..) |e, i| {
            set.cases[i] = .{ .rig = .{ .a = a, .r = r, .s = s }, .k = k, .name = comptime plans.label(e), .geo = e.geo, .kind = e.kind, .which = e.which, .profile = profile };
        }
        set.made = true;
        for (&set.cases) |*x| try list.append(a, x.kernel());
    }

    pub fn deinit(set: *Set) void {
        if (!set.made) return;
        for (&set.cases) |*x| x.deinit();
        set.made = false;
    }
};

test {
    _ = @import("contract_inkling2_norms_ref.zig");
}
