//! ERNIE's gathered VHA outputs against the separate rank sum, output and optional inverse RoPE.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const h = @import("ernie5_5").hca_cuda;
const c = core.contract.spec;
const g = core.contract.gates;
const check_ = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;

const heads = h.hca.vha_heads / 2;
const vr = h.hca.vha_rank;
const hca = h.hca.head_dim;
const dsa = 256;
const served = [_]c.Shape{
    .{ .rows = 9, .n = hca, .k = heads },
    .{ .rows = 1024, .n = hca, .k = heads },
    .{ .rows = 2048, .n = hca, .k = heads },
    .{ .rows = 9, .n = dsa, .k = heads },
    .{ .rows = 1024, .n = dsa, .k = heads },
    .{ .rows = 2048, .n = dsa, .k = heads },
};

fn depth(_: c.Shape) usize {
    return 1 + vr + 1;
}

const Mode = enum { sum, back };
const Entry = struct {
    name: []const u8,
    mode: Mode,
    plant: bool = false,

    fn spec(e: Entry) c.Spec {
        const rotate = e.mode == .back;
        return .{
            .name = e.name,
            .accum = .f32,
            .depth = depth,
            .ops = if (rotate) 3 else 1,
            .mids = if (rotate) 1 else 0,
            .out = .bf16,
            .replaces = if (rotate) "sumZ + vha_out_part + inv_rope_heads" else "sumZ + vha_out_part",
            .nan = .{ .stated = "the original launches' bytes, including non-finite outputs" },
            .served = if (e.plant) served[0..1] else if (rotate) served[0..3] else &served,
        };
    }
};

const entries = [_]Entry{
    .{ .name = "cuda ernie5_5 hca tf_ernie55_vha_gathered", .mode = .sum },
    .{ .name = "control: ernie5_5 tf_ernie55_vha_gathered using rank zero alone", .mode = .sum, .plant = true },
    .{ .name = "cuda ernie5_5 hca tf_ernie55_vha_gathered_back", .mode = .back },
    .{ .name = "control: ernie5_5 tf_ernie55_vha_gathered_back turning before rounding", .mode = .back, .plant = true },
};

const Fixture = struct {
    rig: Rig,
    reduce: cuda.Function,
    old: h.SplitKernels,
    fused: cuda.Function,
    entry: Entry,
    shape: c.Shape = undefined,
    o: u64 = 0,
    v: u64 = 0,
    parts: u64 = 0,
    zsum: u64 = 0,
    turn: h.Turn = undefined,
    mid: u64 = 0,
    baseline: u64 = 0,
    out: u64 = 0,

    const vt = g.hooks(Fixture);

    fn kernel(self: *Fixture) g.Kernel {
        return .{ .spec = self.entry.spec(), .ctx = self, .vt = &vt, .control = if (self.entry.plant) .shapes else null };
    }

    pub fn count(self: *Fixture) usize {
        return self.shape.rows * self.shape.n * heads;
    }

    pub fn prepare(self: *Fixture, sh: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (sh.rows == 0 or sh.k != heads or (sh.n != hca and sh.n != dsa)) return false;
        if (self.entry.mode == .back and sh.n != hca) return false;
        self.rig.reset();
        self.shape = sh;
        const a = self.rig.gpu.gpa;
        const zn = sh.rows * sh.n * vr;
        const o = try a.alloc(u16, self.count());
        defer a.free(o);
        const z = try a.alloc(f32, 2 * zn);
        defer a.free(z);
        var v: [heads * vr]u16 = undefined;
        var freq = core.rope_yarn.yarn(160000, 16, 65536).freq;
        const pos: i32 = 4093;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        if (fill == .stress) {
            @memset(o, c.toBf16(0.25));
            @memset(&v, c.toBf16(0x1p-4));
            @memset(z[0..zn], 0x1p20);
            @memset(z[zn..], -0x1p20 + 24);
            @memset(&freq, 0);
        } else {
            for (o) |*x| x.* = c.toBf16(rng.float(f32) * 2 - 1);
            for (&v) |*x| x.* = c.toBf16(rng.float(f32) * 0.5 - 0.25);
            for (z) |*x| x.* = rng.float(f32) * 2 - 1;
            for (0..vr) |j| {
                z[j] = -0.0;
                z[zn + j] = if (j % 2 == 0) -0.0 else 0.0;
                z[vr + j] = 0x1p20;
                z[zn + vr + j] = -0x1p20 + @as(f32, @floatFromInt(j));
                z[2 * vr + j] = 0x1p30;
                z[zn + 2 * vr + j] = -0x1p30;
            }
            o[0] = c.toBf16(-0.0);
            o[1] = c.toBf16(0.0);
            o[2] = c.toBf16(0x1p24);
            if (fill == .nonfinite) {
                z[3 * vr] = std.math.nan(f32);
                z[zn + 4 * vr] = std.math.inf(f32);
                o[o.len - 1] = c.toBf16(-std.math.inf(f32));
            }
        }
        self.o = try self.rig.input(std.mem.sliceAsBytes(o));
        self.v = try self.rig.input(std.mem.sliceAsBytes(&v));
        self.parts = try self.rig.input(std.mem.sliceAsBytes(z));
        self.zsum = try self.rig.scratch(zn * 4);
        self.turn = .{ .freq = try self.rig.input(std.mem.sliceAsBytes(&freq)), .pos = try self.rig.input(std.mem.asBytes(&pos)) };
        if (self.entry.mode == .back) self.mid = try self.rig.scratch(o.len * 2);
        self.baseline = try self.rig.scratch(o.len * 2);
        self.out = try self.rig.output(o.len * 2);
        return true;
    }

    /// The old chain consumes exactly the same slots, V, input rows, positions and frequencies.
    fn original(self: *Fixture) !void {
        const sh = self.shape;
        const s = self.rig.s;
        const rotate = self.entry.mode == .back;
        const count_z = sh.rows * sh.n * vr;
        var args: cuda.Args = .{};
        args.add(self.parts);
        args.add(self.zsum);
        args.add(@as(i64, @intCast(count_z)));
        args.add(@as(i32, 2));
        args.add(@as(f32, 1));
        const grid = (count_z + 255) / 256;
        try cuda.launch.launch(self.reduce, .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = 256 } }, s, &args);
        try h.vhaOutPartWith(self.old.out, s, self.o, self.v, self.zsum, if (rotate) self.mid else self.baseline, sh.rows, sh.n, heads);
        if (rotate) try h.invRopeHeadsWith(self.old.inv, s, self.mid, self.turn.freq, self.turn.pos, self.baseline, sh.rows, heads);
    }

    pub fn run(self: *Fixture) !void {
        const sh = self.shape;
        const t: ?h.Turn = if (self.entry.mode == .back) self.turn else null;
        try h.gatheredWith(self.fused, self.rig.s, self.o, self.v, self.parts, self.out, sh.rows, sh.n, heads, t);
    }

    pub fn replaced(self: *Fixture) ![]const u8 {
        try self.original();
        return self.rig.bytes(self.baseline, self.count() * 2);
    }

    pub fn check(self: *Fixture, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (!std.mem.eql(u8, got, try self.replaced())) return "non-finite results differ from the original chain";
        var bad: usize = 0;
        for (0..self.count()) |i| bad += @intFromBool(c.classOf(c.read(.bf16, got, i)) != .finite);
        return if (bad == 0 or bad == self.count()) "expected both finite and non-finite outputs" else null;
    }

    /// Gate 4 only: equal columns, unit total V weight and a zero angle give 24 + 1/4 exactly.
    pub fn reference(_: *Fixture, want: []f64, mag: []f64) !void {
        @memset(want, 24.25);
        @memset(mag, 0x1p21 - 24 + 0.25);
    }

    pub fn simulate(_: *Fixture, acc: c.Accum, order: g.Order, values: []f64) !void {
        @memset(values, stressSum(acc, order));
    }
};

fn stressSum(acc: c.Accum, order: g.Order) f64 {
    const add = core.contract.rows.sumIn;
    const z = add(acc, order, &.{ 0x1p20, -0x1p20 + 24 });
    const terms: [vr]f64 = @splat(z / 16.0);
    return add(acc, order, &.{ add(acc, order, &terms), 0.25 });
}

/// Borrow the VHA set's image and keep the baseline reduce module alive until all gates finish.
pub const Set = struct {
    gpa: std.mem.Allocator,
    qmmf: cuda.Module,
    items: [entries.len]Fixture = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel), image: *const h.Hca) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        set.* = .{ .gpa = gpu.gpa, .qmmf = try cuda.Module.load(gpu.d, cuda.kernels.qmmf) };
        errdefer set.qmmf.unload();
        const reduce = try set.qmmf.function(cuda.qmmf.reduce_symbols[@backingInt(cuda.qmmf.Out.f32)]);
        const old = try h.SplitKernels.load(image);
        const raw = try image.mod.function("tf_ctl_ernie55_vha_raw_back");
        for (&set.items, entries) |*x, e| {
            const f = switch (e.mode) {
                .sum => if (e.plant) old.out else old.gathered,
                .back => if (e.plant) raw else old.back,
            };
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .reduce = reduce, .old = old, .entry = e, .fused = f };
            try list.append(a, x.kernel());
        }
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.items) |*x| x.rig.deinit();
        set.qmmf.unload();
        set.gpa.destroy(set);
    }
};

test "gathered VHA covers both widths and only turns HCA, each kernel followed by its control" {
    const t = std.testing;
    for (entries, 0..) |e, i| {
        try t.expectEqual(i % 2 == 1, e.plant);
        try t.expectEqual(e.plant, std.mem.startsWith(u8, e.name, "control: "));
        const spec = e.spec();
        try t.expect(spec.replaces != null);
        try t.expectEqual(@as(usize, if (e.plant) 1 else if (e.mode == .back) 3 else 6), spec.served.len);
        for (spec.served) |sh| {
            try h.hca.vhaPartCheck(sh.rows, sh.n, sh.k);
            if (e.mode == .back) try t.expectEqual(@as(usize, hca), sh.n);
        }
    }
}

test "rank cancellation is exact in fp32 and exposes narrower sums before and after rotation" {
    for ([_]g.Order{ .sequential, .pairwise, .strided }) |order| {
        try std.testing.expectEqual(@as(f64, 24.25), stressSum(.f32, order));
        for ([_]c.Accum{ .f16, .bf16 }) |acc| {
            const got = stressSum(acc, order);
            for (entries) |e| {
                const allowed = c.boundExact(e.spec(), 24.25);
                try std.testing.expect(!std.math.isFinite(got) or @abs(got - 24.25) >= 100 * allowed);
            }
        }
    }
}
