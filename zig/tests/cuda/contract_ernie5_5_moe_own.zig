//! ERNIE 5.5's range slots (ernie5_5/moe.cu) under the contract: a rank's ids, an owner's weights, a rank's partial.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ernie = @import("ernie5_5").moe_cuda;
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;

/// A planted fault: the range's end taken in, or the ids not moved to the range's start.
pub const Fault = enum { none, edge, shift };

pub const Entry = struct { name: []const u8, symbol: [:0]const u8, fault: Fault = .none };

pub const entries = [_]Entry{
    .{ .name = "cuda ernie5_5 moe tf_ernie55_moe_own (a range's experts as ids from 0, else -1; their weights, else 0)", .symbol = "tf_ernie55_moe_own" },
    .{ .name = "control: ernie5_5 range slots taking the range's end in", .symbol = "tf_ctl_ernie55_moe_own_edge", .fault = .edge },
    .{ .name = "control: ernie5_5 range slots keeping the experts' own ids", .symbol = "tf_ctl_ernie55_moe_own_shift", .fault = .shift },
};

/// pairs (rows), experts (n) and the range's first (k; it holds n / 2): a window's mask and rank 1's, a chunk's.
const served = &[_]c.Shape{ .{ .rows = 80, .n = 512, .k = 0 }, .{ .rows = 80, .n = 512, .k = 256 }, .{ .rows = 2560, .n = 512, .k = 256 }, .{ .rows = 10, .n = 512, .k = 0 } };

fn noSums(_: c.Shape) usize {
    return 0;
}

const rule = "the host's slots: an expert in [first, first + count) as its id minus first and its weight's bits, else -1 and 0";

pub fn spec(e: Entry) c.Spec {
    const tiles = [3]c.Tile{ .{ .size = ernie.own_threads }, .{}, .{} };
    return .{ .name = e.name, .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = rule }, .tiles = tiles, .served = if (e.fault == .none) served else served[0..2] };
}

pub fn control(e: Entry) ?g.Gate {
    return if (e.fault == .none) null else .shapes;
}

/// The host's slot of pair p: its id in the range, or -1; its weight's bits, or 0.
fn want(e: i32, w: u32, first: usize, count: usize) struct { id: i32, w: u32 } {
    const lo: i64 = @intCast(first);
    if (e >= lo and e < lo + @as(i64, @intCast(count))) return .{ .id = @intCast(e - lo), .w = w };
    return .{ .id = -1, .w = 0 };
}

pub const Own = struct {
    rig: rig_.Rig,
    entry: Entry,
    f: cuda.Function,
    shape: c.Shape = undefined,
    ids: []i32 = &.{},
    wts: []f32 = &.{},
    dev: [2]u64 = @splat(0),
    out: [2]u64 = @splat(0), // the ids, the weights
    msg: [200]u8 = undefined,

    const vt = g.hooks(Own);

    pub fn kernel(self: *Own) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = control(self.entry) };
    }

    fn free(self: *Own) void {
        const a = self.rig.gpu.gpa;
        a.free(self.ids);
        a.free(self.wts);
        self.ids = &.{};
        self.wts = &.{};
    }

    pub fn deinit(self: *Own) void {
        self.free();
        self.rig.deinit();
    }

    /// The range's experts: half of them.
    fn half(self: *const Own) usize {
        return self.shape.n / 2;
    }

    /// Experts in [0, n), the range's edges planted (first - 1, first, its last, first + count, -1); gate 1: NaN, inf.
    pub fn prepare(self: *Own, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 2) return false;
        self.rig.reset();
        self.free();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        self.ids = try a.alloc(i32, shape.rows);
        self.wts = try a.alloc(f32, shape.rows);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.ids, self.wts) |*e, *w| {
            e.* = @intCast(rng.uintLessThan(usize, shape.n));
            w.* = rng.float(f32) * 2 - 1;
        }
        const first: i64 = @intCast(shape.k);
        const end = first + @as(i64, @intCast(self.half()));
        for ([_]i64{ first - 1, first, end - 1, end, -1 }, 0..) |e, i| if (i < shape.rows and e < shape.n) {
            self.ids[i] = @intCast(e);
        };
        if (fill == .nonfinite and shape.rows >= 8) {
            self.wts[5] = std.math.nan(f32);
            self.wts[6] = std.math.inf(f32);
            self.wts[7] = -std.math.inf(f32);
        }
        self.dev = .{ try self.rig.input(std.mem.sliceAsBytes(self.ids)), try self.rig.input(std.mem.sliceAsBytes(self.wts)) };
        self.out = .{ try self.rig.output(shape.rows * 4), try self.rig.output(shape.rows * 4) };
        return true;
    }

    pub fn run(self: *Own) !void {
        try ernie.launchOwn(self.f, self.rig.s, .{ .ids = self.dev[0], .wts = self.dev[1], .ids_out = self.out[0], .wts_out = self.out[1], .pairs = self.shape.rows, .first = self.shape.k, .count = self.half() });
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Own) usize {
        return self.shape.rows * 8;
    }

    pub fn reference(_: *Own, w: []f64, mag: []f64) !void {
        @memset(w, 0);
        @memset(mag, 0);
    }

    fn fail(self: *Own, comptime fmt: []const u8, args: anytype) !?[]const u8 {
        return try std.fmt.bufPrint(&self.msg, fmt, args);
    }

    /// Each pair's id and weight's bits, the host's to the byte.
    pub fn check(self: *Own, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        const rows = self.shape.rows;
        for (self.ids, self.wts, 0..) |e, w, p| {
            const x = want(e, @bitCast(w), self.shape.k, self.half());
            const id = std.mem.readInt(i32, got[p * 4 ..][0..4], .little);
            const wb = std.mem.readInt(u32, got[(rows + p) * 4 ..][0..4], .little);
            if (id != x.id) return self.fail("pair {d} (expert {d}) is {d}, the host's {d}", .{ p, e, id, x.id });
            if (wb != x.w) return self.fail("pair {d}'s weight bits 0x{x:0>8}, the host's 0x{x:0>8}", .{ p, wb, x.w });
        }
        return null;
    }
};

/// A planted fault in the partial: y read at every slot, or the others' slots' fma left out.
pub const Take = enum { mine, every, skip };

pub const PartialEntry = struct { name: []const u8, symbol: [:0]const u8, take: Take = .mine };

pub const partial_entries = [_]PartialEntry{
    .{ .name = "cuda ernie5_5 moe tf_ernie55_moe_combine (a rank's fp32 partial, y read at its slots only)", .symbol = "tf_ernie55_moe_combine" },
    .{ .name = "control: ernie5_5 rank partial reading y at every slot", .symbol = "tf_ctl_ernie55_moe_combine_every", .take = .every },
    .{ .name = "control: ernie5_5 rank partial leaving the others' slots' fma out", .symbol = "tf_ctl_ernie55_moe_combine_skip", .take = .skip },
};

/// rows, latent dims (n), slots (k): a decode row, a verify window, a prompt chunk's rows, at the release's 10 picks.
const partial_served = &[_]c.Shape{ .{ .rows = 1, .n = 2048, .k = 10 }, .{ .rows = 8, .n = 2048, .k = 10 }, .{ .rows = 1024, .n = 2048, .k = 10 } };

/// A row's fma chain over its slots.
fn slotChain(s: c.Shape) usize {
    return s.k + 1;
}

const partial_rule = "moe_glue tf_moe_combine's bytes over y zeroed at the others' slots: NaN and infinities in y and weights";

pub fn partialSpec(e: PartialEntry) c.Spec {
    const tiles = [3]c.Tile{ .{}, .{ .size = ernie.combine_threads }, .{ .size = 8 } };
    return .{ .name = e.name, .accum = .f32, .depth = slotChain, .out = .f32, .replaces = "tf_moe_combine", .nan = .{ .stated = partial_rule }, .tiles = tiles, .served = if (e.take == .mine) partial_served else partial_served[0..2] };
}

/// tf_moe_combine's bytes from a rank's slots alone: y NaN at the others' slots, the replaced run's y zeroed there.
pub const Partial = struct {
    rig: rig_.Rig,
    entry: PartialEntry,
    f: cuda.Function,
    glue: *const cuda.moe_glue.MoeGlue,
    shape: c.Shape = undefined,
    y: []f32 = &.{}, // [rows][slots][dims], zeroed at the others' slots
    w: []f32 = &.{}, // [rows][slots]
    own: []i32 = &.{}, // [rows][slots]: >= 0 the rank's
    dev: [4]u64 = @splat(0), // y poisoned at the others' slots, y zeroed there, w, own
    out: u64 = 0,
    base: u64 = 0,
    msg: [200]u8 = undefined,

    const vt = g.hooks(Partial);

    pub fn kernel(self: *Partial) g.Kernel {
        return .{ .spec = partialSpec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.take == .mine) null else .shapes };
    }

    fn free(self: *Partial) void {
        const a = self.rig.gpu.gpa;
        a.free(self.y);
        a.free(self.w);
        a.free(self.own);
        self.y = &.{};
        self.w = &.{};
        self.own = &.{};
    }

    pub fn deinit(self: *Partial) void {
        self.free();
        self.rig.deinit();
    }

    fn mine(self: *const Partial, p: usize) bool {
        return self.own[p] >= 0;
    }

    /// y in [-2, 2), weights in [-1, 1), each slot the rank's at even odds; the plants below, or `stress` for gate 4.
    pub fn prepare(self: *Partial, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k > 64) return false;
        self.rig.reset();
        self.free();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const n = shape.n;
        const k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.y = try a.alloc(f32, shape.rows * k * n);
        self.w = try a.alloc(f32, shape.rows * k);
        self.own = try a.alloc(i32, shape.rows * k);
        for (self.y) |*v| v.* = rng.float(f32) * 4 - 2;
        for (self.w) |*v| v.* = rng.float(f32) * 2 - 1;
        for (self.own) |*v| v.* = if (rng.boolean()) @intCast(rng.uintLessThan(u32, 256)) else -1;
        if (fill == .stress) self.stress(rng) else if (k >= 2) {
            // rows 0-4: an own slot, then another's; row 0 at -0 (2^-100 x -2^-100), +0 after the others' kept fma
            for (0..@min(shape.rows, 5)) |r| {
                self.own[r * k] = 0;
                self.own[r * k + 1] = -1;
            }
            for (1..k) |j| {
                self.own[j] = -1;
                self.w[j] = 0.5;
            }
            self.w[0] = 0x1p-100;
            self.y[0] = -0x1p-100;
            if (fill == .nonfinite) { // NaN, inf, -inf in rows 1-3's own y; an infinite weight at row 4's other slot
                const put = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
                for (put, 1..) |v, r| if (r < shape.rows) {
                    self.y[r * k * n + 3] = v;
                };
                if (shape.rows > 4) self.w[4 * k + 1] = std.math.inf(f32);
            }
        }
        for (self.own, 0..) |o, p| if (o < 0) @memset(self.y[p * n ..][0..n], 0);
        const poisoned = try a.dupe(f32, self.y);
        defer a.free(poisoned);
        for (self.own, 0..) |o, p| if (o < 0) @memset(std.mem.sliceAsBytes(poisoned[p * n ..][0..n]), 0xff);
        self.dev = .{ try self.rig.input(std.mem.sliceAsBytes(poisoned)), try self.rig.input(std.mem.sliceAsBytes(self.y)), try self.rig.input(std.mem.sliceAsBytes(self.w)), try self.rig.input(std.mem.sliceAsBytes(self.own)) };
        self.out = try self.rig.output(shape.rows * n * 4);
        self.base = try self.rig.scratch(shape.rows * n * 4);
        return true;
    }

    /// Gate 4: all slots the rank's, weight 1 at y bf16-exact in [2^15, 2^16), -1 at mirrors (the first 256 more).
    fn stress(self: *Partial, rng: std.Random) void {
        const n = self.shape.n;
        const k = self.shape.k;
        const half = k / 2;
        @memset(self.own, 0);
        for (0..self.shape.rows) |r| for (0..k) |j| {
            self.w[r * k + j] = if (j < half) 1 else -1;
            for (0..n) |d| {
                const at = (r * k + j) * n + d;
                self.y[at] = if (j < half) @floatFromInt(@as(u32, 128 + rng.uintLessThan(u32, 128)) << 8) else if (j - half < half) self.y[(r * k + j - half) * n + d] + @as(f32, if (j == half) 256 else 0) else 0;
            }
        };
    }

    pub fn run(self: *Partial) !void {
        const sh = self.shape;
        try ernie.launchCombine(self.f, self.rig.s, .{ .y = self.dev[0], .wts = self.dev[2], .own = self.dev[3], .out = self.out, .rows = sh.rows, .slots = sh.k, .dims = sh.n });
        try self.rig.s.synchronize();
    }

    /// moe_glue's combine over y zeroed at the others' slots, with every weight: the kernel it replaces.
    pub fn replaced(self: *Partial) ![]const u8 {
        const sh = self.shape;
        try self.glue.combine(self.rig.s, self.dev[1], .f32, self.dev[2], self.base, .f32, sh.rows, sh.k, sh.n);
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base, sh.rows * sh.n * 4);
    }

    /// Gate 1: the replaced kernel's bytes, with some output non-finite so the planted values reach it.
    pub fn check(self: *Partial, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const theirs = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, theirs)) |at| return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from tf_moe_combine's", .{ at, got.len });
        for (0..self.count()) |i| if (c.classOf(c.read(.f32, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&self.msg, "no output is non-finite: the planted values prove nothing", .{});
    }

    pub fn count(self: *Partial) usize {
        return self.shape.rows * self.shape.n;
    }

    /// Output o's terms: each slot's weight times its y (0 at the others' slots).
    fn terms(self: *const Partial, o: usize, t: []f64) void {
        const n = self.shape.n;
        const k = self.shape.k;
        const r = o / n;
        const d = o % n;
        for (t, 0..) |*v, j| {
            const p = r * k + j;
            v.* = @as(f64, self.w[p]) * (if (self.mine(p)) @as(f64, self.y[p * n + d]) else 0);
        }
    }

    pub fn reference(self: *Partial, sums: []f64, mag: []f64) !void {
        var t: [64]f64 = undefined;
        const ts = t[0..self.shape.k];
        for (sums, mag, 0..) |*w, *m, o| {
            self.terms(o, ts);
            w.* = 0;
            m.* = 0;
            for (ts) |v| {
                w.* += v;
                m.* += @abs(v);
            }
        }
    }

    pub fn simulate(self: *Partial, acc: c.Accum, order: g.Order, out: []f64) !void {
        var t: [64]f64 = undefined;
        const ts = t[0..self.shape.k];
        for (out, 0..) |*v, o| {
            self.terms(o, ts);
            v.* = contract.rows.sumIn(acc, order, ts);
        }
    }
};

/// Every registration, on the heap: the gates hold pointers to them.
pub const Set = struct {
    gpa: std.mem.Allocator,
    moe: ernie.Moe,
    glue: cuda.moe_glue.MoeGlue,
    items: [entries.len]Own = undefined,
    partials: [partial_entries.len]Partial = undefined,

    /// The set, its kernels appended to `list` (each control after the kernel it breaks).
    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var moe = try ernie.Moe.load(gpu.d);
        errdefer moe.unload();
        var glue = try cuda.moe_glue.MoeGlue.load(gpu.d);
        errdefer glue.unload();
        set.* = .{ .gpa = gpu.gpa, .moe = moe, .glue = glue };
        for (&set.items, entries) |*x, e| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .f = try set.moe.mod.function(e.symbol) };
        for (&set.partials, partial_entries) |*x, e| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .f = try set.moe.mod.function(e.symbol), .glue = &set.glue };
        for (&set.items) |*x| try list.append(a, x.kernel());
        for (&set.partials) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.items) |*x| x.deinit();
        for (&set.partials) |*x| x.deinit();
        set.glue.unload();
        set.moe.unload();
        set.gpa.destroy(set);
    }
};

/// The slots' gates 1-4 and their controls alone.
pub fn run(gpu: check_.Gpu) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try Set.init(gpu, s, a, &list);
    defer set.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x6f77_6e73, &t);
    std.debug.print("SUMMARY ernie5_5 moe_own: {d} kernels, {d} pass gates 1-4, {d} fail, {d} known findings; {d} controls: {d} red as planted, {d} missed\n", .{ t.kernels, t.passed, t.failed, t.known, t.controls, t.caught, t.missed });
    try check_.expect(t.problems() == 0, "ernie5_5-moe-own contract: {d} gate failures, {d} controls missed", .{ t.failed, t.missed });
}

test "every control is named one, and only the controls plant a fault" {
    for (entries) |e| try std.testing.expectEqual(e.fault != .none, std.mem.startsWith(u8, e.name, "control: "));
    for (partial_entries) |e| try std.testing.expectEqual(e.take != .mine, std.mem.startsWith(u8, e.name, "control: "));
}

test "the host's slots: the range's edges, a negative expert, and a weight's bits kept" {
    try std.testing.expectEqual(@as(i32, -1), want(255, 7, 256, 256).id);
    try std.testing.expectEqual(@as(i32, 0), want(256, 7, 256, 256).id);
    try std.testing.expectEqual(@as(i32, 255), want(511, 7, 256, 256).id);
    try std.testing.expectEqual(@as(i32, -1), want(256, 7, 0, 256).id);
    try std.testing.expectEqual(@as(u32, 0), want(-1, 7, 0, 256).w);
    try std.testing.expectEqual(@as(u32, 0x7fc00001), want(3, 0x7fc00001, 0, 256).w);
}
