//! ERNIE 5.5's range slots (ernie5_5/moe.cu) under the contract: a rank's picks as its ids, an owner's weights.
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

/// Every registration, on the heap: the gates hold pointers to them.
pub const Set = struct {
    gpa: std.mem.Allocator,
    moe: ernie.Moe,
    items: [entries.len]Own = undefined,

    /// The set, its kernels appended to `list` (each control after the kernel it breaks).
    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var moe = try ernie.Moe.load(gpu.d);
        errdefer moe.unload();
        set.* = .{ .gpa = gpu.gpa, .moe = moe };
        for (&set.items, entries) |*x, e| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .f = try set.moe.mod.function(e.symbol) };
        for (&set.items) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.items) |*x| x.deinit();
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
}

test "the host's slots: the range's edges, a negative expert, and a weight's bits kept" {
    try std.testing.expectEqual(@as(i32, -1), want(255, 7, 256, 256).id);
    try std.testing.expectEqual(@as(i32, 0), want(256, 7, 256, 256).id);
    try std.testing.expectEqual(@as(i32, 255), want(511, 7, 256, 256).id);
    try std.testing.expectEqual(@as(i32, -1), want(256, 7, 0, 256).id);
    try std.testing.expectEqual(@as(u32, 0), want(-1, 7, 0, 256).w);
    try std.testing.expectEqual(@as(u32, 0x7fc00001), want(3, 0x7fc00001, 0, 256).w);
}
