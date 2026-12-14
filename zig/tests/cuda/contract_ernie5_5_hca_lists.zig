//! ERNIE 5.5's HCA key lists (ernie5_5/index.cu) under the contract: a call's rows' keys as state.Store.lists.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const fam = @import("ernie5_5");
const ernie = fam.index_cuda;
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const Store = fam.state.Store;

/// A planted fault: the window's rows listed off the ring, or a block counted a row late.
pub const Fault = enum { none, no_ring, block_late };

pub const Entry = struct { name: []const u8, symbol: [:0]const u8, fault: Fault = .none };

pub const entries = [_]Entry{
    .{ .name = "cuda ernie5_5 index tf_ernie55_hca_lists (a row's window on the ring, then its finished blocks)", .symbol = "tf_ernie55_hca_lists" },
    .{ .name = "control: ernie5_5 HCA lists with the window off the ring", .symbol = "tf_ctl_ernie55_hca_lists_no_ring", .fault = .no_ring },
    .{ .name = "control: ernie5_5 HCA lists counting a block a row late", .symbol = "tf_ctl_ernie55_hca_lists_block_late", .fault = .block_late },
};

/// rows, positions (n), chunk (k, 0: full rings): the served context's chunk, window and row, then the fixture's.
const served = &[_]c.Shape{ .{ .rows = 256, .n = 32_776, .k = 256 }, .{ .rows = 8, .n = 32_776, .k = 256 }, .{ .rows = 1, .n = 32_776, .k = 256 }, .{ .rows = 256, .n = 4096, .k = 256 }, .{ .rows = 100, .n = 4096, .k = 0 } };

fn noSums(_: c.Shape) usize {
    return 0;
}

const rule = "state.Store.lists: each row's window on the ring, then the compressed rows of its finished blocks, 0 after; no NaN";

pub fn spec(e: Entry) c.Spec {
    const tiles = [3]c.Tile{ .{ .size = 128 }, .{}, .{} };
    return .{ .name = e.name, .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = rule }, .tiles = tiles, .served = if (e.fault == .none) served else served[0..1] };
}

pub fn control(e: Entry) ?g.Gate {
    return if (e.fault == .none) null else .shapes;
}

pub const Lists = struct {
    rig: rig_.Rig,
    entry: Entry,
    f: cuda.Function,
    shape: c.Shape = undefined,
    p0: [3]u64 = @splat(0), // the store's first rows, a random call, its last rows
    out: [6]u64 = @splat(0), // each call's lists, then its counts
    msg: [200]u8 = undefined,

    const vt = g.hooks(Lists);

    pub fn kernel(self: *Lists) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = control(self.entry) };
    }

    pub fn deinit(self: *Lists) void {
        self.rig.deinit();
    }

    fn store(self: *const Lists) Store {
        return .{ .positions = @intCast(self.shape.n), .chunk = @intCast(self.shape.k) };
    }

    /// Three calls of the shape's rows: at 0, at a random row, and at the store's last rows.
    pub fn prepare(self: *Lists, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > shape.n) return false;
        self.rig.reset();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const last = shape.n - shape.rows;
        self.p0 = .{ 0, prng.random().uintAtMost(u64, last), last };
        const w = self.store().width();
        for (0..3) |i| {
            self.out[2 * i] = try self.rig.output(shape.rows * w * 4);
            self.out[2 * i + 1] = try self.rig.output(shape.rows * 4);
        }
        return true;
    }

    pub fn run(self: *Lists) !void {
        for (self.p0, 0..) |p0, i| try ernie.launchHca(self.f, self.rig.s, self.store(), p0, self.shape.rows, self.out[2 * i], self.out[2 * i + 1]);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Lists) usize {
        return 3 * self.shape.rows * (self.store().width() + 1) * 4;
    }

    pub fn reference(_: *Lists, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    fn fail(self: *Lists, comptime fmt: []const u8, args: anytype) !?[]const u8 {
        return try std.fmt.bufPrint(&self.msg, fmt, args);
    }

    /// Each call's lists and counts, state.Store.lists' to the byte.
    pub fn check(self: *Lists, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const s = self.store();
        const rows = self.shape.rows;
        const w = s.width();
        const tok = try a.alloc(i32, rows * w);
        defer a.free(tok);
        const cnt = try a.alloc(i32, rows);
        defer a.free(cnt);
        var got = try self.rig.outputBytes();
        for (self.p0) |p0| {
            try s.lists(p0, rows, w, tok, cnt);
            const lists = got[0 .. rows * w * 4];
            const counts = got[lists.len..][0 .. rows * 4];
            if (std.mem.indexOfDiff(u8, lists, std.mem.sliceAsBytes(tok))) |at| return self.fail("call at {d}: row {d}'s entry {d} is {d}, the store lists {d}", .{ p0, at / 4 / w, at / 4 % w, std.mem.bytesAsSlice(i32, lists)[at / 4], tok[at / 4] });
            if (std.mem.indexOfDiff(u8, counts, std.mem.sliceAsBytes(cnt))) |at| return self.fail("call at {d}: row {d}'s count is {d}, the store's {d}", .{ p0, at / 4, std.mem.bytesAsSlice(i32, counts)[at / 4], cnt[at / 4] });
            got = got[lists.len + counts.len ..];
        }
        return null;
    }
};

/// Every registration, on the heap: the gates hold pointers to them.
pub const Set = struct {
    gpa: std.mem.Allocator,
    index: ernie.Index,
    items: [entries.len]Lists = undefined,

    /// The set, its kernels appended to `list` (each control after the kernel it breaks).
    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var index = try ernie.Index.load(gpu.d);
        errdefer index.unload();
        set.* = .{ .gpa = gpu.gpa, .index = index };
        for (&set.items, entries) |*x, e| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .f = try set.index.mod.function(e.symbol) };
        for (&set.items) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.items) |*x| x.deinit();
        set.index.unload();
        set.gpa.destroy(set);
    }
};

/// The lists' gates 1-4 and their controls alone.
pub fn run(gpu: check_.Gpu) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try Set.init(gpu, s, a, &list);
    defer set.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x6863_616c, &t);
    std.debug.print("SUMMARY ernie5_5 hca_lists: {d} kernels, {d} pass gates 1-4, {d} fail, {d} known findings; {d} controls: {d} red as planted, {d} missed\n", .{ t.kernels, t.passed, t.failed, t.known, t.controls, t.caught, t.missed });
    try check_.expect(t.problems() == 0, "ernie5_5-hca-lists contract: {d} gate failures, {d} controls missed", .{ t.failed, t.missed });
}

test "every control is named one, and only the controls plant a fault" {
    for (entries) |e| try std.testing.expectEqual(e.fault != .none, std.mem.startsWith(u8, e.name, "control: "));
}

test "the controls' faults show at the served chunk's calls: rows past the ring, and a block's last row" {
    const s: Store = .{ .positions = served[0].n, .chunk = served[0].k };
    try std.testing.expect(s.windowRing() < s.positions and s.windowRing() < served[0].n - served[0].rows);
    try std.testing.expect(served[0].rows >= fam.hca_cuda.hca.ratio);
}
