//! ERNIE 5.5's DSpark pick on two halves of the vocabulary under the contract: the halves joined are the whole's.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ernie = @import("ernie5_5").head_cuda;
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const mm = ernie.multimax;

/// The kernel under the contract: a half's pick (joined by the release's join) or the join (of the release's halves).
pub const Kind = enum { half, join };

/// A planted fault: a half's ties taken to its higher index, its Markov bias not added, or the join's ties high.
pub const Fault = enum { none, upper, unbiased, join_upper };

pub const Entry = struct { name: []const u8, symbol: [:0]const u8, kind: Kind, fault: Fault = .none };

pub const entries = [_]Entry{
    .{ .name = "cuda ernie5_5 head tf_ernie55_dsp_pick_half (a half's MultiMax(logits + bias), its top and lowest greatest index)", .symbol = "tf_ernie55_dsp_pick_half", .kind = .half },
    .{ .name = "control: ernie5_5 DSpark half pick taking the highest index of the greatest", .symbol = "tf_ctl_ernie55_dsp_pick_half_upper", .kind = .half, .fault = .upper },
    .{ .name = "control: ernie5_5 DSpark half pick without the Markov bias", .symbol = "tf_ctl_ernie55_dsp_pick_half_unbiased", .kind = .half, .fault = .unbiased },
    .{ .name = "cuda ernie5_5 head tf_ernie55_dsp_join (the halves' slots: the upper half's only when greater, w1's row)", .symbol = "tf_ernie55_dsp_join", .kind = .join },
    .{ .name = "control: ernie5_5 DSpark join taking a tie to the upper half", .symbol = "tf_ctl_ernie55_dsp_join_upper", .kind = .join, .fault = .join_upper },
};

/// The MultiMax contract's coefficients (contract_ernie5_5_dsp_pick.zig's): the greatest output at 57 alone.
const coeffs: mm.Coeffs = .{ .ranges = .{ -12.5, 15.25, -20, 25 }, .ts = .{ 0.375, -0.5, 0.01953125, -0.0078125 } };
const top = 57;

/// vocab (n, both halves) and the Markov rank (k): the release's, then the fixture's.
const served = &[_]c.Shape{ .{ .rows = 1, .n = 201_216, .k = 256 }, .{ .rows = 1, .n = 2048, .k = 8 } };

fn noSums(_: c.Shape) usize {
    return 0;
}

const rule = "the host's multimax.apply(logits + bias) over both halves, its lowest greatest index, w1's row of it; a non-finite output in either half: fault 1, pick 0";

pub fn spec(e: Entry) c.Spec {
    const tiles = [3]c.Tile{ .{}, .{ .size = if (e.kind == .half) ernie.pick_threads else ernie.join_threads }, .{} };
    return .{ .name = e.name, .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = rule }, .tiles = tiles, .served = if (e.fault == .none) served else served[0..1] };
}

pub fn control(e: Entry) ?g.Gate {
    return if (e.fault == .none) null else .shapes;
}

/// The host's pick over the whole vocabulary: the lowest index of the greatest output, or null when one is not finite.
fn want(z: []const f32, e: []const f32) ?usize {
    var best: usize = 0;
    var most = -std.math.inf(f32);
    for (z, e, 0..) |zv, ev, j| {
        const y = mm.apply(zv + ev, coeffs);
        if (!std.math.isFinite(y)) return null;
        if (y > most) {
            most = y;
            best = j;
        }
    }
    return best;
}

pub const Halves = struct {
    rig: rig_.Rig,
    entry: Entry,
    half_f: cuda.Function,
    join_f: cuda.Function,
    shape: c.Shape = undefined,
    z: []f32 = &.{},
    e: []f32 = &.{},
    w1: []u16 = &.{}, // [n][k]: raw bits, a row's first two its index, so the row copied names itself
    dev: [3]u64 = @splat(0),
    out: [4]u64 = @splat(0), // the pick, the fault, ev, the halves' slots
    msg: [200]u8 = undefined,

    const vt = g.hooks(Halves);

    pub fn kernel(self: *Halves) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = control(self.entry) };
    }

    fn free(self: *Halves) void {
        const a = self.rig.gpu.gpa;
        a.free(self.z);
        a.free(self.e);
        a.free(self.w1);
        self.z = &.{};
        self.e = &.{};
        self.w1 = &.{};
    }

    pub fn deinit(self: *Halves) void {
        self.free();
        self.rig.deinit();
    }

    /// Logits in [-48, 48), bias in [-4, 4); the top at n/4, n/3 and n - 2, sunk by bias at n/5; gate 1: NaN, inf.
    pub fn prepare(self: *Halves, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.n < 8 or shape.n % 2 != 0 or shape.k == 0) return false;
        self.rig.reset();
        self.free();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const n = shape.n;
        const k = shape.k;
        self.z = try a.alloc(f32, n);
        self.e = try a.alloc(f32, n);
        self.w1 = try a.alloc(u16, n * k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.z, self.e) |*zv, *ev| {
            zv.* = (rng.float(f32) * 2 - 1) * 48;
            ev.* = (rng.float(f32) * 2 - 1) * 4;
        }
        for (self.w1, 0..) |*w, i| w.* = switch (i % k) {
            0 => @truncate(i / k),
            1 => @truncate(i / k >> 16),
            else => |d| @truncate((i / k) *% 0x9e37 +% d *% 0x3b),
        };
        for ([_]usize{ n / 4, n / 3, n - 2 }) |j| {
            self.z[j] = top;
            self.e[j] = 0;
        }
        self.z[n / 5] = top;
        self.e[n / 5] = -8;
        if (fill == .nonfinite) {
            self.z[n / 2 - 1] = std.math.nan(f32);
            self.e[n - 1] = std.math.inf(f32);
        }
        self.dev = .{ try self.rig.input(std.mem.sliceAsBytes(self.z)), try self.rig.input(std.mem.sliceAsBytes(self.e)), try self.rig.input(std.mem.sliceAsBytes(self.w1)) };
        self.out = .{ try self.rig.output(4), try self.rig.output(4), try self.rig.output(k * 2), try self.rig.output(2 * ernie.slot_words * 4) };
        return true;
    }

    /// Each half's slot, then the join (one of them the entry's kernel, the other the release's).
    pub fn run(self: *Halves) !void {
        const vh = self.shape.n / 2;
        const s = self.rig.s;
        for (0..2) |i| try ernie.launchPickHalf(self.half_f, s, .{ .logits = self.dev[0] + i * vh * 4, .bias = self.dev[1] + i * vh * 4, .vocab = vh, .k = coeffs, .slot = self.out[3] + i * ernie.slot_words * 4 });
        try ernie.launchJoin(self.join_f, s, .{ .slots = self.out[3], .half = vh, .w1 = self.dev[2], .rank = self.shape.k, .ev = self.out[2], .out = self.out[0], .fault = self.out[1] });
        try s.synchronize();
    }

    pub fn count(self: *Halves) usize {
        return 8 + self.shape.k * 2 + 2 * ernie.slot_words * 4;
    }

    pub fn reference(_: *Halves, w: []f64, mag: []f64) !void {
        @memset(w, 0);
        @memset(mag, 0);
    }

    fn fail(self: *Halves, comptime fmt: []const u8, args: anytype) !?[]const u8 {
        return try std.fmt.bufPrint(&self.msg, fmt, args);
    }

    /// The host's whole-vocabulary pick and fault, and w1's row of the pick, to the byte.
    pub fn check(self: *Halves, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        const k = self.shape.k;
        const found = std.mem.readInt(i32, got[0..4], .little);
        const fault = std.mem.readInt(i32, got[4..8], .little);
        const p = want(self.z, self.e);
        const pick: usize = p orelse 0;
        if (found != @as(i32, @intCast(pick))) return self.fail("picked {d}, the host picks {d}", .{ found, pick });
        if (fault != @intFromBool(p == null)) return self.fail("fault {d} where the host's outputs are {s}", .{ fault, if (p == null) "not all finite" else "finite" });
        if (std.mem.indexOfDiff(u8, got[8..][0 .. k * 2], std.mem.sliceAsBytes(self.w1[pick * k ..][0..k]))) |at| return self.fail("ev's entry {d} is not w1's row {d}", .{ at / 2, pick });
        return null;
    }
};

/// Every registration, on the heap: the gates hold pointers to them.
pub const Set = struct {
    gpa: std.mem.Allocator,
    head: ernie.Head,
    items: [entries.len]Halves = undefined,

    /// The set, its kernels appended to `list` (each control after the kernel it breaks).
    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var head = try ernie.Head.load(gpu.d);
        errdefer head.unload();
        set.* = .{ .gpa = gpu.gpa, .head = head };
        for (&set.items, entries) |*x, e| {
            const f = try set.head.mod.function(e.symbol);
            x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .half_f = if (e.kind == .half) f else set.head.half_fn, .join_f = if (e.kind == .join) f else set.head.join_fn };
        }
        for (&set.items) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.items) |*x| x.deinit();
        set.head.unload();
        set.gpa.destroy(set);
    }
};

/// The halves' gates 1-4 and their controls alone.
pub fn run(gpu: check_.Gpu) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try Set.init(gpu, s, a, &list);
    defer set.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x6861_6c66, &t);
    std.debug.print("SUMMARY ernie5_5 dsp_halves: {d} kernels, {d} pass gates 1-4, {d} fail, {d} known findings; {d} controls: {d} red as planted, {d} missed\n", .{ t.kernels, t.passed, t.failed, t.known, t.controls, t.caught, t.missed });
    try check_.expect(t.problems() == 0, "ernie5_5-dsp-halves contract: {d} gate failures, {d} controls missed", .{ t.failed, t.missed });
}

test "every control is named one, and only the controls plant a fault" {
    for (entries) |e| try std.testing.expectEqual(e.fault != .none, std.mem.startsWith(u8, e.name, "control: "));
}

test "the planted tops: within the lower half and across the halves the lowest wins, and the bias sinks n/5" {
    const n = 16;
    var z: [n]f32 = @splat(1);
    var e: [n]f32 = @splat(0);
    for ([_]usize{ n / 4, n / 3, n - 2 }) |j| z[j] = top;
    z[n / 5] = top;
    e[n / 5] = -8;
    try std.testing.expectEqual(@as(?usize, n / 4), want(&z, &e));
    try std.testing.expect(n / 3 < n / 2 and n - 2 >= n / 2 and n / 5 < n / 4);
}
