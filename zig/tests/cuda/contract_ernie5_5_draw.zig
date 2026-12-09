//! ERNIE 5.5's target draw (ernie5_5/head.cu) under the contract: each row's greedy token and logit, as the host's.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ernie = @import("ernie5_5").head_cuda;
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;

/// A planted fault: ties taken to the higher index, or each row's first logit as its top.
pub const Fault = enum { none, upper, first_top };

pub const Entry = struct { name: []const u8, symbol: [:0]const u8, fault: Fault = .none };

pub const entries = [_]Entry{
    .{ .name = "cuda ernie5_5 head tf_ernie55_draw (each fp32 row's lowest greatest index and its logit, -0 equal to +0)", .symbol = "tf_ernie55_draw" },
    .{ .name = "control: ernie5_5 draw taking the highest index of the greatest", .symbol = "tf_ctl_ernie55_draw_upper", .fault = .upper },
    .{ .name = "control: ernie5_5 draw writing each row's first logit as its top", .symbol = "tf_ctl_ernie55_draw_first_top", .fault = .first_top },
};

/// Logits above every random one, tied in each row at two of its own places.
const top = 64;

/// rows, vocab (n): the release's window and first draw, the fixture's window.
const served = &[_]c.Shape{ .{ .rows = 8, .n = 201_216, .k = 0 }, .{ .rows = 1, .n = 201_216, .k = 0 }, .{ .rows = 8, .n = 2048, .k = 0 } };

fn noSums(_: c.Shape) usize {
    return 0;
}

const rule = "the host's first largest logit of each row, -0 equal to +0, and the logit there; a non-finite logit: fault 1, pick 0";

pub fn spec(e: Entry) c.Spec {
    const tiles = [3]c.Tile{ .{ .size = 8 }, .{ .size = ernie.pick_threads }, .{} };
    return .{ .name = e.name, .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = rule }, .tiles = tiles, .served = if (e.fault == .none) served else served[0..1] };
}

pub fn control(e: Entry) ?g.Gate {
    return if (e.fault == .none) null else .shapes;
}

/// The host's draw of a row: the first index of its greatest logit (-0 equal to +0), or null when one is not finite.
fn want(z: []const f32) ?usize {
    var best: usize = 0;
    for (z, 0..) |v, j| {
        if (!std.math.isFinite(v)) return null;
        if (v > z[best]) best = j;
    }
    return best;
}

pub const Draw = struct {
    rig: rig_.Rig,
    entry: Entry,
    f: cuda.Function,
    shape: c.Shape = undefined,
    z: []f32 = &.{}, // [rows][n] logits
    dev: u64 = 0,
    out: [3]u64 = @splat(0), // the picks, the faults, the picks' logits
    msg: [200]u8 = undefined,

    const vt = g.hooks(Draw);

    pub fn kernel(self: *Draw) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = control(self.entry) };
    }

    fn free(self: *Draw) void {
        self.rig.gpu.gpa.free(self.z);
        self.z = &.{};
    }

    pub fn deinit(self: *Draw) void {
        self.free();
        self.rig.deinit();
    }

    /// Logits in [-48, 48), each row's top tied twice, the last's below 0 but -0 then +0; gate 1: NaN, -inf, inf.
    pub fn prepare(self: *Draw, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0) return false;
        self.rig.reset();
        self.free();
        self.shape = shape;
        const n = shape.n;
        self.z = try self.rig.gpu.gpa.alloc(f32, shape.rows * n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.z) |*v| v.* = (rng.float(f32) * 2 - 1) * 48;
        for (0..shape.rows) |r| {
            const z = self.z[r * n ..][0..n];
            if (n >= 64) {
                if (r + 1 == shape.rows) {
                    for (z) |*v| v.* = -@abs(v.*) - 1;
                    z[n / 5] = -0.0;
                    z[n / 4] = 0.0;
                } else {
                    z[n / 3 + r] = top;
                    z[n - 2 - r] = top;
                }
            }
            if (fill == .nonfinite and r < 3 and n >= 8) z[n / 2 - r] = switch (r) {
                0 => std.math.nan(f32),
                1 => -std.math.inf(f32),
                else => std.math.inf(f32),
            };
        }
        self.dev = try self.rig.input(std.mem.sliceAsBytes(self.z));
        self.out = .{ try self.rig.output(shape.rows * 4), try self.rig.output(shape.rows * 4), try self.rig.output(shape.rows * 4) };
        return true;
    }

    pub fn run(self: *Draw) !void {
        try ernie.launchDraw(self.f, self.rig.s, .{ .logits = self.dev, .vocab = self.shape.n, .rows = self.shape.rows, .out = self.out[0], .fault = self.out[1], .top = self.out[2] });
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Draw) usize {
        return self.shape.rows * 12;
    }

    pub fn reference(_: *Draw, w: []f64, mag: []f64) !void {
        @memset(w, 0);
        @memset(mag, 0);
    }

    fn fail(self: *Draw, comptime fmt: []const u8, args: anytype) !?[]const u8 {
        return try std.fmt.bufPrint(&self.msg, fmt, args);
    }

    /// Each row's host pick and fault to the byte, and the logit at the pick to the bit.
    pub fn check(self: *Draw, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        const rows = self.shape.rows;
        const n = self.shape.n;
        for (0..rows) |r| {
            const found = std.mem.readInt(i32, got[r * 4 ..][0..4], .little);
            const fault = std.mem.readInt(i32, got[(rows + r) * 4 ..][0..4], .little);
            const logit = std.mem.readInt(u32, got[(2 * rows + r) * 4 ..][0..4], .little);
            const p = want(self.z[r * n ..][0..n]);
            const pick: usize = p orelse 0;
            if (found != @as(i32, @intCast(pick))) return self.fail("row {d} picked {d}, the host picks {d}", .{ r, found, pick });
            if (fault != @intFromBool(p == null)) return self.fail("row {d}'s fault {d} where its logits are {s}", .{ r, fault, if (p == null) "not all finite" else "finite" });
            const at: u32 = @bitCast(self.z[r * n + pick]);
            if (logit != at) return self.fail("row {d}'s top 0x{x:0>8}, its logit at {d} is 0x{x:0>8}", .{ r, logit, pick, at });
        }
        return null;
    }
};

/// Every registration, on the heap: the gates hold pointers to them.
pub const Set = struct {
    gpa: std.mem.Allocator,
    head: ernie.Head,
    items: [entries.len]Draw = undefined,

    /// The set, its kernels appended to `list` (each control after the kernel it breaks).
    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var head = try ernie.Head.load(gpu.d);
        errdefer head.unload();
        set.* = .{ .gpa = gpu.gpa, .head = head };
        for (&set.items, entries) |*x, e| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .f = try set.head.mod.function(e.symbol) };
        for (&set.items) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.items) |*x| x.deinit();
        set.head.unload();
        set.gpa.destroy(set);
    }
};

/// The draw's gates 1-4 and its controls alone.
pub fn run(gpu: check_.Gpu) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try Set.init(gpu, s, a, &list);
    defer set.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x6472_6177, &t);
    std.debug.print("SUMMARY ernie5_5 draw: {d} kernels, {d} pass gates 1-4, {d} fail, {d} known findings; {d} controls: {d} red as planted, {d} missed\n", .{ t.kernels, t.passed, t.failed, t.known, t.controls, t.caught, t.missed });
    try check_.expect(t.problems() == 0, "ernie5_5-draw contract: {d} gate failures, {d} controls missed", .{ t.failed, t.missed });
}

test "every control is named one, and only the controls plant a fault" {
    for (entries) |e| try std.testing.expectEqual(e.fault != .none, std.mem.startsWith(u8, e.name, "control: "));
}

test "the host takes the first of tied logits, -0 and +0 alike, and no pick past a non-finite one" {
    try std.testing.expectEqual(@as(?usize, 1), want(&[_]f32{ 1, top, 2, top }));
    try std.testing.expectEqual(@as(?usize, 1), want(&[_]f32{ -2, -0.0, -1, 0.0 }));
    try std.testing.expectEqual(@as(?usize, 1), want(&[_]f32{ -2, 0.0, -1, -0.0 }));
    try std.testing.expectEqual(@as(?usize, null), want(&[_]f32{ 1, -std.math.inf(f32) }));
}
