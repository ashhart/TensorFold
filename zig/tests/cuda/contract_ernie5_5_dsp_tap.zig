//! ERNIE 5.5's DSpark tap (ernie5_5/dspark.cu) under the contract: a row's 4 mHC streams averaged, as vLLM-ERNIE does.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ernie = @import("ernie5_5").dspark_cuda;
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const rows = contract.rows;
const bfr = core.bf16_round;

/// The release's hidden width and mHC streams.
const hidden = 4096;
const streams = 4;

/// A planted fault (control entries): stream 0 alone, or the streams' sum not divided by their count.
pub const Fault = enum { none, first, undivided };

pub const Entry = struct { name: []const u8, symbol: [:0]const u8, fault: Fault = .none };

pub const entries = [_]Entry{
    .{ .name = "cuda ernie5_5 dspark tf_ernie55_dsp_tap (a row's 4 streams summed in fp32, divided by 4, rounded once)", .symbol = "tf_ernie55_dsp_tap" },
    .{ .name = "control: ernie5_5 dspark tap of stream 0 alone", .symbol = "tf_ctl_ernie55_dsp_tap_first", .fault = .first },
    .{ .name = "control: ernie5_5 dspark tap of the streams' sum, not divided", .symbol = "tf_ctl_ernie55_dsp_tap_undivided", .fault = .undivided },
};

/// rows x hidden x streams: a decode row, a verify window, a prompt chunk.
pub const served = &[_]c.Shape{ .{ .rows = 1, .n = hidden, .k = streams }, .{ .rows = 8, .n = hidden, .k = streams }, .{ .rows = 256, .n = hidden, .k = streams } };

/// One chain of 3 adds over the 4 streams.
fn depth(s: c.Shape) usize {
    return s.k - 1;
}

const why = "stress rows are 4096 + a - 4096 + b with a, b on 2^-4: exact in fp32 in any order, past fp16's and bf16's ulp at 4096";

/// ops: the division by the stream count (exact at 4, counted as one rounding).
pub fn spec(e: Entry) c.Spec {
    // edges: widths about the block's 256 threads, so a thread's last column runs short
    const tiles = [3]c.Tile{ .{}, .{ .size = 256, .step = 1, .min = 1 }, .{} };
    return .{ .name = e.name, .accum = .f32, .depth = depth, .ops = 1, .out = .bf16, .tiles = tiles, .served = if (e.fault == .none) served else served[0..1], .sums = .{ .why = why } };
}

pub const Tap = struct {
    rig: rig_.Rig,
    entry: Entry,
    f: cuda.Function,
    shape: c.Shape = undefined,
    x: []u16 = &.{}, // rows of `k` bf16 streams, `n` wide each
    out: u64 = 0,
    dev: u64 = 0,

    const vt = g.hooks(Tap);

    pub fn kernel(self: *Tap) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.fault == .none) null else .shapes };
    }

    fn free(self: *Tap) void {
        self.rig.gpu.gpa.free(self.x);
        self.x = &.{};
    }

    pub fn deinit(self: *Tap) void {
        self.free();
        self.rig.deinit();
    }

    /// Streams in [-4, 4), every 13th column 20x; stress: 4096 + a - 4096 + b; gate 1: NaN, infinities, +inf with -inf.
    pub fn prepare(self: *Tap, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        self.rig.reset();
        self.free();
        self.shape = shape;
        const n = shape.n;
        const k = shape.k;
        self.x = try self.rig.gpu.gpa.alloc(u16, shape.rows * k * n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (0..shape.rows) |r| for (0..k) |s| for (0..n) |d| {
            const at = (r * k + s) * n + d;
            const small: f32 = @as(f32, @floatFromInt(rng.intRangeAtMost(i32, -63, 63))) / 16;
            self.x[at] = bfr.bits(switch (fill) {
                .stress => switch (s % 4) {
                    0 => 4096,
                    2 => -4096,
                    else => small,
                },
                else => (rng.float(f32) * 8 - 4) * (if (d % 13 == 5) @as(f32, 20) else 1),
            });
        };
        if (fill == .nonfinite) {
            const planted = [_]struct { usize, usize, usize, f32 }{ .{ 0, 0, 7, std.math.nan(f32) }, .{ 0, 1, n - 1, std.math.inf(f32) }, .{ 0, 2, 3, std.math.inf(f32) }, .{ 0, 3, 3, -std.math.inf(f32) } };
            for (planted) |p| if (p[1] < k and p[2] < n) {
                self.x[(p[0] * k + p[1]) * n + p[2]] = bfr.bits(p[3]);
            };
        }
        self.dev = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.out = try self.rig.output(shape.rows * n * 2);
        return true;
    }

    pub fn run(self: *Tap) !void {
        const n = self.shape.n;
        try ernie.launchTap(self.f, self.rig.s, self.dev, self.shape.k * n * 2, self.out, n * 2, self.shape.rows, n, self.shape.k);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Tap) usize {
        return self.shape.rows * self.shape.n;
    }

    fn terms(self: *Tap, r: usize, d: usize, t: []f64) void {
        const n = self.shape.n;
        for (t, 0..) |*v, s| v.* = c.fromBf16(self.x[(r * self.shape.k + s) * n + d]);
    }

    /// The streams' mean in float64; mag: their magnitudes' mean.
    pub fn reference(self: *Tap, want: []f64, mag: []f64) !void {
        var t: [streams]f64 = undefined;
        const k = self.shape.k;
        for (0..self.shape.rows) |r| for (0..self.shape.n) |d| {
            self.terms(r, d, t[0..k]);
            var sum: f64 = 0;
            var abs: f64 = 0;
            for (t[0..k]) |v| {
                sum += v;
                abs += @abs(v);
            }
            want[r * self.shape.n + d] = sum / @as(f64, @floatFromInt(k));
            mag[r * self.shape.n + d] = abs / @as(f64, @floatFromInt(k));
        };
    }

    /// The sum in `acc`, in `order`, divided by the count.
    pub fn simulate(self: *Tap, acc: c.Accum, order: g.Order, out: []f64) !void {
        var t: [streams]f64 = undefined;
        const k = self.shape.k;
        for (0..self.shape.rows) |r| for (0..self.shape.n) |d| {
            self.terms(r, d, t[0..k]);
            out[r * self.shape.n + d] = rows.sumIn(acc, order, t[0..k]) / @as(f64, @floatFromInt(k));
        };
    }
};

/// Every registration, on the heap: the gates hold pointers to them.
pub const Set = struct {
    gpa: std.mem.Allocator,
    dsp: ernie.Dspark,
    items: [entries.len]Tap = undefined,

    /// The set, its kernels appended to `list` (each control after the kernel it breaks).
    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var m = try ernie.Dspark.load(gpu.d);
        errdefer m.unload();
        set.* = .{ .gpa = gpu.gpa, .dsp = m };
        for (&set.items, entries) |*x, e| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .f = try set.dsp.mod.function(e.symbol) };
        for (&set.items) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.items) |*x| x.deinit();
        set.dsp.unload();
        set.gpa.destroy(set);
    }
};

/// The tap's gates 1-4 and its controls alone.
pub fn run(gpu: check_.Gpu) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try Set.init(gpu, s, a, &list);
    defer set.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x7461_7073, &t);
    std.debug.print("SUMMARY ernie5_5 dsp_tap: {d} kernels, {d} pass gates 1-4, {d} fail, {d} known findings; {d} controls: {d} red as planted, {d} missed\n", .{ t.kernels, t.passed, t.failed, t.known, t.controls, t.caught, t.missed });
    try check_.expect(t.problems() == 0, "ernie5_5-dsp-tap contract: {d} gate failures, {d} controls missed", .{ t.failed, t.missed });
}

test "every control is named one, and only the controls plant a fault" {
    for (entries) |e| try std.testing.expectEqual(e.fault != .none, std.mem.startsWith(u8, e.name, "control: "));
}

test "the stress rows' sums are exact in fp32 in every order and leave fp16 and bf16" {
    const t = [_]f64{ 4096, 37.0 / 16.0, -4096, -5.0 / 16.0 };
    const exact = (t[1] + t[3]);
    for ([_]g.Order{ .sequential, .pairwise, .strided }) |o| {
        try std.testing.expectEqual(exact, rows.sumIn(.f32, o, &t));
        try std.testing.expect(rows.sumIn(.f16, o, &t) != exact and rows.sumIn(.bf16, o, &t) != exact);
    }
}
