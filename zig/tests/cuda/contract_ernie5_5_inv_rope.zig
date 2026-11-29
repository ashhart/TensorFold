//! ERNIE 5.5's inverse rope (ernie5_5/hca.cu) under the contract: the output's rope dims turned back, and by ranks.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ernie = @import("ernie5_5_hca_cuda");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const hh = ernie.hca;

const hd = hh.head_dim;
const nh = hh.vha_heads;
/// The released config's compress_rope_theta and rope_scaling (YaRN, factor 16 over 65,536 positions).
const theta = 160000;
const factor = 16;
const original = 65536;

/// A planted fault (control entries): the pairs turned forward, or by the next position's angle.
pub const Fault = enum { none, forward, next_position };

pub const Entry = struct { name: []const u8, symbol: [:0]const u8, fault: Fault = .none };

pub const entries = [_]Entry{
    .{ .name = "cuda ernie5_5 hca tf_ernie55_inv_rope (the output's GPT-J pairs turned back at the row's position)", .symbol = "tf_ernie55_inv_rope" },
    .{ .name = "control: ernie5_5 inv rope turned forward, the q's rope again", .symbol = "tf_ctl_ernie55_inv_rope_forward", .fault = .forward },
    .{ .name = "control: ernie5_5 inv rope at the next position", .symbol = "tf_ctl_ernie55_inv_rope_next_position", .fault = .next_position },
};

/// rows, the first row's position, the heads: the window filling, position 0, a chunk, past sincosf's fast range, 1M.
pub const served = &[_]c.Shape{ .{ .rows = 4, .n = 126, .k = nh }, .{ .rows = 1, .n = 0, .k = nh }, .{ .rows = 64, .n = 4000, .k = nh }, .{ .rows = 1, .n = 199_999, .k = nh }, .{ .rows = 2, .n = (1 << 20) - 2, .k = nh } };

/// No sums: a pair's two products and their sum, each output checked against float64 with its own roundings.
fn noSums(_: c.Shape) usize {
    return 0;
}

pub fn spec(e: Entry) c.Spec {
    return .{ .name = e.name, .accum = .none, .depth = noSums, .out = .bf16, .served = if (e.fault == .none) served else served[0..1] };
}

pub const Inv = struct {
    rig: rig_.Rig,
    entry: Entry,
    f: cuda.Function,
    shape: c.Shape = undefined,
    x: []u16 = &.{}, // [rows][64][512], bf16
    freq: [hh.rope / 2]f32 = undefined,
    extra: []f64 = &.{}, // per output: the allowance for its own roundings beyond the spec's bound
    dev: [3]u64 = @splat(0), // x, freq, pos
    out: u64 = 0,

    const vt = g.hooks(Inv);

    pub fn kernel(self: *Inv) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.fault == .none) null else .shapes };
    }

    fn free(self: *Inv) void {
        const a = self.rig.gpu.gpa;
        a.free(self.x);
        a.free(self.extra);
        self.x = &.{};
        self.extra = &.{};
    }

    pub fn deinit(self: *Inv) void {
        self.free();
        self.rig.deinit();
    }

    /// x in [-2, 2); gate 1 plants NaN in a nope dim, inf in a rope dim and -inf in the last.
    pub fn prepare(self: *Inv, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k != nh) return false;
        hh.invCheck(shape.rows) catch return false;
        self.rig.reset();
        self.free();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        self.x = try a.alloc(u16, shape.rows * nh * hd);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * 4 - 2);
        if (fill == .nonfinite) {
            const planted = [_]struct { usize, f32 }{ .{ 5, std.math.nan(f32) }, .{ hd + hh.nope + 3, std.math.inf(f32) }, .{ self.x.len - 1, -std.math.inf(f32) } };
            for (planted) |p| if (p[0] < self.x.len) {
                self.x[p[0]] = c.toBf16(p[1]);
            };
        }
        self.freq = core.rope_yarn.yarn(theta, factor, original).freq;
        const pos0 = [1]i32{@intCast(shape.n)};
        self.dev = .{ try self.rig.input(std.mem.sliceAsBytes(self.x)), try self.rig.input(std.mem.sliceAsBytes(&self.freq)), try self.rig.input(std.mem.sliceAsBytes(&pos0)) };
        self.out = try self.rig.output(self.x.len * 2);
        return true;
    }

    pub fn run(self: *Inv) !void {
        try ernie.invRopeWith(self.f, self.rig.s, self.dev[0], self.dev[1], self.dev[2], self.out, self.shape.rows);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Inv) usize {
        return self.x.len;
    }

    /// hca.turnBack in float64; mag: a pair's |x c| + |x' s| (a nope dim's |x|); extra: 8 units of those terms.
    pub fn reference(self: *Inv, want: []f64, mag: []f64) !void {
        const a = self.rig.gpu.gpa;
        a.free(self.extra);
        self.extra = &.{};
        self.extra = try a.alloc(f64, want.len);
        @memset(self.extra, 0);
        for (0..self.shape.rows) |r| {
            const pos: i64 = @intCast(self.shape.n + r);
            for (0..nh) |h| {
                const at = (r * nh + h) * hd;
                const o = want[at..][0..hd];
                for (o, self.x[at..][0..hd], mag[at..][0..hd]) |*w, b, *m| {
                    w.* = c.fromBf16(b);
                    m.* = @abs(w.*);
                }
                hh.turnBack(o, &self.freq, pos);
                for (self.freq, 0..) |f, l| {
                    const ang = hh.angle(f, pos);
                    const co = @abs(@cos(ang));
                    const si = @abs(@sin(ang));
                    const k = at + hh.nope + 2 * l;
                    const x0 = c.fromBf16(self.x[k]);
                    const x1 = c.fromBf16(self.x[k + 1]);
                    mag[k] = @abs(x0) * co + @abs(x1) * si;
                    mag[k + 1] = @abs(x1) * co + @abs(x0) * si;
                    self.extra[k] = 8 * 0x1p-24 * mag[k];
                    self.extra[k + 1] = 8 * 0x1p-24 * mag[k + 1];
                }
            }
        }
    }

    pub fn bounds(self: *Inv, want: []const f64, mag: []const f64, allow: []f64) !void {
        _ = want;
        _ = mag;
        for (allow, self.extra) |*l, x| l.* += x * (1 + 0x1p-7);
    }
};

/// tf_ernie55_inv_rope_heads's launches: two ranks of 32 heads, one of all 64, and the control's rank 1 a position on.
pub const Ranks = enum { two, one, next_position };

pub const HeadsEntry = struct { name: []const u8, ranks: Ranks };

pub const heads_entries = [_]HeadsEntry{
    .{ .name = "cuda ernie5_5 hca tf_ernie55_inv_rope_heads (two ranks of 32 heads, each turned back alone)", .ranks = .two },
    .{ .name = "cuda ernie5_5 hca tf_ernie55_inv_rope_heads (one rank of all 64 heads)", .ranks = .one },
    .{ .name = "control: ernie5_5 inv rope heads with rank 1 at the next position", .ranks = .next_position },
};

pub fn headsSpec(e: HeadsEntry) c.Spec {
    return .{ .name = e.name, .accum = .none, .depth = noSums, .out = .bf16, .replaces = "tf_ernie55_inv_rope", .nan = .{ .stated = "tf_ernie55_inv_rope's bytes, non-finite outputs included" }, .served = if (e.ranks == .next_position) served[0..1] else served };
}

/// tf_ernie55_inv_rope's bytes from a rank's heads at a time: each rank's rows copied apart, turned back, put back.
pub const Heads = struct {
    rig: rig_.Rig,
    entry: HeadsEntry,
    whole: Inv, // tf_ernie55_inv_rope on the same inputs: the bytes to equal
    f: cuda.Function,
    x: [2]u64 = @splat(0), // each rank's rows, [rows][n][512]
    freq: u64 = 0,
    pos: [2]u64 = @splat(0), // each rank's first position: the row's, or for the control's rank 1 the next
    part: [2]u64 = @splat(0),
    out: u64 = 0, // [rows][64][512]
    msg: [160]u8 = undefined,

    const vt = g.hooks(Heads);

    pub fn kernel(self: *Heads) g.Kernel {
        return .{ .spec = headsSpec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.ranks == .next_position) .shapes else null };
    }

    pub fn deinit(self: *Heads) void {
        self.whole.deinit();
        self.rig.deinit();
    }

    fn ranks(self: *const Heads) usize {
        return if (self.entry.ranks == .one) 1 else 2;
    }

    fn heads(self: *const Heads) usize {
        return nh / self.ranks();
    }

    /// tf_ernie55_inv_rope's inputs (Inv.prepare), each rank's heads of x copied apart.
    pub fn prepare(self: *Heads, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!try self.whole.prepare(shape, fill, seed)) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        const rows = shape.rows;
        const n = self.heads();
        for (0..self.ranks()) |r| {
            const mine = try a.alloc(u16, rows * n * hd);
            defer a.free(mine);
            for (0..rows) |t| @memcpy(mine[t * n * hd ..][0 .. n * hd], self.whole.x[(t * nh + r * n) * hd ..][0 .. n * hd]);
            self.x[r] = try self.rig.input(std.mem.sliceAsBytes(mine));
            self.part[r] = try self.rig.scratch(mine.len * 2);
            const p0 = [1]i32{@intCast(shape.n + @intFromBool(r == 1 and self.entry.ranks == .next_position))};
            self.pos[r] = try self.rig.input(std.mem.sliceAsBytes(&p0));
        }
        self.freq = try self.rig.input(std.mem.sliceAsBytes(&self.whole.freq));
        self.out = try self.rig.output(self.whole.x.len * 2);
        return true;
    }

    pub fn run(self: *Heads) !void {
        const rows = self.whole.shape.rows;
        const n = self.heads();
        const a = self.rig.gpu.gpa;
        for (0..self.ranks()) |r| try ernie.invRopeHeadsWith(self.f, self.rig.s, self.x[r], self.freq, self.pos[r], self.part[r], rows, n);
        const all = try a.alloc(u16, rows * nh * hd);
        defer a.free(all);
        const mine = try a.alloc(u16, rows * n * hd);
        defer a.free(mine);
        for (0..self.ranks()) |r| {
            @memcpy(std.mem.sliceAsBytes(mine), try self.rig.bytes(self.part[r], mine.len * 2));
            for (0..rows) |t| @memcpy(all[(t * nh + r * n) * hd ..][0 .. n * hd], mine[t * n * hd ..][0 .. n * hd]);
        }
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.out, .len = all.len * 2 }).upload(0, std.mem.sliceAsBytes(all));
        try self.rig.s.synchronize();
    }

    /// The kernel it replaces on the same inputs.
    pub fn replaced(self: *Heads) ![]const u8 {
        try self.whole.run();
        return self.whole.rig.bytes(self.whole.out, self.whole.count() * 2);
    }

    /// Gate 1: tf_ernie55_inv_rope's bytes, with some output non-finite so the planted values reach it.
    pub fn check(self: *Heads, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from tf_ernie55_inv_rope's", .{ at, got.len });
        for (0..self.count()) |i| if (c.classOf(c.read(.bf16, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&self.msg, "no output is non-finite: the planted values prove nothing", .{});
    }

    pub fn count(self: *Heads) usize {
        return self.whole.count();
    }

    pub fn reference(self: *Heads, want: []f64, mag: []f64) !void {
        return self.whole.reference(want, mag);
    }
};

/// Every registration, on the heap: the gates hold pointers to them.
pub const Set = struct {
    gpa: std.mem.Allocator,
    hca: ernie.Hca,
    items: [entries.len]Inv = undefined,
    parts: [heads_entries.len]Heads = undefined,

    /// The set, its kernels appended to `list` (each control after the kernel it breaks).
    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var m = try ernie.Hca.load(gpu.d);
        errdefer m.unload();
        set.* = .{ .gpa = gpu.gpa, .hca = m };
        for (&set.items, entries) |*x, e| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .f = try set.hca.mod.function(e.symbol) };
        const fh = try set.hca.mod.function("tf_ernie55_inv_rope_heads");
        for (&set.parts, heads_entries) |*x, e| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = e, .whole = .{ .rig = .{ .gpu = gpu, .s = s }, .entry = entries[0], .f = set.items[0].f }, .f = fh };
        for (&set.items) |*x| try list.append(a, x.kernel());
        for (&set.parts) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.items) |*x| x.deinit();
        for (&set.parts) |*x| x.deinit();
        set.hca.unload();
        set.gpa.destroy(set);
    }
};

/// The inverse rope's gates 1-4 and its controls alone.
pub fn run(gpu: check_.Gpu) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try Set.init(gpu, s, a, &list);
    defer set.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x696e76, &t);
    std.debug.print("SUMMARY ernie5_5 inv_rope: {d} kernels, {d} pass gates 1-4, {d} fail, {d} known findings; {d} controls: {d} red as planted, {d} missed\n", .{ t.kernels, t.passed, t.failed, t.known, t.controls, t.caught, t.missed });
    try check_.expect(t.problems() == 0, "ernie5_5-inv-rope contract: {d} gate failures, {d} controls missed", .{ t.failed, t.missed });
}

test "every control is named one, and only the controls plant a fault" {
    for (entries) |e| try std.testing.expectEqual(e.fault != .none, std.mem.startsWith(u8, e.name, "control: "));
    for (heads_entries) |e| try std.testing.expectEqual(e.ranks == .next_position, std.mem.startsWith(u8, e.name, "control: "));
}

test "the served shapes fit the launch, the controls' first one away from position 0, the last ending at the 1M end" {
    for (served) |x| try hh.invCheck(x.rows);
    try std.testing.expect(served[0].n > 0);
    const last = served[served.len - 1];
    try std.testing.expectEqual(@as(usize, (1 << 20) - 1), last.n + last.rows - 1);
}
