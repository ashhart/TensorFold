//! Ordered top-block selection against an independent host sort, including dense rows and partial blocks.
const std = @import("std");
const core = @import("core");
const xpu = @import("xpu");
const device = @import("contract_rig.zig");
const c = core.spec;
const g = core.gates;

const top = 512;
const width = 2052;

fn depth(_: c.Shape) usize {
    return 0;
}

fn key(bits: u32) u32 {
    return if (bits >> 31 == 1) ~bits else bits | 0x80000000;
}

pub const Selector = struct {
    rig: device.Rig,
    k: xpu.Kernel,
    control: bool,
    arena: std.heap.ArenaAllocator,
    rows: usize = 0,
    pos: usize = 0,
    stride: usize = 0,
    scores: ?*anyopaque = null,
    ids: ?*anyopaque = null,
    counts: ?*anyopaque = null,
    flags: ?*anyopaque = null,
    expected: []u32 = &.{},

    pub fn init(a: std.mem.Allocator, dev: *device.Dev, control: bool) !Selector {
        return .{ .rig = .{ .a = a, .dev = dev }, .k = try dev.kernelFor(.flashnext_fp8, "fn_qsa_select", a), .arena = .init(a), .control = control };
    }

    pub fn deinit(self: *Selector) void {
        self.k.deinit();
        self.arena.deinit();
        self.rig.deinit();
    }

    const served = [_]c.Shape{
        .{ .rows = 64, .n = 2047, .k = 0 },
        .{ .rows = 1, .n = 8192, .k = 0 },
        .{ .rows = 63, .n = 32768, .k = 0 },
        .{ .rows = 64, .n = 61440, .k = 0 },
    };
    const vt = g.hooks(Selector);

    pub fn kernel(self: *Selector) g.Kernel {
        return .{ .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null, .spec = .{
            .name = if (self.control) "QSA selector one token behind" else "QSA owner ordered block selection",
            .accum = .none,
            .depth = depth,
            .out = .raw,
            .nan = .{ .stated = "scores use their monotonic IEEE bit keys, ties retain source block order" },
            .served = &served,
            .tiles = .{ .{ .size = 64 }, .{}, .{} },
        } };
    }

    pub fn prepare(self: *Selector, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 64 or shape.n > 65536) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.rows = shape.rows;
        self.pos = shape.n;
        self.stride = (self.pos + self.rows + 3) / 4;
        self.expected = try a.alloc(u32, self.count());
        @memset(self.expected, 0xffffffff);
        const scores = try a.alloc(u32, self.stride * self.rows);
        const sorted = try a.alloc(u32, self.stride);
        var prng = std.Random.DefaultPrng.init(seed);
        const random = prng.random();
        for (0..self.rows) |r| {
            const end = self.pos + r + 1;
            const blocks = end / 4;
            const row = scores[r * self.stride ..][0..self.stride];
            for (row) |*x| x.* = @bitCast(@as(f32, @floatFromInt(random.intRangeAtMost(i16, -12, 12))));
            if (fill == .nonfinite and row.len >= 4) @memcpy(row[0..4], &[_]u32{ 0xff800000, 0x7f800000, 0x7fc00001, 0xffc00001 });
            const sparse = blocks > top;
            self.expected[self.rows * width + r] = @intCast(if (sparse) top * 4 + end % 4 else end);
            self.expected[self.rows * (width + 1) + r] = @intFromBool(sparse);
            if (!sparse) continue;
            for (row[0..blocks], sorted[0..blocks]) |score, *k| k.* = key(score);
            std.mem.sortUnstable(u32, sorted[0..blocks], {}, std.sort.desc(u32));
            const cutoff = sorted[top - 1];
            const ids = self.expected[r * width ..][0..width];
            var used: usize = 0;
            for ([_]bool{ false, true }) |ties| {
                for (row[0..blocks], 0..) |score, block| {
                    if (used == 4 * top) break;
                    const k = key(score);
                    if (if (ties) k != cutoff else k <= cutoff) continue;
                    for (0..4) |j| ids[used + j] = @intCast(4 * block + j);
                    used += 4;
                }
            }
            for (0..end % 4) |j| ids[used + j] = @intCast(4 * blocks + j);
        }
        self.scores = try self.rig.input(std.mem.sliceAsBytes(scores));
        self.ids = try self.rig.output(self.rows * width * 4);
        self.counts = try self.rig.output(self.rows * 4);
        self.flags = try self.rig.output(self.rows * 4);
        return true;
    }

    pub fn run(self: *Selector) !void {
        const pos = self.pos -| @intFromBool(self.control);
        try self.rig.launch(self.k, .{ @intCast(self.rows), 1, 1 }, .{ self.scores, @as(i32, @intCast(pos)), self.ids, self.counts, self.flags, @as(i32, @intCast(self.stride)) });
    }

    pub fn count(self: *Selector) usize {
        return self.rows * (width + 2);
    }

    pub fn reference(_: *Selector, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *Selector, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        return if (std.mem.eql(u8, got, std.mem.sliceAsBytes(self.expected))) null else "block order, key count, sparse flag or unused slot differs";
    }
};
