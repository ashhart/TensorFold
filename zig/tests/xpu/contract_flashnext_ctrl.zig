//! Bit-exact 4-launch QSA radix select contract against an independent host sort (plus planted negative control).
const std = @import("std");
const core = @import("core");
const xpu = @import("xpu");
const device = @import("contract_rig.zig");
const c = core.spec;
const g = core.gates;

const top: usize = 512;
const width: usize = 2052;
const parts: usize = 16;
const bins: usize = 2048;

fn depth(_: c.Shape) usize {
    return 0;
}

fn key(bits: u32) u32 {
    return if (bits >> 31 == 1) ~bits else bits | 0x8000_0000;
}

pub const FastSelector = struct {
    rig: device.Rig,
    k_hist: xpu.Kernel,
    k_collect: xpu.Kernel,
    k_refine: xpu.Kernel,
    k_emit: xpu.Kernel,
    control: bool,
    arena: std.heap.ArenaAllocator,
    rows: usize = 0,
    pos: usize = 0,
    stride: usize = 0,
    scores: ?*anyopaque = null,
    hist: ?*anyopaque = null,
    cand: ?*anyopaque = null,
    cnt: ?*anyopaque = null,
    win: ?*anyopaque = null,
    meta: ?*anyopaque = null,
    offs: ?*anyopaque = null,
    ids: ?*anyopaque = null,
    counts: ?*anyopaque = null,
    flags: ?*anyopaque = null,
    expected: []u32 = &.{},

    pub fn init(a: std.mem.Allocator, dev: *device.Dev, control: bool) !FastSelector {
        return .{
            .rig = .{ .a = a, .dev = dev },
            .k_hist = try dev.kernel(.flashnext35_ctrlfast, "fn_qsa_fast_hist", .{ 256, 1, 1 }),
            .k_collect = try dev.kernel(.flashnext35_ctrlfast, "fn_qsa_fast_collect", .{ 256, 1, 1 }),
            .k_refine = try dev.kernel(.flashnext35_ctrlfast, "fn_qsa_fast_refine", .{ 256, 1, 1 }),
            .k_emit = try dev.kernel(.flashnext35_ctrlfast, "fn_qsa_fast_emit", .{ 256, 1, 1 }),
            .control = control,
            .arena = .init(a),
        };
    }

    pub fn deinit(self: *FastSelector) void {
        self.k_emit.deinit();
        self.k_refine.deinit();
        self.k_collect.deinit();
        self.k_hist.deinit();
        self.arena.deinit();
        self.rig.deinit();
    }

    const served = [_]c.Shape{
        .{ .rows = 1, .n = 8192, .k = 0 },
        .{ .rows = 16, .n = 32768, .k = 0 },
        .{ .rows = 64, .n = 61440, .k = 0 },
    };
    const vt = g.hooks(FastSelector);

    pub fn kernel(self: *FastSelector) g.Kernel {
        return .{ .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null, .spec = .{
            .name = if (self.control) "QSA fast radix selector one token behind" else "QSA fast 4-launch radix block selection",
            .accum = .none,
            .depth = depth,
            .out = .raw,
            .nan = .{ .stated = "monotonic IEEE bit keys, ties retain source block order" },
            .served = &served,
            .tiles = .{ .{ .size = 64 }, .{}, .{} },
        } };
    }

    pub fn prepare(self: *FastSelector, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 64 or shape.n < 2048 or shape.n > 65536) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.rows = shape.rows;
        self.pos = shape.n;
        self.stride = (self.pos + self.rows + 3) / 4;
        self.expected = try a.alloc(u32, self.count());
        @memset(self.expected, 0xffff_ffff);
        const scores = try a.alloc(u32, self.stride * self.rows);
        const sorted = try a.alloc(u32, self.stride);
        var prng = std.Random.DefaultPrng.init(seed);
        const random = prng.random();
        for (0..self.rows) |r| {
            const end = self.pos + r + 1;
            const blocks = end / 4;
            const row = scores[r * self.stride ..][0..self.stride];
            for (row) |*x| x.* = @bitCast(@as(f32, @floatFromInt(random.intRangeAtMost(i16, -12, 12))));
            if (fill == .nonfinite and row.len >= 4) @memcpy(row[0..4], &[_]u32{ 0xff80_0000, 0x7f80_0000, 0x7fc0_0001, 0xffc0_0001 });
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
        const cs = (self.stride + parts - 1) / parts;
        self.scores = try self.rig.input(std.mem.sliceAsBytes(scores));
        self.hist = try self.rig.scratch(self.rows * bins * 4);
        self.cand = try self.rig.scratch(self.rows * parts * cs * 4);
        self.cnt = try self.rig.scratch(self.rows * parts * 2 * 4);
        self.win = try self.rig.scratch(self.rows * 2 * 4);
        self.meta = try self.rig.scratch(self.rows * 4 * 4);
        self.offs = try self.rig.scratch(self.rows * parts * 2 * 4);
        self.ids = try self.rig.output(self.rows * width * 4);
        self.counts = try self.rig.output(self.rows * 4);
        self.flags = try self.rig.output(self.rows * 4);
        return true;
    }

    pub fn run(self: *FastSelector) !void {
        const pos: i32 = @intCast(self.pos -| @intFromBool(self.control));
        const nb: i32 = @intCast(self.stride);
        const r_u: u32 = @intCast(self.rows);
        try self.rig.launch(self.k_hist, .{ parts, r_u, 1 }, .{ self.scores, pos, self.hist, nb });
        try self.rig.launch(self.k_collect, .{ parts, r_u, 1 }, .{ self.scores, pos, self.hist, self.cand, self.cnt, self.win, nb });
        try self.rig.launch(self.k_refine, .{ r_u, 1, 1 }, .{ pos, self.hist, self.cand, self.cnt, self.win, self.meta, self.offs, nb });
        try self.rig.launch(self.k_emit, .{ parts, r_u, 1 }, .{ self.scores, pos, self.meta, self.offs, self.ids, self.counts, self.flags, nb });
    }

    pub fn count(self: *FastSelector) usize {
        return self.rows * (width + 2);
    }

    pub fn reference(_: *FastSelector, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *FastSelector, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        return if (std.mem.eql(u8, got, std.mem.sliceAsBytes(self.expected))) null else "QSA fast block order, count, sparse flag or unused slot differs";
    }
};
