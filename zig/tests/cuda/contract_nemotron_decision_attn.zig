//! Nemotron Decision's bidirectional attention over packed segments, head by head against core/attention_ref.zig.
const std = @import("std");
const cuda = @import("cuda");
const gpu_check = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const attn = @import("contract_attn.zig");
const common = @import("contract_nemotron_decision_common.zig");

const D = common.head_dim;
const H = common.heads;
const KV = common.kv_heads;
const tile_rows = common.nd.rows_per_tile;

/// The P x V chain of a row: every key it sees, folded 64 at a time.
fn keyChain(s: c.Shape) usize {
    return s.k + 64;
}

/// Shape: rows in the pass, query heads (n), and the most keys a row sees (k).
const served = [_]c.Shape{
    .{ .rows = 300, .n = H, .k = 130 },
    .{ .rows = 1, .n = H, .k = 1 },
    .{ .rows = 45, .n = H, .k = 33 },
    .{ .rows = 800, .n = H, .k = 520 },
};

pub const Case = struct {
    /// own: state_sees_own_question (trunkless reads); shared: state_sees_no_questions (trunk + branches).
    pub const Which = enum { own, shared };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    k: *const common.nd.Kernels,
    which: Which,
    control: bool,
    r: ?attn.Ref = null,
    rows: usize = 0,
    seg: []i32 = &.{},
    tile: []i32 = &.{},
    of: []usize = &.{},
    q: []u16 = &.{},
    kk: []u16 = &.{},
    v: []u16 = &.{},
    dev: [5]u64 = @splat(0),
    out: u64 = 0,

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, k: *const common.nd.Kernels, which: Which, control: bool) !Case {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .k = k, .which = which, .control = control };
    }

    pub fn deinit(self: *Case) void {
        if (self.r) |*r| r.deinit();
        self.rig.deinit();
        self.arena.deinit();
    }

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.which) {
            inline else => |w| if (self.control) "control nemotron_decision attention " ++ @tagName(w) ++ " omits the last tile" else "nemotron_decision attention " ++ @tagName(w),
        };
        return .{
            .name = name,
            .accum = .f32,
            .depth = keyChain,
            .ops = 1,
            .out = .bf16,
            .tiles = .{ .{ .size = tile_rows }, .{}, .{ .size = 64 } },
            .served = &served,
            .sums = .{ .why = attn.why },
        };
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub fn count(self: *Case) usize {
        return self.rows * H * D;
    }

    fn scale() f32 {
        return @floatCast(1 / @sqrt(@as(f64, D)));
    }

    fn keys(self: *const Case, row: usize) usize {
        const s = self.seg[4 * self.of[row] ..][0..4];
        return @intCast(s[1] + s[3]);
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n != H or shape.k == 0) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.rows = if (fill == .nonfinite) @max(shape.rows, shape.k) else shape.rows;
        const sg = try common.segments(a, self.which == .shared, self.rows, shape.k);
        self.seg = sg.seg;
        self.tile = sg.tile;
        self.of = try a.alloc(usize, self.rows);
        for (0..self.seg.len / 4) |sn| for (0..@intCast(self.seg[4 * sn + 1])) |j| {
            self.of[@as(usize, @intCast(self.seg[4 * sn])) + j] = sn;
        };
        var most: usize = 0;
        for (0..self.rows) |row| most = @max(most, self.keys(row));
        if (self.r) |*r| r.deinit();
        self.r = null;
        self.r = try attn.Ref.init(self.rig.gpu.gpa, D, most);
        self.q = try a.alloc(u16, self.rows * H * D);
        self.kk = try a.alloc(u16, self.rows * KV * D);
        self.v = try a.alloc(u16, self.rows * KV * D);
        for ([_][]u16{ self.q, self.kk, self.v }) |x| for (x) |*e| {
            e.* = attn.normal(rng);
        };
        switch (fill) {
            .random => {},
            .nonfinite => self.plant(),
            .stress => try self.stress(rng),
        }
        for ([_][]const u8{ std.mem.sliceAsBytes(self.q), std.mem.sliceAsBytes(self.kk), std.mem.sliceAsBytes(self.v), std.mem.sliceAsBytes(self.seg), std.mem.sliceAsBytes(self.tile) }, &self.dev) |bytes, *p| p.* = try self.rig.input(bytes);
        self.out = try self.rig.output(self.count() * 2);
        return true;
    }

    /// NaN in a query, key and value; ±inf values; and a head whose first 64-key tile scores -inf.
    fn plant(self: *Case) void {
        const b = c.toBf16;
        self.q[(0 * H + 0) * D + 3] = b(std.math.nan(f32));
        if (self.rows > 1) self.kk[(1 * KV + 2) * D + 4] = b(std.math.nan(f32));
        if (self.rows > 2) self.v[(2 * KV + 1) * D + 9] = b(-std.math.inf(f32));
        if (self.rows > 3) self.v[(3 * KV + 5) * D + 20] = b(std.math.inf(f32));
        if (self.rows > 4) self.v[(4 * KV + 5) * D + 20] = b(-std.math.inf(f32));
        // Key head 3 scores -inf on its first 64-key tile and finite after, so its outputs stay finite.
        if (self.rows > 64) {
            for (0..self.rows) |row| for (3 * (H / KV)..4 * (H / KV)) |h| {
                self.q[(row * H + h) * D] = b(1.0);
            };
            for (0..64) |row| self.kk[(row * KV + 3) * D] = b(-std.math.inf(f32));
        }
    }

    /// Gate 4: every key alike (each p is 1); a read's values mirrored over its rows, the other branches' zero.
    fn stress(self: *Case, rng: std.Random) !void {
        const a = self.arena.allocator();
        var key: [D]u16 = undefined;
        for (&key) |*e| e.* = attn.normal(rng);
        for (0..self.rows * KV) |i| @memcpy(self.kk[i * D ..][0..D], &key);
        @memset(self.v, 0);
        for (0..self.seg.len / 4) |s| {
            const x = self.seg[4 * s ..][0..4];
            // shared: one read is the trunk and its first branch, contiguous rows; the other branches stay zero
            if (self.which == .shared and s > 0) break;
            const len: usize = @intCast(if (self.which == .shared and self.seg.len >= 8) x[1] + self.seg[5] else x[1]);
            const col = try a.alloc(f32, len);
            for (0..KV) |kh| for (0..D) |e| {
                attn.mirrored(rng, col);
                for (col, 0..) |y, j| self.v[((@as(usize, @intCast(x[0])) + j) * KV + kh) * D + e] = c.toBf16(y);
            };
        }
    }

    pub fn run(self: *Case) !void {
        const tiles = self.tile.len / 2 - @intFromBool(self.control);
        try self.k.attention(self.rig.s, self.dev[0], self.dev[1], self.dev[2], self.out, self.dev[3], self.dev[4], tiles, H, KV, scale());
        try self.rig.s.synchronize();
    }

    /// Output head i (row i / H, head i % H): its segment's trunk rows, then its own rows.
    pub fn load(self: *Case, i: usize, hd: *attn.Head) !void {
        const row = i / H;
        const head = i % H;
        const kh = head / (H / KV);
        const s = self.seg[4 * self.of[row] ..][0..4];
        for (hd.q, 0..) |*y, e| y.* = c.fromBf16(self.q[(row * H + head) * D + e]);
        var n: usize = 0;
        for ([_][2]usize{ .{ @intCast(s[2]), @intCast(s[3]) }, .{ @intCast(s[0]), @intCast(s[1]) } }) |span| for (0..span[1]) |j| {
            const kr = span[0] + j;
            for (0..D) |e| {
                hd.k[n * D + e] = c.fromBf16(self.kk[(kr * KV + kh) * D + e]);
                hd.v[n * D + e] = c.fromBf16(self.v[(kr * KV + kh) * D + e]);
            }
            n += 1;
        };
        hd.n = n;
    }

    fn heads(self: *Case) usize {
        return self.rows * H;
    }

    pub fn check(self: *Case, at: g.Gate) !?[]const u8 {
        return self.r.?.check(self, self.heads(), scale(), try self.rig.outputBytes(), at);
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        return self.r.?.reference(self, self.heads(), scale(), want, mag);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.r.?.simulate(self, self.heads(), scale(), acc, order, out);
    }
};
