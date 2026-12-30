//! TF_GLM_KV4's kernels that write rows, keys and lists, under the contract: every byte as the host's replay of them.
const std = @import("std");
const core = @import("core");
const glm = @import("glm_cuda");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_glm_kvt_ref.zig");
const long = @import("contract_glm_kvt_rows.zig").long;

const c = core.contract.spec;
const g = core.contract.gates;
const kvr = glm.kv_ranks;
const reach = glm.kvt_ranks.reach;
const row_bytes = ref.row_bytes;
const tile_bytes = ref.words * 4;

pub const Which = enum { beam, put, weave, split, window, key };

const Said = struct { clean: []const u8, planted: []const u8, rule: []const u8 };
const said = std.enums.EnumArray(Which, Said).init(.{
    .beam = .{ .clean = "cuda glm tf_glm_kvt_beam: TFQ's turbo search, a tile a block", .planted = "control: GLM kvt beam keeps 32 paths", .rule = "tf_glm_kvt_unit sends zeros for a row with a NaN or an infinity, so no such tile is searched: here its words are held to nothing, the other tiles' to the host's" },
    .put = .{ .clean = "cuda glm tf_glm_kvt_put: a row's words and its int8 roped key", .planted = "control: GLM kvt put lands one row late", .rule = "one roped value that is no number makes the key's scale NaN, so all 64 read back as NaN" },
    .weave = .{ .clean = "cuda glm tf_glm_kvt_weave: the ranks' stored rows in the window's order", .planted = "control: GLM kvt weave counts a rank's rows one short", .rule = "row copies: every byte as stored, NaN and infinities included" },
    .split = .{ .clean = "cuda glm tf_glm_kvt_split: a row's keys apart at the reach, listed or all", .planted = "control: GLM kvt split reaches 63 keys", .rule = "integers only: positions, rows and counts" },
    .window = .{ .clean = "cuda glm tf_glm_kvt_window: each row's newest positions", .planted = "control: GLM kvt window starts a row late", .rule = "integers only: positions and counts" },
    .key = .{ .clean = "cuda glm tf_glm_kvt_key: index keys turned into int8", .planted = "control: GLM kvt key writes a row late", .rule = "one value that is no number makes the key's scale NaN, so all 128 read back as NaN; fp16 or bf16 sums would give other codes" },
});

fn noSums(_: c.Shape) usize {
    return 0;
}

/// put: k layers' caches, or 0 for one's rows; split: lists of n, or 0 for every key, on a ring of k, or 0 for a stage.
fn served(which: Which) []const c.Shape {
    return switch (which) {
        .beam => &.{ .{ .rows = 4, .n = ref.latent, .k = 1 }, .{ .rows = 1, .n = ref.latent, .k = 1 } },
        .put => &.{ .{ .rows = 8, .n = 1, .k = 2 }, .{ .rows = 1, .n = 1, .k = 1 }, .{ .rows = 700, .n = 1, .k = 0 } },
        .weave => &.{ .{ .rows = 8, .n = 1, .k = 1 }, .{ .rows = 1, .n = 1, .k = 1 }, .{ .rows = 2048, .n = 1, .k = 1 } },
        .split => &.{ .{ .rows = 8, .n = 2048, .k = 96 }, .{ .rows = 1, .n = 2048, .k = 96 }, .{ .rows = 512, .n = 2048, .k = 0 }, .{ .rows = 4, .n = 0, .k = 96 }, .{ .rows = 512, .n = 0, .k = 0 } },
        .window => &.{ .{ .rows = 8, .n = 128, .k = 1 }, .{ .rows = 1, .n = 128, .k = 1 }, .{ .rows = 512, .n = 128, .k = 1 } },
        .key => &.{ .{ .rows = 8, .n = ref.key, .k = ref.key }, .{ .rows = 1, .n = ref.key, .k = ref.key }, .{ .rows = 600, .n = ref.key, .k = ref.key } },
    };
}

/// One kernel's case: its inputs, and the bytes the host says its outputs hold.
pub const Case = struct {
    rig: rig_.Rig,
    k: *const glm.kvt.Kernels,
    which: Which,
    planted: bool = false,
    shape: c.Shape = undefined,
    at: usize = 0,
    in: [5]u64 = @splat(0),
    out: [3]u64 = @splat(0),
    from: glm.kvt.Rows = undefined,
    want: std.ArrayList(u8) = .empty,
    skip: std.ArrayList(bool) = .empty, // the bytes another registration or the rule holds
    narrow: bool = true, // narrower sums give other bytes
    msg: [160]u8 = undefined,

    const world = 3;
    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        const s = said.get(self.which);
        return .{ .spec = .{ .name = if (self.planted) s.planted else s.clean, .accum = .none, .depth = noSums, .out = .raw, .nan = .{ .stated = s.rule }, .served = served(self.which) }, .ctx = self, .vt = &vt, .control = if (self.planted) .shapes else null };
    }

    pub fn deinit(self: *Case) void {
        self.want.deinit(self.rig.gpu.gpa);
        self.skip.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0) return false;
        self.rig.reset();
        self.shape = shape;
        self.want.clearRetainingCapacity();
        self.skip.clearRetainingCapacity();
        self.narrow = true;
        const gpa = self.rig.gpu.gpa;
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        switch (self.which) {
            .beam => try self.beam(a, rng, fill),
            .put => try self.put(a, rng, fill),
            .weave => {
                const each = std.mem.alignForward(usize, (shape.rows + world - 1) / world, 2);
                const sent = try a.alloc(u8, world * each * row_bytes);
                rng.bytes(sent);
                for (0..shape.rows) |r| try self.want.appendSlice(gpa, sent[(r % world * each + r / world) * row_bytes ..][0..row_bytes]);
                self.in[0] = try self.rig.input(sent);
                self.at = each;
            },
            .split => try self.split(a, rng),
            .window => {
                self.at = if (shape.rows == 1) 5000 else 124; // some rows see fewer than the window holds
                try self.want.appendNTimes(gpa, 0xff, shape.rows * (shape.n + 1) * 4);
                const lists = std.mem.bytesAsSlice(i32, self.want.items);
                for (0..shape.rows) |r| {
                    const n = @min(shape.n, self.at + r + 1);
                    for (0..n) |i| lists[r * shape.n + i] = @intCast(self.at + r + 1 - n + i);
                    lists[shape.rows * shape.n + r] = @intCast(n);
                }
                self.in[0] = try self.position(self.at + @intFromBool(self.planted));
                self.out[0] = try self.rig.output(shape.rows * shape.n * 4);
                self.out[1] = try self.rig.output(shape.rows * 4);
            },
            .key => try self.key(a, rng, fill),
        }
        if (self.which == .beam or self.which == .split or self.which == .window) return true; // several outputs
        self.out[0] = try self.rig.output(self.want.items.len);
        if (self.which == .put and shape.k > 0) {
            var caches: [2]u64 = undefined;
            for (caches[0..shape.k], 0..) |*x, i| x.* = self.out[0] + i * self.want.items.len / shape.k;
            self.in[4] = try self.rig.input(std.mem.sliceAsBytes(caches[0..shape.k]));
        }
        return true;
    }

    fn position(self: *Case, p: usize) !u64 {
        const x: i32 = @intCast(p);
        return self.rig.input(std.mem.asBytes(&x));
    }

    fn beam(self: *Case, a: std.mem.Allocator, rng: std.Random, fill: g.Fill) !void {
        const gpa = self.rig.gpu.gpa;
        const n = 2 * self.shape.rows;
        const x = try a.alloc(f32, n * ref.tile);
        for (x, 0..) |*v, i| v.* = if (i / ref.tile == 3) 0 else rng.floatNorm(f32); // a tile of zeros
        const stats = try a.alloc([3]f32, n);
        if (fill == .nonfinite) {
            x[200] = std.math.nan(f32);
            x[ref.tile + 1] = std.math.inf(f32);
        } else self.narrow = telling(rng, x[0..ref.tile]);
        for (0..n) |i| {
            const tile = x[i * ref.tile ..][0..ref.tile];
            var words: [ref.words]u32 = undefined;
            const planted = fill == .nonfinite and i < 2;
            if (planted) @memset(&words, 0) else ref.search(.f32, .f32, tile, &words, &stats[i]);
            try self.want.appendSlice(gpa, std.mem.sliceAsBytes(&words));
            try self.skip.appendNTimes(gpa, planted, tile_bytes);
            if (planted) stats[i] = @splat(0);
        }
        for (stats, 0..) |s, i| {
            try self.want.appendSlice(gpa, std.mem.sliceAsBytes(&s));
            try self.skip.appendNTimes(gpa, fill == .nonfinite and i < 2, 12);
        }
        self.in[0] = try self.rig.input(std.mem.sliceAsBytes(x));
        self.in[1] = try self.rig.scratch(n * 64 * 128 * 4);
        self.out[0] = try self.rig.output(n * tile_bytes);
        self.out[1] = try self.rig.output(n * 12);
    }

    /// Rows as a decode window's lie, into two layers' caches or one, seven rows in; or a prompt's, into `out`.
    fn put(self: *Case, a: std.mem.Allocator, rng: std.Random, fill: g.Fill) !void {
        const gpa = self.rig.gpu.gpa;
        const rows = self.shape.rows;
        const sets = @max(1, self.shape.k);
        const each = rows / sets;
        self.at = if (self.shape.k > 0) 7 else 0;
        self.from = if (self.shape.k > 0) .{ .src = 0, .ring = 96, .first = 5090, .step = world, .each = each } else .{ .src = 0, .ring = 64 + world * rows, .first = 64 + 1, .step = world, .each = each };
        const words = try a.alloc(u8, rows * 2 * tile_bytes);
        rng.bytes(words);
        const x = try a.alloc(f32, rows * ref.latent);
        for (x) |*v| v.* = rng.floatNorm(f32);
        const rms = try a.alloc(f32, rows);
        for (rms) |*v| v.* = rng.float(f32) + 0.5;
        const source = try a.alloc(u16, sets * self.from.ring * ref.row);
        for (source, 0..) |*h, i| h.* = c.toBf16(rng.floatNorm(f32) * std.math.pow(f32, 2, @floatFromInt(@as(i32, @intCast(i / ref.row % 30)) - 15)));
        const held = self.at + each + 1; // and a row past them, which only the control writes
        try self.want.appendNTimes(gpa, 0xff, sets * held * row_bytes);
        try self.skip.appendNTimes(gpa, false, sets * held * row_bytes);
        for (0..rows) |b| {
            const roped = source[ref.sourceRow(self.from, b) * ref.row + ref.latent ..][0..ref.rope];
            if (b == 1) @memset(roped, 0);
            if (fill == .nonfinite and b != 1 and b < 4) roped[11] = c.toBf16(switch (b) {
                0 => std.math.nan(f32),
                2 => std.math.inf(f32),
                else => -std.math.inf(f32),
            });
            var own: [ref.rope]f32 = undefined;
            for (&own, roped) |*v, h| v.* = ref.wide(h);
            const to = (b / each * held + self.at + b % each) * row_bytes;
            const row = self.want.items[to..][0..row_bytes];
            @memcpy(row[0 .. 2 * tile_bytes], words[b * 2 * tile_bytes ..][0 .. 2 * tile_bytes]);
            const scale = ref.int8(&own, row[ref.at_rope..ref.at_scale]);
            row[ref.at_scale + 4 ..].* = std.mem.toBytes(scale);
            @memset(self.skip.items[to + ref.at_scale ..][0..4], true); // the fitted scale: Fit's
        }
        self.in = .{ try self.rig.input(words), try self.rig.input(std.mem.sliceAsBytes(x)), try self.rig.input(std.mem.sliceAsBytes(rms)), try self.rig.input(std.mem.sliceAsBytes(source)), 0 };
    }

    /// The position a prompt's stage of bf16 rows starts at.
    fn stage(self: *const Case) i32 {
        return @as(i32, @intCast(self.at)) - reach;
    }

    fn split(self: *Case, a: std.mem.Allocator, rng: std.Random) !void {
        const gpa = self.rig.gpu.gpa;
        const rows = self.shape.rows;
        const w = self.shape.n;
        self.at = if (w == 0) 40 else 3000; // every key: the first rows see fewer than the reach
        const lists = try a.alloc(i32, rows * w);
        const counts = try a.alloc(i32, rows);
        for (counts, 0..) |*n, r| n.* = if (w == 0 or r == 1) 0 else @intCast(w - r % 4); // row 1's list is empty
        for (0..rows) |r| { // w of the positions a row sees, ascending
            const seen = self.at + r + 1;
            var left = w;
            for (0..seen) |p| if (rng.uintLessThan(usize, seen - p) < left) {
                lists[r * w + w - left] = @intCast(p);
                left -= 1;
            };
        }
        const words = rows * (2 + reach);
        try self.want.appendNTimes(gpa, 0xff, words * 4);
        const out = std.mem.bytesAsSlice(i32, self.want.items);
        for (0..rows) |r| {
            const own = self.at + r;
            const n: usize = if (w == 0) own + 1 else @intCast(counts[r]);
            var far: usize = 0;
            var near: usize = 0;
            for (0..n) |i| {
                const p: usize = if (w == 0) i else @intCast(lists[r * w + i]);
                if (p + reach <= own) {
                    far += 1;
                } else if (near < reach) {
                    out[2 * rows + r * reach + near] = if (self.shape.k > 0) @intCast(p % self.shape.k) else @as(i32, @intCast(p)) - self.stage();
                    near += 1;
                }
            }
            out[r] = if (w == 0) 0 else @intCast(far);
            out[rows + r] = @intCast(near);
        }
        self.in[0] = if (w > 0) try self.rig.input(std.mem.sliceAsBytes(lists)) else 0;
        self.in[1] = if (w > 0) try self.rig.input(std.mem.sliceAsBytes(counts)) else 0;
        self.in[2] = try self.position(self.at);
        for (&self.out, [_]usize{ 1, 1, reach }) |*o, n| o.* = try self.rig.output(rows * n * 4);
    }

    fn key(self: *Case, a: std.mem.Allocator, rng: std.Random, fill: g.Fill) !void {
        const gpa = self.rig.gpu.gpa;
        self.at = 5;
        const rows = self.at + self.shape.rows;
        const x = try a.alloc(u16, rows * ref.key);
        for (x, 0..) |*h, i| h.* = if (i / ref.key == 7) 0 else c.toBf16(rng.floatNorm(f32) * @as(f32, if (i % ref.key == 3) 20 else 1)); // a zero key, a loud column
        if (fill == .nonfinite) for ([_]f32{ std.math.nan(f32), std.math.inf(f32) }, self.at..) |v, r| {
            x[r * ref.key + 9] = c.toBf16(v);
        };
        try self.want.appendNTimes(gpa, 0xff, (rows + 1) * ref.key_bytes);
        for (self.at..rows) |r| {
            var two: [2][ref.key_bytes]u8 = undefined;
            for (&two, [_]c.Accum{ .f32, .f16 }) |*o, acc| o.* = keyOf(acc, x[r * ref.key ..][0..ref.key]);
            const row = self.want.items[r * ref.key_bytes ..][0..ref.key_bytes];
            row.* = two[0];
            if (r == self.at and fill == .random) self.narrow = !std.mem.eql(u8, row, &two[1]) and !std.mem.eql(u8, row, &keyOf(.bf16, x[r * ref.key ..][0..ref.key]));
        }
        self.in[0] = try self.rig.input(std.mem.sliceAsBytes(x));
        self.in[1] = try self.position(self.at);
    }

    /// As glm.kvt.Kernels and cuda_kvt_ranks.zig launch each.
    pub fn run(self: *Case) !void {
        const s = self.rig.s;
        const i = kvr.cint;
        const k = self.k;
        const rows = self.shape.rows;
        const off: usize = @intFromBool(self.planted);
        switch (self.which) {
            .beam => try kvr.launch(k.beam, s, 2 * rows, 256, .{ self.in[0], self.in[1], self.out[0], self.out[1], i(2 * rows), i(if (self.planted) 32 else 64) }),
            .put => {
                const x = self.from;
                const table = self.in[4];
                try kvr.launch(k.put, s, rows, 64, .{ self.in[0], self.in[1], self.in[2], self.in[3], long(x.ring), long(x.first), i(x.step), i(x.each), long(0), if (table == 0) self.out[0] else 0, table, long(self.at + off) });
            },
            .weave => try kvr.launch(k.weave, s, rows, 64, .{ self.in[0], self.out[0], i(self.at - off), i(world) }),
            .split => try kvr.launch(k.split, s, rows, 64, .{ self.in[0], self.in[1], self.in[2], i(self.shape.n), i(reach - off), i(self.shape.k), @as(c_int, self.stage()), self.out[0], self.out[2], self.out[1] }),
            .window => try k.newest(s, self.in[0], self.shape.n, self.out[0], self.out[1], rows),
            .key => try k.writeKeys(s, self.in[0], self.out[0] + off * ref.key_bytes, self.in[1], rows),
        }
        try s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return self.want.items.len;
    }

    pub fn reference(_: *Case, want: []f64, mag: []f64) !void {
        @memset(want, 0); // held to bytes, not to a bound
        @memset(mag, 0);
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        if (!self.narrow) return "sums in fp16 or bf16 give the same bytes: no proof of fp32 ones";
        const got = try self.rig.outputBytes();
        if (got.len != self.want.items.len) return "its outputs are of another size";
        for (got, self.want.items, 0..) |x, y, i| if (x != y and !(i < self.skip.items.len and self.skip.items[i]) and !self.nanAt(got, i))
            return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} is not the host's", .{ i, got.len });
        return null;
    }

    /// A scale's bytes where both sides hold a NaN: its sign and payload are the machine's.
    fn nanAt(self: *const Case, got: []const u8, i: usize) bool {
        const step: usize, const scale: usize = switch (self.which) {
            .put => .{ row_bytes, ref.at_scale + 4 },
            .key => .{ ref.key_bytes, ref.key },
            else => return false,
        };
        const at = i / step * step + scale; // a row's last four bytes
        return i >= at and std.math.isNan(std.mem.bytesToValue(f32, got[at..][0..4])) and std.math.isNan(std.mem.bytesToValue(f32, self.want.items[at..][0..4]));
    }
};

/// A tile whose words change with fp16 or bf16 sums in the search, and its stats with theirs: one value in four loud.
fn telling(rng: std.Random, tile: *[ref.tile]f32) bool {
    tries: for (0..64) |_| {
        for (tile, 0..) |*v, i| v.* = rng.floatNorm(f32) * @as(f32, if (i % 4 == 0) 8 else 1);
        var words: [ref.words]u32 = undefined;
        var stats: [3]f32 = undefined;
        ref.search(.f32, .f32, tile, &words, &stats);
        for ([_]c.Accum{ .f16, .bf16 }) |acc| {
            var other: [ref.words]u32 = undefined;
            var sums: [3]f32 = undefined;
            ref.search(acc, .f32, tile, &other, &sums);
            if (std.mem.eql(u32, &other, &words)) continue :tries;
            ref.search(.f32, acc, tile, &other, &sums);
            if (std.meta.eql(sums, stats)) continue :tries;
        }
        return true;
    }
    return false;
}

/// An index key as stored: turned with sums in `acc`, rounded to bf16, then its codes and scale.
fn keyOf(acc: c.Accum, x: *const [ref.key]u16) [ref.key_bytes]u8 {
    var y: [ref.key]f32 = undefined;
    for (&y, x) |*v, h| v.* = ref.wide(h);
    ref.turn(acc, ref.key, &y);
    for (&y) |*v| v.* = ref.wide(c.toBf16(v.*));
    var out: [ref.key_bytes]u8 = undefined;
    const scale = ref.int8(&y, out[0..ref.key]);
    out[ref.key..].* = std.mem.toBytes(scale);
    return out;
}
