//! #6251 attention replacements: every partial byte, or fused output, against the frozen pre-PR bodies.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const glm = @import("glm_cuda");
const rig_ = @import("contract_rig.zig");
const sums = @import("contract_glm6251_sums.zig");
const c = core.contract.spec;
const g = core.contract.gates;

pub const Family = enum { glm, pages, mla, split, hy4, hca };
pub const Entry = struct {
    name: []const u8,
    symbol: [:0]const u8,
    family: Family = .glm,
    hb: u32 = 16,
    fp8: bool = false,
    sparse: bool = true,
    fused: bool = false,
};

fn depth(s: c.Shape) usize {
    return 576 + 512 + (s.k + 511) / 512;
}

const shapes = [_]c.Shape{
    .{ .rows = 8, .n = 17, .k = 513 },
    .{ .rows = 1, .n = 1, .k = 1 },
    .{ .rows = 63, .n = 15, .k = 31 },
    .{ .rows = 64, .n = 16, .k = 32 },
    .{ .rows = 65, .n = 31, .k = 33 },
    .{ .rows = 127, .n = 32, .k = 511 },
    .{ .rows = 128, .n = 33, .k = 512 },
    .{ .rows = 129, .n = 32, .k = 1025 },
    .{ .rows = 641, .n = 32, .k = 2048 },
};

pub const Probe = struct {
    rig: rig_.Rig,
    entry: Entry,
    f: cuda.Function,
    old: cuda.Function,
    merge: cuda.Function,
    wrong_count: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    nch: usize = 0,
    split_rank: c_int = 0,
    counts: []const i32 = &.{},
    in: [7]u64 = @splat(0), // q, cache, scales, pos, tokens, counts, changed counts or position
    pt: u64 = 0,
    ps: i64 = 0,
    parts: [3]u64 = @splat(0),
    base_parts: [3]u64 = @splat(0),
    out: u64 = 0,
    base_out: u64 = 0,
    baseline: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Probe) void {
        self.rig.deinit();
        if (self.arena) |*a| a.deinit();
        self.baseline.deinit(self.rig.gpu.gpa);
    }

    pub fn kernel(self: *Probe) g.Kernel {
        return .{
            .spec = .{
                .name = self.entry.name,
                .accum = .f32,
                .depth = depth,
                .out = if (self.entry.fused) .bf16 else .f32,
                .replaces = "pre-6251 common/mla.cuh, and tf_glm_merge for fused outputs",
                .nan = .{ .stated = "predecessor bytes, including exceptional payloads and count-zero sentinels" },
                // Uniform scores isolate value sums; separate QK, mass and merge precision proofs remain unproven.
                .sums = .{ .why = "value stress does not independently discriminate QK, mass or merge precision" },
                .tiles = .{ .{ .size = 64 }, .{ .size = self.entry.hb }, .{ .size = 512 } },
                .served = &shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.wrong_count) .shapes else null,
        };
    }

    const vt = g.hooks(Probe);

    fn width(self: *const Probe) usize {
        return switch (self.entry.family) {
            .mla, .split, .hy4 => 576,
            else => 512,
        };
    }

    fn lengths(self: *const Probe) [3]usize {
        const n = self.nch * self.shape.rows * self.shape.n;
        return .{ n * 512 * 4, n * 4, n * 4 };
    }

    pub fn count(self: *const Probe) usize {
        if (self.entry.fused) return self.shape.rows * self.shape.n * 512;
        const n = self.lengths();
        return (n[0] + n[1] + n[2]) / 4;
    }

    pub fn prepare(self: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n == 0 or s.k == 0 or s.n > 64 or s.k > 2048) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = s;
        self.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const kw = self.width();
        const span = s.k + s.rows + 1024;
        const q = try a.alloc(u16, s.rows * s.n * kw);
        const cache = try a.alloc(u16, span * kw);
        const codes = try a.alloc(u8, span * 512);
        const scales = try a.alloc(f32, span);
        for (q) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        for (cache) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        for (codes) |*v| v.* = rng.uintLessThan(u8, 127) | (rng.int(u8) & 128);
        for (scales, 0..) |*v, i| v.* = @as(f32, @floatFromInt(1 + i % 7)) * 0.125;
        if (fill == .stress) {
            @memset(q, 0);
            for (0..span) |key| {
                const v = sums.value(key);
                @memset(cache[key * kw ..][0..kw], c.toBf16(v));
                @memset(codes[key * 512 ..][0..512], if (v < 0) 0xb8 else 0x38);
                scales[key] = @abs(v);
            }
        }
        const tok = try a.alloc(i32, s.rows * s.k);
        const cnt = try a.alloc(i32, s.rows);
        const bad = try a.alloc(i32, s.rows);
        const edges = [_]usize{ 0, 1, 31, 32, 33, 511, 512, 513, 1025, 2048 };
        for (0..s.rows) |r| {
            cnt[r] = @intCast(@min(s.k, if (r % edges.len == edges.len - 1) s.k else edges[r % edges.len]));
            bad[r] = @max(cnt[r] - 1, 0);
            for (0..s.k) |i| tok[r * s.k + i] = @intCast((r * 257 + i * 17) % span);
            if (fill == .stress) {
                cnt[r] = @intCast(s.k);
                bad[r] = @intCast(s.k - 1);
                for (0..s.k) |i| tok[r * s.k + i] = @intCast(i);
            }
        }
        if (s.rows == 1) {
            cnt[0] = @intCast(s.k);
            bad[0] = @intCast(s.k - 1);
        }
        self.counts = cnt;
        if (fill == .nonfinite) {
            const values = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
            for (values, 1..) |v, r| if (r < s.rows) {
                q[r * s.n * kw + 3] = c.toBf16(v);
            };
            if (s.rows > 4) {
                q[4 * s.n * kw + 3] = c.toBf16(std.math.inf(f32));
                q[4 * s.n * kw + 4] = c.toBf16(-std.math.inf(f32));
            }
            const key: usize = if (self.entry.sparse and s.rows > 4) @intCast(tok[4 * s.k]) else 0;
            cache[key * kw + 9] = c.toBf16(std.math.nan(f32));
            codes[key * 512 + 9] = 0x7f;
        }
        const pos: i32 = @intCast(s.k - 1);
        const bad_pos = pos - 1;
        self.nch = if (self.entry.sparse) (s.k + 511) / 512 else (s.k + s.rows - 1 + 511) / 512;
        var cache_bytes: []const u8 = if (self.entry.fp8) codes else std.mem.sliceAsBytes(cache);
        self.pt = 0;
        self.ps = 0;
        if (self.entry.family == .pages) {
            const np = (span + 511) / 512;
            const ids = try a.alloc(i32, np);
            const paged = try a.alloc(u16, (np + 2) * 512 * kw);
            @memset(paged, c.toBf16(0.75));
            for (ids, 0..) |*id, i| id.* = @intCast(np - i);
            for (0..span) |i| {
                const at = (@as(usize, @intCast(ids[i / 512])) * 512 + i % 512) * kw;
                @memcpy(paged[at..][0..kw], cache[i * kw ..][0..kw]);
            }
            if (self.entry.sparse) for (tok) |*v| {
                const i: usize = @intCast(v.*);
                v.* = @intCast(@as(usize, @intCast(ids[i / 512])) * 512 + i % 512);
            };
            cache_bytes = std.mem.sliceAsBytes(paged);
            self.pt = try self.rig.input(std.mem.sliceAsBytes(ids));
            self.ps = @intCast(512 * kw * 2);
        }
        if (self.entry.family == .split) {
            self.split_rank = if (self.nch > 1) 1 else 0;
            const rank: usize = @intCast(self.split_rank);
            const local = (self.nch + 1 - rank) / 2;
            const split = try a.alloc(u16, local * 512 * kw);
            @memset(split, 0);
            for (0..local) |i| {
                const first = (2 * i + rank) * 512;
                const n = @min(@as(usize, 512), span - first);
                @memcpy(split[i * 512 * kw ..][0 .. n * kw], cache[first * kw ..][0 .. n * kw]);
            }
            cache_bytes = std.mem.sliceAsBytes(split);
            self.nch = local;
        }
        self.in = .{
            try self.rig.input(std.mem.sliceAsBytes(q)),
            try self.rig.input(cache_bytes),
            try self.rig.input(std.mem.sliceAsBytes(scales)),
            try self.rig.input(std.mem.asBytes(&pos)),
            try self.rig.input(std.mem.sliceAsBytes(tok)),
            try self.rig.input(std.mem.sliceAsBytes(cnt)),
            try self.rig.input(if (self.entry.sparse) std.mem.sliceAsBytes(bad) else std.mem.asBytes(&bad_pos)),
        };
        for (self.lengths(), 0..) |n, i| {
            self.parts[i] = if (self.entry.fused) try self.rig.scratch(n) else try self.rig.output(n);
            self.base_parts[i] = try self.rig.scratch(n);
        }
        if (self.entry.fused) {
            self.out = try self.rig.output(self.count() * 2);
            self.base_out = try self.rig.scratch(self.count() * 2);
        }
        return true;
    }

    fn chunkLaunch(self: *Probe, f: cuda.Function, parts: [3]u64, bad: bool, baseline: bool) !void {
        const e = self.entry;
        const family: Family = if (baseline and e.family == .hy4) .mla else e.family;
        const s = self.shape;
        const pos = if (bad and !e.sparse) self.in[6] else self.in[3];
        const counts = if (bad and e.sparse) self.in[6] else self.in[5];
        var args: cuda.Args = .{};
        args.add(self.in[0]);
        args.add(self.in[1]);
        if (e.fp8) args.add(self.in[2]);
        if (family != .hy4) args.add(pos);
        if (family != .split) {
            args.add(self.in[4]);
            args.add(counts);
        }
        for (parts) |p| args.add(p);
        inline for (.{ s.rows, s.n }) |v| args.add(@as(i64, @intCast(v)));
        if (family != .split) args.add(@as(i64, @intCast(s.k)));
        args.add(@as(f32, 1.0 / 16.0));
        if (family == .split) {
            args.add(@as(c_int, 2));
            args.add(self.split_rank);
        } else if (family != .hy4) {
            args.add(@as(c_int, @intFromBool(e.sparse)));
            if (!e.fp8) {
                args.add(self.pt);
                args.add(self.ps);
            }
        }
        const smem: u32 = if (self.width() == 576) 93568 else if (e.hb == 32) glm.glue.chunksSmem(32) else glm.glue.chunksSmem(16);
        try cuda.launch.launch(f, .{
            .grid = .{ .x = @intCast(s.rows), .y = @intCast((s.n + e.hb - 1) / e.hb), .z = @intCast(self.nch) },
            .block = .{ .x = 256 },
            .shared = smem,
        }, self.rig.s, &args);
    }

    pub fn run(self: *Probe) !void {
        if (!self.entry.fused) {
            try self.chunkLaunch(self.f, self.parts, self.wrong_count, false);
        } else {
            var args: cuda.Args = .{};
            args.add(self.in[0]);
            args.add(self.in[1]);
            if (self.entry.fp8) args.add(self.in[2]);
            inline for (.{ self.in[4], if (self.wrong_count) self.in[6] else self.in[5], self.out }) |p| args.add(p);
            inline for (.{ self.shape.rows, self.shape.n, self.shape.k }) |v| args.add(@as(i64, @intCast(v)));
            args.add(@as(f32, 1.0 / 16.0));
            args.add(@as(c_int, @intCast(self.nch)));
            try cuda.launch.launch(self.f, .{
                .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast((self.shape.n + self.entry.hb - 1) / self.entry.hb) },
                .block = .{ .x = 256 },
                .shared = if (self.entry.hb == 32) glm.glue.chunksSmem(32) else glm.glue.chunksSmem(16),
            }, self.rig.s, &args);
        }
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Probe) ![]const u8 {
        for (self.base_parts, self.lengths()) |p, n| {
            try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = p, .len = n }).fill8(0xff, self.rig.s.handle);
        }
        try self.chunkLaunch(self.old, self.base_parts, false, true);
        self.baseline.clearRetainingCapacity();
        if (self.entry.fused) {
            try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.base_out, .len = self.count() * 2 }).fill8(0xff, self.rig.s.handle);
            var args: cuda.Args = .{};
            inline for (.{ self.base_parts[0], self.base_parts[1], self.base_parts[2], self.base_out, self.in[5] }) |p| args.add(p);
            inline for (.{ self.shape.rows, self.shape.n }) |v| args.add(@as(i64, @intCast(v)));
            args.add(@as(c_int, @intCast(self.nch)));
            args.add(@as(c_int, 1));
            try cuda.launch.launch(self.merge, .{
                .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast(self.shape.n) },
                .block = .{ .x = 128 },
            }, self.rig.s, &args);
            try self.baseline.appendSlice(self.rig.gpu.gpa, try self.rig.bytes(self.base_out, self.count() * 2));
        } else for (self.base_parts, self.lengths()) |p, n| {
            try self.baseline.appendSlice(self.rig.gpu.gpa, try self.rig.bytes(p, n));
        }
        return self.baseline.items;
    }

    pub fn check(self: *Probe, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at|
            return try std.fmt.bufPrint(&self.msg, "predecessor differs at byte {d} of {d}", .{ at, got.len });
        return null;
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        return sums.reference(self, want, mag);
    }

    pub fn simulate(self: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        return sums.simulate(self, acc, order, out);
    }

    pub fn bounds(_: *Probe, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0);
    }
};
