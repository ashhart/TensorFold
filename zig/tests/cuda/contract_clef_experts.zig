//! Clef-2 hyper-connection mixing and sparse expert dispatch on SM121.
const std = @import("std");
const cuda = @import("cuda");
const gpu_check = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const common = @import("contract_clef_common.zig");
const bf = common.bf;
const sum = contract.rows.sumIn;

fn depth(s: c.Shape) usize {
    return if (s.k == 2048) 24 else if (s.k == 256) 16 else s.k - 1;
}

// Four rows, the fewest the warp-per-item mix takes, then the usual sizes.
fn fromFour(comptime n: usize, comptime k: usize) []const c.Shape {
    return &.{ .{ .rows = 5, .n = n, .k = k }, .{ .rows = 4, .n = n, .k = k }, .{ .rows = 33, .n = n, .k = k }, .{ .rows = 8192, .n = n, .k = k } };
}

fn shapes(comptime n: usize, comptime k: usize) []const c.Shape {
    return &.{ .{ .rows = 5, .n = n, .k = k }, .{ .rows = 33, .n = n, .k = k }, .{ .rows = 8192, .n = n, .k = k } };
}

fn sigmoid(x: f64) f64 {
    return bf(1 / (1 + @exp(-x)));
}

fn silu(x: f64) f64 {
    return bf(x / (1 + @exp(-x)));
}

fn signal(i: usize, salt: usize) f64 {
    return (@as(f64, @floatFromInt((i *% 43 +% (i >> 5) *% 7 +% salt) % 127)) - 63) / 16;
}

fn readInt(bytes: []const u8, i: usize) u32 {
    return std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
}

pub const Case = struct {
    pub const Which = enum { normalize, normalize_warp, activate, combine_bf16, combine_f32, combine_fused_bf16, combine_fused_f32, gated, route, positions, gather, unpack, reduce_bf16, reduce_f32, reduce_part };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    which: Which,
    control: bool,
    f: cuda.Function,
    rows: usize = 0,
    width: usize = 0,
    fill: g.Fill = .random,
    salt: usize = 0,
    x: []u16 = &.{},
    y: []u16 = &.{},
    h: []f32 = &.{},
    ids: []u32 = &.{},
    src: u64 = 0,
    aux: u64 = 0,
    pos: u64 = 0,
    shared_h: []u16 = &.{},
    gate_h: []u16 = &.{},
    shared: u64 = 0,
    gate: u64 = 0,
    out: u64 = 0,
    extra: u64 = 0,
    counts: u64 = 0,
    experts: []i32 = &.{},
    inv: []f32 = &.{},
    weight: []u16 = &.{},
    inv_ptr: u64 = 0,
    weight_ptr: u64 = 0,

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, module: cuda.Module, which: Which, control: bool) !Case {
        const symbol = switch (which) {
            inline else => |op| contract.registry.clefSymbol("expert." ++ @tagName(op)),
        };
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .f = try module.function(symbol), .which = which, .control = control };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.which) {
            inline else => |op| if (self.control) "control clef_cuda expert." ++ @tagName(op) ++ " short launch" else "clef_cuda expert." ++ @tagName(op),
        };
        const served: []const c.Shape = switch (self.which) {
            // The block-per-item form serves one to three rows; four and more take the warp-per-item form.
            .normalize => &.{ .{ .rows = 3, .n = 8192, .k = 2048 }, .{ .rows = 1, .n = 8192, .k = 2048 }, .{ .rows = 2, .n = 8192, .k = 2048 } },
            .normalize_warp => fromFour(8192, 2048),
            .activate => shapes(260, 1),
            .combine_bf16, .combine_f32 => shapes(2048, 4),
            .combine_fused_bf16, .combine_fused_f32 => fromFour(2048, 4),
            .gated => shapes(512, 1),
            .route => shapes(8, 256),
            .positions => shapes(8, 1),
            .gather => shapes(16384, 1),
            // The unpacker addresses whole 32-row strips, including in the five-to-eight-row nonfinite gate.
            .unpack => &.{ .{ .rows = 32, .n = 32 * 2048, .k = 1 }, .{ .rows = 64, .n = 32 * 512, .k = 1 } },
            .reduce_bf16, .reduce_f32, .reduce_part => shapes(2048, 8),
        };
        return .{
            .name = name,
            .accum = if (served[0].k > 1) .f32 else .none,
            .depth = depth,
            .out = switch (self.which) {
                .normalize, .normalize_warp, .combine_f32, .combine_fused_f32, .reduce_f32 => .f32,
                .positions => .raw,
                else => .bf16,
            },
            .nan = switch (self.which) {
                .route => .{ .stated = "any nonfinite logit leaves that row unwritten and contributes no counts" },
                .positions => .{ .stated = "integer permutation only, including repeated IDs and empty experts" },
                .reduce_part => .{ .stated = "a non-finite routed value or weight reaches its row only through the experts in the share's range, and a shared or gate value only through the share's own rows" },
                else => .propagate,
            },
            .in_place = self.which == .activate,
            .tiles = .{ .{ .size = if (self.which == .unpack) 32 else 4 }, .{}, .{} },
            .served = served,
            .ops = if (self.normalizes()) 5 else 0,
            .sums = .{ .exact = self.which != .route },
        };
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub fn count(self: *Case) usize {
        return if (self.which == .normalize_warp) self.rows * 4 else self.rows * self.width;
    }

    fn normalizes(self: *const Case) bool {
        return self.which == .normalize or self.which == .normalize_warp;
    }

    fn fused(self: *const Case) bool {
        return self.which == .combine_fused_bf16 or self.which == .combine_fused_f32;
    }

    fn input(self: *Case, data: anytype) !u64 {
        return self.rig.input(std.mem.sliceAsBytes(data));
    }

    fn vector(self: *Case, len: usize, offset: usize) ![]u16 {
        const v = try self.arena.allocator().alloc(u16, len);
        for (v, 0..) |*p, i| p.* = c.toBf16(@floatCast(signal(i, self.salt + offset)));
        if (self.fill == .nonfinite) {
            v[0] = 0x7fc0;
            v[len / 3] = 0x7f80;
            v[len - 1] = 0xff80;
        }
        return v;
    }

    // The eight winners occupy different lanes, with the eighth tied against a later expert on alternate rows.
    fn winner(self: *Case, row: usize, rank: usize) usize {
        return ((self.salt + row * 19 + rank * 59) % 239);
    }

    fn logit(self: *Case, rank: usize) f64 {
        return -@as(f64, @floatFromInt(rank)) * (if (self.fill == .stress) @as(f64, 0.3125) else 0.5);
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const strip: usize = if (self.which == .unpack) 32 else 1;
        if (shape.rows == 0 or shape.rows > 8192 / strip or shape.n % strip != 0) return false;
        const n = shape.rows * strip;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        self.rows = n;
        self.width = shape.n / strip;
        self.fill = fill;
        self.salt = seed % 127;
        const a = self.arena.allocator();
        const len = self.count();
        self.inv = &.{};
        self.out = try self.rig.output(if (self.which == .positions) len * 4 else len * c.size(self.spec().out));
        switch (self.which) {
            .normalize, .normalize_warp, .combine_bf16, .combine_f32, .combine_fused_bf16, .combine_fused_f32 => {
                const norm = self.normalizes();
                self.x = try self.vector(if (norm) 8192 else n * 8192, 1);
                self.h = try a.alloc(f32, n * 8192);
                for (self.h, 0..) |*v, i| {
                    v.* = @floatCast(signal(i, self.salt));
                    if (fill == .stress) {
                        self.x[if (norm) i % 8192 else i] = 0;
                        v.* = if (norm) (if (i % 2048 == 0) 247 else 1) else switch (i / 2048 % 4) {
                            0 => 2,
                            1 => 0x1p-7,
                            2 => 0x1p-12,
                            else => 0,
                        };
                    }
                }
                if (fill == .nonfinite) {
                    self.h[0] = std.math.nan(f32);
                    self.h[2048] = std.math.inf(f32);
                    self.h[4096] = -std.math.inf(f32);
                }
                self.src = try self.input(self.x);
                self.aux = try self.input(self.h);
                if (norm) self.extra = try self.rig.output(n * 8192 * 2);
                // Powers of two keep every recomputed normalised value exact, as the combine probes need.
                if (self.fused()) {
                    self.inv = try a.alloc(f32, n * 4);
                    for (self.inv, 0..) |*v, r| v.* = if (fill == .stress) 1 else @as(f32, 1) / @as(f32, @floatFromInt(@as(u32, 1) << @intCast(r % 3)));
                    self.weight = try a.alloc(u16, 8192);
                    for (self.weight, 0..) |*v, i| v.* = c.toBf16(if (fill == .stress) 0 else ([4]f32{ 0, 1, -0.5, 3 })[(i + self.salt) % 4]);
                    self.inv_ptr = try self.input(self.inv);
                    self.weight_ptr = try self.input(self.weight);
                }
            },
            .activate, .gated, .unpack => {
                self.x = try self.vector(if (self.which == .gated) n * 1024 else len, 0);
                self.src = try self.input(self.x);
            },
            .route => {
                self.x = try a.alloc(u16, n * 256);
                @memset(self.x, c.toBf16(-16));
                for (0..n) |r| {
                    for (0..8) |j| self.x[r * 256 + self.winner(r, j)] = c.toBf16(@floatCast(self.logit(j)));
                    if (r % 2 == 1) self.x[r * 256 + 255] = c.toBf16(@floatCast(self.logit(7)));
                }
                if (fill == .nonfinite) {
                    self.x[0] = 0x7fc0;
                    self.x[256 + 127] = 0x7f80;
                    self.x[3 * 256 - 1] = 0xff80;
                }
                self.src = try self.input(self.x);
                self.extra = try self.rig.output(len * 4);
                self.counts = try self.rig.output(256 * 4);
            },
            .positions => {
                self.ids = try a.alloc(u32, len);
                var offsets: [256]u32 = @splat(0);
                for (self.ids, 0..) |*id, i| {
                    id.* = @intCast(if (i % 3 == 0) 255 else self.winner(i / 8, i % 8));
                    offsets[id.*] += 1;
                }
                var total: u32 = 0;
                for (&offsets) |*v| {
                    const k = v.*;
                    v.* = total;
                    total += k;
                }
                self.src = try self.input(self.ids);
                self.aux = try self.input(&offsets);
            },
            .gather, .reduce_bf16, .reduce_f32, .reduce_part => {
                self.ids = try a.alloc(u32, n * 8);
                for (self.ids, 0..) |*p, i| p.* = @intCast((i % 8) * n + i / 8);
                self.pos = try self.input(self.ids);
                if (self.which == .gather) {
                    self.x = try self.vector(n * 2048, 0);
                } else {
                    self.x = try self.vector(n * 16384, 0);
                    self.y = try self.vector(n * 8, 1);
                    const shared = try self.vector(len, 2);
                    const gate = try self.vector(n, 3);
                    if (fill == .stress) {
                        @memset(shared, 0);
                        @memset(self.y, c.toBf16(0.125));
                        for (self.x, 0..) |*v, i| v.* = c.toBf16(switch (i / (n * 2048)) {
                            0 => 8,
                            1 => 0x1p-5,
                            2 => 0x1p-10,
                            else => 0,
                        });
                    }
                    self.aux = try self.input(self.y);
                    self.shared = try self.input(shared);
                    self.gate = try self.input(gate);
                    if (self.which == .reduce_part) {
                        self.experts = try a.alloc(i32, n * 8);
                        for (self.experts, 0..) |*e, i| e.* = if (i % 13 == 5) -1 else @intCast((i * 37 + 11 + self.salt) % 256);
                        self.extra = try self.input(self.experts);
                    }
                    self.shared_h = shared;
                    self.gate_h = gate;
                }
                self.src = try self.input(self.x);
            },
        }
        return true;
    }

    pub fn run(self: *Case) !void {
        const n = self.rows;
        const blocks = n - @as(usize, @intFromBool(self.control));
        const r = &self.rig;
        switch (self.which) {
            .normalize => try common.launch(r, self.f, blocks * 4, 1, if (n == 1) 128 else 64, .{ self.aux, self.src, self.out, self.extra, @as(u8, 0) }),
            .normalize_warp => {
                const items = n * 4;
                try common.launch(r, self.f, (items + 7) / 8 - @intFromBool(self.control), 1, 256, .{ self.aux, self.src, self.out, self.extra, @as(i32, @intCast(items)) });
            },
            .activate => {
                try common.copy(r, self.out, self.src, n * 260 * 2);
                try common.launch(r, self.f, blocks, 1, 256, .{ self.out, self.out + n * 256 * 2, @as(i32, @intCast(n)) });
            },
            .combine_bf16, .combine_f32 => try common.launch(r, self.f, blocks * 8, 1, 256, .{ self.src, self.aux, self.out, @as(u8, @intFromBool(self.which == .combine_bf16)) }),
            .combine_fused_bf16, .combine_fused_f32 => {
                const first: u8 = @intFromBool(self.which == .combine_fused_bf16);
                try common.launch(r, self.f, blocks * 8, 1, 256, .{ self.src, self.aux, self.inv_ptr, self.weight_ptr, self.out, first });
            },
            .gated => try common.launch(r, self.f, blocks, 1, 512, .{ self.src, self.src + 1024, self.out, @as(i32, 1024) }),
            .route => {
                try r.zero(self.counts, 1024);
                try common.launch(r, self.f, blocks, 1, 32, .{ self.src, self.extra, self.out, self.counts });
            },
            .positions => try common.launch(r, self.f, if (self.control) 255 else 256, 1, 32, .{ self.src, self.aux, self.out, @as(i32, @intCast(n * 8)) }),
            .gather => try common.launch(r, self.f, blocks * 8, 1, 256, .{ self.src, self.pos, self.out }),
            .unpack => try common.launch(r, self.f, self.count() / 1024 - @as(usize, @intFromBool(self.control)), 1, 256, .{ self.src, self.out, @as(i32, @intCast(self.width)) }),
            .reduce_bf16, .reduce_f32 => try common.launch(r, self.f, blocks * 8, 1, 256, .{ self.src, self.aux, self.pos, self.shared, self.gate, self.out }),
            .reduce_part => {
                const own = self.ownRows();
                try common.launch(r, self.f, blocks * 8, 1, 256, .{ self.src, self.aux, self.pos, self.extra, @as(i32, part_lo), @as(i32, part_hi), self.shared + own.first * 4096, self.gate + own.first * 2, @as(i32, @intCast(own.first)), @as(i32, @intCast(own.count)), self.out });
            },
        }
    }

    fn routing(self: *Case, acc: c.Accum, order: g.Order) [8]f64 {
        var terms: [8]f64 = undefined;
        for (&terms, 0..) |*v, j| v.* = @exp(self.logit(j));
        const denom = sum(acc, order, &terms);
        for (&terms) |*v| v.* = bf(v.* / denom);
        return terms;
    }

    fn scale(self: *Case, row: usize, acc: c.Accum, order: g.Order) f64 {
        var terms: [2048]f64 = undefined;
        for (&terms, self.h[row * 2048 ..][0..2048]) |*t, v| t.* = @as(f64, v) * v;
        return 1 / @sqrt(sum(acc, order, &terms) / 2048 + 1e-6);
    }

    fn mix(self: *Case, i: usize, acc: c.Accum, order: g.Order) f64 {
        var terms: [4]f64 = undefined;
        const first = self.which == .combine_bf16 or self.which == .combine_fused_bf16;
        for (&terms, 0..) |*t, j| {
            const k = (i / 2048 * 4 + j) * 2048 + i % 2048;
            const h: f64 = self.h[k];
            const a = if (self.inv.len == 0) h else h * self.inv[k / 2048] * (1 + @as(f64, c.fromBf16(self.weight[k % 8192])));
            const p = sigmoid(c.fromBf16(self.x[k])) * (if (first and self.inv.len != 0) bf(a) else a);
            t.* = if (first) bf(p) else p;
        }
        const v = sum(acc, order, &terms) * 0.25;
        return if (first) bf(v) else v;
    }

    /// reduce_part (a token-split rank's share): experts [64, 192), rejected pairs, own rows' shared expert.
    const part_lo = 64;
    const part_hi = 192;

    /// reduce_part's own rows: from a quarter of the way down, half of them (at least one).
    fn ownRows(self: *const Case) struct { first: usize, count: usize } {
        return .{ .first = self.rows / 4, .count = @max(1, self.rows / 2) };
    }

    fn reducePart(self: *Case, i: usize, acc: c.Accum, order: g.Order) f64 {
        var terms: [9]f64 = undefined;
        var len: usize = 0;
        const r = i / 2048;
        for (0..8) |j| {
            const pair = r * 8 + j;
            const e = self.experts[pair];
            if (e < part_lo or e >= part_hi) continue;
            terms[len] = bf(@as(f64, c.fromBf16(self.x[self.ids[pair] * 2048 + i % 2048])) * c.fromBf16(self.y[pair]));
            len += 1;
        }
        const own = self.ownRows();
        if (r >= own.first and r < own.first + own.count) {
            terms[len] = bf(sigmoid(c.fromBf16(self.gate_h[r])) * c.fromBf16(self.shared_h[i]));
            len += 1;
        }
        return if (len == 0) 0 else bf(sum(acc, order, terms[0..len]));
    }

    fn reduce(self: *Case, i: usize, acc: c.Accum, order: g.Order) f64 {
        if (self.which == .reduce_part) return self.reducePart(i, acc, order);
        var terms: [8]f64 = undefined;
        const r = i / 2048;
        for (&terms, 0..) |*t, j| {
            const pair = r * 8 + j;
            const k = self.ids[pair] * 2048 + i % 2048;
            t.* = bf(@as(f64, c.fromBf16(self.x[k])) * c.fromBf16(self.y[pair]));
        }
        const v = bf(sum(acc, order, &terms)) + bf(sigmoid(c.fromBf16(self.gate_h[r])) * c.fromBf16(self.shared_h[i]));
        return if (self.which == .reduce_bf16) bf(v) else v;
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        switch (self.which) {
            .normalize => for (0..self.rows * 4) |r| {
                const inv = self.scale(r, acc, order);
                for (out[r * 2048 ..][0..2048], 0..) |*v, j| v.* = self.h[r * 2048 + j] * inv * (1 + @as(f64, c.fromBf16(self.x[r % 4 * 2048 + j])));
            },
            .normalize_warp => for (out, 0..) |*v, r| {
                v.* = self.scale(r, acc, order);
            },
            .combine_bf16, .combine_f32, .combine_fused_bf16, .combine_fused_f32 => for (out, 0..) |*v, i| {
                v.* = self.mix(i, acc, order);
            },
            .reduce_bf16, .reduce_f32, .reduce_part => for (out, 0..) |*v, i| {
                v.* = self.reduce(i, acc, order);
            },
            .route => {
                const p = self.routing(acc, order);
                for (out, 0..) |*v, i| v.* = p[i % 8];
            },
            else => unreachable,
        }
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        try self.simulate(.none, .sequential, want);
        @memset(mag, 0);
    }

    // The stress probes compare already rounded BF16 values. Even one different BF16 bit is significant.
    pub fn bounds(self: *Case, _: []const f64, _: []const f64, allow: []f64) !void {
        if (!self.normalizes()) @memset(allow, 0);
    }

    fn routes(self: *Case, out: []const u8) ?[]const u8 {
        var expected: [256]u32 = @splat(0);
        const p = self.routing(.none, .sequential);
        const ids = out[self.count() * 2 ..];
        for (0..self.rows) |r| {
            for (0..8) |j| {
                const i = r * 8 + j;
                if (self.fill == .nonfinite and r < 3) {
                    if (readInt(ids, i) != 0xffffffff or std.mem.readInt(u16, out[i * 2 ..][0..2], .little) != 0xffff) return "invalid route wrote an ID or weight";
                    continue;
                }
                const id = self.winner(r, j);
                if (readInt(ids, i) != id or c.read(.bf16, out, i) != p[j]) return "wrong top-eight ID or normalized weight";
                expected[id] += 1;
            }
        }
        for (expected, 0..) |v, j| if (readInt(ids, self.count() + j) != v) return "expert count mismatch";
        return null;
    }

    fn positions(self: *Case, out: []const u8) ?[]const u8 {
        var hist: [256]u32 = @splat(0);
        for (self.ids) |id| hist[id] += 1;
        var starts: [256]u32 = @splat(0);
        for (1..256) |i| starts[i] = starts[i - 1] + hist[i - 1];
        for (self.ids, 0..) |id, i| {
            if (readInt(out, i) != starts[id]) return "unstable expert ordering";
            starts[id] += 1;
        }
        return null;
    }

    fn unpackIndex(self: *Case, i: usize) usize {
        const r = i / self.width;
        const col = i % self.width;
        const tile = (r / 32) * (self.width / 32) + col / 32;
        return tile * 1024 + r % 32 * 32 + col % 16 / 4 * 8 + col % 32 / 16 * 4 + col % 4;
    }

    // Each item's inverse RMS, then its projections rounded exactly as the kernel's two FP32 products.
    fn warpNorm(self: *Case, out: []const u8, gate: g.Gate) ?[]const u8 {
        const projected = out[self.count() * 4 ..];
        for (0..self.count()) |r| {
            const got: f32 = @floatCast(c.read(.f32, out, r));
            const want = self.scale(r, .none, .sequential);
            if (c.classOf(want) != c.classOf(got)) return "wrong element class";
            if (gate != .nonfinite and @abs(got - want) > 5 * c.unit(.f32) * @abs(want)) return "wrong inverse RMS";
            for (r * 2048..(r + 1) * 2048) |i| {
                const a: f32 = (self.h[i] * got) * (1 + @as(f32, @floatCast(c.fromBf16(self.x[i % 8192]))));
                const p = c.read(.bf16, projected, i);
                if (c.classOf(p) != c.classOf(a) or (std.math.isFinite(a) and p != bf(a))) return "projection rounding differs";
            }
        }
        return null;
    }

    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        const out = try self.rig.outputBytes();
        if (self.which == .normalize_warp) return self.warpNorm(out, gate);
        if (self.which == .route) return self.routes(out);
        if (self.which == .positions) return self.positions(out);
        const elem = self.spec().out;
        var inv: f64 = 0;
        for (0..self.count()) |i| {
            const got = c.read(elem, out, i);
            const want: f64 = switch (self.which) {
                .normalize => blk: {
                    if (i % 2048 == 0) inv = self.scale(i / 2048, .none, .sequential);
                    const p = c.read(.bf16, out[self.count() * 4 ..], i);
                    if (c.classOf(p) != c.classOf(got) or (std.math.isFinite(got) and p != bf(got))) return "projection rounding differs";
                    break :blk self.h[i] * inv * (1 + @as(f64, c.fromBf16(self.x[i % 8192])));
                },
                .combine_bf16, .combine_f32, .combine_fused_bf16, .combine_fused_f32 => self.mix(i, .none, .sequential),
                .reduce_bf16, .reduce_f32, .reduce_part => self.reduce(i, .none, .sequential),
                .gated => blk: {
                    const j = i / 512 * 1024 + i % 512;
                    break :blk bf(silu(c.fromBf16(self.x[j])) * c.fromBf16(self.x[j + 512]));
                },
                .activate => if (i < self.rows * 256) silu(c.fromBf16(self.x[i]) * 0.25) else 2 * sigmoid(c.fromBf16(self.x[i]) * 0.25),
                .gather => c.fromBf16(self.x[i % (self.rows * 2048)]),
                .unpack => c.fromBf16(self.x[self.unpackIndex(i)]),
                else => unreachable,
            };
            if (c.classOf(want) != c.classOf(got)) return "wrong element class";
            if (gate == .nonfinite) continue;
            if (self.which == .normalize) {
                // Dyadic signals make sums of squares exact; leave room for rsqrt and the two products.
                if (@abs(got - want) > 5 * c.unit(.f32) * @abs(want)) return "wrong normalized value";
            } else if (got != want) return "incorrect expert output";
        }
        return null;
    }
};
