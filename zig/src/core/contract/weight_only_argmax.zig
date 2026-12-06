//! Fused BF16 projection-argmax cases: shared fixtures, each backend's greedy rule, binary64 picks and simulated sums.
const std = @import("std");
const wo = @import("../weight_only.zig");

/// CUDA keeps TFMaxCandidate's order and Metal keeps fz_argmax's; both take the lowest id of equal values.
pub const Rule = enum { cuda, metal };

pub fn stated(rule: Rule) []const u8 {
    return switch (rule) {
        .cuda => "the first NaN wins, else the lowest id of the largest BF16 logit (-0 equals +0); all -inf gives 0",
        .metal => "NaN never wins; the lowest id of the largest BF16 logit (-0 equals +0); else 0xffffffff",
    };
}

/// A planted control or none: wrong NaN rule, a write past the picks, weights one column late, BF16 sums.
pub const Control = enum { none, nan_rule, guard, column, sums };

/// Leading bytes before the activation and weight views, moving them off 16-byte alignment.
pub const Shift = struct { x: usize = 0, w: usize = 0, label: []const u8 = "aligned" };

pub const Variant = struct { shift: Shift = .{}, control: Control = .none };
pub const variants = [_]Variant{
    .{},
    .{ .shift = .{ .x = 2, .label = "x+2" } },
    .{ .shift = .{ .w = 1, .label = "w+1" } },
    .{ .control = .nan_rule },
    .{ .control = .guard },
    .{ .control = .column },
    .{ .control = .sums },
};
pub const case_count = variants.len;

pub const Dims = struct { rows: usize, n: usize, k: usize };

/// Decode first (gates 1, 2 and 4 use it), the five row modes, part, K and row-tile edges, then Qwen4's LM head.
pub const served = [_]Dims{
    .{ .rows = 1, .n = 520, .k = 2048 },
    .{ .rows = 2, .n = 257, .k = 512 },
    .{ .rows = 4, .n = 300, .k = 1024 },
    .{ .rows = 8, .n = 513, .k = 256 },
    .{ .rows = 16, .n = 7, .k = 65 },
    .{ .rows = 3, .n = 9, .k = 129 },
    .{ .rows = 17, .n = 33, .k = 64 },
    .{ .rows = 1, .n = 248320, .k = 2048 },
    .{ .rows = 16, .n = 248320, .k = 2048 },
};

/// The served shapes less the two LM-head ones, for CPU models of the same bodies.
pub const host_served = served[0 .. served.len - 2];

fn value(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// One row's id under a backend's rule, scanning ids in order.
pub fn pick(rule: Rule, row: []const u16) u32 {
    switch (rule) {
        .cuda => {
            var at: usize = 0;
            for (row, 0..) |bits, i| {
                const best = value(row[at]);
                if (std.math.isNan(best)) break;
                const v = value(bits);
                if (std.math.isNan(v) or v > best) at = i;
            }
            return @intCast(at);
        },
        .metal => {
            var best = -std.math.inf(f32);
            var at: u32 = 0xffffffff;
            for (row, 0..) |bits, i| {
                const v = value(bits);
                if (v > best) {
                    best = v;
                    at = @intCast(i);
                }
            }
            return at;
        },
    }
}

/// One in sixteen a signed zero, otherwise a random sign and mantissa at exponents `lo` to `lo + 7`.
fn spread(bits: u32, lo: u16) u16 {
    const sign: u16 = @intCast((bits >> 14) & 0x8000);
    if ((bits >> 10) & 15 == 0) return sign;
    const exp: u16 = lo + @as(u16, @intCast((bits >> 7) & 7));
    return sign | exp << 7 | @as(u16, @intCast(bits & 0x7f));
}

pub const Fixture = struct {
    p: wo.Params,
    shift: Shift,
    /// Activations and weights as the device binds them, after `shift` leading zero bytes.
    xb: []u8,
    wb: []u8,

    pub fn rows(f: Fixture) usize {
        return @intCast(f.p.rows);
    }
    pub fn n(f: Fixture) usize {
        return @intCast(f.p.n);
    }
    pub fn k(f: Fixture) usize {
        return @intCast(f.p.k);
    }
    pub fn x(f: Fixture, row: usize, i: usize) u16 {
        return std.mem.readInt(u16, f.xb[f.shift.x + 2 * (row * f.k() + i) ..][0..2], .little);
    }
    pub fn w(f: Fixture, col: usize, i: usize) u16 {
        return std.mem.readInt(u16, f.wb[f.shift.w + 2 * (col * f.k() + i) ..][0..2], .little);
    }
    fn setX(f: Fixture, row: usize, i: usize, v: u16) void {
        std.mem.writeInt(u16, f.xb[f.shift.x + 2 * (row * f.k() + i) ..][0..2], v, .little);
    }
    fn setW(f: Fixture, col: usize, i: usize, v: u16) void {
        std.mem.writeInt(u16, f.wb[f.shift.w + 2 * (col * f.k() + i) ..][0..2], v, .little);
    }

    /// Null when a planted fill needs more rows, ids or inputs than the shape has.
    pub fn init(a: std.mem.Allocator, d: Dims, shift: Shift, fill: anytype, seed: u64) !?Fixture {
        if (fill == .nonfinite and (d.rows < 5 or d.n < 8 or d.k < 9)) return null;
        if (fill == .stress and (d.n < 2 or d.k < 10)) return null;
        const p: wo.Params = .{
            .rows = @intCast(d.rows),
            .n = @intCast(d.n),
            .k = @intCast(d.k),
            .format = .bf16,
            .group = 64,
            .scale_kind = .bf16,
        };
        const sizes = try wo.validate(p);
        const f: Fixture = .{
            .p = p,
            .shift = shift,
            .xb = try a.alignedAlloc(u8, .@"16", shift.x + sizes.x),
            .wb = try a.alignedAlloc(u8, .@"16", shift.w + sizes.weight),
        };
        @memset(f.xb[0..shift.x], 0);
        @memset(f.wb[0..shift.w], 0);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (0..d.rows) |r| for (0..d.k) |i| f.setX(r, i, spread(rng.int(u32), 123));
        for (0..d.n) |c| for (0..d.k) |i| f.setW(c, i, spread(rng.int(u32), 117));
        switch (fill) {
            .random => f.ties(),
            .nonfinite => f.nonfinite(),
            .stress => f.stress(),
        }
        return f;
    }

    /// Rows 1, 4..: ids n/5 and n-1 round to one BF16 value; rows 2, 5..: zero maxima at n/3 (-0) and 2n/3.
    fn ties(f: Fixture) void {
        const n_ = f.n();
        const k_ = f.k();
        if (f.rows() < 2 or n_ < 2 or k_ < 2) return;
        f.setW(n_ / 5, 0, 0x4000);
        f.setW(n_ - 1, 0, 0x4000);
        f.setW(n_ / 5, 1, 0x3f80);
        f.setW(n_ - 1, 1, 0x4040);
        const zero = k_ >= 3 and n_ >= 3;
        if (zero) {
            for (0..n_) |c| {
                const v = f.w(c, 2) | 0x8000;
                f.setW(c, 2, if (v == 0x8000) 0xbf80 else v);
            }
            f.setW(n_ / 3, 2, 0x8000);
            f.setW(2 * n_ / 3, 2, 0x0000);
        }
        for (0..f.rows()) |r| {
            if (r % 3 == 0 or (r % 3 == 2 and !zero)) continue;
            for (0..k_) |i| f.setX(r, i, if (i % 2 == 1) 0x8000 else 0);
            if (r % 3 == 1) {
                f.setX(r, 0, 0x3f80);
                f.setX(r, 1, 0x3a80);
            } else f.setX(r, 2, 0x3f80);
        }
    }

    /// Rows 0-4: NaN mixes, +inf ties, all -inf, all NaN, NaN among -inf; finite weights, FP32 MAX * 2 overflows.
    fn nonfinite(f: Fixture) void {
        const n_ = f.n();
        const max = 0x7f7f;
        for (0..f.rows()) |r| for (3..9) |i| f.setX(r, i, 0);
        for (0..n_) |c| {
            for (3..7) |i| f.setW(c, i, 0);
            f.setW(c, 7, 0x3f80);
            f.setW(c, 8, 0x3f80);
        }
        for ([_]usize{ n_ / 2, n_ - 1 }) |c| {
            f.setW(c, 3, 0x4000);
            f.setW(c, 4, 0xc000);
        }
        for ([_]usize{ n_ / 4, 3 * n_ / 4 }) |c| f.setW(c, 5, 0x4000);
        f.setW(0, 5, 0xc000);
        for ([_]usize{ 1, n_ - 1 }) |c| f.setW(c, 8, 0);
        for ([_]usize{ 0, 1 }) |r| {
            f.setX(r, 3, max);
            f.setX(r, 4, max);
        }
        f.setX(1, 5, max);
        f.setX(2, 7, 0xff80);
        f.setX(3, 0, 0x7fc0);
        f.setX(4, 8, 0xff80);
    }

    /// Id n-1 sums 2^15, eight ones and -2^15: 8 in FP32, 0 in FP16 or BF16 in any order; id n/4 sums 4.
    fn stress(f: Fixture) void {
        const n_ = f.n();
        const k_ = f.k();
        for (0..f.rows()) |r| for (0..k_) |i| f.setX(r, i, 0x3f80);
        @memset(f.wb[f.shift.w..], 0);
        f.setW(n_ / 4, 0, 0x4080);
        f.setW(n_ - 1, 0, 0x4700);
        for (1..9) |i| f.setW(n_ - 1, i, 0x3f80);
        f.setW(n_ - 1, k_ - 1, 0xc700);
    }

    /// One logit in binary64 before any rounding.
    pub fn dot(f: Fixture, row: usize, col: usize) f64 {
        var sum: f64 = 0;
        for (0..f.k()) |i| sum += @as(f64, value(f.x(row, i))) * value(f.w(col, i));
        return sum;
    }
};

/// A pick as the four little-endian bytes the device writes, one float each.
fn put(out: []f64, id: u32) void {
    for (out[0..4], 0..) |*o, i| o.* = @floatFromInt(@as(u8, @truncate(id >> @as(u5, @intCast(8 * i)))));
}

/// B owns the uploads and launches: the fused pair, the replaced baseline projection and greedy kernel, and controls.
pub fn Case(comptime contract: type, comptime B: type) type {
    const c = contract.spec;
    const g = contract.gates;
    return struct {
        const Self = @This();
        const dims: []const Dims = if (@hasDecl(B, "served")) B.served else &served;
        const shapes = blk: {
            var out: [dims.len]c.Shape = undefined;
            for (dims, 0..) |d, i| out[i] = .{ .rows = d.rows, .n = d.n, .k = d.k };
            const held = out;
            break :blk &held;
        };
        fn depth(shape: c.Shape) usize {
            // The baseline projection's chain: per-lane FMAs, shuffle adds and group totals, then one BF16 rounding.
            return (shape.k + 31) / 32 + 10;
        }
        a: std.mem.Allocator,
        rig: B.Rig,
        backend: B,
        shift: Shift = .{},
        control: Control = .none,
        label: [128]u8 = undefined,
        msg: [192]u8 = undefined,
        arena: ?std.heap.ArenaAllocator = null,
        fixture: Fixture = undefined,

        pub fn deinit(self: *Self) void {
            self.rig.deinit();
            if (@hasDecl(B, "deinit")) self.backend.deinit();
            if (self.arena) |*arena| arena.deinit();
        }
        pub fn kernel(self: *Self) g.Kernel {
            const name = if (self.control == .none)
                std.fmt.bufPrint(&self.label, "{s} weight-only fast argmax {s}", .{ B.name, self.shift.label })
            else
                std.fmt.bufPrint(&self.label, "{s} weight-only fast argmax control {t}", .{ B.name, self.control });
            return .{ .ctx = self, .vt = &vt, .control = switch (self.control) {
                .none => null,
                .nan_rule => .nonfinite,
                .guard => .repeat,
                .column => .shapes,
                .sums => .sums,
            }, .spec = .{
                .name = name catch unreachable,
                .accum = .f32,
                .depth = depth,
                .out = .raw,
                .replaces = B.replaces,
                .nan = .{ .stated = stated(B.rule) },
                .tiles = .{ .{ .size = 16 }, .{ .size = 256 }, .{ .size = 512 } },
                .served = shapes,
            } };
        }
        const vt = g.hooks(Self);
        pub fn prepare(self: *Self, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.rows > 128 or shape.n == 0 or shape.n > 1 << 20) return false;
            if (shape.k == 0 or shape.k > 20480) return false;
            if (self.control == .column and shape.n < 2) return false;
            self.rig.reset();
            if (self.arena) |*arena| arena.deinit();
            self.arena = .init(self.a);
            const d: Dims = .{ .rows = shape.rows, .n = shape.n, .k = shape.k };
            self.fixture = try Fixture.init(self.arena.?.allocator(), d, self.shift, fill, seed) orelse return false;
            try self.backend.bind(&self.rig, self.fixture);
            return true;
        }
        pub fn count(self: *Self) usize {
            return self.fixture.rows() * 4;
        }
        pub fn run(self: *Self) !void {
            if (self.control == .sums) {
                try self.backend.oracle(&self.rig, self.fixture.p, true, true);
            } else try self.backend.fused(&self.rig, self.fixture.p, self.control == .column);
            if (self.control == .guard) try self.backend.spoil(&self.rig);
        }
        /// The baseline projection's BF16 logits then the backend's served greedy kernel, on the same bound inputs.
        pub fn replaced(self: *Self) ![]const u8 {
            try self.backend.oracle(&self.rig, self.fixture.p, false, false);
            return self.backend.oracleBytes(&self.rig);
        }
        /// Binary64 logits rounded to FP32 then BF16, then picked; exact on the stress fill, its only reader.
        pub fn reference(self: *Self, want: []f64, mag: []f64) !void {
            @memset(mag, 0);
            const row = try self.a.alloc(u16, self.fixture.n());
            defer self.a.free(row);
            for (0..self.fixture.rows()) |r| {
                for (row, 0..) |*v, col| v.* = c.toBf16(@floatCast(self.fixture.dot(r, col)));
                put(want[4 * r ..], pick(B.rule, row));
            }
        }
        pub fn simulate(self: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
            const f = self.fixture;
            const terms = try self.a.alloc(f64, f.k());
            defer self.a.free(terms);
            const row = try self.a.alloc(u16, f.n());
            defer self.a.free(row);
            for (0..f.rows()) |r| {
                for (row, 0..) |*v, col| {
                    for (terms, 0..) |*t, i| t.* = @as(f64, value(f.x(r, i))) * value(f.w(col, i));
                    v.* = c.toBf16(@floatCast(contract.rows.sumIn(acc, order, terms)));
                }
                put(out[4 * r ..], pick(B.rule, row));
            }
        }
        /// Gate 1: picks equal the replaced pair's, which follow the stated rule on partly nonfinite logits.
        pub fn check(self: *Self, at: g.Gate) !?[]const u8 {
            if (at != .nonfinite) return null;
            const f = self.fixture;
            const got = try self.a.dupe(u8, try self.rig.outputBytes());
            defer self.a.free(got);
            const want = try self.a.dupe(u8, try self.replaced());
            defer self.a.free(want);
            if (std.mem.indexOfDiff(u8, got, want)) |byte|
                return try std.fmt.bufPrint(&self.msg, "picks differ from {s} from byte {d}", .{ B.replaces, byte });
            const logits = try self.backend.logits(&self.rig);
            const rule: Rule = if (self.control != .nan_rule) B.rule else if (B.rule == .cuda) .metal else .cuda;
            const row = try self.a.alloc(u16, f.n());
            defer self.a.free(row);
            var planted: usize = 0;
            for (0..f.rows()) |r| {
                for (row, 0..) |*v, col| {
                    v.* = std.mem.readInt(u16, logits[2 * (r * f.n() + col) ..][0..2], .little);
                    if (!std.math.isFinite(value(v.*))) planted += 1;
                }
                const id = std.mem.readInt(u32, got[4 * r ..][0..4], .little);
                const want_id = pick(rule, row);
                const what = "row {d} picked {d}, {t} rule {d}";
                if (id != want_id) return try std.fmt.bufPrint(&self.msg, what, .{ r, id, rule, want_id });
            }
            if (planted == 0 or planted == f.rows() * f.n()) return "no mix of finite and nonfinite logits: no proof";
            return null;
        }
    };
}
