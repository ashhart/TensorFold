//! Reference for the BF16 256-to-8 router and the gated sum of eight routed experts.
const std = @import("std");
const ct = @import("core").contract;
const c = ct.spec;
pub const Kind = enum { route, mix };
pub const Control = enum { production, bad_nan, bad_repeat, bad_tail, bad_sums };
pub const experts = @import("moe_geometry.zig").experts;
pub const top = @import("moe_geometry.zig").top;
const Ranked = struct {
    id: i32,
    logit: f64,
    fn before(_: void, a: Ranked, b: Ranked) bool {
        if (std.math.isNan(a.logit) != std.math.isNan(b.logit)) return std.math.isNan(a.logit);
        if (a.logit > b.logit) return true;
        if (a.logit < b.logit) return false;
        return a.id < b.id;
    }
};
fn bits(x: f64) u16 {
    return c.toBf16(@floatCast(x));
}
fn rounded(x: f64) f64 {
    return c.fromBf16(bits(x));
}
const Route = struct { logits: []u16, ids: []i32, terms: [][top]f64 };
const Mix = struct {
    values: []u16,
    weights: []u16,
    shared: []u16,
    gate: []u16,
    wide: ?[]f32 = null,

    fn value(m: Mix, i: usize) f64 {
        return if (m.wide) |w| w[i] else c.fromBf16(m.values[i]);
    }
};
pub const Fixture = union(Kind) {
    route: Route,
    mix: Mix,
    fn init(a: std.mem.Allocator, kind: Kind, shape: c.Shape, fill: ct.gates.Fill, seed: u64) !Fixture {
        const r = shape.rows;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        switch (kind) {
            .route => {
                const f = Route{ .logits = try a.alloc(u16, r * experts), .ids = try a.alloc(i32, r * top), .terms = try a.alloc([top]f64, r) };
                // This denominator crosses a BF16 rounding boundary if accumulated in FP16 or BF16.
                const witness = [_]f64{ -1, -4.5, -4.5, -5.875, -6, -6, -7.25, -7.625 };
                for (0..r) |row| {
                    var ranked: [experts]Ranked = undefined;
                    for (&ranked, 0..) |*entry, i| {
                        var v: f64 = @as(f64, @floatFromInt(rng.intRangeAtMost(i16, -128, 128))) / 8;
                        if (row % 5 == 0) v = 0; // all ties, including the selection boundary
                        if (fill == .stress) v = if (i < top) witness[i] else -100;
                        if (fill == .nonfinite) switch (row % 5) {
                            1 => if (i == experts - 1) {
                                v = std.math.nan(f64);
                            },
                            2 => if (i == 71 or i == 23) {
                                v = std.math.inf(f64);
                            },
                            3 => v = -std.math.inf(f64),
                            4 => if (i == 9) {
                                v = -std.math.inf(f64);
                            },
                            else => {},
                        };
                        f.logits[row * experts + i] = bits(v);
                        entry.* = .{ .id = @intCast(i), .logit = rounded(v) };
                    }
                    std.mem.sort(Ranked, &ranked, {}, Ranked.before);
                    for (ranked[0..top], 0..) |entry, j| {
                        f.ids[row * top + j] = entry.id;
                        f.terms[row][j] = @exp(entry.logit - ranked[0].logit);
                    }
                }
                return .{ .route = f };
            },
            .mix => {
                const n = r * shape.n;
                const f = Mix{ .values = try a.alloc(u16, n * top), .weights = try a.alloc(u16, r * top), .shared = try a.alloc(u16, n), .gate = try a.alloc(u16, r) };
                for ([_][]u16{ f.values, f.shared, f.gate }) |buf| for (buf) |*v| {
                    v.* = bits(@as(f64, @floatFromInt(rng.intRangeAtMost(i16, -100, 100))) / 16);
                };
                for (f.weights) |*v| v.* = bits(@as(f64, @floatFromInt(rng.intRangeAtMost(u16, 1, 100))) / 256);
                if (fill == .nonfinite) {
                    f.values[0] = bits(std.math.nan(f64));
                    f.shared[shape.n] = bits(std.math.inf(f64));
                    f.gate[2] = bits(-std.math.inf(f64));
                    f.values[3 * shape.n * top] = bits(-std.math.inf(f64));
                }
                if (fill == .stress) {
                    @memset(f.shared, 0);
                    @memset(f.weights, bits(1));
                    const witness = [_]f64{ 4096, 1, -4096, 0, 0, 0, 0, 0 };
                    for (f.values, 0..) |*v, i| v.* = bits(witness[i / shape.n % top]);
                }
                return .{ .mix = f };
            },
        }
    }
};

pub fn Case(comptime contract: type, comptime B: type) type {
    const g = contract.gates;
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        rig: B.Rig,
        backend: B,
        kind: Kind,
        control: Control,
        fp32_experts: bool = false,
        arena: ?std.heap.ArenaAllocator = null,
        f: Fixture = undefined,
        shape: c.Shape = undefined,
        label: [96]u8 = undefined,
        repeat: u32 = 0,
        pub fn deinit(s: *Self) void {
            s.rig.deinit();
            if (s.arena) |*arena| arena.deinit();
        }
        fn depth(_: c.Shape) usize {
            return top;
        }
        const vt = g.hooks(Self);
        pub fn kernel(s: *Self) g.Kernel {
            const name = std.fmt.bufPrint(&s.label, "{s} Qwen4 MoE {s} {t}", .{ B.name, if (s.fp32_experts) "mix_exl3" else @tagName(s.kind), s.control }) catch unreachable;
            return .{ .ctx = s, .vt = &vt, .control = switch (s.control) {
                .production => null,
                .bad_nan => .nonfinite,
                .bad_repeat => .repeat,
                .bad_tail => .shapes,
                .bad_sums => .sums,
            }, .spec = .{
                .name = name,
                .accum = .f32,
                .depth = depth,
                .out = if (s.kind == .route) .raw else .bf16,
                .nan = .{ .stated = if (s.kind == .route) "NaNs rank first, ties keep lower IDs, undefined normalizations produce NaN weights" else "BF16 products, FP32 sum and sigmoid-gated BF16 residual follow IEEE arithmetic" },
                .served = if (s.kind == .route) &.{ .{ .rows = 4, .n = experts, .k = top }, .{ .rows = 1, .n = experts, .k = top }, .{ .rows = 128, .n = experts, .k = top } } else &.{ .{ .rows = 4, .n = 129, .k = top }, .{ .rows = 1, .n = 2048, .k = top }, .{ .rows = 128, .n = 2048, .k = top } },
                .tiles = .{ .{ .size = 8 }, .{ .size = if (s.kind == .mix) 128 else 0 }, .{} },
            } };
        }
        pub fn prepare(s: *Self, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
            s.rig.reset();
            if (s.arena) |*arena| arena.deinit();
            s.arena = .init(s.a);
            s.shape = shape;
            s.repeat = 0;
            s.f = try Fixture.init(s.arena.?.allocator(), s.kind, shape, fill, seed);
            if (s.fp32_experts) {
                const wide = try s.arena.?.allocator().alloc(f32, s.f.mix.values.len);
                for (s.f.mix.values, wide, 0..) |v, *dst, i| {
                    // The random rows include values between BF16 numbers so a premature cast is observable.
                    const fine: f32 = if (fill == .random) @as(f32, @floatFromInt(i % 7 + 1)) / 2048 else 0;
                    dst.* = c.fromBf16(v) + fine;
                }
                s.f.mix.wide = wide;
            }
            try s.backend.bind(&s.rig, s.f);
            return true;
        }
        pub fn run(s: *Self) !void {
            try s.backend.launch(&s.rig, s.kind, s.shape, s.control, s.repeat);
            s.repeat += 1;
        }
        pub fn count(s: *Self) usize {
            return switch (s.f) {
                .route => |f| f.ids.len * 6,
                .mix => |f| f.shared.len,
            };
        }
        pub fn simulate(s: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
            switch (s.f) {
                .route => |f| {
                    for (std.mem.sliceAsBytes(f.ids), 0..) |byte, i| out[i] = @floatFromInt(byte);
                    const off = f.ids.len * 4;
                    for (f.terms, 0..) |terms, row| {
                        const denominator = ct.rows.sumIn(acc, order, &terms);
                        for (terms, 0..) |term, j| {
                            const word = bits(term / denominator);
                            const i = off + (row * top + j) * 2;
                            out[i] = @floatFromInt(word & 255);
                            out[i + 1] = @floatFromInt(word >> 8);
                        }
                    }
                },
                .mix => |f| for (out, 0..) |*result, i| {
                    const row = i / s.shape.n;
                    var terms: [top]f64 = undefined;
                    for (&terms, 0..) |*v, j| {
                        const slot = row * top + j;
                        v.* = rounded(f.value(slot * s.shape.n + i % s.shape.n) * c.fromBf16(f.weights[slot]));
                    }
                    const gate = rounded(1 / (1 + @exp(-@as(f64, c.fromBf16(f.gate[row])))));
                    result.* = rounded(rounded(ct.rows.sumIn(acc, order, &terms)) + rounded(gate * c.fromBf16(f.shared[i])));
                },
            }
        }
        pub fn reference(s: *Self, want: []f64, mag: []f64) !void {
            try s.simulate(.none, .sequential, want);
            @memset(mag, 0);
        }
        pub fn check(s: *Self, _: g.Gate) !?[]const u8 {
            if (!try s.rig.intact()) return "wrote past a guarded buffer";
            const actual = try s.rig.outputBytes();
            const want = try s.a.alloc(f64, s.count());
            defer s.a.free(want);
            try s.simulate(.none, .sequential, want);
            if (s.kind == .mix) {
                for (want, 0..) |v, i| {
                    const got = c.read(.bf16, actual, i);
                    if (v != got and !(std.math.isNan(v) and std.math.isNan(got))) return "gated expert output differs";
                }
            } else {
                const n = s.f.route.ids.len;
                if (!std.mem.eql(u8, actual[0 .. 4 * n], std.mem.sliceAsBytes(s.f.route.ids))) return "ordered expert IDs differ";
                for (0..n) |j| {
                    const at = 4 * n + j * 2;
                    const expected: u16 = @as(u16, @intFromFloat(want[at])) | (@as(u16, @intFromFloat(want[at + 1])) << 8);
                    const got = std.mem.readInt(u16, actual[at..][0..2], .little);
                    if (got != expected and !(std.math.isNan(c.fromBf16(expected)) and std.math.isNan(c.fromBf16(got)))) return "normalized expert weights differ";
                }
            }
            return null;
        }
    };
}
