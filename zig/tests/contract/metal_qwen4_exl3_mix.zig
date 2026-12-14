//! Metal mixes FP32 expert outputs with BF16 routing weights and a sigmoid-gated shared expert.
const std = @import("std");
const ct = @import("contract");
const common = @import("qwen4").family.moe_contract;
const top = common.top;
const c = ct.spec;

pub fn Case(comptime Backend: type) type {
    return struct {
        const Self = @This();
        const vt = ct.gates.hooks(Self);
        rig: Backend.Rig,
        backend: Backend,
        control: common.Control,
        shape: c.Shape = undefined,
        arena: ?std.heap.ArenaAllocator = null,
        experts: []f32 = &.{},
        weights: []u16 = &.{},
        shared: []u16 = &.{},
        gates: []u16 = &.{},
        repeat: u32 = 0,

        pub fn deinit(s: *Self) void {
            if (s.arena) |*arena| arena.deinit();
            s.backend.pipe.deinit();
            s.rig.deinit();
        }
        fn depth(_: c.Shape) usize {
            return top + 4;
        }
        pub fn kernel(s: *Self, name: []const u8) ct.gates.Kernel {
            return .{ .ctx = s, .vt = &vt, .control = switch (s.control) {
                .production => null,
                .bad_nan => .nonfinite,
                .bad_repeat => .repeat,
                .bad_tail => .shapes,
                .bad_sums => .sums,
            }, .spec = .{
                .name = name,
                .accum = .f32,
                .out = .bf16,
                .depth = depth,
                .served = &.{ .{ .rows = 1, .n = 2048, .k = top }, .{ .rows = 16, .n = 2048, .k = top } },
                .tiles = .{ .{}, .{ .size = 128 }, .{} },
            } };
        }
        pub fn count(s: *Self) usize {
            return s.shape.rows * s.shape.n;
        }
        pub fn prepare(s: *Self, shape: c.Shape, fill: ct.gates.Fill, seed: u64) !bool {
            if (shape.rows == 0 or shape.n == 0 or shape.k != top) return false;
            s.rig.reset();
            if (s.arena) |*arena| arena.deinit();
            s.arena = .init(s.rig.a);
            const a = s.arena.?.allocator();
            s.shape = shape;
            s.repeat = 0;
            s.experts = try a.alloc(f32, s.count() * top);
            s.weights = try a.alloc(u16, shape.rows * top);
            s.shared = try a.alloc(u16, s.count());
            s.gates = try a.alloc(u16, shape.rows);
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            for (s.experts) |*v| v.* = (rng.float(f32) - 0.5) * 8;
            for (s.weights) |*v| v.* = c.toBf16(rng.float(f32));
            for ([_][]u16{ s.shared, s.gates }) |buf| for (buf) |*v| {
                v.* = c.toBf16((rng.float(f32) - 0.5) * 4);
            };
            switch (fill) {
                .random => {},
                .nonfinite => {
                    s.experts[0] = std.math.nan(f32);
                    s.experts[shape.n * top] = std.math.inf(f32);
                    s.experts[2 * shape.n * top] = -std.math.inf(f32);
                    s.shared[3 * shape.n] = c.toBf16(std.math.inf(f32));
                    s.gates[4] = c.toBf16(-std.math.inf(f32));
                },
                .stress => {
                    @memset(s.shared, 0);
                    @memset(s.weights, c.toBf16(1));
                    const witness = [top]f32{ 65536, 1, -65536, 0, 0, 0, 0, 0 };
                    for (s.experts, 0..) |*v, i| v.* = witness[i / shape.n % top];
                },
            }
            inline for (.{ s.experts, s.weights, s.shared, s.gates }, 0..) |v, i| s.backend.buffers[i] = try s.rig.input(std.mem.sliceAsBytes(v));
            s.backend.buffers[4] = try s.rig.output(s.count() * 2);
            return true;
        }
        pub fn run(s: *Self) !void {
            try s.backend.launch(&s.rig, .mix, s.shape, s.control, s.repeat);
            s.repeat += 1;
        }
        fn terms(s: *Self, i: usize) [top + 1]f64 {
            const row = i / s.shape.n;
            var values: [top + 1]f64 = undefined;
            values[0] = c.fromBf16(s.shared[i]) / (1 + @exp(-c.fromBf16(s.gates[row])));
            for (values[1..], 0..) |*v, j| {
                const slot = row * top + j;
                v.* = @as(f64, s.experts[slot * s.shape.n + i % s.shape.n]) * c.fromBf16(s.weights[slot]);
            }
            return values;
        }
        pub fn reference(s: *Self, want: []f64, mag: []f64) !void {
            for (want, mag, 0..) |*w, *m, i| {
                w.* = 0;
                m.* = 0;
                for (s.terms(i)) |v| {
                    w.* += v;
                    m.* += @abs(v);
                }
            }
        }
        pub fn simulate(s: *Self, acc: c.Accum, order: ct.gates.Order, out: []f64) !void {
            for (out, 0..) |*v, i| v.* = ct.rows.sumIn(acc, order, &s.terms(i));
        }
    };
}
