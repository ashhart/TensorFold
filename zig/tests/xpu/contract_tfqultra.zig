//! Ultra combines the eight routed slots before rounding and adding the separately gated shared expert.
const std = @import("std");
const xpu = @import("xpu");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const spec = core.spec;
const gates = core.gates;
const hidden = 2048;
const routed = 8;
const slots = routed + 1;

fn depth(_: spec.Shape) usize {
    return 0;
}

fn bf16(v: f32) f32 {
    return spec.fromBf16(spec.toBf16(v));
}

pub const Combine = struct {
    const vt = gates.hooks(Combine);
    const served = [_]spec.Shape{
        .{ .rows = 1, .n = hidden, .k = routed },
        .{ .rows = 4, .n = hidden, .k = routed },
        .{ .rows = 17, .n = hidden, .k = routed },
        .{ .rows = 64, .n = hidden, .k = routed },
    };

    rig: rig_.Rig,
    sum: xpu.Kernel,
    add_shared: xpu.Kernel,
    skip_shared: bool,
    expected: std.ArrayList(f32) = .empty,
    projections: ?*anyopaque = null,
    peers: [4]?*anyopaque = @splat(null),
    picks: ?*anyopaque = null,
    weights: ?*anyopaque = null,
    output: ?*anyopaque = null,

    pub fn init(a: std.mem.Allocator, d: *rig_.Dev, skip_shared: bool) !Combine {
        var sum = try d.kernelFor(.tfq6, "tfq6_routed_sum", a);
        errdefer sum.deinit();
        return .{ .rig = .{ .a = a, .dev = d }, .sum = sum, .add_shared = try d.kernelFor(.tfq6, "tfq6_add_shared", a), .skip_shared = skip_shared };
    }

    pub fn deinit(self: *Combine) void {
        self.expected.deinit(self.rig.a);
        self.sum.deinit();
        self.add_shared.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Combine) gates.Kernel {
        return .{
            .spec = .{
                .name = if (self.skip_shared) "TFQ Ultra MoE with shared expert omitted" else "TFQ Ultra routed and shared BF16 combine",
                .accum = .none,
                .depth = depth,
                .out = .f32,
                .served = &served,
                .tiles = .{ .{ .size = 4 }, .{}, .{} },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.skip_shared) .shapes else null,
        };
    }

    pub fn prepare(self: *Combine, shape: spec.Shape, fill: gates.Fill, seed: u64) !bool {
        self.rig.reset();
        const a = self.rig.a;
        const x = try a.alloc(u16, shape.rows * slots * hidden);
        defer a.free(x);
        const w = try a.alloc(f32, shape.rows * slots);
        defer a.free(w);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (x, 0..) |*value, i| {
            const stress = [_]f32{ 4096, 1.0625, -4096, -0.109375 };
            value.* = spec.toBf16(if (fill == .stress) stress[(i / hidden + i % hidden) % stress.len] else rng.float(f32) * 4 - 2);
        }
        for (w) |*weight| weight.* = bf16(0.125 + rng.float(f32) * 0.75);
        if (fill == .nonfinite) {
            x[0] = 0x7f80;
            x[1] = 0xff80;
            x[routed * hidden + 2] = 0x7fc0;
        }
        try self.expected.resize(a, shape.rows * hidden);
        for (0..shape.rows) |row| {
            const base = row * slots;
            for (0..hidden) |col| {
                var sum: f32 = 0;
                for (0..routed) |slot| sum += bf16(spec.fromBf16(x[(base + slot) * hidden + col]) * w[base + slot]);
                const shared = bf16(spec.fromBf16(x[(base + routed) * hidden + col]) * w[base + routed]);
                self.expected.items[row * hidden + col] = bf16(bf16(sum) + shared);
            }
        }
        self.projections = try self.rig.input(std.mem.sliceAsBytes(x));
        const picks = try a.alloc(i32, shape.rows * slots);
        defer a.free(picks);
        const shard = try a.alloc(u16, x.len);
        defer a.free(shard);
        for (picks, 0..) |*pick, i| pick.* = if (i % slots == routed) 256 else rng.intRangeLessThan(i32, 0, 256);
        for (&self.peers, 0..) |*peer, rank| {
            @memset(shard, 0x7fc0);
            for (picks, 0..) |pick, slot| {
                if (@as(usize, @intCast(pick)) / 64 == rank) {
                    @memcpy(shard[slot * hidden ..][0..hidden], x[slot * hidden ..][0..hidden]);
                }
            }
            peer.* = try self.rig.input(std.mem.sliceAsBytes(shard));
        }
        self.picks = try self.rig.input(std.mem.sliceAsBytes(picks));
        self.weights = try self.rig.input(std.mem.sliceAsBytes(w));
        self.output = try self.rig.output(self.expected.items.len * @sizeOf(f32));
        return true;
    }

    pub fn run(self: *Combine) !void {
        const groups: [3]u32 = .{ hidden / 128, @intCast(self.count() / hidden), 1 };
        const args = .{ self.projections, self.weights, self.output };
        try self.rig.launch(self.sum, groups, .{ self.peers[0], self.peers[1], self.peers[2], self.peers[3], self.picks, self.weights, self.output, @as(u32, 64) });
        if (!self.skip_shared) try self.rig.launch(self.add_shared, groups, args);
    }

    pub fn count(self: *Combine) usize {
        return self.expected.items.len;
    }

    pub fn reference(self: *Combine, want: []f64, mag: []f64) !void {
        for (self.expected.items, want, mag) |value, *y, *bound| {
            y.* = value;
            bound.* = 0;
        }
    }

    pub fn check(self: *Combine, _: gates.Gate) !?[]const u8 {
        return if (std.mem.eql(u8, try self.rig.outputBytes(), std.mem.sliceAsBytes(self.expected.items))) null else "routed/shared output differs from the rounded BF16 products";
    }
};
