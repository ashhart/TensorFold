//! Guarded numerical trials shared by the device contract and CPU checks of the input generators.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const nc = @import("nemochonk_ops");
pub const abi = nc.abi;
pub const Grid = abi.Grid;
pub const Rig = @import("../contract_rig.zig").Rig;
pub const c = core.contract.spec;
pub const g = core.contract.gates;
pub const sumIn = core.contract.rows.sumIn;
pub const bits = c.toBf16;
pub const val = c.fromBf16;
pub const bytes = std.mem.sliceAsBytes;
pub fn float(n: usize) f64 {
    return @floatFromInt(n);
}

pub fn rounded(x: f64) f64 {
    return val(bits(@floatCast(x)));
}

pub fn dotDepth(s: c.Shape) usize {
    return s.k;
}
pub fn reductionDepth(s: c.Shape) usize {
    return s.k / 32 + 16;
}

pub fn plant(x: []u16, stride: usize) void {
    x[0] = bits(std.math.nan(f32));
    x[stride + 1] = bits(std.math.inf(f32));
    x[stride * 2 + 2] = bits(-std.math.inf(f32));
}

/// One trial's read-only host inputs and independently computed answers live until its next preparation.
pub const Scene = struct {
    rig: *Rig,
    ops: *const nc.Ops,
    a: std.mem.Allocator,
    shape: c.Shape,
    fill: g.Fill,
    want: []f64 = &.{},
    mag: ?[]f64 = null,
    alias: bool,
    planted: ?u64 = null,

    /// The control intentionally writes to a guard-checked input, not to an out-of-range address.
    pub fn writable(s: *Scene, input_address: u64) u64 {
        s.planted = input_address;
        return input_address;
    }

    pub fn array(s: *Scene, comptime T: type, n: usize, x: T) ![]T {
        const buf = try s.a.alloc(T, n);
        @memset(buf, x);
        return buf;
    }

    pub fn output(s: *Scene, n: usize, elem: c.Elem) !u64 {
        s.want = try s.a.alloc(f64, n);
        return s.rig.output(n * c.size(elem));
    }

    pub fn input(s: *Scene, data: anytype) !u64 {
        return s.rig.input(bytes(data));
    }
};

pub const Suite = struct {
    rig: *Rig,
    ops: *const nc.Ops,
    full: bool,
    tally: g.Tally = .{},

    aliases: usize = 0,

    pub fn add(s: *Suite, data: anytype) !void {
        try s.submit(data, null);
    }

    pub fn control(s: *Suite, data: anytype, name: []const u8) !void {
        try s.submit(data, name);
        s.aliases += 1;
    }

    fn submit(s: *Suite, data: anytype, fault: ?[]const u8) !void {
        const T = Trial(@TypeOf(data));
        var t: T = .{ .rig = s.rig, .ops = s.ops, .arena = .init(s.rig.a), .data = data, .alias = fault != null };
        defer t.arena.deinit();
        var spec = data.spec(s.full);
        if (fault) |name| spec.name = name;
        const seed = 0x6e616e6f;
        if (builtin.is_test) {
            // Validate the fixtures, not the kernels. The CPU runner never opens the HIP library.
            try @import("contract_host.zig").validate(&t, spec, seed);
        } else {
            const k: g.Kernel = .{
                .ctx = &t,
                .spec = spec,
                .vt = &T.vt,
                .control = if (t.alias) .repeat else null,
            };
            try g.runAll(s.rig.a, &.{k}, seed, &s.tally);
        }
    }
};

fn Trial(comptime T: type) type {
    return struct {
        const Self = @This();
        const vt = g.hooks(Self);
        rig: *Rig,
        ops: *const nc.Ops,
        arena: std.heap.ArenaAllocator,
        scene: Scene = undefined,
        data: T,
        alias: bool,

        pub fn prepare(t: *Self, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
            t.rig.reset();
            _ = t.arena.reset(.retain_capacity);
            t.scene = .{
                .rig = t.rig,
                .ops = t.ops,
                .a = t.arena.allocator(),
                .shape = shape,
                .fill = fill,
                .alias = t.alias,
            };
            var prng = std.Random.DefaultPrng.init(seed);
            return t.data.prepare(&t.scene, prng.random());
        }

        pub fn run(t: *Self) !void {
            try t.data.run(&t.scene);
            try t.rig.s.synchronize();
        }

        pub fn count(t: *Self) usize {
            return t.scene.want.len;
        }

        pub fn reference(t: *Self, want: []f64, mag: []f64) !void {
            @memcpy(want, t.scene.want);
            if (t.scene.mag) |m| {
                @memcpy(mag, m);
            } else {
                for (mag, want) |*x, w| x.* = @abs(w);
            }
        }

        pub fn simulate(t: *Self, acc: c.Accum, order: g.Order, out: []f64) !void {
            if (!@hasDecl(T, "simulate")) return error.NoSum;
            try t.data.simulate(&t.scene, acc, order, out);
        }
    };
}
