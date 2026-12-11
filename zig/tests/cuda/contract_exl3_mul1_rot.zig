//! Contract gates for tf_exl3_experts_rot_in_fused bit-equal to tf_exl3_experts_rot_in, with a planted control.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const fmt = core.exl3_format;

const experts: usize = 4;
const slots: usize = 2;

fn randF16(rng: std.Random, out: []u16) void {
    for (out) |*v| v.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2 - 1)));
}

fn fillPicks(rng: std.Random, rows: usize, pick: []i32) void {
    for (0..rows) |r| {
        const a = rng.uintLessThan(usize, experts);
        const b = (a + 1 + rng.uintLessThan(usize, experts - 1)) % experts;
        pick[r * slots] = @intCast(a);
        pick[r * slots + 1] = @intCast(b);
    }
}

fn rotDepth(_: c.Shape) usize {
    return 15;
}

const rot_served = [_]c.Shape{
    .{ .rows = 1, .n = 1024, .k = 1024 },
    .{ .rows = 4, .n = 1024, .k = 2048 },
    .{ .rows = 8, .n = 1024, .k = 1024 },
    .{ .rows = 17, .n = 1024, .k = 2048 },
};

const RotFused = struct {
    rig: rig_.Rig,
    fused: cuda.Function,
    base_fn: cuda.Function,
    control: bool,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    pick: []i32 = &.{},
    suh_g: []u16 = &.{},
    suh_u: []u16 = &.{},
    in: [4]u64 = undefined,
    out: u64 = 0,
    base: u64 = 0,
    msg: [160]u8 = undefined,

    fn deinit(self: *RotFused) void {
        self.drop();
        self.rig.deinit();
    }

    fn drop(self: *RotFused) void {
        const a = self.rig.gpu.gpa;
        a.free(self.x);
        a.free(self.pick);
        a.free(self.suh_g);
        a.free(self.suh_u);
        self.x = &.{};
        self.pick = &.{};
        self.suh_g = &.{};
        self.suh_u = &.{};
        self.rig.reset();
    }

    const vt = g.hooks(RotFused);

    fn kernel(self: *RotFused) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: tf_exl3_experts_rot_in_fused with gate/up scales swapped" else "cuda exl3 fused rot_in tf_exl3_experts_rot_in_fused",
                .accum = .f32,
                .depth = rotDepth,
                .ops = 2,
                .out = .f16,
                .replaces = "tf_exl3_experts_rot_in",
                .nan = .{ .stated = "as tf_exl3_experts_rot_in gives them: NaN and infinite inputs" },
                .tiles = .{ .{ .size = 16 }, .{}, .{ .size = 1024, .step = 1024, .min = 1024 } },
                .served = &rot_served,
                .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = "128-term rotations of bf16 inputs: fp32 is not exact on them, so gate 4 proves fp16's miss alone" },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *RotFused, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k == 0 or shape.k % 1024 != 0) return false;
        self.drop();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x4071);
        const rng = prng.random();
        const pairs = shape.rows * slots;
        self.x = try a.alloc(u16, shape.rows * shape.k);
        self.pick = try a.alloc(i32, pairs);
        self.suh_g = try a.alloc(u16, experts * shape.k);
        self.suh_u = try a.alloc(u16, experts * shape.k);
        for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        fillPicks(rng, shape.rows, self.pick);
        randF16(rng, self.suh_g);
        randF16(rng, self.suh_u);
        switch (fill) {
            .random => {},
            .nonfinite => if (shape.rows > 2) {
                self.x[shape.k + 3] = 0x7fc0;
                self.x[2 * shape.k + 5] = 0x7f80;
                self.x[2 * shape.k + 9] = 0xff80;
            },
            .stress => for (self.x) |*v| {
                v.* = c.toBf16(c.fromBf16(v.*) * 64);
            },
        }
        self.in = .{
            try self.rig.input(std.mem.sliceAsBytes(self.x)),
            try self.rig.input(std.mem.sliceAsBytes(self.pick)),
            try self.rig.input(std.mem.sliceAsBytes(self.suh_g)),
            try self.rig.input(std.mem.sliceAsBytes(self.suh_u)),
        };
        const bytes = self.count() * 2;
        self.out = try self.rig.output(bytes);
        self.base = try self.rig.scratch(bytes);
        return true;
    }

    fn launch(self: *RotFused, f: cuda.Function, is_fused: bool, swap: bool, dest: u64) !void {
        const pairs = self.shape.rows * slots;
        const half_bytes = pairs * self.shape.k * 2;
        var args: cuda.Args = .{};
        args.add(self.in[0]);
        args.add(@as(i32, @intCast(self.shape.k)));
        args.add(@as(i32, @backingInt(cuda.exl3_experts.DType.bf16)));
        args.add(self.in[1]);
        args.add(if (swap) self.in[3] else self.in[2]);
        args.add(if (swap) self.in[2] else self.in[3]);
        args.add(dest);
        args.add(dest + half_bytes);
        args.add(@as(i32, @intCast(self.shape.k)));
        args.add(@as(i32, slots));
        args.add(@as(i32, experts));
        const grid = if (is_fused) cuda.launch.Dim3{ .x = @intCast(pairs), .y = @intCast(self.shape.k / 1024), .z = 1 } else cuda.launch.Dim3{ .x = @intCast(pairs), .y = @intCast(self.shape.k / 128), .z = 2 };
        try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = if (is_fused) 256 else 32 } }, self.rig.s, &args);
    }

    pub fn run(self: *RotFused) !void {
        try self.launch(self.fused, true, self.control, self.out);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *RotFused) ![]const u8 {
        try self.launch(self.base_fn, false, false, self.base);
        return self.rig.bytes(self.base, self.count() * 2);
    }

    pub fn check(self: *RotFused, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from tf_exl3_experts_rot_in", .{ at, got.len });
        for (0..self.count()) |i| if (c.classOf(c.read(.f16, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&self.msg, "no output is non-finite: the planted values prove nothing", .{});
    }

    pub fn count(self: *RotFused) usize {
        return 2 * self.shape.rows * slots * self.shape.k;
    }

    fn outputs(self: *RotFused, out: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const a = self.rig.gpu.gpa;
        const k = self.shape.k;
        const pairs = self.shape.rows * slots;
        const h = try a.alloc(f64, 128 * 128);
        defer a.free(h);
        @memset(h, 0);
        for (0..128) |q| h[q * 128 + q] = 1;
        fmt.rotate(h, 128, 128, 1);
        var v: [128]f64 = undefined;
        var t: [128]f64 = undefined;
        for ([_][]const u16{ self.suh_g, self.suh_u }, 0..) |suh, side| {
            const base = side * pairs * k;
            for (0..pairs) |p| {
                const r = p / slots;
                const e: usize = @intCast(self.pick[p]);
                for (0..k / 128) |b| {
                    for (&v, 0..) |*el, q| el.* = c.fromBf16(self.x[r * k + b * 128 + q]) * @as(f64, @floatCast(@as(f16, @bitCast(suh[e * k + b * 128 + q]))));
                    for (0..128) |j| {
                        var abs: f64 = 0;
                        for (&t, 0..) |*el, q| {
                            el.* = h[q * 128 + j] * v[q];
                            abs += @abs(el.*);
                        }
                        var sum: f64 = 0;
                        if (acc) |ac| {
                            sum = contract.rows.sumIn(ac, order, &t);
                        } else {
                            for (t) |el| sum += el;
                        }
                        out[base + p * k + b * 128 + j] = sum;
                        if (mag) |mg| mg[base + p * k + b * 128 + j] = abs;
                    }
                }
            }
        }
    }

    pub fn reference(self: *RotFused, want: []f64, mag: []f64) !void {
        return self.outputs(want, mag, null, .sequential);
    }

    pub fn simulate(self: *RotFused, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(out, null, acc, order);
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    mod: cuda.Module,
    rot: [2]RotFused,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.exl3_experts);
        errdefer self.mod.unload();
        const f_rot = try self.mod.function("tf_exl3_experts_rot_in_fused");
        const f_rot_base = try self.mod.function("tf_exl3_experts_rot_in");
        for (&self.rot, [_]bool{ false, true }) |*r, ctl| r.* = .{ .rig = .{ .gpu = gpu, .s = s }, .fused = f_rot, .base_fn = f_rot_base, .control = ctl };
        errdefer for (&self.rot) |*r| r.deinit();
        for (&self.rot) |*r| try kernels.append(a, r.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.rot) |*r| r.deinit();
        self.mod.unload();
        self.a.destroy(self);
    }
};
