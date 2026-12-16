//! Thor's packed W4A16 prompt operand against the E2M1 and E4M3 fields before packing.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;
const thor = cuda.nvfp4.thor;
const rule = "unpack every FP4 pair with its scale, including signed zero and the prompt decoder's finite scale bytes";

const shapes = [_]c.Shape{
    .{ .rows = 64, .n = 64, .k = 1 },
    .{ .rows = 65, .n = 128, .k = 1 },
    .{ .rows = thor.output, .n = thor.input, .k = 1 },
};
const control_shapes = [_]c.Shape{shapes[0]};

fn noSums(_: c.Shape) usize {
    return 0;
}

/// The prompt decoder extends both E4M3 sign encodings through their final code.
fn scale(byte: u8) f32 {
    const exp: u32 = (byte >> 3) & 15;
    const mant: f32 = @floatFromInt((byte & 7) + @as(u8, if (exp == 0) 0 else 8));
    const power: f32 = @bitCast((@max(1, exp) + 120) << 23);
    const magnitude = mant * 0.125 * power;
    return if (byte & 128 != 0) -magnitude else magnitude;
}

fn code(nibble: u8) f32 {
    const magnitude = [8]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const value = magnitude[nibble & 7];
    return if (nibble & 8 != 0) -value else value;
}

const Unpack = struct {
    rig: Rig,
    f: cuda.Function,
    planted: bool,
    shape: c.Shape = shapes[0],
    codes: u64 = 0,
    scales: u64 = 0,
    out: u64 = 0,
    expected: std.ArrayList(u16) = .empty,

    fn kernel(self: *Unpack) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.planted) "control: Thor NVFP4 unpack with the first scale block corrupted" else "cuda Thor NVFP4 unpack",
                .accum = .none,
                .depth = noSums,
                .out = .raw,
                .nan = .{ .stated = rule },
                .served = if (self.planted) &control_shapes else &shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.planted) .shapes else null,
        };
    }

    const vt = g.hooks(Unpack);

    pub fn prepare(self: *Unpack, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.shape = shape;
        const n = shape.rows;
        const k = shape.n;
        const a = self.rig.gpu.gpa;
        const codes = try a.alloc(u8, n * k / 2);
        defer a.free(codes);
        const scales = try a.alloc(u8, n * k / 16);
        defer a.free(scales);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (codes) |*byte| byte.* = rng.int(u8);
        for (scales, 0..) |*byte, i| byte.* = if (fill == .nonfinite) @truncate(i) else rng.int(u8);
        codes[0] = 0x22;
        scales[0] = 0x38;
        try self.expected.resize(a, n * k);
        for (self.expected.items, 0..) |*want, i| {
            const pair = codes[i / 2];
            const nibble = if (i % 2 == 0) pair & 15 else pair >> 4;
            want.* = c.toBf16(code(nibble) * scale(scales[i / 16]));
        }
        if (self.planted) scales[0] = 0x40;
        const packed_codes = try a.alloc(u32, cuda.nvfp4.padded(n) * k / 8);
        defer a.free(packed_codes);
        const packed_scales = try a.alloc(u8, cuda.nvfp4.padded(n) * k / 16);
        defer a.free(packed_scales);
        cuda.nvfp4.packWords(packed_codes, codes, n, k);
        cuda.nvfp4.packScales(packed_scales, scales, n, k);
        self.codes = try self.rig.input(std.mem.sliceAsBytes(packed_codes));
        self.scales = try self.rig.input(packed_scales);
        self.out = try self.rig.output(n * k * 2);
        return true;
    }

    pub fn run(self: *Unpack) !void {
        const n = self.shape.rows;
        const k = self.shape.n;
        var args: cuda.Args = .{};
        args.add(self.codes);
        args.add(self.scales);
        args.add(self.out);
        args.add(@as(c_int, @intCast(n)));
        args.add(@as(c_int, @intCast(k)));
        const blocks: u32 = @intCast((n * k / 2 + 255) / 256);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = blocks, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, self.rig.s, &args);
    }

    pub fn check(self: *Unpack, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        const diff = std.mem.indexOfDiff(u8, got, std.mem.sliceAsBytes(self.expected.items)) orelse return null;
        std.debug.print("Thor unpack mismatch at BF16 index {d}: got 0x{x:0>4}, want 0x{x:0>4}\n", .{
            diff / 2, std.mem.readInt(u16, got[diff & ~@as(usize, 1) ..][0..2], .little), self.expected.items[diff / 2],
        });
        return rule;
    }

    pub fn count(self: *Unpack) usize {
        return self.expected.items.len * 2;
    }

    pub fn reference(_: *Unpack, _: []f64, _: []f64) !void {}

    fn deinit(self: *Unpack) void {
        self.expected.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }
};

pub fn run(gpu: check.Gpu) !void {
    if (try gpu.d.currentCapability() != 110) return;
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.prompt16);
    defer mod.unload();
    const f = try mod.function(thor.symbol);
    var unpack: Unpack = .{ .rig = .{ .gpu = gpu, .s = stream }, .f = f, .planted = false };
    defer unpack.deinit();
    var control: Unpack = .{ .rig = .{ .gpu = gpu, .s = stream }, .f = f, .planted = true };
    defer control.deinit();
    var tally: g.Tally = .{};
    try g.runAll(gpu.gpa, &.{ unpack.kernel(), control.kernel() }, 0x7431, &tally);
    std.debug.print("SUMMARY thor_nvfp4_unpack: {d} pass, {d} fail; {d} controls red, {d} missed\n", .{
        tally.passed, tally.failed, tally.caught, tally.missed,
    });
    try check.expect(tally.problems() == 0, "Thor NVFP4 unpack contract: {d} failures", .{tally.problems()});
}
