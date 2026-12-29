//! affine4_pack.cu's tf_transpose_part16, including a one-row destination-shift control.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;

// Shape mapping: rows is this part's n, n is the full destination npad, k is row0.
const served = [_]c.Shape{
    .{ .rows = 128, .n = 512, .k = 128 },
    .{ .rows = 256, .n = 512, .k = 256 }, // ends exactly at npad
    .{ .rows = 384, .n = 768, .k = 128 },
};

fn noSums(_: c.Shape) usize {
    return 0;
}

fn spec(shifted: bool) c.Spec {
    return .{
        .name = if (shifted)
            "control: tf_transpose_part16 shifts every destination row by one"
        else
            "cuda affine4_pack tf_transpose_part16 (84 metadata groups, exact uint16 copy)",
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .nan = .{ .stated = "the destination bytes equal the source uint16 bits at [group, row0 + row], with all other bytes untouched" },
        .tiles = .{
            .{ .size = 128, .step = 128, .min = 128 },
            .{}, // full npad is relational to row0 + rows; exercise its real values through served shapes
            .{ .size = 128, .step = 128, .min = 0 },
        },
        .served = &served,
    };
}

pub const Part16 = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    shifted: bool = false,
    kg: usize = 84, // Gemma 4 31B: K=5376, so K/64=84 metadata groups.
    x: u64 = 0,
    out: u64 = 0,
    input: []u16 = &.{},
    expected: []u8 = &.{},
    rows: usize = 0,
    npad: usize = 0,
    row0: usize = 0,
    arena: ?std.heap.ArenaAllocator = null,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Part16) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(Part16);

    pub fn kernel(self: *Part16) g.Kernel {
        return .{
            .spec = spec(self.shifted),
            .ctx = self,
            .vt = &vt,
            .control = if (self.shifted) .shapes else null,
        };
    }

    pub fn prepare(self: *Part16, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const rows = shape.rows;
        const npad = shape.n;
        const row0 = shape.k;
        if (rows == 0 or npad == 0 or row0 > npad or rows > npad - row0) return false;
        const max_c_int: usize = @intCast(std.math.maxInt(c_int));
        if (rows > max_c_int or npad > max_c_int or row0 > max_c_int or self.kg > max_c_int) return false;

        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = std.heap.ArenaAllocator.init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.rows = rows;
        self.npad = npad;
        self.row0 = row0;

        const input_count = try std.math.mul(usize, rows, self.kg);
        self.input = try a.alloc(u16, input_count);
        var rng = std.Random.DefaultPrng.init(seed);
        const random = rng.random();
        for (self.input, 0..) |*word, i| {
            if (i < self.kg) {
                word.* = @truncate(0x1234 + i); // row zero cannot match the poisoned 0xffff destination
                continue;
            }
            word.* = switch (fill) {
                .nonfinite => switch (i % 4) {
                    0 => 0x7fc1,
                    1 => 0x7f80,
                    2 => 0xff80,
                    else => random.int(u16),
                },
                .random, .stress => random.int(u16),
            };
        }

        const output_count = try std.math.mul(usize, self.kg, npad);
        const output_bytes = try std.math.mul(usize, output_count, @sizeOf(u16));
        self.expected = try a.alloc(u8, output_bytes);
        @memset(self.expected, 0xff); // poisoned bytes outside this part must remain untouched
        for (0..rows) |row| for (0..self.kg) |group| {
            const src = row * self.kg + group;
            const dst = (group * npad + row0 + row) * @sizeOf(u16);
            std.mem.writeInt(u16, self.expected[dst..][0..2], self.input[src], .little);
        };

        self.x = try self.rig.input(std.mem.sliceAsBytes(self.input));
        self.out = try self.rig.output(output_bytes);
        return true;
    }

    pub fn run(self: *Part16) !void {
        var args: cuda.Args = .{};
        args.add(self.x);
        args.add(@as(c_int, @intCast(self.rows)));
        args.add(@as(c_int, @intCast(self.kg)));
        args.add(@as(c_int, @intCast(self.npad)));
        args.add(@as(c_int, @intCast(self.row0)));
        args.add(self.out);
        const cells = self.rows * self.kg;
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast((cells + 255) / 256) }, .block = .{ .x = 256 } }, self.rig.s, &args);
    }

    pub fn count(self: *Part16) usize {
        return self.expected.len;
    }

    pub fn reference(self: *Part16, out: []f64, mag: []f64) !void {
        if (out.len != self.expected.len or mag.len != self.expected.len) return error.InvalidReferenceSize;
        for (self.expected, out) |byte, *value| value.* = @floatFromInt(byte);
        @memset(mag, 0);
    }

    pub fn check(self: *Part16, _: g.Gate) !?[]const u8 {
        if (!try self.rig.intact()) return "a buffer guard changed";
        const got = try self.rig.outputBytes();
        if (std.mem.eql(u8, got, self.expected)) return null;
        const at = std.mem.indexOfDiff(u8, self.expected, got) orelse return null;
        return try std.fmt.bufPrint(&self.msg, "first differing byte is {d}", .{at});
    }
};

pub const Set = struct {
    good: Part16,
    shifted: Part16,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, image: cuda.Module, controls: cuda.Module) !Set {
        return .{
            .good = .{ .rig = .{ .gpu = gpu, .s = s }, .f = try image.function("tf_transpose_part16") },
            .shifted = .{ .rig = .{ .gpu = gpu, .s = s }, .f = try controls.function("tf_ctl_transpose_part16_shifted_row"), .shifted = true },
        };
    }

    pub fn append(self: *Set, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !void {
        try kernels.append(a, self.good.kernel());
        try kernels.append(a, self.shifted.kernel());
    }

    pub fn deinit(self: *Set) void {
        self.good.deinit();
        self.shifted.deinit();
    }

    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, s: cuda.Stream, image: cuda.Module, controls: cuda.Module, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.* = try init(gpu, s, image, controls);
        errdefer self.deinit();
        try self.append(a, kernels);
        return self;
    }

    pub fn destroy(self: *Set, a: std.mem.Allocator) void {
        self.deinit();
        a.destroy(self);
    }
};
