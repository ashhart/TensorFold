//! Clef-2 dense MXFP8: packed E4M3 rows and tiled UE8M0 scales, including the zero-filled tail of the last tile.
const std = @import("std");
const cuda = @import("cuda");
const gpu_check = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const common = @import("contract_clef_common.zig");
const mx = @import("contract_clef_mx8.zig");

pub const Case = struct {
    pub const Which = enum { quantize };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    control: bool,
    f: cuda.Function,
    rows: usize = 0,
    width: usize = 0,
    stride: usize = 0,
    src: []u16 = &.{},
    input: u64 = 0,
    values: u64 = 0,
    scales: u64 = 0,

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, module: cuda.Module, _: Which, control: bool) !Case {
        const f = try module.function(contract.registry.clefSymbol("dense.quantize"));
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .f = f, .control = control };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn zero(_: c.Shape) usize {
        return 0;
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        const spec: c.Spec = .{
            .name = if (self.control) "control clef_cuda dense.quantize short launch" else "clef_cuda dense.quantize",
            .accum = .none,
            .depth = zero,
            .out = .raw,
            .nan = .{ .stated = "NaNs stay NaN and do not enter amax; infinity saturates with unit block scale" },
            .tiles = .{ .{ .size = 128 }, .{}, .{} },
            .served = &.{
                .{ .rows = 129, .n = 2048, .k = 2048 },
                .{ .rows = 1, .n = 4096, .k = 4096 },
                .{ .rows = 127, .n = 1024, .k = 4096 },
                .{ .rows = 128, .n = 2048, .k = 4096 },
                .{ .rows = 8192, .n = 2048, .k = 2048 },
            },
        };
        return .{ .spec = spec, .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub fn count(self: *Case) usize {
        return self.rows * self.width;
    }

    fn padded(self: *Case) usize {
        return (self.rows + 127) / 128 * 128;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 8192 or shape.n % 128 != 0 or shape.n == 0 or shape.n > shape.k or shape.k > 4096) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        self.rows = shape.rows;
        self.width = shape.n;
        self.stride = shape.k;
        const offset: usize = @intFromBool(self.rows == 127);
        const data = try self.arena.allocator().alloc(u16, self.rows * self.stride + offset);
        @memset(data, 0x7fc0);
        self.src = data[offset..];
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        for (0..self.rows) |row| {
            for (self.src[row * self.stride ..][0..self.width], 0..) |*b, i| {
                const group = (row * 7 + i / 32) % 23;
                const exp: i32 = @as(i32, @intCast(group)) - 11;
                b.* = switch (group) {
                    0 => 0,
                    1 => 0x7f7f,
                    2 => 1,
                    3 => 0x43e0,
                    4 => 0x43e1,
                    else => c.toBf16(std.math.ldexp(2 * rnd.float(f32) - 1, exp)),
                };
            }
        }
        if (fill == .nonfinite) {
            self.src[0] = 0x7fc0;
            self.src[33] = 0xff80;
            self.src[68] = 0x7f80;
            self.src[100] = 0x7fc0;
        }
        self.input = try self.rig.input(std.mem.sliceAsBytes(data)) + 2 * offset;
        self.values = try self.rig.output(self.count());
        self.scales = try self.rig.output(self.padded() * self.width / 32);
        return true;
    }

    pub fn run(self: *Case) !void {
        const blocks = self.padded() * self.width / 2048 - @intFromBool(self.control);
        try common.launch(&self.rig, self.f, blocks, 1, 256, .{
            self.input, self.values, self.scales, @as(i32, @intCast(self.rows)), @as(i32, @intCast(self.width)), @as(i32, @intCast(self.stride)),
        });
    }

    pub fn reference(_: *Case, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const out = try self.rig.outputBytes();
        // Invert cuBLASLt's 128 x 4 layout, visiting every byte of the scale tensor in address order.
        for (out[self.count()..], 0..) |scale, i| {
            const tile = i / 512;
            const row = tile / (self.width / 128) * 128 + i % 16 / 4 * 32 + i % 512 / 16;
            const col = tile % (self.width / 128) * 128 + i % 4 * 32;
            if (row >= self.rows) {
                if (scale != 0) return "nonzero scale in padded row";
                continue;
            }
            var xs: [32]f32 = undefined;
            for (&xs, self.src[row * self.stride + col ..][0..32]) |*x, bits| x.* = c.fromBf16(bits);
            const amax = mx.amaxOf(&xs);
            const expected = if (amax > 0 and amax < 0x1p-126) 1 else mx.scaleByte(amax, 448, 1);
            if (scale != expected) return "wrong tiled scale";
            for (xs, out[row * self.width + col ..][0..32]) |x, code| {
                const want = mx.toE4m3(mx.scaled(x, expected));
                if (code != want and !(std.math.isNan(x) and std.math.isNan(mx.e4m3(code)))) return "wrong dense E4M3 byte";
            }
        }
        return null;
    }
};
