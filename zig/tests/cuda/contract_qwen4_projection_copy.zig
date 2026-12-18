//! Permutation and packed-column byte copies retain every payload bit and every untouched output column.
const std = @import("std");
const C = @import("cuda");
const core = @import("core");
const c = core.contract.spec;
const g = core.contract.gates;
const rig = @import("contract_rig.zig");
fn depth(_: c.Shape) usize {
    return 0;
}
const permute_shapes = [_]c.Shape{ .{ .rows = 17, .n = 64, .k = 0 }, .{ .rows = 33, .n = 192, .k = 0 } };
const pack_shapes = [_]c.Shape{ .{ .rows = 17, .n = 9, .k = 0 }, .{ .rows = 33, .n = 257, .k = 0 } };
pub const Copy = struct {
    rig: rig.Rig,
    f: C.Function,
    pack: bool,
    control: bool,
    arena: ?std.heap.ArenaAllocator = null,
    input: u64 = 0,
    output: u64 = 0,
    base: u64 = 0,
    rows: usize = 0,
    n: usize = 0,
    width: usize = 0,
    initial: []u8 = &.{},
    want: []u8 = &.{},
    pub fn deinit(self: *Copy) void {
        self.rig.deinit();
        if (self.arena) |*a| a.deinit();
    }
    pub fn kernel(self: *Copy) g.Kernel {
        return .{ .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null, .spec = .{
            .name = if (self.pack) (if (self.control) "qwen4_projection tf_qwen4_pack_columns corrupt tail control" else "qwen4_projection tf_qwen4_pack_columns") else (if (self.control) "qwen4_projection tf_qwen4_wide_permute corrupt tail control" else "qwen4_projection tf_qwen4_wide_permute"),
            .out = .raw,
            .accum = .none,
            .depth = depth,
            .replaces = if (self.pack) "original per-row device copies" else "scalar 64-element bit permutation",
            .nan = .{ .stated = "all bits, including nonfinite payloads and untouched columns, equal the byte-copy reference" },
            .served = if (self.pack) &pack_shapes else &permute_shapes,
            .tiles = .{ .{ .size = 32 }, .{ .size = if (self.pack) 256 else 64, .step = if (self.pack) 1 else 64, .min = if (self.pack) 1 else 64 }, .{ .size = 0 } },
        } };
    }
    const vt = g.hooks(Copy);
    pub fn prepare(self: *Copy, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 128 or shape.n == 0 or shape.n > 8192 or (!self.pack and shape.n % 64 != 0)) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.rows = shape.rows;
        self.n = shape.n;
        self.width = self.n + (if (self.pack) @as(usize, 7) else 0);
        const input = try a.alloc(u16, self.rows * self.n);
        var rng: std.Random.DefaultPrng = .init(seed);
        for (input) |*v| v.* = rng.random().int(u16);
        if (fill == .nonfinite) for (input, 0..) |*v, i| {
            if (i % self.n == 0) v.* = ([_]u16{ 0x7fc1, 0x7f80, 0xff80, 0x3f80 })[(i / self.n) % 4];
        };
        self.input = try self.rig.input(std.mem.sliceAsBytes(input));
        self.initial = try a.alloc(u8, self.rows * self.width * 2);
        @memset(self.initial, 0xa5);
        self.want = try a.dupe(u8, self.initial);
        for (input, 0..) |_, i| {
            const e = i & 63;
            const source = if (self.pack) i else i - e + ((e >> 4) & 3) + 4 * (e & 15);
            const target = if (self.pack) (i / self.n) * self.width + 3 + i % self.n else i;
            std.mem.writeInt(u16, self.want[2 * target ..][0..2], input[source], .little);
        }
        self.output = try self.rig.output(self.want.len);
        self.base = try self.rig.scratch(self.want.len);
        return true;
    }
    pub fn run(self: *Copy) !void {
        const output: C.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.output, .len = self.want.len };
        try output.upload(0, self.initial);
        var args: C.Args = .{};
        args.add(self.input);
        args.add(self.output);
        if (self.pack) {
            args.add(@as(c_int, @intCast(self.n)));
            args.add(@as(c_int, @intCast(self.width)));
            args.add(@as(c_int, 3));
        } else {
            args.add(@as(c_int, @intCast(self.rows)));
            args.add(@as(c_int, @intCast(self.n)));
        }
        try C.launch.launch(self.f, .{ .grid = .{ .x = @intCast(((if (self.pack) self.n else self.rows * self.n) + 255) / 256), .y = @intCast(if (self.pack) self.rows else 1) }, .block = .{ .x = 256 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
        if (self.control) {
            const at = (if (self.pack) (self.rows - 1) * self.width + 3 + self.n - 1 else self.rows * self.n - 1) * 2;
            var bits = [_]u8{self.want[at] ^ 1};
            try output.upload(at, &bits);
        }
    }
    pub fn count(self: *Copy) usize {
        return self.want.len;
    }
    pub fn reference(_: *Copy, _: []f64, _: []f64) !void {}
    pub fn replaced(self: *Copy) ![]const u8 {
        if (!self.pack) return self.want;
        const base: C.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.base, .len = self.want.len };
        try base.upload(0, self.initial);
        for (0..self.rows) |row| try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(self.base + (row * self.width + 3) * 2, self.input + row * self.n * 2, self.n * 2, self.rig.s.handle), "pack-columns reference copy");
        return self.rig.bytes(self.base, self.want.len);
    }
    pub fn check(self: *Copy, _: g.Gate) !?[]const u8 {
        if (!std.mem.eql(u8, self.want, try self.rig.outputBytes())) return "copy bytes or untouched columns differ";
        return null;
    }
};
