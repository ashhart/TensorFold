//! Contract probes for q27_stack raw-copy sentinel placement and tf_byte 5-bit g64 parity over 9B/27B shapes.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const c = contract.spec;
const g = contract.gates;
const checkpoint = tf.checkpoint_metal;
const lane = tf.lane_projection;
const projection = tf.qwen27.projection;
const quant = tf.qwen27.quant_gpu;
const quant_bytes = tf.qwen27.quant_bytes;
const quant_stack = tf.qwen27.quant_stack;

fn none(_: c.Shape) usize {
    return 0;
}

const stack_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 97, .k = 211 },
    .{ .rows = 19, .n = 97, .k = 211 },
    .{ .rows = 65, .n = 256, .k = 640 },
    .{ .rows = 129, .n = 2048, .k = 4608 },
};

const byte_shapes = [_]c.Shape{
    .{ .rows = 17, .n = 34816, .k = 5120 }, // 27B fused gate_up, sk=1
    .{ .rows = 17, .n = 17408, .k = 5120 }, // 27B gate/up, sk=2
    .{ .rows = 33, .n = 12288, .k = 4096 }, // 9B gate/up, sk=4
    .{ .rows = 17, .n = 4096, .k = 4096 }, // 9B q/o, sk=4
    .{ .rows = 17, .n = 5120, .k = 6144 }, // 27B o_proj, sk=8
    .{ .rows = 17, .n = 4096, .k = 12288 }, // 9B down_proj, sk=8
    .{ .rows = 1, .n = 5120, .k = 17408 }, // 27B down_proj single row, sk=8
    .{ .rows = 17, .n = 5120, .k = 17408 }, // 27B down_proj prompt, sk=8
};

fn fillBf(rng: std.Random, fill: g.Fill, dst: []u16) void {
    const special = [_]u16{ 0x0000, 0x8000, 0x0001, 0x7f80, 0xff80, 0x7f81, 0x7fc1, 0x3f80 };
    for (dst, 0..) |*v, i| {
        v.* = switch (fill) {
            .random => c.toBf16(rng.float(f32) * 2 - 1),
            .stress => c.toBf16((rng.float(f32) * 2 - 1) * 32.0),
            .nonfinite => if (i < special.len) special[i] else c.toBf16(rng.float(f32) * 2 - 1),
        };
    }
}

/// Direct raw-copy contract for q27_stack with stride > width, nonzero offsets, and surrounding sentinels.
pub const StackProbe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    kern: quant.Kernels,
    bad: bool,
    name: []const u8,
    shape: c.Shape = undefined,
    src: rig_.Ref = undefined,
    dst: rig_.Ref = undefined,
    lead_words: usize = 53,
    col_off: usize = 37,
    tail_words: usize = 71,
    stride: usize = 0,
    dst_bytes: usize = 0,
    want: std.ArrayList(u8) = .empty,

    pub fn init(a: std.mem.Allocator, d: mtl.Device, q: mtl.Queue, bad: bool, name: []const u8) StackProbe {
        return .{
            .a = a,
            .rig = .{ .a = a, .device = d, .queue = q },
            .kern = .{ .allocator = a, .device = d, .raw_tiles = !d.tensorUnits() },
            .bad = bad,
            .name = name,
        };
    }

    pub fn deinit(p: *StackProbe) void {
        p.want.deinit(p.a);
        p.kern.deinit();
        p.rig.deinit();
    }

    pub fn kernel(p: *StackProbe) g.Kernel {
        return .{
            .spec = .{
                .name = p.name,
                .accum = .none,
                .out = .raw,
                .depth = none,
                .served = &stack_shapes,
                .tiles = .{ .{ .size = 16, .min = 1 }, .{ .size = 256, .min = 1 }, .{} },
                .replaces = "direct strided u16 row placement with surrounding sentinels",
                .nan = .{ .stated = "raw u16 copy keeps every input bit including NaN/Inf/subnormals and leaves all sentinels untouched" },
                .sums = .{ .f16 = 0, .bf16 = 0, .why = "raw bit copy without arithmetic" },
            },
            .ctx = p,
            .vt = &vt,
            .control = if (p.bad) .shapes else null,
        };
    }

    const vt = g.hooks(StackProbe);

    pub fn prepare(p: *StackProbe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.rows > 256 or s.n == 0 or s.n > 4096) return false;
        p.rig.reset();
        p.shape = s;
        p.col_off = 37;
        p.stride = @max(s.k, p.col_off + s.n + 41);
        const src_words = s.rows * s.n;
        const src_buf = try p.a.alloc(u16, src_words);
        defer p.a.free(src_buf);
        var prng = std.Random.DefaultPrng.init(seed);
        fillBf(prng.random(), fill, src_buf);
        p.src = try p.rig.input(std.mem.sliceAsBytes(src_buf));

        const total_words = p.lead_words + s.rows * p.stride + p.tail_words;
        p.dst_bytes = total_words * 2;
        p.dst = try p.rig.output(p.dst_bytes);
        const dst_w: []u16 = @alignCast(std.mem.bytesAsSlice(u16, p.rig.bytes(p.dst, p.dst_bytes)));
        for (0..p.lead_words) |i| dst_w[i] = 0xcafe;
        for (0..s.rows) |row| {
            const base = p.lead_words + row * p.stride;
            for (0..p.col_off) |col| dst_w[base + col] = 0xbeef;
            for (p.col_off..p.col_off + s.n) |col| dst_w[base + col] = 0xdead;
            for (p.col_off + s.n..p.stride) |col| dst_w[base + col] = 0x5a5a;
        }
        for (p.lead_words + s.rows * p.stride..total_words) |i| dst_w[i] = 0xa5a5;

        p.want.clearRetainingCapacity();
        try p.want.appendSlice(p.a, p.rig.bytes(p.dst, p.dst_bytes));
        const want_w: []u16 = @alignCast(std.mem.bytesAsSlice(u16, p.want.items));
        for (0..s.rows) |row| {
            const base = p.lead_words + row * p.stride + p.col_off;
            @memcpy(want_w[base..][0..s.n], src_buf[row * s.n ..][0..s.n]);
        }
        return true;
    }

    pub fn run(p: *StackProbe) !void {
        const pass = p.rig.begin();
        const stride = if (p.bad) p.stride - 1 else p.stride;
        try quant_stack.place(
            &p.kern,
            pass.e,
            .{ .buffer = p.src.buf, .offset = p.src.off },
            .{ .buffer = p.dst.buf, .offset = p.dst.off + p.lead_words * 2 },
            .{
                .rows = @intCast(p.shape.rows),
                .width = @intCast(p.shape.n),
                .stride = @intCast(stride),
                .offset = @intCast(p.col_off),
            },
        );
        try p.rig.finish(pass);
    }

    pub fn replaced(p: *StackProbe) ![]const u8 {
        return p.want.items;
    }

    pub fn check(p: *StackProbe, _: g.Gate) !?[]const u8 {
        if (!std.mem.eql(u8, try p.rig.outputBytes(), p.want.items)) return "q27_stack output or surrounding sentinels differ from raw strided copy";
        return null;
    }

    pub fn count(p: *StackProbe) usize {
        return p.dst_bytes;
    }

    pub fn reference(_: *StackProbe, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
};

/// Byte-exact replacement contract for tf_byte against production reg-order tf_lane at 5-bit g64 over 9B/27B shapes.
pub const ByteProbe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    kern: quant.Kernels,
    owned: std.ArrayList(mtl.Buffer) = .empty,
    bad: bool,
    name: []const u8,
    shape: c.Shape = undefined,
    x: rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    base: rig_.Ref = undefined,
    out_bytes: usize = 0,
    bytes_lin: projection.Linear = undefined,
    lane_lin: projection.Linear = undefined,

    pub fn init(a: std.mem.Allocator, d: mtl.Device, q: mtl.Queue, bad: bool, name: []const u8) ByteProbe {
        return .{
            .a = a,
            .rig = .{ .a = a, .device = d, .queue = q },
            .kern = .{ .allocator = a, .device = d, .raw_tiles = false },
            .bad = bad,
            .name = name,
        };
    }

    fn resetOwned(p: *ByteProbe) void {
        for (p.owned.items) |b| b.deinit();
        p.owned.clearRetainingCapacity();
    }

    pub fn deinit(p: *ByteProbe) void {
        p.resetOwned();
        p.owned.deinit(p.a);
        p.kern.deinit();
        p.rig.deinit();
    }

    pub fn kernel(p: *ByteProbe) g.Kernel {
        return .{
            .spec = .{
                .name = p.name,
                .accum = .none,
                .out = .raw,
                .depth = none,
                .served = &byte_shapes,
                .tiles = .{ .{ .size = 16, .min = 1 }, .{ .size = 32, .step = 32, .min = 32 }, .{ .size = 64, .step = 64, .min = 64 } },
                .replaces = "tf_lane q5 g64 reg-order projection",
                .nan = .{ .stated = "all output bytes match tf_lane q5 g64 bit-for-bit over 9B/27B shapes and K splits" },
                .sums = .{ .f16 = 0, .bf16 = 0, .why = "byte-exact replacement of tf_lane q5 g64" },
            },
            .ctx = p,
            .vt = &vt,
            .control = if (p.bad) .shapes else null,
        };
    }

    const vt = g.hooks(ByteProbe);

    fn tensor(buffer: mtl.Buffer, dtype: checkpoint.DType, r: usize, cols: usize, elem: usize) checkpoint.Tensor {
        return .{ .buffer = buffer, .offset = 0, .bytes = r * cols * elem, .dtype = dtype, .shape = .{ r, cols, 1, 1, 1 }, .rank = 2 };
    }

    pub fn prepare(p: *ByteProbe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!p.rig.device.tensorUnits()) return false;
        if (s.rows == 0 or s.rows > 64 or s.n == 0 or s.n % 32 != 0 or s.k == 0 or s.k % 64 != 0) return false;
        p.rig.reset();
        p.resetOwned();
        p.shape = s;

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const opts = mtl.ResourceOptions.shared;
        const ng = s.k / 64;
        const w_bytes = s.n * s.k * 5 / 8;
        const w = try p.rig.device.buffer(w_bytes, opts);
        try p.owned.append(p.a, w);
        const sc = try p.rig.device.buffer(s.n * ng * 2, opts);
        try p.owned.append(p.a, sc);
        const bi = try p.rig.device.buffer(s.n * ng * 2, opts);
        try p.owned.append(p.a, bi);
        rng.bytes(w.slice(u8, w_bytes));
        for (sc.slice(u16, s.n * ng), bi.slice(u16, s.n * ng)) |*sv, *bv| {
            sv.* = c.toBf16((rng.float(f32) + 0.5) / 512.0);
            bv.* = c.toBf16(-(rng.float(f32) + 0.5) * 0.15);
        }
        const t = projection.Triple{
            .weight = tensor(w, .u32, s.n, s.k * 5 / 32, 4),
            .scales = tensor(sc, .bf16, s.n, ng, 2),
            .biases = tensor(bi, .bf16, s.n, ng, 2),
            .bits = 5,
            .group = 64,
        };
        const slices = try projection.split(s.n, s.k);
        p.bytes_lin = try projection.prepareBytes(p.rig.device, p.a, &p.owned, &.{t}, s.k, 32);
        p.lane_lin = try projection.prepareLanes(p.rig.device, p.a, &p.owned, &.{t}, s.n, s.k, 32, slices, s.n);
        const jobs = [_]lane.Order{.{
            .w = .{ .buf = p.lane_lin.words.buffer, .off = p.lane_lin.words.offset },
            .n = p.lane_lin.n,
            .k = p.lane_lin.k,
            .bits = p.lane_lin.bits,
        }};
        try lane.regOrder(p.rig.device, &jobs);
        if (p.bad) p.bytes_lin.words.buffer.slice(u8, s.n * s.k)[0] ^= 1;

        const x_vals = try p.a.alloc(u16, s.rows * s.k);
        defer p.a.free(x_vals);
        fillBf(rng, fill, x_vals);
        p.x = try p.rig.input(std.mem.sliceAsBytes(x_vals));
        p.out_bytes = s.rows * s.n * 2;
        p.out = try p.rig.output(p.out_bytes);
        p.base = try p.rig.scratch(p.out_bytes);
        return true;
    }

    pub fn run(p: *ByteProbe) !void {
        @memset(p.rig.bytes(p.out, p.out_bytes), 0xff);
        const pass = p.rig.begin();
        try quant_bytes.product(
            &p.kern,
            pass.e,
            p.bytes_lin,
            .{ .buffer = p.x.buf, .offset = p.x.off },
            .{ .buffer = p.out.buf, .offset = p.out.off },
            @intCast(p.shape.rows),
            @intCast(p.shape.n),
        );
        try p.rig.finish(pass);
    }

    pub fn replaced(p: *ByteProbe) ![]const u8 {
        @memset(p.rig.bytes(p.base, p.out_bytes), 0xff);
        const pass = p.rig.begin();
        p.kern.prompt = false;
        for (0..p.shape.rows) |row| {
            try p.kern.quant(
                pass.e,
                p.lane_lin,
                .{ .buffer = p.x.buf, .offset = p.x.off + row * p.shape.k * 2 },
                null,
                .{ .buffer = p.x.buf, .offset = p.x.off + row * p.shape.k * 2 },
                .{ .buffer = p.base.buf, .offset = p.base.off + row * p.shape.n * 2 },
                1,
            );
        }
        try p.rig.finish(pass);
        return p.rig.bytes(p.base, p.out_bytes);
    }

    pub fn check(p: *ByteProbe, _: g.Gate) !?[]const u8 {
        if (!std.mem.eql(u8, try p.rig.outputBytes(), try p.replaced())) return "tf_byte output differs from reg-order tf_lane q5 g64";
        return null;
    }

    pub fn count(p: *ByteProbe) usize {
        return p.out_bytes;
    }

    pub fn reference(_: *ByteProbe, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    stacks: std.ArrayList(*StackProbe) = .empty,
    bytes: std.ArrayList(*ByteProbe) = .empty,

    fn wanted(only: ?[]const u8, name: []const u8) bool {
        return if (only) |f| std.mem.indexOf(u8, name, f) != null else true;
    }

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        for ([_]bool{ false, true }) |bad| {
            const name: []const u8 = if (bad) "control: qwen27 copy q27_stack, wrong stride" else "qwen27 copy q27_stack";
            if (!wanted(only, name)) continue;
            const p = try s.a.create(StackProbe);
            errdefer s.a.destroy(p);
            p.* = StackProbe.init(s.a, s.device, s.queue, bad, name);
            errdefer p.deinit();
            try s.stacks.append(s.a, p);
            try s.kernels.append(s.a, p.kernel());
        }
        if (s.device.tensorUnits()) for ([_]bool{ false, true }) |bad| {
            const name: []const u8 = if (bad) "control: metal qwen27 tf_byte q5 g64, perturbed byte" else "metal qwen27 tf_byte q5 g64";
            if (!wanted(only, name)) continue;
            const p = try s.a.create(ByteProbe);
            errdefer s.a.destroy(p);
            p.* = ByteProbe.init(s.a, s.device, s.queue, bad, name);
            errdefer p.deinit();
            try s.bytes.append(s.a, p);
            try s.kernels.append(s.a, p.kernel());
        };
    }

    pub fn deinit(s: *Suite) void {
        for (s.stacks.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.stacks.deinit(s.a);
        for (s.bytes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.bytes.deinit(s.a);
    }
};
