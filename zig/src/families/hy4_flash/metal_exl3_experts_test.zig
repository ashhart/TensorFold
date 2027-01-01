//! EXL3 routed experts on the GPU against the format's own float64 decode, and each row against its lone run.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const x3 = @import("../../core/exl3_projection.zig");
const exl3 = @import("exl3_weights.zig");
const ours = @import("metal_exl3_experts.zig");
const act_ref = @import("../../core/act_ref.zig");
const bf = core.quant.convert.bf16;

/// What a loaded layer's buffer owner does, without the rest of the family.
const Buffers = struct {
    a: std.mem.Allocator,
    d: mtl.Device,
    list: std.ArrayList(mtl.Buffer) = .empty,

    pub fn alloc(self: *Buffers, bytes: usize) !mtl.Buffer {
        const b = try self.d.buffer(bytes, mtl.ResourceOptions.shared);
        errdefer b.deinit();
        try self.list.append(self.a, b);
        return b;
    }

    fn upload(self: *Buffers, bytes: []const u8) !mtl.Buffer {
        const b = try self.alloc(bytes.len);
        @memcpy(b.contents()[0..bytes.len], bytes);
        return b;
    }

    fn clear(self: *Buffers) void {
        for (self.list.items) |b| b.deinit();
        self.list.deinit(self.a);
    }
};

const width = 128;
const inner = 256;
const count = 20;
const picks = 16;
const limit: f32 = 0.5;

fn wide(v: u16) f64 {
    return @as(f32, @bitCast(@as(u32, v) << 16));
}

fn round(v: f64) f64 {
    return wide(bf(@floatCast(v)));
}

fn tensor(dtype: core.safetensors.DType, shape: []const usize, bytes: []const u8) core.safetensors.Tensor {
    var out: core.safetensors.Tensor = .{ .dtype = dtype, .rank = @intCast(shape.len), .shape = @splat(1), .bytes = bytes };
    @memcpy(out.shape[0..shape.len], shape);
    return out;
}

/// A random mul1 matrix, k in and n out.
pub fn matrix(a: std.mem.Allocator, rng: std.Random, k: usize, n: usize, halves: usize) !exl3.Projection {
    const shape = [3]usize{ k / 16, n / 16, 8 * halves };
    const words = try a.alloc(i16, shape[0] * shape[1] * shape[2]);
    rng.bytes(std.mem.sliceAsBytes(words));
    const suh = try a.alloc(f16, k);
    for (suh) |*v| v.* = if (rng.boolean()) 1.125 else -0.75;
    const svh = try a.alloc(f16, n);
    for (svh) |*v| v.* = if (rng.boolean()) 0.0625 else -0.03125;
    return .{
        .parts = .{
            .trellis = tensor(.i16, &shape, std.mem.sliceAsBytes(words)),
            .suh = tensor(.f16, &.{k}, std.mem.sliceAsBytes(suh)),
            .svh = tensor(.f16, &.{n}, std.mem.sliceAsBytes(svh)),
        },
        .geometry = try core.exl3_layout.Group.fromShape(&shape),
    };
}

/// [k][n] in float64.
pub fn decode(a: std.mem.Allocator, p: exl3.Projection) ![]f64 {
    const size = @as(usize, p.geometry.k()) * p.geometry.n();
    const out = try a.alloc(f64, size);
    const words: []const i16 = @alignCast(std.mem.bytesAsSlice(i16, p.parts.trellis.bytes));
    const suh: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, p.parts.suh.bytes));
    const svh: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, p.parts.svh.bytes));
    core.exl3_format.dequantize(.{ .halves = @intCast(p.geometry.k2()) }, .mul1, words, p.geometry.k_tiles, p.geometry.n_tiles, suh, svh, out, try a.alloc(f64, 2 * size));
    return out;
}

fn times(x: []const f64, w: []const f64, out: []f64) void {
    @memset(out, 0);
    for (x, 0..) |v, i| for (out, w[i * out.len ..][0..out.len]) |*o, c| {
        o.* += v * c;
    };
}

const Rig = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: ours.Kernels,
    weights: ours.Weights,
    scratch: ours.Scratch,

    fn run(r: *const Rig, own: *Buffers, x: []const u16, ids: []const u32, rows: u32) ![]const f32 {
        const in = try own.upload(std.mem.sliceAsBytes(x));
        const route = try own.upload(std.mem.sliceAsBytes(ids));
        const act = try own.alloc(ids.len * inner * 2);
        const out = try own.alloc(ids.len * width * 4);
        const cb = r.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        try r.kernels.run(e, r.weights, r.scratch, .{ .buffer = in }, .{ .buffer = route }, .{ .buffer = act }, .{ .buffer = out }, .{ .rows = rows, .picks = picks, .width = width, .inner = inner, .limit = limit });
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GpuFailure;
        return out.slice(f32, ids.len * width);
    }
};

test "Hy4 EXL3 experts of mixed widths match the float64 decode, a row the same alone or in a prompt" {
    return parity(.{ 6, 8, 5, 7 }, 30); // 3, 4, 2.5 and 3.5 bits; past one launch of 24 rows
}

test "Hy4 EXL3 experts of 2.5, 3 and 4 bits match the float64 decode, a row the same alone or in a prompt" {
    try parity(.{ 5, 5, 5, 5 }, 30); // pure 2.5 bpw tiled reply launches
    try parity(.{ 5, 6, 5, 8 }, 150); // mixed 2.5, 3 and 4 bpw prompt plan
    try parity(.{ 6, 8, 6, 8 }, 30); // two launches of a reply's plan
    return parity(.{ 6, 8, 6, 8 }, 150); // the prompt's plan
}

fn parity(widths: [4]usize, comptime most: u32) !void {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var prng = std.Random.DefaultPrng.init(41);
    const rng = prng.random();
    var own: Buffers = .{ .a = std.testing.allocator, .d = device };
    defer own.clear();

    const list = try a.alloc(exl3.Expert, count);
    const plain = try a.alloc([3][]f64, count);
    for (list, plain, 0..) |*e, *p, i| {
        e.* = .{
            .gate = try matrix(a, rng, width, inner, widths[i % 4]),
            .up = try matrix(a, rng, width, inner, widths[(i + 1) % 4]),
            .down = try matrix(a, rng, inner, width, widths[(i / 2) % 4]),
        };
        p.* = .{ try decode(a, e.gate), try decode(a, e.up), try decode(a, e.down) };
    }
    var rig: Rig = .{
        .device = device,
        .queue = try device.queue(),
        .kernels = try ours.Kernels.load(device),
        .weights = try ours.Weights.upload(&own, list),
        .scratch = try ours.Scratch.init(&own, most, picks, width, inner),
    };
    defer rig.queue.deinit();
    defer rig.kernels.deinit();
    const all_tiled = for (widths) |w| {
        if (w != 5 and w != 6 and w != 8) break false;
    } else true;
    try std.testing.expectEqual(all_tiled, rig.weights.tiled);

    var x: [most * width]u16 = undefined;
    for (&x) |*v| v.* = bf(rng.float(f32) * 2 - 1);
    var ids: [most * picks]u32 = undefined;
    for (0..most) |r| {
        var order: [count]u32 = undefined;
        for (&order, 0..) |*v, i| v.* = @intCast(i);
        rng.shuffle(u32, &order);
        @memcpy(ids[r * picks ..][0..picks], order[0..picks]);
    }
    const got = try rig.run(&own, &x, &ids, most);

    var clamped: usize = 0;
    var worst: f64 = 0;
    var size: f64 = 0;
    for (ids, 0..) |id, pair| {
        var row: [width]f64 = undefined;
        for (&row, x[pair / picks * width ..][0..width]) |*v, s| v.* = wide(s);
        var gate: [inner]f64 = undefined;
        var up: [inner]f64 = undefined;
        times(&row, plain[id][0], &gate);
        times(&row, plain[id][1], &up);
        for (&gate, up) |*g, u| {
            const cut = @min(round(g.*), limit);
            const held = std.math.clamp(round(u), -limit, limit);
            clamped += @intFromBool(cut != round(g.*) or held != round(u));
            g.* = round(round(cut * act_ref.sigmoid(cut)) * held);
        }
        var want: [width]f64 = undefined;
        times(&gate, plain[id][2], &want);
        for (want, got[pair * width ..][0..width]) |w, v| {
            try std.testing.expect(std.math.isFinite(v));
            worst = @max(worst, @abs(w - v));
            size = @max(size, @abs(w));
        }
    }
    try std.testing.expect(clamped > 100);
    // fp16 rotated inputs and bf16 activations leave about 2^-8 of the largest output
    if (worst > size / 128) {
        std.debug.print("worst {d} of {d}\n", .{ worst, size });
        return error.TooFar;
    }
    // alone, and beside others whose picks fall in the same tiles
    for ([_]usize{ 0, 7, 23, 24, most - 6 }) |r| for ([_]u32{ 1, 2, 6 }) |rows| {
        const few = try rig.run(&own, x[r * width ..][0 .. rows * width], ids[r * picks ..][0 .. rows * picks], rows);
        try std.testing.expectEqualSlices(u32, @ptrCast(got[r * picks * width ..][0 .. rows * picks * width]), @ptrCast(few));
    };
}

test "Hy4 EXL3 experts refuse an empty list and a pick count past the kernels' plan" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    var own: Buffers = .{ .a = std.testing.allocator, .d = device };
    defer own.clear();
    try std.testing.expectError(error.BadHy4ExpertShape, ours.Weights.upload(&own, &.{}));
    try std.testing.expectError(error.BadHy4ExpertRows, ours.Scratch.init(&own, 1, 33, width, inner));
}
