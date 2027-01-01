//! Dense EXL3 projections on the GPU against the format's float64 decode, and each row against its lone run.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const exl3 = @import("exl3_weights.zig");
const ours = @import("metal_exl3_linears.zig");
const nax = @import("../../core/exl3_nax.zig");
const Buffers = @import("metal_linears.zig").Buffers;
const experts_test = @import("metal_exl3_experts_test.zig");
const bf = core.quant.convert.bf16;

const k = 256;

fn wide(v: u16) f64 {
    return @as(f32, @bitCast(@as(u32, v) << 16));
}

const Rig = struct {
    queue: mtl.Queue,
    kernels: *const ours.Kernels,
    own: *Buffers,

    /// Every projection's rows for one input, in one call.
    fn run(r: Rig, ms: []const ours.Matrix, x: []const u16, rows: usize) ![2][]const u16 {
        const in = try r.own.upload(std.mem.sliceAsBytes(x));
        var outs: [2]ours.Out = undefined;
        for (ms, outs[0..ms.len]) |m, *o| o.* = .{ .w = m, .y = .{ .buffer = try r.own.alloc(rows * m.m.n * 2) } };
        const cb = r.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        errdefer e.end();
        try r.kernels.encode(e, .{ .buffer = in }, outs[0..ms.len], rows);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GpuFailure;
        var got: [2][]const u16 = undefined;
        for (ms, outs[0..ms.len], got[0..ms.len]) |m, o, *g| g.* = o.y.buffer.slice(u16, rows * m.m.n);
        return got;
    }
};

test "Hy4 EXL3 linears match the float64 decode, and a row is the same alone, in a reply or in a prompt" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    var own: Buffers = .{ .a = a, .d = device };
    defer own.clear();
    const queue = try device.queue();
    defer queue.deinit();
    // room for 128 rows of the widest call: 150 rows take two slices
    var kernels = try ours.Kernels.loadWith(device, 128 * (2 * k * 2 + (384 + 640) * 4));
    defer kernels.deinit();
    const rig: Rig = .{ .queue = queue, .kernels = &kernels, .own = &own };
    const most = 150;
    const x = try arena.allocator().alloc(u16, most * k);
    for (x) |*v| v.* = bf(rng.floatNorm(f32));
    for ([_][2]usize{ .{ 6, 8 }, .{ 8, 10 }, .{ 5, 12 } }) |halves| {
        const hosts = [2]exl3.Projection{ try experts_test.matrix(arena.allocator(), rng, k, 384, halves[0]), try experts_test.matrix(arena.allocator(), rng, k, 640, halves[1]) };
        const ms = [2]ours.Matrix{ try ours.Matrix.upload(&own, .{ .projection = hosts[0], .n = 384 }), try ours.Matrix.upload(&own, .{ .projection = hosts[1], .n = 576 }) };
        const all = try rig.run(&ms, x, most);
        for (hosts, all, ms) |host, got, m| {
            const w = try experts_test.decode(arena.allocator(), host);
            const n = m.m.n;
            for (0..most) |row| for (0..n) |c| {
                var sum: f64 = 0;
                var size: f64 = 0;
                for (0..k) |i| {
                    sum += wide(x[row * k + i]) * w[i * n + c];
                    size += @abs(wide(x[row * k + i]) * w[i * n + c]);
                }
                try std.testing.expectApproxEqAbs(sum, wide(got[row * n + c]), @abs(sum) / 128 + size * 2e-3);
            };
        }
        for ([_][2]usize{ .{ 0, 1 }, .{ 3, 5 }, .{ 8, 8 }, .{ 20, 17 }, .{ 60, 64 }, .{ 85, 65 } }) |part| {
            const some = try rig.run(&ms, x[part[0] * k ..][0 .. part[1] * k], part[1]);
            for (some, all, ms) |got, whole, m| try std.testing.expectEqualSlices(u16, whole[part[0] * m.m.n ..][0 .. part[1] * m.m.n], got);
        }
        // the trim keeps each row's first 576 columns
        const small = try own.alloc(most * 576 * 2);
        const from = try own.upload(std.mem.sliceAsBytes(all[1]));
        const cb = queue.commandBuffer();
        const e = cb.compute(.concurrent);
        kernels.trim(e, .{ .buffer = from }, .{ .buffer = small }, most, ms[1].n, 640);
        e.end();
        cb.commit();
        cb.wait();
        for (0..most) |row| try std.testing.expectEqualSlices(u16, all[1][row * 640 ..][0..576], small.slice(u16, most * 576)[row * 576 ..][0..576]);
    }
}

test "Hy4 EXL3 linears take the K order the GPU repack writes" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(11);
    var own: Buffers = .{ .a = a, .d = device };
    defer own.clear();
    const queue = try device.queue();
    defer queue.deinit();
    var units = try nax.Pipelines.load(device);
    defer units.deinit();
    const host = try experts_test.matrix(arena.allocator(), prng.random(), k, 384, 8);
    const m = try ours.Matrix.upload(&own, .{ .projection = host, .n = 384 });
    var stored = m.m;
    stored.trellis = .{ .buffer = try own.upload(host.parts.trellis.bytes) };
    const bytes = try nax.repackedBytes(k, 384, m.m.width);
    const want = try own.alloc(bytes);
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    try units.encodeRepack(e, stored, want, 0);
    e.end();
    cb.commit();
    cb.wait();
    try std.testing.expectEqualSlices(u8, want.slice(u8, bytes), m.m.trellis.buffer.slice(u8, bytes));
    try std.testing.expectError(error.BadHy4Trellis, ours.Matrix.upload(&own, .{ .projection = host, .n = 385 }));
}
