//! Attention over listed keys on the tensor units against the row kernels' result.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const frags = @import("../../core/frags.zig");
const bf = @import("core").quant.convert.bf16;

const rows = 19;
const heads = 32;
const stride = 2048;
const slots = 6000;
const opts = mtl.ResourceOptions.shared;

fn value(w: u16) f32 {
    return @bitCast(@as(u32, w) << 16);
}

test "Hy4 lists: the tensor units' attention agrees with the row kernels, short and uneven lists too" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const d = mtl.Device.init() catch return error.SkipZigTest;
    defer d.deinit();
    if (!d.tensorUnits()) return error.SkipZigTest;
    const text = try frags.source(d, std.testing.allocator, sources.hy4_flash_mla_lists_nax);
    defer std.testing.allocator.free(text);
    var pipes: [3]mtl.Pipeline = undefined;
    for (&pipes, [_][]const u8{ sources.hy4_flash_mla_attention, sources.hy4_flash_mla_attention, text }, [_][:0]const u8{ "tf_hy4_attend_chunks", "tf_hy4_attend_merge", "tf_hy4_attend_lists_nax" }) |*p, src, name| {
        const lib = try mtl.Library.fromSource(d, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        p.* = try mtl.Pipeline.init(d, lib, name, false);
    }
    defer for (pipes) |p| p.deinit();
    const queue = try d.queue();
    defer queue.deinit();
    const query = try d.buffer(rows * heads * 576 * 2, opts);
    const cache = try d.buffer(slots * 576 * 2, opts);
    const list = try d.buffer(rows * stride * 4, opts);
    const counts = try d.buffer(rows * 4, opts);
    const sinks = try d.buffer(heads * 4, opts);
    const scratch = try d.buffer(4 * rows * heads * 514 * 4, opts);
    const out = [2]mtl.Buffer{ try d.buffer(rows * heads * 512 * 2, opts), try d.buffer(rows * heads * 512 * 2, opts) };
    defer for ([_]mtl.Buffer{ query, cache, list, counts, sinks, scratch, out[0], out[1] }) |b| b.deinit();
    var prng = std.Random.DefaultPrng.init(41);
    const rng = prng.random();
    for (query.slice(u16, rows * heads * 576)) |*v| v.* = bf(rng.floatNorm(f32));
    for (cache.slice(u16, slots * 576)) |*v| v.* = bf(rng.floatNorm(f32));
    for (sinks.slice(f32, heads)) |*v| v.* = rng.floatNorm(f32);
    for (counts.slice(u32, rows), 0..) |*c, r| {
        c.* = if (r < 5) ([_]u32{ 0, 1, 31, 33, 2047 })[r] else 1500 + rng.uintLessThan(u32, 549);
        for (list.slice(u32, rows * stride)[r * stride ..][0..stride]) |*s| s.* = rng.uintLessThan(u32, slots);
    }
    const scale: f32 = 0.06;
    const cb = queue.commandBuffer();
    const e = cb.compute(.concurrent);
    e.setPipeline(pipes[0]);
    for ([_]mtl.Buffer{ query, cache, list, counts, scratch }, 0..) |b, i| e.setBuffer(b, 0, i);
    e.setValue([4]u32{ rows, heads, stride, 4 }, 5);
    e.setValue(scale, 6);
    e.dispatchGroups(mtl.Size.of(heads / 4, 4, rows), mtl.Size.of(128, 1, 1));
    e.setPipeline(pipes[2]);
    for ([_]mtl.Buffer{ query, cache, list, counts, sinks, out[1] }, 0..) |b, i| e.setBuffer(b, 0, i);
    e.setValue(extern struct { r: u32, h: u32, k: u32, s: f32 }{ .r = rows, .h = heads, .k = stride, .s = scale }, 6);
    e.dispatchGroups(mtl.Size.of(heads / 16, rows, 1), mtl.Size.of(128, 1, 1));
    e.barrier();
    e.setPipeline(pipes[1]);
    for ([_]mtl.Buffer{ scratch, sinks, out[0] }, 0..) |b, i| e.setBuffer(b, 0, i);
    e.setValue([4]u32{ rows, heads, stride, 4 }, 3);
    e.dispatchGroups(mtl.Size.of(heads, rows, 1), mtl.Size.of(128, 1, 1));
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailure;
    var worst: f32 = 0;
    var size: f32 = 0;
    for (out[0].slice(u16, rows * heads * 512), out[1].slice(u16, rows * heads * 512)) |x, y| {
        try std.testing.expect(std.math.isFinite(value(y)));
        worst = @max(worst, @abs(value(x) - value(y)));
        size = @max(size, @abs(value(x)));
    }
    // the weights take bf16 on the tensor units: a part in 256 each, and they average out over a list
    if (worst > size / 128) {
        std.debug.print("worst {d} of {d}\n", .{ worst, size });
        return error.TooFar;
    }
}
