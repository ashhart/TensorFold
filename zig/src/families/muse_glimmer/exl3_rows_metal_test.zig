//! Live Metal 4 check of #12100: a 5..8-stream EXL3 verify pass in 64-row launches gives each row its 1-row bits.
const std = @import("std");
const mtl = @import("metal");
const mg = @import("muse_glimmer");
const metallib_mod = @import("muse_glimmer_metallib");
const parity = @import("metal_parity_test.zig");

const H: u32 = 256;
const N: u32 = 128;

test "EXL3 rows of 1,2,4,5,6,8-stream verify passes (16-row windows) equal their 1-row dispatch bit for bit" {
    if (metallib_mod.bytes.len == 0) return error.SkipZigTest;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const q = dev.queue4() catch try dev.queue();
    defer q.deinit();
    var ex = try mg.exl3.Gpu.init(std.testing.allocator, dev);
    defer ex.deinit();
    var prng = std.Random.DefaultPrng.init(0x1210_0005);
    const rng = prng.random();
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const max_rows: u32 = 128;
    const x_buf = try dev.buffer(max_rows * H * 2, opts);
    defer x_buf.deinit();
    for (x_buf.slice(u16, max_rows * H)) |*v| v.* = parity.f32ToBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
    var m = try parity.fillRandomExl3Mat(dev, rng, H, N, 7, .mul1);
    defer {
        m.trellis.deinit();
        m.suh.deinit();
        m.svh.deinit();
    }
    var mats = [_]*mg.exl3_weights.Exl3Mat{&m.em};
    try ex.repackMatrices(dev, q, &mats);
    const y_one = try dev.buffer(max_rows * N * 4, opts);
    defer y_one.deinit();
    const y_pass = try dev.buffer(max_rows * N * 4, opts);
    defer y_pass.deinit();
    const a = mg.kernels.DenseArgs{ .K = H, .N = N, .rows = 1, .x_stride = H, .y_stride = N };
    for (0..max_rows) |r| {
        const c1 = q.commandBuffer();
        const e1 = c1.compute(.concurrent);
        ex.encodeExl3(e1, m.em, .{ .buf = x_buf, .off = r * H * 2 }, .{ .buf = y_one, .off = r * N * 4 }, true, a);
        e1.end();
        c1.commit();
        c1.wait();
        try std.testing.expect(c1.failure() == null);
    }
    for ([_]u32{ 1, 2, 4, 5, 6, 8 }) |streams| {
        const rows = streams * 16;
        const cap = mg.exl3_rows.piece(rows, mg.exl3_rows.exact(streams == 1, rows));
        const cmd = q.commandBuffer();
        const enc = cmd.compute(.concurrent);
        var pa = a;
        pa.rows = rows;
        ex.encodeExl3Rows(enc, m.em, .{ .buf = x_buf }, .{ .buf = y_pass }, true, pa, cap);
        enc.end();
        cmd.commit();
        cmd.wait();
        try std.testing.expect(cmd.failure() == null);
        try std.testing.expectEqualSlices(u32, y_one.slice(u32, rows * N), y_pass.slice(u32, rows * N));
    }
}
