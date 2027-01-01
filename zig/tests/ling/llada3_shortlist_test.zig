//! Live Metal GPU adversarial full-vocab top-20 shortlist regression test for LLaDA3.
const std = @import("std");
const mtl = @import("metal");
const ling = @import("ling");

fn bf16FromF32(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const r = u + 0x7FFF + ((u >> 16) & 1);
    return @truncate(r >> 16);
}

fn bfToF64(u: u16) f64 {
    return @floatCast(@as(f32, @bitCast(@as(u32, u) << 16)));
}

fn refShortlistRow(row: []const u16, want_ids: *[20]u32, want_lp: *[20]f64) void {
    var top_v: [20]f64 = @splat(-std.math.inf(f64));
    var top_id: [20]u32 = @splat(0xFFFF_FFFF);
    var gmax: f64 = -std.math.inf(f64);
    for (row, 0..) |hv, idx| {
        const v = bfToF64(hv);
        const id: u32 = @intCast(idx);
        if (v > gmax) gmax = v;
        if (top_id[19] == 0xFFFF_FFFF or v > top_v[19] or (v == top_v[19] and id < top_id[19])) {
            var pos: usize = 19;
            while (pos > 0 and (top_id[pos - 1] == 0xFFFF_FFFF or v > top_v[pos - 1] or (v == top_v[pos - 1] and id < top_id[pos - 1]))) : (pos -= 1) {
                top_v[pos] = top_v[pos - 1];
                top_id[pos] = top_id[pos - 1];
            }
            top_v[pos] = v;
            top_id[pos] = id;
        }
    }
    var sum_e: f64 = 0;
    for (row) |hv| {
        const v = bfToF64(hv);
        if (std.math.isFinite(v)) sum_e += @exp(v - gmax);
    }
    const lse = gmax + @log(sum_e);
    for (0..20) |k| {
        want_ids[k] = top_id[k];
        want_lp[k] = top_v[k] - lse;
    }
}

fn checkVocab(device: mtl.Device, queue: mtl.Queue, k: *const ling.kernels.Kernels, vocab: u32, valid_v: u32, mask_tok: u32) !void {
    const rows: u32 = 4;
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const log_buf = try device.buffer(@as(usize, rows) * vocab * 2, opts);
    defer log_buf.deinit();
    const ids_buf = try device.buffer(@as(usize, rows) * 20 * 4, opts);
    defer ids_buf.deinit();
    const lp_buf = try device.buffer(@as(usize, rows) * 20 * 4, opts);
    defer lp_buf.deinit();
    const logits = log_buf.slice(u16, @as(usize, rows) * vocab);
    var rng = std.Random.DefaultPrng.init(0x11aDA3 ^ vocab);

    // Row 0: same-bucket stride-128 collision (IDs 0, 128, 256 -> logits 10, 9, 8; rest 0).
    @memset(logits[0..vocab], bf16FromF32(0.0));
    logits[0] = bf16FromF32(10.0);
    logits[128] = bf16FromF32(9.0);
    logits[256] = bf16FromF32(8.0);
    // Row 1: all 20 global top-20 tokens inside warp 0 (same lane when vocab >= 5120, else 4/lane).
    @memset(logits[vocab .. 2 * vocab], bf16FromF32(-1.0));
    for (0..20) |i| {
        const id: usize = if (vocab >= 5120) i * 256 else (i / 4) + (i % 4) * 256;
        logits[vocab + id] = bf16FromF32(6.0 + @as(f32, @floatFromInt(i)) * 0.5);
    }
    // Row 2: random full-vocab logits + cross-warp exact ties.
    for (logits[2 * vocab .. 3 * vocab]) |*v| v.* = bf16FromF32((rng.random().float(f32) * 2.0 - 1.0) * 6.0);
    for ([_]usize{ 3, 259, 32, 288, 64, 511 }) |tid| logits[2 * vocab + tid] = bf16FromF32(12.0);
    // Row 3: degenerate all -INFINITY row.
    @memset(logits[3 * vocab .. 4 * vocab], 0xFF80);
    for (0..3) |r| {
        logits[r * vocab + mask_tok] = bf16FromF32(40.0);
        for (valid_v..vocab) |j| logits[r * vocab + j] = bf16FromF32(35.0);
    }

    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        k.maskVocab(e, .{ .buf = log_buf }, rows, vocab, valid_v, mask_tok);
        try k.llada3Shortlist(e, .{ .buf = log_buf }, .{ .buf = ids_buf }, .{ .buf = lp_buf }, .{ .rows = rows, .vocab = vocab, .row_offset = 0 });
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GpuFailed;
    }

    const got_ids = ids_buf.slice(u32, @as(usize, rows) * 20);
    const got_lp = lp_buf.slice(f32, @as(usize, rows) * 20);
    for (0..rows) |r| {
        var want_ids: [20]u32 = undefined;
        var want_lp: [20]f64 = undefined;
        refShortlistRow(logits[r * vocab ..][0..vocab], &want_ids, &want_lp);
        try std.testing.expectEqualSlices(u32, &want_ids, got_ids[r * 20 ..][0..20]);
        if (r < 3) for (0..20) |j| {
            try std.testing.expect(@abs(@as(f64, got_lp[r * 20 + j]) - want_lp[j]) < 1e-3);
        };
    }
}

test "LLaDA3 Metal shortlist matches exact full-vocab top-20 on same-bucket adversarial rows" {
    const a = std.testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var k = try ling.kernels.Kernels.init(a, device, false);
    defer k.deinit();
    try checkVocab(device, queue, &k, 1024, 1019, 894);
    try checkVocab(device, queue, &k, 157184, 157179, 156894);
}
