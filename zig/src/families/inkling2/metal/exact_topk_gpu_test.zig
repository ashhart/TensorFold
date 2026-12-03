//! Metal: core/exact_topk.metal's rows equal lanes.exact_topk's reference for f32 (Mini) and bf16 (Qwen) logits.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const sources = @import("kernel_sources");
const exact = lanes.exact_topk;

const rows = 32;
const vocab: u32 = 200_003; // not a multiple of the 1024 threads: every row has a tail

fn value(r: std.Random, row: usize, id: usize) u32 {
    const x: f32 = switch (row % 6) {
        0 => @as(f32, @floatFromInt(r.uintLessThan(u32, 9))) / 4.0 - 1.0, // few values: k-th ties
        1 => if (r.boolean()) 0.0 else -0.0, // both zeros
        2 => 1.0 + @as(f32, @floatFromInt(r.uintLessThan(u32, 4))) * std.math.floatEps(f32), // adjacent floats
        3 => (if (r.boolean()) @as(f32, 3.0e38) else -3.0e38) * r.float(f32), // extreme finite
        4 => r.floatNorm(f32) * 8.0,
        else => if (id == 100_001) switch (row % 4) { // one value the GPU must leave to the host
            0 => std.math.nan(f32),
            1 => std.math.inf(f32),
            2 => std.math.floatTrueMin(f32),
            else => -std.math.inf(f32),
        } else r.floatNorm(f32),
    };
    return @bitCast(x);
}

fn run(queue: mtl.Queue, pipe: mtl.Pipeline, logits: mtl.Buffer, rules: []const [2]u32, out: mtl.Buffer) !void {
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(pipe);
    e.setBuffer(logits, 0, 0);
    e.setBytes(std.mem.sliceAsBytes(rules), 1);
    e.setBuffer(out, 0, 2);
    e.setValue(vocab, 3);
    e.dispatchGroups(mtl.Size.of(rules.len, 1, 1), mtl.Size.of(exact.threads, 1, 1));
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("exact top-k: {s}", .{msg});
        return error.GpuFailed;
    }
}

test "exact top-k on the GPU: f32 and bf16 rows equal the reference over ties, zeros, extremes and flagged values" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const lib = try mtl.Library.fromSource(device, sources.core_exact_topk, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const f32_pipe = try mtl.Pipeline.init(device, lib, "tf_exact_topk_f32", false);
    defer f32_pipe.deinit();
    const bf16_pipe = try mtl.Pipeline.init(device, lib, "tf_exact_topk_bf16", false);
    defer bf16_pipe.deinit();
    const logits = try device.buffer(rows * vocab * 4, mtl.ResourceOptions.shared);
    defer logits.deinit();
    const words = try device.buffer(rows * vocab * 2, mtl.ResourceOptions.shared);
    defer words.deinit();
    const out = try device.buffer(rows * exact.row_bytes, mtl.ResourceOptions.shared);
    defer out.deinit();
    var prng = std.Random.DefaultPrng.init(0xe8ac7);
    const r = prng.random();
    const f = logits.slice(u32, rows * vocab);
    const w = words.slice(u16, rows * vocab);
    var rules: [rows][2]u32 = undefined;
    for (0..rows) |row| {
        for (0..vocab) |id| f[row * vocab + id] = value(r, row, id);
        for (0..vocab) |id| w[row * vocab + id] = @intCast(f[row * vocab + id] >> 16);
        const inv_t: f32 = 1.0 / (0.3 + @as(f32, @floatFromInt(row % 7)) * 0.2);
        const k: u32 = switch (row) { // the kernel's largest k and the one below it, then a spread
            0 => exact.max_k,
            1 => exact.max_k - 1,
            else => 1 + @as(u32, @intCast(row * 37 % exact.max_k)),
        };
        rules[row] = .{ k, @bitCast(inv_t) };
    }
    var ranked: usize = 0;
    var flagged: usize = 0;
    for ([_]bool{ true, false }) |is_f32| {
        try run(queue, if (is_f32) f32_pipe else bf16_pipe, if (is_f32) logits else words, &rules, out);
        const got = out.slice(u32, rows * exact.row_words);
        for (0..rows) |row| {
            var want: [exact.row_words]u32 = undefined;
            const inv_t: f32 = @bitCast(rules[row][1]);
            if (is_f32) {
                const values: []const f32 = @ptrCast(f[row * vocab ..][0..vocab]);
                exact.reference(f32, values, rules[row][0], inv_t, &want);
            } else exact.reference(u16, w[row * vocab ..][0..vocab], rules[row][0], 1.0, &want);
            const have = got[row * exact.row_words ..][0..exact.row_words];
            try std.testing.expectEqualSlices(u32, want[0 .. 2 + want[0]], have[0 .. 2 + want[0]]);
            if (want[1] == 0) ranked += 1 else flagged += 1;
        }
    }
    try std.testing.expect(ranked > 40 and flagged > 4);
}
