//! DeepSeek V4.1 Living Weights Metal GPU gate (#1569): hidden=5120 untaught 0-ULP, row invariance, restart.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const pkg = @import("dsv41_metal");

const testing = std.testing;
const shared = mtl.ResourceOptions.shared;
const pocket = pkg.pocket;

fn runGpu(
    device: mtl.Device,
    queue: mtl.Queue,
    p: *pocket.Pockets,
    layer: usize,
    x_bf16: []const u16,
    y_init: []const u16,
    scales: []const f32,
    rows: u32,
    out: []u16,
) !bool {
    const xb = try device.buffer(x_bf16.len * 2, shared);
    defer xb.deinit();
    @memcpy(xb.slice(u16, x_bf16.len), x_bf16);
    const yb = try device.buffer(y_init.len * 2, shared);
    defer yb.deinit();
    @memcpy(yb.slice(u16, y_init.len), y_init);
    const sb = try device.buffer(scales.len * 4, shared);
    defer sb.deinit();
    @memcpy(sb.slice(f32, scales.len), scales);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    const launched = try p.encodeAdd(e, layer, xb, yb, sb, rows);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.CommandBufferFailed;
    @memcpy(out, yb.slice(u16, out.len));
    return launched;
}

test "dsv41 metal pocket gpu: hidden=5120 untaught 0-ULP, trainer parity, row invariance, untaught mask & restart" {
    const a = testing.allocator;
    const io = testing.io;
    const hidden: usize = 5120;
    const used: usize = 8;
    const max_r: usize = 4;

    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var p = try pocket.Pockets.init(a, device, hidden, 40);
    defer p.deinit();

    var prng = std.Random.DefaultPrng.init(1569);
    const rng = prng.random();
    const x_bf16 = try a.alloc(u16, max_r * hidden);
    defer a.free(x_bf16);
    const y_base = try a.alloc(u16, max_r * hidden);
    defer a.free(y_base);
    for (x_bf16, y_base) |*xv, *yv| {
        xv.* = core.bf16_round.bits((rng.float(f32) - 0.5) * 0.5);
        yv.* = core.bf16_round.bits((rng.float(f32) - 0.5) * 0.5);
    }
    const scales = [max_r]f32{ 1.0, 0.0, 1.0, 1.0 };

    // 1. Untaught layer launches nothing and preserves s.sout 0-ULP.
    const y_untaught = try a.alloc(u16, max_r * hidden);
    defer a.free(y_untaught);
    try testing.expect(!try runGpu(device, queue, &p, 12, x_bf16, y_base, &scales, max_r, y_untaught));
    try testing.expectEqualSlices(u16, y_base, y_untaught);

    // 2. Teach layer 12 at full DeepSeek V4.1 hidden=5120 width.
    const gate = try a.alloc(f32, used * hidden);
    defer a.free(gate);
    const up = try a.alloc(f32, used * hidden);
    defer a.free(up);
    const down = try a.alloc(f32, used * hidden);
    defer a.free(down);
    for (gate, up, down) |*g, *u, *d| {
        g.* = (rng.float(f32) - 0.5) * 0.08;
        u.* = (rng.float(f32) - 0.5) * 0.08;
        d.* = (rng.float(f32) - 0.5) * 0.08;
    }
    try p.set(12, gate, up, down, used);

    const y_batch = try a.alloc(u16, max_r * hidden);
    defer a.free(y_batch);
    try testing.expect(try runGpu(device, queue, &p, 12, x_bf16, y_base, &scales, max_r, y_batch));

    const y_ref = try a.dupe(u16, y_base);
    defer a.free(y_ref);
    pocket.forwardRef(x_bf16, gate, up, down, &scales, y_ref, max_r, hidden, used);

    // Untaught row 1 is 0-ULP identical to y_base; taught rows match trainer forward reference.
    var changed: usize = 0;
    for (0..max_r) |r| {
        const sl = y_batch[r * hidden ..][0..hidden];
        const bs = y_base[r * hidden ..][0..hidden];
        const rf = y_ref[r * hidden ..][0..hidden];
        if (scales[r] == 0.0) {
            try testing.expectEqualSlices(u16, bs, sl);
        } else {
            for (sl, rf, bs) |gv, rv, bv| {
                if (gv != bv) changed += 1;
                const gf: f32 = @bitCast(@as(u32, gv) << 16);
                const rff: f32 = @bitCast(@as(u32, rv) << 16);
                try testing.expect(@abs(gf - rff) <= 2e-2 * (@abs(rff) + 1.0));
            }
        }
    }
    try testing.expect(changed > 0);

    // Row-by-row invariance: 1-row decode == 4-row verify window bit-for-bit on Metal GPU.
    const one_out = try a.alloc(u16, hidden);
    defer a.free(one_out);
    for (0..max_r) |r| {
        _ = try runGpu(device, queue, &p, 12, x_bf16[r * hidden ..][0..hidden], y_base[r * hidden ..][0..hidden], scales[r .. r + 1], 1, one_out);
        try testing.expectEqualSlices(u16, y_batch[r * hidden ..][0..hidden], one_out);
    }

    // 3. Exact pocket.safetensors save -> restart reload -> bit-identical Metal GPU output.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_path);

    var host_layers: [40]?pocket.LayerHost = @splat(null);
    host_layers[12] = .{ .gate = gate, .up = up, .down = down, .cap = used, .used = used };
    const nbytes = try pocket.saveShard(a, io, dir_path, &host_layers, hidden);
    try testing.expect(nbytes > 0);

    const reloaded = try pocket.loadShard(a, io, dir_path, 40, hidden);
    defer {
        for (reloaded) |slot| if (slot) |lh| lh.deinit(a);
        a.free(reloaded);
    }
    const rl = reloaded[12].?;
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(gate)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(rl.gate)));

    var p2 = try pocket.Pockets.init(a, device, hidden, 40);
    defer p2.deinit();
    try p2.set(12, rl.gate, rl.up, rl.down, rl.used);
    const y_reloaded = try a.alloc(u16, max_r * hidden);
    defer a.free(y_reloaded);
    _ = try runGpu(device, queue, &p2, 12, x_bf16, y_base, &scales, max_r, y_reloaded);
    try testing.expectEqualSlices(u16, y_batch, y_reloaded);
}
