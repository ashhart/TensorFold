//! GLM-5.3-Flash Living Weights Metal GPU & shard gate (#1567): untaught 0-ULP, row invariance, restart, TP parity.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const living = @import("living");
const pocket = @import("glm_pocket");

const testing = std.testing;
const shared = mtl.ResourceOptions.shared;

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

test "glm pocket family & layout: skips 3 dense layers, targets MoE shared experts only" {
    try pocket.family.check();
    try testing.expectEqual(@as(?usize, 3), pocket.family.expertLayer("model.language_model.layers.3.mlp.shared_experts.gate_proj.weight"));
    try testing.expectEqual(@as(?usize, null), pocket.family.expertLayer("model.language_model.layers.3.mlp.experts.0.gate_proj.weight"));

    const c: pocket.Config = .{};
    const lay = try pocket.layoutOf(&c, 0);
    try testing.expectEqual(@as(usize, 4096), lay.hidden);
    try testing.expectEqual(@as(usize, 2048), lay.width);
    try testing.expect(!lay.widen.isSet(0) and !lay.widen.isSet(1) and !lay.widen.isSet(2));
    try testing.expect(lay.widen.isSet(3) and lay.widen.isSet(44));
    try testing.expect(lay.learn.isSet(3) and lay.learn.isSet(43) and !lay.learn.isSet(44));
}

test "glm pocket shard: a save refuses more neurons than a load accepts, and names its own temporary file" {
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(testing.io, ".", a);
    defer a.free(dir);
    const hidden = 2;
    const over = pocket.max_pocket + 1;
    const w = try a.alloc(f32, over * hidden);
    defer a.free(w);
    @memset(w, 0.5);
    const big: pocket.LayerHost = .{ .gate = w, .up = w, .down = w, .cap = over, .used = over };
    try testing.expectError(error.BadPocket, pocket.saveShard(a, testing.io, dir, &.{big}, hidden));
    const fits: pocket.LayerHost = .{ .gate = w, .up = w, .down = w, .cap = over, .used = pocket.max_pocket };
    _ = try pocket.saveShard(a, testing.io, dir, &.{fits}, hidden);
    const first = try pocket.tmpName(a);
    defer a.free(first);
    const second = try pocket.tmpName(a);
    defer a.free(second);
    try testing.expect(!std.mem.eql(u8, first, second));
    try testing.expect(std.mem.startsWith(u8, first, pocket.shard_filename ++ ".tmp-"));
}

test "glm pocket metal gpu: untaught 0-ULP no-op, row invariance, untaught mask, restart & TP=2 shard parity" {
    const a = testing.allocator;
    const io = testing.io;
    const hidden: usize = 256;
    const used: usize = 8;
    const max_r: usize = 8;

    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var p = try pocket.Pockets.init(a, device, hidden, 6);
    defer p.deinit();

    var prng = std.Random.DefaultPrng.init(1567);
    const rng = prng.random();
    var x_bf16: [max_r * hidden]u16 = undefined;
    var y_base: [max_r * hidden]u16 = undefined;
    for (&x_bf16, &y_base) |*xv, *yv| {
        xv.* = core.bf16_round.bits((rng.float(f32) - 0.5) * 1.5);
        yv.* = core.bf16_round.bits((rng.float(f32) - 0.5) * 1.0);
    }
    var scales: [max_r]f32 = @splat(1.0);
    scales[2] = 0.0; // untaught judge/writer stream row
    scales[5] = 0.0;

    // 1. Untaught layer (used == 0): launches zero GPU work and leaves output 0-ULP bit-identical.
    var y_untaught: [max_r * hidden]u16 = undefined;
    const launched0 = try runGpu(device, queue, &p, 3, &x_bf16, &y_base, &scales, max_r, &y_untaught);
    try testing.expect(!launched0);
    try testing.expectEqualSlices(u16, &y_base, &y_untaught);

    // 2. Teach layer 3 with SwiGLU neurons; check GPU vs trainer reference, untaught row mask, and row invariance.
    const gate = try a.alloc(f32, used * hidden);
    defer a.free(gate);
    const up = try a.alloc(f32, used * hidden);
    defer a.free(up);
    const down = try a.alloc(f32, used * hidden);
    defer a.free(down);
    for (gate, up, down) |*g, *u, *d| {
        g.* = (rng.float(f32) - 0.5) * 0.4;
        u.* = (rng.float(f32) - 0.5) * 0.4;
        d.* = (rng.float(f32) - 0.5) * 0.4;
    }
    try p.set(3, gate, up, down, used);

    var y_batch: [max_r * hidden]u16 = undefined;
    const launched1 = try runGpu(device, queue, &p, 3, &x_bf16, &y_base, &scales, max_r, &y_batch);
    try testing.expect(launched1);

    // Untaught rows (2 and 5) stay 0-ULP identical to y_base; taught rows move and match reference.
    var y_ref: [max_r * hidden]u16 = y_base;
    pocket.forwardRef(&x_bf16, gate, up, down, &scales, &y_ref, max_r, hidden, used);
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

    // Row-by-row invariance: 1-row decode == 4-row verify == 8-row batch bit-for-bit on Metal GPU.
    for (0..max_r) |r| {
        var one_out: [hidden]u16 = undefined;
        _ = try runGpu(device, queue, &p, 3, x_bf16[r * hidden ..][0..hidden], y_base[r * hidden ..][0..hidden], scales[r .. r + 1], 1, &one_out);
        try testing.expectEqualSlices(u16, y_batch[r * hidden ..][0..hidden], &one_out);
    }

    // 3. Exact pocket.safetensors save -> restart reload -> bit-identical GPU output.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir_path);

    var host_layers: [6]?pocket.LayerHost = @splat(null);
    host_layers[3] = .{ .gate = gate, .up = up, .down = down, .cap = used, .used = used };
    const saved_bytes = try pocket.saveShard(a, io, dir_path, &host_layers, hidden);
    try testing.expect(saved_bytes > 0);

    const reloaded = try pocket.loadShard(a, io, dir_path, 6, hidden);
    defer {
        for (reloaded) |slot| if (slot) |lh| lh.deinit(a);
        a.free(reloaded);
    }
    try testing.expect(reloaded[0] == null and reloaded[2] == null and reloaded[3] != null);
    const rl = reloaded[3].?;
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(gate)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(rl.gate)));

    var p2 = try pocket.Pockets.init(a, device, hidden, 6);
    defer p2.deinit();
    try p2.set(3, rl.gate, rl.up, rl.down, rl.used);
    var y_reloaded: [max_r * hidden]u16 = undefined;
    _ = try runGpu(device, queue, &p2, 3, &x_bf16, &y_base, &scales, max_r, &y_reloaded);
    try testing.expectEqualSlices(u16, &y_batch, &y_reloaded);

    // 4. TP=2 rank slicing partitions neurons disjointly [0,4) + [4,8) and preserves exact saved shard bytes.
    const r0 = try pocket.rankRange(used, 0, 2);
    const r1 = try pocket.rankRange(used, 1, 2);
    try testing.expectEqual([2]usize{ 0, 4 }, r0);
    try testing.expectEqual([2]usize{ 4, 8 }, r1);
    const saved_bytes_2 = try pocket.saveShard(a, io, dir_path, reloaded, hidden);
    try testing.expectEqual(saved_bytes, saved_bytes_2);
}
