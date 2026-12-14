//! Qwen3.6-35B-A3B Living Weights gate (#1802): Metal GPU gated pocket + exact group-64 MoE FD backward check.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const living = @import("living");
const pocket = @import("qwen35_moe_pocket");

const testing = std.testing;
const shared = mtl.ResourceOptions.shared;

fn makePackedQ4(a: std.mem.Allocator, rows: usize, cols: usize, rng: std.Random) !struct {
    m: pocket.PackedQ4,
    w: []u32,
    s: []u16,
    b: []u16,
} {
    const w = try a.alloc(u32, rows * (cols / 8));
    errdefer a.free(w);
    const s = try a.alloc(u16, rows * (cols / pocket.group_size));
    errdefer a.free(s);
    const b = try a.alloc(u16, rows * (cols / pocket.group_size));
    errdefer a.free(b);
    for (w) |*x| x.* = rng.int(u32);
    for (s, b) |*sv, *bv| {
        sv.* = core.bf16_round.bits(0.015 + rng.float(f32) * 0.02);
        bv.* = core.bf16_round.bits(-0.12 - rng.float(f32) * 0.05);
    }
    return .{ .m = .{ .words = w, .scales = s, .biases = b, .rows = rows, .cols = cols }, .w = w, .s = s, .b = b };
}

fn runGpu(
    device: mtl.Device,
    queue: mtl.Queue,
    p: *pocket.Pockets,
    layer: usize,
    x_bf16: []const u16,
    y_init: []const u16,
    gate_logits: []const f32,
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
    const gb = try device.buffer(gate_logits.len * 4, shared);
    defer gb.deinit();
    @memcpy(gb.slice(f32, gate_logits.len), gate_logits);
    const sb = try device.buffer(scales.len * 4, shared);
    defer sb.deinit();
    @memcpy(sb.slice(f32, scales.len), scales);

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    const launched = try p.encodeAdd(e, layer, xb, yb, gb, sb, rows);
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.CommandBufferFailed;
    @memcpy(out, yb.slice(u16, out.len));
    return launched;
}

test "qwen3_5_moe pocket metal gpu: gated shared-expert untaught 0-ULP, gate scaling, and row invariance" {
    try pocket.family.check();
    try testing.expect(pocket.family.neuron.gated);
    try testing.expectEqual(@as(?usize, 5), pocket.family.expertLayer("language_model.model.layers.5.mlp.shared_expert.gate_proj.weight"));
    try testing.expectEqual(@as(?usize, null), pocket.family.expertLayer("language_model.model.layers.5.mlp.shared_expert_gate.weight"));
    const lay = try pocket.layout(2048, 40, 512, 0);
    try testing.expect(lay.widen.isSet(0) and lay.widen.isSet(39) and lay.learn.isSet(38) and !lay.learn.isSet(39));

    const a = testing.allocator;
    const hidden: usize = 256;
    const used: usize = 8;
    const max_r: usize = 6;

    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    var p = try pocket.Pockets.init(a, device, hidden, 8);
    defer p.deinit();

    var prng = std.Random.DefaultPrng.init(1802);
    const rng = prng.random();
    var x_bf16: [max_r * hidden]u16 = undefined;
    var y_base: [max_r * hidden]u16 = undefined;
    for (&x_bf16, &y_base) |*xv, *yv| {
        xv.* = core.bf16_round.bits((rng.float(f32) - 0.5) * 1.5);
        yv.* = core.bf16_round.bits((rng.float(f32) - 0.5) * 1.0);
    }
    const gate_logits = [max_r]f32{ -1.2, 0.0, 1.5, -0.4, 2.2, 0.7 };
    const scales = [max_r]f32{ 1.0, 0.0, 1.0, 1.0, 1.0, 0.0 };

    // Untaught layer launches zero work and leaves output 0-ULP bit-identical.
    var y_untaught: [max_r * hidden]u16 = undefined;
    try testing.expect(!try runGpu(device, queue, &p, 4, &x_bf16, &y_base, &gate_logits, &scales, max_r, &y_untaught));
    try testing.expectEqualSlices(u16, &y_base, &y_untaught);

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
    try p.set(4, gate, up, down, used);

    var y_batch: [max_r * hidden]u16 = undefined;
    try testing.expect(try runGpu(device, queue, &p, 4, &x_bf16, &y_base, &gate_logits, &scales, max_r, &y_batch));

    var y_ref: [max_r * hidden]u16 = y_base;
    pocket.forwardPocketRef(&x_bf16, gate, up, down, &gate_logits, &scales, &y_ref, max_r, hidden, used);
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

    // Row-by-row invariance: 1-row decode == 6-row window bit-for-bit on Metal GPU.
    for (0..max_r) |r| {
        var one_out: [hidden]u16 = undefined;
        _ = try runGpu(device, queue, &p, 4, x_bf16[r * hidden ..][0..hidden], y_base[r * hidden ..][0..hidden], gate_logits[r .. r + 1], scales[r .. r + 1], 1, &one_out);
        try testing.expectEqualSlices(u16, y_batch[r * hidden ..][0..hidden], &one_out);
    }
}

test "qwen3_5_moe group-64 packed backward: central FD directional check passes; missing gate Jacobians fail red" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const hidden: usize = 64;
    const inter: usize = 64;
    const experts: usize = 8;
    const topk: usize = 4;
    var prng = std.Random.DefaultPrng.init(180201);
    const rng = prng.random();

    const router = try a.alloc(f64, experts * hidden);
    for (router) |*v| v.* = (rng.float(f64) - 0.5) * 1.4;
    const sg_w = try a.alloc(f64, hidden);
    for (sg_w) |*v| v.* = (rng.float(f64) - 0.5) * 1.4;

    const rg = try a.alloc(pocket.PackedQ4, experts);
    const ru = try a.alloc(pocket.PackedQ4, experts);
    const rd = try a.alloc(pocket.PackedQ4, experts);
    for (0..experts) |e| {
        rg[e] = (try makePackedQ4(a, inter, hidden, rng)).m;
        ru[e] = (try makePackedQ4(a, inter, hidden, rng)).m;
        rd[e] = (try makePackedQ4(a, hidden, inter, rng)).m;
    }
    const layer: pocket.MoeLayer = .{
        .hidden = hidden,
        .inter = inter,
        .experts = experts,
        .topk = topk,
        .router = router,
        .shared_gate_w = sg_w,
        .shared_gate = (try makePackedQ4(a, inter, hidden, rng)).m,
        .shared_up = (try makePackedQ4(a, inter, hidden, rng)).m,
        .shared_down = (try makePackedQ4(a, hidden, inter, rng)).m,
        .routed_gate = rg,
        .routed_up = ru,
        .routed_down = rd,
    };

    var x: [hidden]f64 = undefined;
    var dy: [hidden]f64 = undefined;
    var dir: [hidden]f64 = undefined;
    for (&x, &dy, &dir) |*xv, *dv, *uv| {
        xv.* = (rng.float(f64) - 0.5) * 1.2;
        dv.* = (rng.float(f64) - 0.5) * 1.2;
        uv.* = (rng.float(f64) - 0.5) * 1.0;
    }

    // Central finite difference of L(x) = dy . moeForwardExact(x) along `dir`.
    const eps: f64 = 1e-6;
    var xp: [hidden]f64 = undefined;
    var xm: [hidden]f64 = undefined;
    for (0..hidden) |i| {
        xp[i] = x[i] + eps * dir[i];
        xm[i] = x[i] - eps * dir[i];
    }
    var yp: [hidden]f64 = undefined;
    var ym: [hidden]f64 = undefined;
    try pocket.moeForwardExact(a, layer, &xp, &yp);
    try pocket.moeForwardExact(a, layer, &xm, &ym);
    var fd: f64 = 0.0;
    for (0..hidden) |i| fd += dy[i] * (yp[i] - ym[i]) / (2.0 * eps);

    // Complete exact backward (packed group-64 experts + router gate + shared-expert gate) matches FD < 1e-6.
    var dx_exact: [hidden]f64 = undefined;
    try pocket.moeBackwardExact(a, layer, &x, &dy, &dx_exact, .{});
    var an_exact: f64 = 0.0;
    for (0..hidden) |i| an_exact += dx_exact[i] * dir[i];
    const rel_exact = @abs(an_exact - fd) / @max(@abs(fd), 1e-9);
    try testing.expect(rel_exact < 1e-6);

    // Planted red control: omitting router + shared-expert gate Jacobians produces large directional error!
    var dx_missing: [hidden]f64 = undefined;
    try pocket.moeBackwardExact(a, layer, &x, &dy, &dx_missing, .{ .include_router_gate = false, .include_shared_gate = false });
    var an_missing: f64 = 0.0;
    for (0..hidden) |i| an_missing += dx_missing[i] * dir[i];
    const rel_missing = @abs(an_missing - fd) / @max(@abs(fd), 1e-9);
    try testing.expect(rel_missing > 0.15);
}
