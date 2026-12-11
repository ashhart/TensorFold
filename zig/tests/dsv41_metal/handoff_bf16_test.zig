//! Exact 256-byte BF16 index keys on Metal: compress copy, index scoring, and exact-key Slot layers.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");
const ref = @import("ref.zig");

const testing = std.testing;
const cp = pkg.pipelines.compress;
const ix = pkg.pipelines.index;

fn scoreHostF64(q: []const u8, qs: []const u8, w: []const u16, ik: []const u16, row: usize, key: usize, w_scale: f64) f64 {
    var sum: f64 = 0;
    for (0..ix.heads) |h| {
        const qbase = row * (ix.heads * ix.dim) + h * ix.dim;
        var dot: f64 = 0;
        for (0..ix.dim) |d| {
            const qi = qbase + d;
            const nib: u8 = @intCast((q[qi / 2] >> @intCast(4 * (qi & 1))) & 0xf);
            const qv = @as(f64, ref.e2m1(nib)) * @as(f64, ref.e8m0(qs[qi / 32]));
            const kv_f64: f64 = @floatCast(ref.bf(ik[key * ix.dim + d]));
            dot += qv * kv_f64;
        }
        if (dot > 0) sum += dot * @as(f64, @floatCast(ref.bf(w[row * ix.heads + h]))) * w_scale;
    }
    return sum;
}

test "dsv41 metal compress copyBf16 and copyBf16Segs preserve off-E2M1 BF16 rows and skip dest < 0" {
    const dev = mtl.Device.init() catch |err| switch (err) {
        error.NoDevice => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    const queue = try pkg.boot.openQueue(dev, false);
    defer queue.deinit();
    var exact = try pkg.kv.Slot.initExactKeys(testing.allocator, dev, &fixture.config(), 8);
    defer exact.deinit();
    const p = exact.exactKeys().?;

    const rows: u32 = 4;
    const dim: u32 = ix.dim;
    const opts = mtl.ResourceOptions.shared;
    const x_buf = try dev.buffer(rows * dim * 2, opts);
    defer x_buf.deinit();
    const y_single = try dev.buffer(4 * dim * 2, opts);
    defer y_single.deinit();
    const y0_buf = try dev.buffer(4 * dim * 2, opts);
    defer y0_buf.deinit();
    const y1_buf = try dev.buffer(4 * dim * 2, opts);
    defer y1_buf.deinit();
    const d_buf = try dev.buffer(rows * 4, opts);
    defer d_buf.deinit();
    const seg_buf = try dev.buffer(2 * @sizeOf(pkg.segs.Seg), opts);
    defer seg_buf.deinit();
    const rs_buf = try dev.buffer(rows * 4, opts);
    defer rs_buf.deinit();

    const xs = x_buf.slice(u16, rows * dim);
    var prng = std.Random.DefaultPrng.init(11);
    const rng = prng.random();
    const off_grid = [_]f32{ 1.25, -1.25, 0.330078125, -0.875, 0.001953125, 2.75 };
    for (xs, 0..) |*v, i| v.* = if (i < off_grid.len) ref.toBf(off_grid[i]) else ref.toBf((rng.float(f32) * 2 - 1) * 3);
    @memset(y_single.slice(u16, 4 * dim), 0xaaaa);
    @memset(y0_buf.slice(u16, 4 * dim), 0xaaaa);
    @memset(y1_buf.slice(u16, 4 * dim), 0xaaaa);

    const dest = d_buf.slice(i32, rows);
    @memcpy(dest, &[_]i32{ 2, -1, 1, 0 });
    const pass = fixture.Pass.begin(queue);
    cp.copyBf16(p, pass.e, .{ .buf = x_buf }, .{ .buf = y_single }, .{ .buf = d_buf }, rows, dim);
    const seg_ptr = seg_buf.slice(pkg.segs.Seg, 2);
    seg_ptr[0] = .{ .window = y0_buf.gpuAddress(), .keys = y0_buf.gpuAddress(), .base = 0, .rows = 2 };
    seg_ptr[1] = .{ .window = y1_buf.gpuAddress(), .keys = y1_buf.gpuAddress(), .base = 2, .rows = 2 };
    @memcpy(rs_buf.slice(i32, rows), &[_]i32{ 0, 0, 1, 1 });
    const use = mtl.ResourceUsage.read | mtl.ResourceUsage.write;
    pass.e.useResources(&.{ y0_buf.id, y1_buf.id }, use);
    cp.copyBf16Segs(p, pass.e, .{ .buf = x_buf }, .{ .buf = d_buf }, .{ .buf = seg_buf }, .{ .buf = rs_buf }, rows, dim);
    try pass.finish();

    const ys = y_single.slice(u16, 4 * dim);
    try testing.expectEqualSlices(u16, xs[0..dim], ys[2 * dim ..][0..dim]);
    try testing.expectEqualSlices(u16, xs[2 * dim ..][0..dim], ys[1 * dim ..][0..dim]);
    try testing.expectEqualSlices(u16, xs[3 * dim ..][0..dim], ys[0 * dim ..][0..dim]);
    const y0 = y0_buf.slice(u16, 4 * dim);
    const y1 = y1_buf.slice(u16, 4 * dim);
    try testing.expectEqualSlices(u16, xs[0..dim], y0[2 * dim ..][0..dim]);
    for (y0[0..dim]) |v| try testing.expectEqual(@as(u16, 0xaaaa), v);
    try testing.expectEqualSlices(u16, xs[2 * dim ..][0..dim], y1[1 * dim ..][0..dim]);
    try testing.expectEqualSlices(u16, xs[3 * dim ..][0..dim], y1[0 * dim ..][0..dim]);
}

test "dsv41 metal index dec_bf16 and dec_segs_bf16 match float64 reference on off-E2M1 CUDA BF16 keys" {
    const dev = mtl.Device.init() catch |err| switch (err) {
        error.NoDevice => return error.SkipZigTest,
        else => return err,
    };
    defer dev.deinit();
    const queue = try pkg.boot.openQueue(dev, false);
    defer queue.deinit();
    var p = try ix.Pipelines.load(dev);
    var exact = try pkg.kv.Slot.initExactKeys(testing.allocator, dev, &fixture.config(), 8);
    defer exact.deinit();
    defer p.deinit();

    const rows: u32 = 3;
    const keys: u32 = 8;
    const opts = mtl.ResourceOptions.shared;
    const q_buf = try dev.buffer(rows * ix.heads * ix.dim / 2, opts);
    defer q_buf.deinit();
    const qs_buf = try dev.buffer(rows * ix.heads * ix.dim / 32, opts);
    defer qs_buf.deinit();
    const w_buf = try dev.buffer(rows * ix.heads * 2, opts);
    defer w_buf.deinit();
    const ik0_buf = try dev.buffer(keys * 256, opts);
    defer ik0_buf.deinit();
    const ik1_buf = try dev.buffer(keys * 256, opts);
    defer ik1_buf.deinit();
    const s_enc = try dev.buffer(rows * keys * 4, opts);
    defer s_enc.deinit();
    const s_dec = try dev.buffer(rows * keys * 4, opts);
    defer s_dec.deinit();
    const s_segs = try dev.buffer(rows * keys * 4, opts);
    defer s_segs.deinit();
    const seg_buf = try dev.buffer(2 * @sizeOf(pkg.segs.Seg), opts);
    defer seg_buf.deinit();
    const rs_buf = try dev.buffer(rows * 4, opts);
    defer rs_buf.deinit();

    var prng = std.Random.DefaultPrng.init(29);
    const rng = prng.random();
    const q = q_buf.slice(u8, rows * ix.heads * ix.dim / 2);
    const qs = qs_buf.slice(u8, rows * ix.heads * ix.dim / 32);
    rng.bytes(q);
    for (qs) |*s| s.* = 125 + rng.uintLessThan(u8, 4);
    for (w_buf.slice(u16, rows * ix.heads)) |*wv| wv.* = ref.toBf((rng.float(f32) * 2 - 1) * 1.5);
    const ik0 = ik0_buf.slice(u16, keys * ix.dim);
    const ik1 = ik1_buf.slice(u16, keys * ix.dim);
    for (ik0, 0..) |*kv_v, i| kv_v.* = if (i == 0) ref.toBf(1.25) else ref.toBf((rng.float(f32) * 2 - 1) * 2.0);
    for (ik1, 0..) |*kv_v, i| kv_v.* = if (i == 0) ref.toBf(1.125) else ref.toBf((rng.float(f32) * 2 - 1) * 2.0);

    const w = w_buf.slice(u16, rows * ix.heads);
    const call: ix.Call = .{ .rows = rows, .keys = keys, .start = 6, .ratio = 1, .ik_stride = 256, .exact = exact.exactKeys() };
    const segs = seg_buf.slice(pkg.segs.Seg, 2);
    segs[0] = .{ .window = ik0_buf.gpuAddress(), .ikeys = ik0_buf.gpuAddress(), .base = 0, .rows = 2, .nkeys = keys, .start = 6 };
    segs[1] = .{ .window = ik1_buf.gpuAddress(), .ikeys = ik1_buf.gpuAddress(), .base = 2, .rows = 1, .nkeys = 6, .start = 6 };
    @memcpy(rs_buf.slice(i32, rows), &[_]i32{ 0, 0, 1 });

    const pass = fixture.Pass.begin(queue);
    try ix.encode(&p, pass.e, .{ .buf = q_buf }, .{ .buf = qs_buf }, .{ .buf = w_buf }, .{ .buf = ik0_buf }, .{ .buf = s_enc }, .{ .buf = s_enc }, call);
    try ix.encodeDecode(&p, pass.e, .{ .buf = q_buf }, .{ .buf = qs_buf }, .{ .buf = w_buf }, .{ .buf = ik0_buf }, .{ .buf = s_dec }, .{ .buf = s_dec }, call);
    pass.e.useResources(&.{ ik0_buf.id, ik1_buf.id }, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
    try ix.encodeDecodeSegs(&p, pass.e, .{ .buf = q_buf }, .{ .buf = qs_buf }, .{ .buf = w_buf }, .{ .buf = s_segs }, .{ .buf = s_segs }, .{ .buf = seg_buf }, .{ .buf = rs_buf }, keys, call);
    try pass.finish();

    const out_enc = s_enc.slice(f32, rows * keys);
    const out_dec = s_dec.slice(f32, rows * keys);
    const out_segs = s_segs.slice(f32, rows * keys);
    try testing.expectEqualSlices(f32, out_enc, out_dec);
    for (0..2) |r| for (0..keys) |k| {
        const idx = r * keys + k;
        if (k < 6 + r) {
            const want = scoreHostF64(q, qs, w, ik0, r, k, call.w_scale);
            try testing.expect(@abs(@as(f64, out_enc[idx]) - want) <= 2e-4);
            try testing.expectEqual(out_enc[idx], out_segs[idx]);
        } else {
            try testing.expect(out_enc[idx] == -std.math.inf(f32));
        }
    };
    for (0..6) |k| {
        const want = scoreHostF64(q, qs, w, ik1, 2, k, call.w_scale);
        try testing.expect(@abs(@as(f64, out_segs[2 * keys + k]) - want) <= 2e-4);
    }

    // Plant an off-grid change (1.25 -> 1.125) and verify GPU scores move.
    ik0[0] = ref.toBf(1.125);
    const before = out_dec[0];
    const pass2 = fixture.Pass.begin(queue);
    try ix.encodeDecode(&p, pass2.e, .{ .buf = q_buf }, .{ .buf = qs_buf }, .{ .buf = w_buf }, .{ .buf = ik0_buf }, .{ .buf = s_dec }, .{ .buf = s_dec }, call);
    try pass2.finish();
    try testing.expect(out_dec[0] != before);
}

test "dsv41 metal Slot.initExactKeys runs layer.encode cleanly and matches between single and segs paths" {
    const a = testing.allocator;
    const r = try fixture.Rig.init(a, testing.io, 256, 77);
    defer r.deinit();

    var exact0 = try pkg.kv.Slot.initExactKeys(a, r.device, &r.c, 256);
    defer exact0.deinit();
    var exact1 = try pkg.kv.Slot.initExactKeys(a, r.device, &r.c, 256);
    defer exact1.deinit();
    try testing.expectEqual(@as(u32, 256), exact0.regions[1].key_bytes);
    try testing.expectEqual(@as(usize, pkg.kv.poolRows(&r.c, 1, 256)) * 256, exact0.regions[1].keys.?.length());

    const p0: u32 = 140;
    fixture.fillPast(&r.c, &exact0, p0, 17);
    for (exact0.regions, 0..) |reg, l| if (r.c.isKvSource(@intCast(l))) {
        const n = p0 / r.c.compressRatio(@intCast(l));
        const kb = reg.keys.?.slice(u16, n * r.c.index_dim);
        for (kb, 0..) |*v, i| v.* = if (i % 7 == 0) ref.toBf(1.25) else ref.toBf(-0.625);
    };
    const cb_copy = r.queue.commandBuffer();
    exact1.copyFrom(cb_copy, &exact0);
    cb_copy.commit();
    cb_copy.wait();
    fixture.fillInput(r, 2, 91);
    const in_x = r.io[0].slice(u16, 2 * 4 * r.c.hidden);
    @memcpy(in_x[4 * r.c.hidden ..][0 .. 4 * r.c.hidden], in_x[0 .. 4 * r.c.hidden]);
    const in_p = r.io[2].slice(f32, 2 * 4);
    @memcpy(in_p[4..][0..4], in_p[0..4]);

    const w = &r.layers[1];
    try r.s.writeRows(&r.c, p0, 1);
    var single_ctx = r.ctx(&exact0, p0, 1);
    const pass0 = fixture.Pass.begin(r.queue);
    try pkg.layer.encode(&single_ctx, pass0.e, w, .{ .x = r.streams()[0], .pre = r.pres()[0], .x_out = r.streams()[1], .pre_out = r.pres()[1] });
    try pass0.finish();
    const single_out = try a.dupe(u16, r.io[1].slice(u16, 4 * r.c.hidden));
    defer a.free(single_out);

    // Run two exact slots through segs dispatch; reset exact0 first so key writes match single-slot state.
    const cb_reset = r.queue.commandBuffer();
    exact0.copyFrom(cb_reset, &exact1);
    cb_reset.commit();
    cb_reset.wait();
    var spans = [2]pkg.scratch.Span{ .{ .p0 = p0, .n = 1 }, .{ .p0 = p0, .n = 1 } };
    try r.s.writeSpans(&r.c, &spans);
    var segs = [2]pkg.ctx.Seg{
        .{ .slot = &exact0, .p0 = p0, .r0 = 0, .n = 1 },
        .{ .slot = &exact1, .p0 = p0, .r0 = 1, .n = 1 },
    };
    var seg_ctx = r.ctx(&exact0, p0, 2);
    seg_ctx.segs = &segs;
    const pass1 = fixture.Pass.begin(r.queue);
    pkg.segs.declare(&seg_ctx, pass1.e);
    try pkg.layer.encode(&seg_ctx, pass1.e, w, .{ .x = r.streams()[0], .pre = r.pres()[0], .x_out = r.streams()[1], .pre_out = r.pres()[1] });
    try pass1.finish();
    const multi_out = r.io[1].slice(u16, 2 * 4 * r.c.hidden);
    try testing.expectEqualSlices(u16, single_out, multi_out[0 .. 4 * r.c.hidden]);
    try testing.expectEqualSlices(u16, single_out, multi_out[4 * r.c.hidden ..][0 .. 4 * r.c.hidden]);
}
