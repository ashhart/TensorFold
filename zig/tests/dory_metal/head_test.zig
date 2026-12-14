//! Block-FP8 LM head 4-band and fused NAX head parity tests.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const bfr = tf.bf16_round;
const testing = std.testing;
const h = @import("helpers.zig");
const fx = @import("exl3_fixtures.zig");
const dh256Config = h.dh256Config;
const argmaxF32 = h.argmaxF32;
const writeExl3Fp8Option3aCheckpoint = fx.writeExl3Fp8Option3aCheckpoint;

test "Dory Metal Block-FP8 lm_head 4-band (r8/r16/r32 + r64_argmax) 0-ULP parity across m=1..64" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c = dh256Config(1);
    c.quant = .exl3;

    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed + 99);
    defer rw.deinit();

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeExl3Fp8Option3aCheckpoint(arena.allocator(), io, tmp.dir, c, &rw);
    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const dir_path = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });

    const m = try dory.Model.load(gpa, io, dir_path, 1);
    defer m.deinit();
    try testing.expect(m.weights.head == .fp8);

    const max_rows: usize = 64;
    const in_buf = try m.device.buffer(max_rows * c.hidden * 2, mtl.ResourceOptions.shared);
    defer in_buf.deinit();
    const out64_raw = try m.device.buffer(max_rows * c.vocab * 2, mtl.ResourceOptions.shared);
    defer out64_raw.deinit();
    const out64_f32 = try m.device.buffer(max_rows * c.vocab * 4, mtl.ResourceOptions.shared);
    defer out64_f32.deinit();
    const out_sub_raw = try m.device.buffer(max_rows * c.vocab * 2, mtl.ResourceOptions.shared);
    defer out_sub_raw.deinit();

    var prng = std.Random.DefaultPrng.init(0xf0801234);
    const rng = prng.random();
    const in_u16 = in_buf.slice(u16, max_rows * c.hidden);
    for (in_u16) |*v| v.* = bfr.bits(@floatCast((rng.float(f64) - 0.5) * 0.4));

    // Run m=64 raw BF16 (headProj) and m=64 scaled FP32 (fused r64 NAX / m3_r32 + scale) separately.
    {
        const cb = m.queue.commandBuffer();
        const e = cb.compute(.serial);
        try dory.run.encodeHeadLogits(e, m, dory.run.b(in_buf), dory.run.b(out64_raw), null, null, max_rows, false, null, null);
        try dory.run.encodeHeadLogits(e, m, dory.run.b(in_buf), dory.run.b(out_sub_raw), dory.run.b(out64_f32), null, max_rows, false, null, null);
        e.end();
        cb.commit();
        cb.wait();
        try testing.expect(cb.failure() == null);
    }

    // Verify BF16 accuracy vs FP64 exact on all 64 rows (at most 1-ULP FP32/FP64 tie boundary)
    const raw64 = out64_raw.slice(u16, max_rows * c.vocab);
    var ulp_diffs: usize = 0;
    var fp8_max_abs: f64 = 0;
    for (0..max_rows) |r| {
        for (0..c.vocab) |v| {
            var acc: f64 = 0;
            for (0..c.hidden) |k| {
                acc += bfr.value(in_u16[r * c.hidden + k]) * rw.head[v * c.hidden + k];
            }
            const want_u16 = bfr.bits(@floatCast(acc));
            const got_u16 = raw64[r * c.vocab + v];
            if (got_u16 != want_u16) ulp_diffs += 1;
            const diff = @abs(bfr.value(want_u16) - bfr.value(got_u16));
            if (diff > fp8_max_abs) fp8_max_abs = diff;
        }
    }
    try testing.expect(ulp_diffs <= 4);
    try testing.expect(fp8_max_abs <= 5e-4);

    // Verify literal 0-ULP identity between m=64 (r32) and m=1, 8, 12, 15, 16, 40 (r8, r16, r32)
    for ([_]usize{ 1, 8, 12, 15, 16, 40 }) |nr| {
        const cb = m.queue.commandBuffer();
        const e = cb.compute(.serial);
        try dory.run.encodeHeadLogits(e, m, dory.run.b(in_buf), dory.run.b(out_sub_raw), null, null, nr, false, null, null);
        e.end();
        cb.commit();
        cb.wait();
        try testing.expect(cb.failure() == null);
        const got = out_sub_raw.slice(u16, nr * c.vocab);
        try testing.expectEqualSlices(u16, raw64[0 .. nr * c.vocab], got);
    }

    // Verify fused Block-FP8 skip_logits + argmax_dst across m=1, 8, 12, 15, 16, 30, 32, 40, 60, 64.
    {
        const f32_all = out64_f32.slice(f32, max_rows * c.vocab);
        const am_buf = try m.device.buffer(max_rows * 4, mtl.ResourceOptions.shared);
        defer am_buf.deinit();
        for ([_]usize{ 1, 8, 12, 15, 16, 30, 32, 40, 60, 64 }) |nr| {
            const cb = m.queue.commandBuffer();
            const e = cb.compute(.serial);
            try dory.run.encodeHeadLogits(e, m, dory.run.b(in_buf), dory.run.b(out_sub_raw), null, dory.run.b(am_buf), nr, false, null, null);
            e.end();
            cb.commit();
            cb.wait();
            try testing.expect(cb.failure() == null);
            const got_ids = am_buf.slice(u32, nr);
            for (0..nr) |r| {
                const want_id = argmaxF32(f32_all[r * c.vocab ..][0..c.vocab]);
                try testing.expectEqual(want_id, got_ids[r]);
            }
        }
    }
    std.debug.print("[dory-metal Block-FP8 4-band r8/r16/r32 + fused m1/r16/r32/r64 argmax] fp64_ulp_diffs={d}/{d} max_abs={e:.3}, 0-ULP exact m=1..64\n", .{ ulp_diffs, max_rows * c.vocab, fp8_max_abs });
}

test "Dory Metal fused FP8 NAX head r8/r16/r32 + reduce_argmax 0-ULP parity and batch invariance" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c_base = dh256Config(2);
    c_base.quant = .exl3;
    var rw = try dory.ref.random(gpa, c_base, dory.ref_fixture.seed + 211);
    defer rw.deinit();

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var tmp_m = testing.tmpDir(.{});
    defer tmp_m.cleanup();
    try writeExl3Fp8Option3aCheckpoint(arena.allocator(), io, tmp_m.dir, c_base, &rw);
    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const model_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_m.sub_path });

    const m = try dory.Model.load(gpa, io, model_dir, 2);
    defer m.deinit();
    try testing.expect(m.weights.head == .fp8);

    const rows_max: usize = 64;
    const d = m.config.hidden;
    const v = m.config.vocab;
    const h_buf = try m.device.buffer(rows_max * d * 2, mtl.ResourceOptions.shared);
    defer h_buf.deinit();
    const h_slice = h_buf.slice(u16, rows_max * d);
    for (0..rows_max) |r| {
        const src_row = r % rw.embed.len / d;
        for (0..d) |j| {
            const val: f32 = @floatCast(rw.embed[((r * 7 + src_row) % v) * d + j]);
            h_slice[r * d + j] = bfr.bits(val);
        }
    }

    const raw_buf = try m.device.buffer(rows_max * v * 2, mtl.ResourceOptions.shared);
    defer raw_buf.deinit();
    const log_buf = try m.device.buffer(rows_max * v * 4, mtl.ResourceOptions.shared);
    defer log_buf.deinit();
    const arg_buf = try m.device.buffer(rows_max * 4, mtl.ResourceOptions.shared);
    defer arg_buf.deinit();
    const arg_only_buf = try m.device.buffer(rows_max * 4, mtl.ResourceOptions.shared);
    defer arg_only_buf.deinit();

    const ref_logits = try gpa.alloc(f32, rows_max * v);
    defer gpa.free(ref_logits);
    const ref_argmax = try gpa.alloc(u32, rows_max);
    defer gpa.free(ref_argmax);
    const le = m.weights.logit_eff.slice(f32, v);
    for (0..rows_max) |r| {
        var best_v: f32 = -std.math.inf(f32);
        var best_i: u32 = 0;
        for (0..v) |col| {
            var acc: f64 = 0;
            for (0..d) |k_i| acc += @as(f64, bfr.value(h_slice[r * d + k_i])) * rw.head[col * d + k_i];
            const val = bfr.value(bfr.bits(@floatCast(acc))) * le[col];
            ref_logits[r * v + col] = val;
            if (col == 0 or val > best_v) {
                best_v = val;
                best_i = @intCast(col);
            }
        }
        ref_argmax[r] = best_i;
    }

    const r64_logits = try gpa.alloc(f32, rows_max * v);
    defer gpa.free(r64_logits);
    for ([_]usize{ 64, 32, 24, 12, 4 }) |nr| {
        const cb = m.queue.commandBuffer();
        const e = cb.compute(.serial);
        try dory.run.encodeHeadLogits(e, m, .{ .buf = h_buf, .off = 0 }, .{ .buf = raw_buf, .off = 0 }, .{ .buf = log_buf, .off = 0 }, .{ .buf = arg_buf, .off = 0 }, nr, false, null, null);
        e.end();
        cb.commit();
        cb.wait();
        try testing.expect(cb.failure() == null);

        const cb2 = m.queue.commandBuffer();
        const e2 = cb2.compute(.serial);
        try dory.run.encodeHeadLogits(e2, m, .{ .buf = h_buf, .off = 0 }, .{ .buf = raw_buf, .off = 0 }, null, .{ .buf = arg_only_buf, .off = 0 }, nr, false, null, null);
        e2.end();
        cb2.commit();
        cb2.wait();
        try testing.expect(cb2.failure() == null);

        const got_log = log_buf.slice(f32, nr * v);
        const got_arg = arg_buf.slice(u32, nr);
        const got_only = arg_only_buf.slice(u32, nr);
        if (nr == 64) @memcpy(r64_logits, got_log);

        var max_abs: f32 = 0;
        var inv_diffs: usize = 0;
        for (0..nr * v) |i| {
            const diff = @abs(got_log[i] - ref_logits[i]);
            if (diff > max_abs) max_abs = diff;
            if (@as(u32, @bitCast(got_log[i])) != @as(u32, @bitCast(r64_logits[i]))) inv_diffs += 1;
        }
        try testing.expect(max_abs < 2e-2);
        try testing.expectEqual(@as(usize, 0), inv_diffs);
        try testing.expectEqualSlices(u32, ref_argmax[0..nr], got_arg);
        try testing.expectEqualSlices(u32, ref_argmax[0..nr], got_only);
    }
    std.debug.print("[dory-metal fused FP8 head r8/r16/r64] 0-ULP bit-exact and 100% batch-invariant across rows=4,12,24,32,64\n", .{});
}
