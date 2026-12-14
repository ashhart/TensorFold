//! Multi-segment prefill, fused loop boundaries, inline taps, and monotonic blocksFor tests.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const testing = std.testing;
const h = @import("helpers.zig");
const fx = @import("exl3_fixtures.zig");
const dh256Config = h.dh256Config;
const writeExl3Fp8Option3aCheckpoint = fx.writeExl3Fp8Option3aCheckpoint;

test "Dory Metal NAX multi-segment prefill_many (base>0 QN + seg_last_heads), batch_gate_l2_rot (rows>=80), and trimmed r1_prefix reuse (seg.rows < r1_len) parity" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c = dh256Config(2);
    c.quant = .exl3;
    c.positions = 512;

    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed + 909);
    defer rw.deinit();

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeExl3Fp8Option3aCheckpoint(arena.allocator(), io, tmp.dir, c, &rw);
    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const dir_path = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });

    const m = try dory.Model.load(gpa, io, dir_path, 2);
    defer m.deinit();
    try testing.expect(m.allFusedExl3());

    const sc_rows: usize = 128;
    var sc = try dory.state.Scratch.initWith(
        m.device,
        c,
        sc_rows,
        sc_rows,
        m.exl3ScratchBytes(sc_rows),
        .{ .fused_exl3 = true, .max_blocks = dory.state.neededBlocks(c, 512) },
    );
    defer sc.deinit();

    // 1. Multi-segment prefill_many (seg 0 = 24 rows, seg 1 = 32 rows -> seg 1 has base=24 > 0 and rows > 16!)
    {
        var ids0: [24]u32 = undefined;
        var ids1: [32]u32 = undefined;
        for (0..ids0.len) |i| ids0[i] = @intCast((i * 17 + 3) % c.vocab);
        for (0..ids1.len) |i| ids1[i] = @intCast((i * 31 + 11) % c.vocab);

        var c0_ref = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c0_ref.deinit();
        var c1_ref = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c1_ref.deinit();
        const log0_ref = try gpa.alloc(f32, c.vocab);
        defer gpa.free(log0_ref);
        const log1_ref = try gpa.alloc(f32, c.vocab);
        defer gpa.free(log1_ref);
        try dory.run.forward(m, &c0_ref, &sc, &ids0, 0, false, false, log0_ref);
        try dory.run.forward(m, &c1_ref, &sc, &ids1, 0, false, false, log1_ref);

        var c0_many = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c0_many.deinit();
        var c1_many = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c1_many.deinit();
        @memcpy(sc.ids.slice(u32, ids0.len + ids1.len)[0..ids0.len], &ids0);
        @memcpy(sc.ids.slice(u32, ids0.len + ids1.len)[ids0.len..], &ids1);
        const segs = [_]dory.run.Segment{
            .{ .cache = &c0_many, .p0 = 0, .rows = ids0.len },
            .{ .cache = &c1_many, .p0 = 0, .rows = ids1.len },
        };
        const cb = m.queue.commandBuffer();
        try dory.run.encode(cb, m, &sc, &segs, .{
            .head0 = 0,
            .heads = 2,
            .seg_last_heads = true,
            .logits_dst = dory.run.b(sc.logits),
        });
        cb.commit();
        cb.wait();
        try testing.expect(cb.failure() == null);

        const many_out = sc.logits.slice(f32, 2 * c.vocab);
        var max0: f32 = 0;
        var max1: f32 = 0;
        for (0..c.vocab) |v| {
            max0 = @max(max0, @abs(log0_ref[v] - many_out[v]));
            max1 = @max(max1, @abs(log1_ref[v] - many_out[c.vocab + v]));
        }
        std.debug.print("[dory-metal prefill_many seg_last_heads] max_abs_s0={e:.3} max_abs_s1(base>0)={e:.3}\n", .{ max0, max1 });
        try testing.expect(max0 < 2e-3);
        try testing.expect(max1 < 2e-3);
    }

    // 2. Multi-segment decode_vec_batch_gate_l2_rot.
    {
        const n_segs: usize = 6;
        const p0_len: usize = 20;
        const dec_rows: usize = 16;
        var p0_ids: [p0_len]u32 = undefined;
        for (0..p0_len) |i| p0_ids[i] = @intCast((i * 13 + 5) % c.vocab);
        var dec_ids: [n_segs][dec_rows]u32 = undefined;
        for (0..n_segs) |si| {
            for (0..dec_rows) |r| dec_ids[si][r] = @intCast(((si + 1) * 37 + r * 11) % c.vocab);
        }
        var caches_b: [n_segs]dory.state.Cache = undefined;
        var caches_r: [n_segs]dory.state.Cache = undefined;
        const dummy = try gpa.alloc(f32, c.vocab);
        defer gpa.free(dummy);
        const ref_logits = try gpa.alloc(f32, n_segs * dec_rows * c.vocab);
        defer gpa.free(ref_logits);
        for (0..n_segs) |si| {
            caches_b[si] = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
            caches_r[si] = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
            try dory.run.forward(m, &caches_b[si], &sc, &p0_ids, 0, false, false, dummy);
            try dory.run.forward(m, &caches_r[si], &sc, &p0_ids, 0, false, false, dummy);
            try dory.run.forward(m, &caches_r[si], &sc, &dec_ids[si], p0_len, true, false, ref_logits[si * dec_rows * c.vocab ..][0 .. dec_rows * c.vocab]);
        }
        defer for (0..n_segs) |si| {
            caches_b[si].deinit();
            caches_r[si].deinit();
        };
        var segs: [n_segs]dory.run.Segment = undefined;
        const id_dst = sc.ids.slice(u32, n_segs * dec_rows);
        for (0..n_segs) |si| {
            @memcpy(id_dst[si * dec_rows ..][0..dec_rows], &dec_ids[si]);
            segs[si] = .{ .cache = &caches_b[si], .p0 = p0_len, .rows = dec_rows };
        }
        const cb = m.queue.commandBuffer();
        try dory.run.encode(cb, m, &sc, &segs, .{
            .head0 = 0,
            .heads = n_segs * dec_rows,
            .logits_dst = dory.run.b(sc.logits),
        });
        cb.commit();
        cb.wait();
        try testing.expect(cb.failure() == null);
        const got = sc.logits.slice(f32, n_segs * dec_rows * c.vocab);
        var max_diff: f32 = 0;
        for (ref_logits, got) |a, b| max_diff = @max(max_diff, @abs(a - b));
        std.debug.print("[dory-metal batch_gate_l2_rot rows=96>=80] max_abs={e:.3}\n", .{max_diff});
        try testing.expect(max_diff < 2e-3);
    }

    // 3. Causal trimmed r1_prefix reuse.
    {
        var pre: [16]u32 = undefined;
        for (0..pre.len) |i| pre[i] = @intCast((i * 7 + 1) % c.vocab);
        var cand: [8]u32 = undefined;
        for (0..cand.len) |i| cand[i] = @intCast((i * 19 + 9) % c.vocab);
        const trim_rows: usize = 5;

        var c_ref = try dory.state.Cache.initWithR1(m.device, c, m.sched, 64, m.sliding_ring, true);
        defer c_ref.deinit();
        var c_trim = try dory.state.Cache.initWithR1(m.device, c, m.sched, 64, m.sliding_ring, true);
        defer c_trim.deinit();
        const dummy = try gpa.alloc(f32, c.vocab);
        defer gpa.free(dummy);
        try dory.run.forward(m, &c_ref, &sc, &pre, 0, false, false, dummy);
        try dory.run.forward(m, &c_trim, &sc, &pre, 0, false, false, dummy);
        const log_ref = try gpa.alloc(f32, trim_rows * c.vocab);
        defer gpa.free(log_ref);
        try dory.run.forward(m, &c_ref, &sc, cand[0..trim_rows], pre.len, true, false, log_ref);

        @memcpy(sc.ids.slice(u32, cand.len), &cand);
        const cb1 = m.queue.commandBuffer();
        try dory.run.encode(cb1, m, &sc, &.{.{ .cache = &c_trim, .p0 = pre.len, .rows = cand.len, .r1_prefix_off = 0, .r1_sync_end = pre.len }}, .{
            .head0 = 0,
            .heads = cand.len,
            .argmax_dst = dory.run.b(sc.argmax_id),
            .loops_override = 1,
            .isolate_r1_out = true,
            .save_r1_prefix = true,
            .skip_logits = true,
        });
        cb1.commit();
        cb1.wait();
        try testing.expect(cb1.failure() == null);

        @memcpy(sc.ids.slice(u32, trim_rows), cand[0..trim_rows]);
        const cb2 = m.queue.commandBuffer();
        try dory.run.encode(cb2, m, &sc, &.{.{ .cache = &c_trim, .p0 = pre.len, .rows = trim_rows }}, .{
            .head0 = 0,
            .heads = trim_rows,
            .logits_dst = dory.run.b(sc.logits),
            .start_loop = 1,
        });
        cb2.commit();
        cb2.wait();
        try testing.expect(cb2.failure() == null);

        const log_trim = sc.logits.slice(f32, trim_rows * c.vocab);
        var bit_diffs: usize = 0;
        var max_abs: f32 = 0;
        for (log_ref, log_trim) |a, b| {
            max_abs = @max(max_abs, @abs(a - b));
            if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) bit_diffs += 1;
        }
        std.debug.print("[dory-metal trimmed r1_prefix reuse 5<=8] bit_diffs={d}/{d} max_abs={e:.3}\n", .{ bit_diffs, log_ref.len, max_abs });
        try testing.expectEqual(@as(usize, 0), bit_diffs);
    }
}

test "Dory Metal fused loop boundaries and inline taps 0-ULP, multi-stream batch verify, and monotonic blocksFor" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c = dh256Config(4);
    c.quant = .exl3;
    c.positions = 1024;
    c.window = 256;

    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed + 1010);
    defer rw.deinit();

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeExl3Fp8Option3aCheckpoint(arena.allocator(), io, tmp.dir, c, &rw);
    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const dir_path = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });

    const m = try dory.Model.load(gpa, io, dir_path, 4);
    defer m.deinit();
    try testing.expect(m.allFusedExl3());

    const sc_rows: usize = @min(m.batch_rows, @as(usize, 128));
    var sc = try dory.state.Scratch.initWith(
        m.device,
        c,
        sc_rows,
        sc_rows,
        m.exl3ScratchBytes(sc_rows),
        .{ .fused_exl3 = true, .max_blocks = @max(dory.state.neededBlocks(c, 1024), dory.state.blocksFor(1024)) },
    );
    defer sc.deinit();

    // 1. Fused loop boundaries and inline taps match unfused 0-ULP across logits and taps.
    {
        const n_taps: usize = 5;
        const taps_list = [_]u32{
            0,
            @intCast(c.input + c.recurrent - 1),
            @intCast(c.input + 2 * c.recurrent - 1),
            @intCast(c.input + 4 * c.recurrent - 1),
            @intCast(m.sched.len - 1),
        };
        const tap_elems = 16 * n_taps * c.hidden;
        var tap_ref_buf = try m.device.buffer(tap_elems * 2, mtl.ResourceOptions.shared);
        defer tap_ref_buf.deinit();
        var tap_fuse_buf = try m.device.buffer(tap_elems * 2, mtl.ResourceOptions.shared);
        defer tap_fuse_buf.deinit();

        var ids: [16]u32 = undefined;
        for (0..ids.len) |i| ids[i] = @intCast((i * 19 + 5) % c.vocab);

        var c_unfused = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c_unfused.deinit();
        var c_fused = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c_fused.deinit();

        const ref_logits = try gpa.alloc(f32, ids.len * c.vocab);
        defer gpa.free(ref_logits);

        @memcpy(sc.ids.slice(u32, ids.len), &ids);
        const cb0 = m.queue.commandBuffer();
        try dory.run.encode(cb0, m, &sc, &.{.{ .cache = &c_unfused, .p0 = 0, .rows = ids.len }}, .{
            .head0 = 0,
            .heads = ids.len,
            .logits_dst = dory.run.b(sc.logits),
            .taps_dst = dory.run.b(tap_ref_buf),
            .tap_steps_override = &taps_list,
            .disable_loop_fusion = true,
        });
        cb0.commit();
        cb0.wait();
        try testing.expect(cb0.failure() == null);
        @memcpy(ref_logits, sc.logits.slice(f32, ids.len * c.vocab));

        @memcpy(sc.ids.slice(u32, ids.len), &ids);
        const cb1 = m.queue.commandBuffer();
        try dory.run.encode(cb1, m, &sc, &.{.{ .cache = &c_fused, .p0 = 0, .rows = ids.len }}, .{
            .head0 = 0,
            .heads = ids.len,
            .logits_dst = dory.run.b(sc.logits),
            .taps_dst = dory.run.b(tap_fuse_buf),
            .tap_steps_override = &taps_list,
        });
        cb1.commit();
        cb1.wait();
        try testing.expect(cb1.failure() == null);

        const fuse_logits = sc.logits.slice(f32, ids.len * c.vocab);
        for (ref_logits, fuse_logits) |a, b| {
            try testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
        }
        try testing.expectEqualSlices(u16, tap_ref_buf.slice(u16, tap_elems), tap_fuse_buf.slice(u16, tap_elems));
    }

    // 2. Multi-stream batched verify (8x16=128 or 4x16=64) matches solo verify with 0 GPU argmax mismatches.
    {
        const n_segs: usize = sc_rows / 16;
        const dec_rows: usize = 16;
        const total_rows = n_segs * dec_rows;
        const p0_len: usize = 20;
        var p0_ids: [p0_len]u32 = undefined;
        for (0..p0_len) |i| p0_ids[i] = @intCast((i * 13 + 5) % c.vocab);
        var dec_ids: [8][dec_rows]u32 = undefined;
        for (0..n_segs) |si| {
            for (0..dec_rows) |r| dec_ids[si][r] = @intCast(((si + 1) * 37 + r * 11) % c.vocab);
        }
        var caches_b: [8]dory.state.Cache = undefined;
        var caches_r: [8]dory.state.Cache = undefined;
        const dummy = try gpa.alloc(f32, c.vocab);
        defer gpa.free(dummy);
        const ref_logits = try gpa.alloc(f32, total_rows * c.vocab);
        defer gpa.free(ref_logits);
        for (0..n_segs) |si| {
            caches_b[si] = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
            caches_r[si] = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
            try dory.run.forward(m, &caches_b[si], &sc, &p0_ids, 0, false, false, dummy);
            try dory.run.forward(m, &caches_r[si], &sc, &p0_ids, 0, false, false, dummy);
            try dory.run.forward(m, &caches_r[si], &sc, &dec_ids[si], p0_len, true, true, ref_logits[si * dec_rows * c.vocab ..][0 .. dec_rows * c.vocab]);
        }
        defer for (0..n_segs) |si| {
            caches_b[si].deinit();
            caches_r[si].deinit();
        };
        var segs: [8]dory.run.Segment = undefined;
        const id_dst = sc.ids.slice(u32, total_rows);
        for (0..n_segs) |si| {
            @memcpy(id_dst[si * dec_rows ..][0..dec_rows], &dec_ids[si]);
            segs[si] = .{ .cache = &caches_b[si], .p0 = p0_len, .rows = dec_rows };
        }
        const cb = m.queue.commandBuffer();
        try dory.run.encode(cb, m, &sc, segs[0..n_segs], .{
            .head0 = 0,
            .heads = total_rows,
            .logits_dst = dory.run.b(sc.logits),
            .argmax_dst = dory.run.b(sc.argmax_id),
        });
        cb.commit();
        cb.wait();
        try testing.expect(cb.failure() == null);
        const got = sc.logits.slice(f32, total_rows * c.vocab);
        const gpu_ids = sc.argmax_id.slice(u32, total_rows);
        var max_diff: f32 = 0;
        var bit_diffs: usize = 0;
        for (0..total_rows) |r| {
            var gb: usize = 0;
            const r_row = ref_logits[r * c.vocab ..][0..c.vocab];
            const g_row = got[r * c.vocab ..][0..c.vocab];
            for (0..c.vocab) |v| {
                max_diff = @max(max_diff, @abs(r_row[v] - g_row[v]));
                if (@as(u32, @bitCast(r_row[v])) != @as(u32, @bitCast(g_row[v]))) bit_diffs += 1;
                if (g_row[v] > g_row[gb]) gb = v;
            }
            try testing.expectEqual(@as(u32, @intCast(gb)), gpu_ids[r]);
        }
        try testing.expect(max_diff < 3e-3);
        if (m.exl3_nax != null) try testing.expectEqual(@as(usize, 0), bit_diffs);
    }

    // 3. Monotonic blocksFor across fullChunk power-of-two boundaries so shorter sub-streams fit.
    {
        const caps = [_]usize{ 4096, 8208, 32784, 65552, 131072, 131088, 262144, 262160, 524304, 1048576 };
        var prev_b: usize = 0;
        for (caps) |cap| {
            const b = dory.state.blocksFor(cap);
            try testing.expect(b >= prev_b);
            prev_b = b;
            for ([_]usize{ 1, 35229, 126585, 131072, 251935, 262144, cap }) |sub| {
                if (sub > cap) continue;
                const ch = dory.state.fullChunk(sub);
                const need = (sub - 1) / ch + 1;
                try testing.expect(need <= b);
            }
        }
    }
}
