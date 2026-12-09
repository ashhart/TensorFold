//! Non-blocking prefill_step, cancel_prefill, and 10-stream 2DSD-DFlash batching parity tests.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const bfr = tf.bf16_round;
const testing = std.testing;
const Config = dory.Config;
const h = @import("helpers.zig");
const fx = @import("exl3_fixtures.zig");
const dh256Config = h.dh256Config;
const runGreedyStream = h.runGreedyStream;
const writeExl3Fp8Option3aCheckpoint = fx.writeExl3Fp8Option3aCheckpoint;
const dfx = @import("dflash2_fixtures.zig");
const writeDFlash2Nvfp4Checkpoint = dfx.writeDFlash2Nvfp4Checkpoint;

test "Dory Metal non-blocking prefill_step + cancel_prefill with 2DSD-DFlash, R=4 attention, and 10-stream drafter batching" {
    const gpa = testing.allocator;
    const io = testing.io;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();

    var c = dh256Config(2);
    c.hidden = 256;
    c.intermediate = 512;
    c.vocab = 128;
    c.positions = 256;
    c.std = 0.05;
    var rw = try dory.ref.random(gpa, c, 0xD0E9_9009);
    defer rw.deinit();

    var tmp_t = testing.tmpDir(.{});
    defer tmp_t.cleanup();
    var tmp_d = testing.tmpDir(.{});
    defer tmp_d.cleanup();
    try writeExl3Fp8Option3aCheckpoint(arena.allocator(), io, tmp_t.dir, c, &rw);
    const feature_layers = [_]usize{ 0, 1, 3, 5, 7 };
    try writeDFlash2Nvfp4Checkpoint(arena.allocator(), io, tmp_d.dir, c, 3, 16, &feature_layers, 0xDF1A5909);

    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const target_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_t.sub_path });
    const draft_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_d.sub_path });

    const m = try dory.Model.load(gpa, io, target_dir, 2);
    defer m.deinit();

    var prompt40: [40]u32 = undefined;
    for (&prompt40, 0..) |*t, i| t.* = @intCast((i * 19 + 5) % c.vocab);

    // 1. Plain single-shot prefill baseline
    const plain_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 128, .streams = 4, .budget = 2 << 30 });
    defer plain_be.deinit();
    const plain_toks = try runGreedyStream(gpa, io, plain_be.facts(), plain_be.backend(), &prompt40, 16, null);
    defer gpa.free(plain_toks);

    // 2. Stepped non-blocking prefill_step.
    const dc = try dory.dflash2.Drafter.readConfig(gpa, io, draft_dir, &m.config);
    const drafter = try dory.dflash2.Drafter.init(gpa, io, m, draft_dir, dc);
    defer drafter.deinit();
    const draft_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 128, .streams = 12, .budget = 2 << 30 });
    defer draft_be.deinit();
    var wrap = try dory.dflash2_config.wrap(gpa, draft_be.backend(), drafter.drafter());
    defer wrap.deinit();
    const wbe = wrap.backend();
    try testing.expect(wbe.vtable.prefill_step != null);
    try testing.expect(wbe.vtable.cancel_prefill != null);
    try testing.expect(wbe.vtable.reports_fill);

    var eng_cfg = try tf.lanes.Config.init(gpa, wrap.facts(draft_be.facts()), 4, 15);
    defer eng_cfg.deinit(gpa);
    var clk: tf.lanes.backend.WallClock = .{ .io = io };
    var eng = tf.lanes.Engine.init(gpa, &eng_cfg, wbe, clk.clock());
    defer eng.deinit();
    var s_step = try tf.lanes.Stream.init(gpa, .{ .id = "dory-w9-step", .prompt = &prompt40, .max_new = 16 });
    defer s_step.deinit(gpa);
    var n_steps: usize = 0;
    while (true) {
        const done = try eng.fillStreamCommitted(&s_step, n_steps == 0, null, 16);
        n_steps += 1;
        if (done) break;
        try testing.expect(s_step.fill_at.load(.monotonic) < prompt40.len);
    }
    try testing.expectEqual(@as(usize, 3), n_steps);
    while (eng.activeCount() > 0) try eng.step();
    try testing.expectEqualSlices(u32, plain_toks, s_step.emitted());

    // 3. Mid-prompt cancellation via cancel_prefill + clean release
    var s_cancel = try tf.lanes.Stream.init(gpa, .{ .id = "dory-w9-cancel", .prompt = &prompt40, .max_new = 16 });
    defer s_cancel.deinit(gpa);
    const done1 = try wbe.vtable.prefill_step.?(wbe.ptr, &s_cancel, 16);
    try testing.expect(!done1);
    try testing.expectEqual(@as(u32, 16), s_cancel.fill_at.load(.monotonic));
    try wbe.vtable.cancel_prefill.?(wbe.ptr, &s_cancel);
    wbe.release(&s_cancel);
    try testing.expectEqual(@as(usize, 0), draft_be.fills.count());
    std.debug.print("[dory-metal prefill_step + cancel_prefill + 2DSD] 3-chunk stepped 16/16 exact_match=true, mid-prompt cancel clean\n", .{});

    // 4. Multi-block R=4 decode_vec_gqa_r4 == decode_vec_gqa 0-ULP bit-exact (p0=1100, blocks=5)
    {
        const rows: usize = 16;
        const p0: usize = 1100;
        const cap: usize = 1280;
        const qd = c.qDim();
        const kvd = c.kvDim();
        const chunk: u32 = 256;
        const blocks: u32 = @intCast((p0 + rows - 1) / chunk + 1);
        const q_buf = try m.device.buffer(rows * qd * 2, mtl.ResourceOptions.shared);
        defer q_buf.deinit();
        const k_buf = try m.device.buffer(cap * kvd * 2, mtl.ResourceOptions.shared);
        defer k_buf.deinit();
        const v_buf = try m.device.buffer(cap * kvd * 2, mtl.ResourceOptions.shared);
        defer v_buf.deinit();
        const pm_buf = try m.device.buffer(c.heads * rows * blocks * 4, mtl.ResourceOptions.private);
        defer pm_buf.deinit();
        const pl_buf = try m.device.buffer(c.heads * rows * blocks * 4, mtl.ResourceOptions.private);
        defer pl_buf.deinit();
        const po_buf = try m.device.buffer(c.heads * rows * blocks * c.head_dim * 4, mtl.ResourceOptions.private);
        defer po_buf.deinit();
        const out_r1 = try m.device.buffer(rows * qd * 2, mtl.ResourceOptions.shared);
        defer out_r1.deinit();
        const out_r4 = try m.device.buffer(rows * qd * 2, mtl.ResourceOptions.shared);
        defer out_r4.deinit();
        var rng = std.Random.DefaultPrng.init(0x9494_2026);
        for (q_buf.slice(u16, rows * qd)) |*dst| dst.* = bfr.bits(@as(f32, rng.random().float(f32) * 0.4 - 0.2));
        for (k_buf.slice(u16, cap * kvd)) |*dst| dst.* = bfr.bits(@as(f32, rng.random().float(f32) * 0.4 - 0.2));
        for (v_buf.slice(u16, cap * kvd)) |*dst| dst.* = bfr.bits(@as(f32, rng.random().float(f32) * 0.4 - 0.2));
        const VecArgs = extern struct {
            rows: u32,
            pos: u32,
            heads: u32,
            groups: u32,
            ring: u32,
            window: u32,
            blocks: u32,
            chunk: u32,
            first: u32,
            scale: f32,
            eps: f32 = 0,
        };
        const va: VecArgs = .{
            .rows = @intCast(rows),
            .pos = @intCast(p0),
            .heads = @intCast(c.heads),
            .groups = @intCast(c.kv_heads),
            .ring = 0,
            .window = 0,
            .blocks = blocks,
            .chunk = chunk,
            .first = 0,
            .scale = c.factors().attn,
        };
        const cb = m.queue.commandBuffer();
        const e = cb.compute(.serial);
        e.setPipeline(m.pipe(.decode_vec_gqa));
        e.setBuffer(q_buf, 0, 0);
        e.setBuffer(k_buf, 0, 1);
        e.setBuffer(v_buf, 0, 2);
        e.setValue(va, 3);
        e.setBuffer(pm_buf, 0, 4);
        e.setBuffer(pl_buf, 0, 5);
        e.setBuffer(po_buf, 0, 6);
        e.setBuffer(out_r1, 0, 7);
        e.dispatchGroups(mtl.Size.of(c.kv_heads, rows, blocks), mtl.Size.of(32, c.heads / c.kv_heads, 1));
        e.setPipeline(m.pipe(.merge_vec));
        e.setBuffer(pm_buf, 0, 0);
        e.setBuffer(pl_buf, 0, 1);
        e.setBuffer(po_buf, 0, 2);
        e.setValue(va, 3);
        e.setBuffer(out_r1, 0, 4);
        e.dispatchGroups(mtl.Size.of(c.heads, rows, 1), mtl.Size.of(32, 1, 1));

        e.setPipeline(m.pipe(.decode_vec_gqa_r4));
        e.setBuffer(q_buf, 0, 0);
        e.setBuffer(k_buf, 0, 1);
        e.setBuffer(v_buf, 0, 2);
        e.setValue(va, 3);
        e.setBuffer(pm_buf, 0, 4);
        e.setBuffer(pl_buf, 0, 5);
        e.setBuffer(po_buf, 0, 6);
        e.setBuffer(out_r4, 0, 7);
        e.dispatchGroups(mtl.Size.of(c.kv_heads, (rows + 3) / 4, blocks), mtl.Size.of(32, c.heads / c.kv_heads, 1));
        e.setPipeline(m.pipe(.merge_vec));
        e.setBuffer(pm_buf, 0, 0);
        e.setBuffer(pl_buf, 0, 1);
        e.setBuffer(po_buf, 0, 2);
        e.setValue(va, 3);
        e.setBuffer(out_r4, 0, 4);
        e.dispatchGroups(mtl.Size.of(c.heads, rows, 1), mtl.Size.of(32, 1, 1));
        e.end();
        cb.commit();
        cb.wait();
        try testing.expect(cb.failure() == null);
        try testing.expectEqualSlices(u16, out_r1.slice(u16, rows * qd), out_r4.slice(u16, rows * qd));
        std.debug.print("[dory-metal decode_vec_gqa_r4 + 32x-parallel merge_vec (p0=1100, blocks={d})] 0-ULP bit-exact\n", .{blocks});
    }

    // 5. Concurrent n=10.
    {
        const n_conc: usize = 10;
        var streams: [n_conc]tf.lanes.Stream = undefined;
        var prompts: [n_conc][12]u32 = undefined;
        var made_s: usize = 0;
        defer for (0..made_s) |si| streams[si].deinit(gpa);
        for (0..n_conc) |si| {
            for (0..12) |ti| prompts[si][ti] = @intCast((si * 13 + ti * 7 + 3) % c.vocab);
            streams[si] = try tf.lanes.Stream.init(gpa, .{ .id = "dory-w9-c10", .prompt = &prompts[si], .max_new = 8 });
            made_s += 1;
        }
        var eng10_cfg = try tf.lanes.Config.init(gpa, wrap.facts(draft_be.facts()), 10, 15);
        defer eng10_cfg.deinit(gpa);
        var eng10 = tf.lanes.Engine.init(gpa, &eng10_cfg, wbe, clk.clock());
        defer eng10.deinit();
        for (&streams) |*st_i| try eng10.addStream(st_i);
        while (eng10.activeCount() > 0) try eng10.step();
        // Direct 0-ULP check: 10-seg.
        {
            var c_seq = try dory.state.Cache.init(m.device, c, m.sched, 128, m.sliding_ring);
            defer c_seq.deinit();
            var s_seq = try dory.state.Scratch.init(m.device, c, 1, 1, m.exl3ScratchBytes(1));
            defer s_seq.deinit();
            var c_b10: [n_conc]dory.state.Cache = undefined;
            for (0..n_conc) |si| c_b10[si] = try dory.state.Cache.init(m.device, c, m.sched, 128, m.sliding_ring);
            defer for (0..n_conc) |si| c_b10[si].deinit();
            var s_b10 = try dory.state.Scratch.init(m.device, c, n_conc * 16, n_conc * 16, m.exl3ScratchBytes(n_conc * 16));
            defer s_b10.deinit();
            const want_seq = try gpa.alloc(f32, 16 * c.vocab);
            defer gpa.free(want_seq);
            var tok16: [16]u32 = undefined;
            for (&tok16, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % c.vocab);
            for (0..16) |t| try dory.run.forward(m, &c_seq, &s_seq, &.{tok16[t]}, t, true, true, want_seq[t * c.vocab ..][0..c.vocab]);
            var segs10: [n_conc]dory.run.Segment = undefined;
            const ids10 = s_b10.ids.slice(u32, n_conc * 16);
            for (0..n_conc) |si| {
                segs10[si] = .{ .cache = &c_b10[si], .p0 = 0, .rows = 16 };
                @memcpy(ids10[si * 16 ..][0..16], &tok16);
            }
            const cb10 = m.queue.commandBuffer();
            try dory.run.encode(cb10, m, &s_b10, &segs10, .{ .head0 = 0, .heads = n_conc * 16, .force_decode_attn = true });
            cb10.commit();
            cb10.wait();
            try testing.expect(cb10.failure() == null);
            const got_b10 = s_b10.logits.slice(f32, n_conc * 16 * c.vocab);

            var c_b5: [5]dory.state.Cache = undefined;
            for (0..5) |si| c_b5[si] = try dory.state.Cache.init(m.device, c, m.sched, 128, m.sliding_ring);
            defer for (0..5) |si| c_b5[si].deinit();
            var s_b5 = try dory.state.Scratch.init(m.device, c, 80, 80, m.exl3ScratchBytes(80));
            defer s_b5.deinit();
            var segs5: [5]dory.run.Segment = undefined;
            const ids5 = s_b5.ids.slice(u32, 80);
            for (0..5) |si| {
                segs5[si] = .{ .cache = &c_b5[si], .p0 = 0, .rows = 16 };
                @memcpy(ids5[si * 16 ..][0..16], &tok16);
            }
            const cb5 = m.queue.commandBuffer();
            try dory.run.encode(cb5, m, &s_b5, &segs5, .{ .head0 = 0, .heads = 80, .force_decode_attn = true });
            cb5.commit();
            cb5.wait();
            try testing.expect(cb5.failure() == null);
            const got_b5 = s_b5.logits.slice(f32, 80 * c.vocab);
            for (0..16 * c.vocab) |k| {
                try testing.expectEqual(@as(u32, @bitCast(got_b5[k])), @as(u32, @bitCast(got_b10[k])));
                try testing.expectEqual(@as(u32, @bitCast(got_b5[k])), @as(u32, @bitCast(got_b10[9 * 16 * c.vocab + k])));
            }

            var c_40: [n_conc]dory.state.Cache = undefined;
            for (0..n_conc) |si| c_40[si] = try dory.state.Cache.init(m.device, c, m.sched, 128, m.sliding_ring);
            defer for (0..n_conc) |si| c_40[si].deinit();
            var s_40 = try dory.state.Scratch.init(m.device, c, 40, 40, m.exl3ScratchBytes(40));
            defer s_40.deinit();
            var segs40: [n_conc]dory.run.Segment = undefined;
            const ids40 = s_40.ids.slice(u32, 40);
            for (0..n_conc) |si| {
                segs40[si] = .{ .cache = &c_40[si], .p0 = 0, .rows = 4 };
                @memcpy(ids40[si * 4 ..][0..4], tok16[0..4]);
            }
            const cb40 = m.queue.commandBuffer();
            try dory.run.encode(cb40, m, &s_40, &segs40, .{ .head0 = 0, .heads = 40, .force_decode_attn = true });
            cb40.commit();
            cb40.wait();
            try testing.expect(cb40.failure() == null);
            const got_40 = s_40.logits.slice(f32, 40 * c.vocab);
            for (0..4 * c.vocab) |k| {
                try testing.expectEqual(@as(u32, @bitCast(want_seq[k])), @as(u32, @bitCast(got_40[k])));
                try testing.expectEqual(@as(u32, @bitCast(want_seq[k])), @as(u32, @bitCast(got_40[9 * 4 * c.vocab + k])));
            }
        }
        for (0..n_conc) |si| {
            const want = try runGreedyStream(gpa, io, plain_be.facts(), plain_be.backend(), &prompts[si], 8, null);
            defer gpa.free(want);
            try testing.expectEqualSlices(u32, want, streams[si].emitted());
        }
        std.debug.print("[dory-metal concurrent n=10 2DSD-DFlash (>8 streams GPU-addr batch)] 10/10 streams 8/8 exact_match=true\n", .{});
    }
}
