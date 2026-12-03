//! 2D 2DSD cascade, keyed Gumbel sampling, and mixed-bit EXL3 + DFlash2 parity tests.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const testing = std.testing;
const h = @import("helpers.zig");
const fx = @import("exl3_fixtures.zig");
const dh256Config = h.dh256Config;
const argmaxF32 = h.argmaxF32;
const argmaxF64 = h.argmaxF64;
const runStream = h.runStream;
const runGreedyStream = h.runGreedyStream;
const writeExl3Fp8Option3aCheckpoint = fx.writeExl3Fp8Option3aCheckpoint;
const writeExl3MixedAndK5HeadCheckpoint = fx.writeExl3MixedAndK5HeadCheckpoint;
const dfx = @import("dflash2_fixtures.zig");
const writeDFlash2Nvfp4Checkpoint = dfx.writeDFlash2Nvfp4Checkpoint;

test "Dory Metal 2D 2DSD cascade (r1=1 prefix reuse + isolated r1 output KV + DFlash2 -> r1 -> r2) matches plain R=2 and R=4 bit-exact" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();

    const c_base = dh256Config(2);
    var rw = try dory.ref.random(gpa, c_base, dory.ref_fixture.seed + 53);
    defer rw.deinit();

    var tmp_m = testing.tmpDir(.{});
    defer tmp_m.cleanup();
    try writeExl3Fp8Option3aCheckpoint(arena.allocator(), io, tmp_m.dir, c_base, &rw);
    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const model_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_m.sub_path });

    const feature_layers = [_]usize{ 0, 1, 3, 5, 7 };
    var tmp_d = testing.tmpDir(.{});
    defer tmp_d.cleanup();
    try writeDFlash2Nvfp4Checkpoint(arena.allocator(), io, tmp_d.dir, c_base, 5, 16, &feature_layers, 0x2D5D0001);
    const draft_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_d.sub_path });

    const prompt = [_]u32{ 3, 19, 42, 7, 111, 28, 64, 5, 91, 14, 77, 103 };
    const burst = [_]u32{ 12, 33, 55, 77, 99, 17 };

    for ([_]usize{ 2, 4 }) |loops| {
        const m = try dory.Model.load(gpa, io, model_dir, loops);
        defer m.deinit();
        const dc = try dory.dflash2.Drafter.readConfig(gpa, io, draft_dir, &m.config);
        try m.setTaps(dc.taps[0..dc.tap_count]);

        // 1. Direct unit check of r1=1 save_r1_prefix + isolated r1 output KV + r2 start_loop=1 vs full r2.
        {
            const n_pf = prompt.len;
            const n_b = burst.len;
            const tap_bytes = m.taps * m.config.hidden * 2;
            var c_ref = try dory.state.Cache.init(m.device, m.config, m.sched, 64, m.sliding_ring);
            defer c_ref.deinit();
            var c_2dsd = try dory.state.Cache.initWithR1(m.device, m.config, m.sched, 64, m.sliding_ring, true);
            defer c_2dsd.deinit();
            var s = try dory.state.Scratch.init(m.device, m.config, 16, 16, m.exl3ScratchBytes(16));
            defer s.deinit();
            const taps_ref_buf = try m.device.buffer(n_b * tap_bytes, mtl.ResourceOptions.shared);
            defer taps_ref_buf.deinit();
            const taps_reuse_buf = try m.device.buffer(n_b * tap_bytes, mtl.ResourceOptions.shared);
            defer taps_reuse_buf.deinit();

            const pool = mtl.objc.Pool.push();
            defer pool.pop();

            // Prefill both caches identically (c_2dsd also syncs r1 output KV).
            @memcpy(s.ids.slice(u32, n_pf), &prompt);
            {
                const cb = m.queue.commandBuffer();
                try dory.run.encode(cb, m, &s, &.{.{ .cache = &c_ref, .p0 = 0, .rows = n_pf }}, .{ .head0 = 0, .heads = 0 });
                cb.commit();
                cb.wait();
                try testing.expect(cb.failure() == null);
                c_ref.len = n_pf;
            }
            {
                const cb = m.queue.commandBuffer();
                try dory.run.encode(cb, m, &s, &.{.{ .cache = &c_2dsd, .p0 = 0, .rows = n_pf }}, .{ .head0 = 0, .heads = 0, .sync_r1_out = true });
                cb.commit();
                cb.wait();
                try testing.expect(cb.failure() == null);
                c_2dsd.len = n_pf;
            }

            // Reference: full r2 start_loop=0 on burst
            const ref_logits = try gpa.alloc(f32, n_b * m.config.vocab);
            defer gpa.free(ref_logits);
            @memcpy(s.ids.slice(u32, n_b), &burst);
            {
                const cb = m.queue.commandBuffer();
                try dory.run.encode(cb, m, &s, &.{.{ .cache = &c_ref, .p0 = n_pf, .rows = n_b }}, .{
                    .head0 = 0,
                    .heads = n_b,
                    .taps_dst = dory.run.b(taps_ref_buf),
                });
                cb.commit();
                cb.wait();
                try testing.expect(cb.failure() == null);
                @memcpy(ref_logits, s.logits.slice(f32, ref_logits.len));
            }

            // 2DSD single-chunk r1=1 -> r2 start_loop=1 (must be 0-ULP bit-identical!)
            @memcpy(s.ids.slice(u32, n_b), &burst);
            {
                const cb = m.queue.commandBuffer();
                try dory.run.encode(cb, m, &s, &.{.{ .cache = &c_2dsd, .p0 = n_pf, .rows = n_b, .r1_prefix_off = 0, .r1_sync_end = n_pf }}, .{
                    .head0 = 0,
                    .heads = n_b,
                    .argmax_dst = dory.run.b(s.argmax_id),
                    .tap_steps_override = dc.r1_taps[0..dc.tap_count],
                    .loops_override = 1,
                    .isolate_r1_out = true,
                    .save_r1_prefix = true,
                    .skip_logits = true,
                });
                cb.commit();
                cb.wait();
                try testing.expect(cb.failure() == null);
            }
            const reuse_logits = try gpa.alloc(f32, n_b * m.config.vocab);
            defer gpa.free(reuse_logits);
            {
                const cb = m.queue.commandBuffer();
                try dory.run.encode(cb, m, &s, &.{.{ .cache = &c_2dsd, .p0 = n_pf, .rows = n_b, .r1_prefix_off = 0 }}, .{
                    .head0 = 0,
                    .heads = n_b,
                    .taps_dst = dory.run.b(taps_reuse_buf),
                    .start_loop = 1,
                });
                cb.commit();
                cb.wait();
                try testing.expect(cb.failure() == null);
                @memcpy(reuse_logits, s.logits.slice(f32, reuse_logits.len));
            }
            var max_diff: f32 = 0;
            for (ref_logits, reuse_logits) |a, b| max_diff = @max(max_diff, @abs(a - b));
            const tref = taps_ref_buf.slice(u16, n_b * m.taps * m.config.hidden);
            const treuse = taps_reuse_buf.slice(u16, n_b * m.taps * m.config.hidden);
            var tap_diffs: usize = 0;
            for (tref, treuse) |a, b| if (a != b) {
                tap_diffs += 1;
            };
            std.debug.print("[dory-metal 2DSD prefix reuse R={d}] logits_max_abs={e:.3} tap_bf16_diffs={d}/{d}\n", .{ loops, max_diff, tap_diffs, tref.len });
            try testing.expectEqual(@as(f32, 0.0), max_diff);
            try testing.expectEqual(@as(usize, 0), tap_diffs);
        }

        // 2. End-to-end 2D 2DSD cascade via lanes + drafter.attachTarget(draft_be)
        {
            const plain_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 64, .streams = 2, .budget = 2 << 30 });
            defer plain_be.deinit();
            const plain_toks = try runGreedyStream(gpa, io, plain_be.facts(), plain_be.backend(), &prompt, 24, null);
            defer gpa.free(plain_toks);

            const drafter = try dory.dflash2.Drafter.init(gpa, io, m, draft_dir, dc);
            defer drafter.deinit();
            const draft_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 64, .streams = 2, .budget = 2 << 30, .r1_cascade = true });
            defer draft_be.deinit();
            drafter.attachTarget(draft_be);
            var wrap = try dory.dflash2_config.wrap(gpa, draft_be.backend(), drafter.drafter());
            defer wrap.deinit();
            try draft_be.warm();
            try drafter.retime();

            var facts = wrap.facts(draft_be.facts());
            if (drafter.cascade_enabled) facts.shared_step_ms = drafter.step_ms;
            var drafted_rows: u64 = 0;
            const cascade_toks = try runGreedyStream(gpa, io, facts, wrap.backend(), &prompt, 24, &drafted_rows);
            defer gpa.free(cascade_toks);

            std.debug.print("[dory-metal 2D 2DSD cascade R={d}] drafted_rows={d} r1_calls={d} tokens={d} exact_match={}\n", .{
                loops,
                drafted_rows,
                drafter.stat_r1_calls,
                cascade_toks.len,
                std.mem.eql(u32, plain_toks, cascade_toks),
            });
            try testing.expect(drafted_rows > 0);
            try testing.expect(drafter.stat_r1_calls > 0);
            try testing.expectEqualSlices(u32, plain_toks, cascade_toks);
        }
    }
}

test "Dory Metal T=0.8 keyed Gumbel 2DSD-DFlash + 2D cascade matches plain target bit-exact across R=2 and R=4" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c_base = dh256Config(2);
    c_base.quant = .exl3;
    var rw = try dory.ref.random(gpa, c_base, dory.ref_fixture.seed + 137);
    defer rw.deinit();

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var tmp_m = testing.tmpDir(.{});
    defer tmp_m.cleanup();
    try writeExl3Fp8Option3aCheckpoint(arena.allocator(), io, tmp_m.dir, c_base, &rw);
    const feature_layers = [_]usize{ 0, 1, 3, 5, 7 };
    var tmp_d = testing.tmpDir(.{});
    defer tmp_d.cleanup();
    try writeDFlash2Nvfp4Checkpoint(arena.allocator(), io, tmp_d.dir, c_base, 5, 16, &feature_layers, 0x2D5D0800);

    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const model_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_m.sub_path });
    const draft_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_d.sub_path });
    const prompt = [_]u32{ 5, 22, 41, 9, 108, 17, 63, 12, 84, 3, 71, 95 };
    const samp: tf.lanes.Sampling = .{ .seed = 42, .temperature = 0.8, .top_k = 0, .top_p = 0.95 };

    for ([_]usize{ 2, 4 }) |loops| {
        const m = try dory.Model.load(gpa, io, model_dir, loops);
        defer m.deinit();
        try testing.expect(m.sample != null);
        if (loops == 2) {
            // Direct 0-ULP check: GPU encodeSampleDraws.
            var sc = try dory.state.Scratch.init(m.device, m.config, 8, 8, m.exl3ScratchBytes(8));
            defer sc.deinit();
            try sc.ensureSampleTopk(m.device, 4, null);
            const vocab = m.config.vocab;
            const host_logits = sc.logits.slice(f32, 4 * vocab);
            var prng = std.Random.DefaultPrng.init(0x5A17_2026);
            const rng = prng.random();
            for (host_logits) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 6.0;
            const specs = [_]dory.run.DrawSpec{
                .{ .sampling = .{ .seed = 42, .temperature = 1.0, .top_k = 0, .top_p = 0.95 }, .position = 17 },
                .{ .sampling = .{ .seed = 99, .temperature = 0.8, .top_k = 20, .top_p = 0.95 }, .position = 23 },
                .{ .sampling = .{ .seed = 123, .temperature = 0.8, .top_k = 80, .top_p = 0.95 }, .position = 31 },
                .{ .sampling = null, .position = 45 },
            };
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = m.queue.commandBuffer();
                const enc = cb.compute(.serial);
                dory.run.encodeSampleDraws(&m.sample.?, m, enc, &sc, dory.run.b(sc.logits), dory.run.b(sc.argmax_id), &specs, @intCast(vocab));
                enc.end();
                cb.commit();
                cb.wait();
                try testing.expect(cb.failure() == null);
            }
            const gpu_ids = sc.argmax_id.slice(u32, 4);
            for (specs, 0..) |sp_i, ri| {
                const row_l = host_logits[ri * vocab ..][0..vocab];
                const cpu_tok = try tf.lanes.gpu_full.draw(gpa, row_l, sp_i.sampling, @intCast(sp_i.position), null);
                try testing.expectEqual(cpu_tok, gpu_ids[ri]);
            }
            std.debug.print("[dory-metal GPU sample 0-ULP] full(T=1.0,p=0.95) + topk(k=20) + rule_1024(k=80) + greedy == CPU gpu_full.draw (4/4 exact)\n", .{});
        }
        const dc = try dory.dflash2.Drafter.readConfig(gpa, io, draft_dir, &m.config);

        const plain_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 64, .streams = 2, .budget = 2 << 30 });
        defer plain_be.deinit();
        const plain_toks = try runStream(gpa, io, plain_be.facts(), plain_be.backend(), &prompt, 24, samp, null);
        defer gpa.free(plain_toks);

        const drafter = try dory.dflash2.Drafter.init(gpa, io, m, draft_dir, dc);
        defer drafter.deinit();
        const draft_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 64, .streams = 2, .budget = 2 << 30, .r1_cascade = true });
        defer draft_be.deinit();
        drafter.attachTarget(draft_be);
        var wrap = try dory.dflash2_config.wrap(gpa, draft_be.backend(), drafter.drafter());
        defer wrap.deinit();
        try draft_be.warm();
        try drafter.retime();

        var facts = wrap.facts(draft_be.facts());
        if (drafter.cascade_enabled) facts.shared_step_ms = drafter.step_ms;
        var drafted_rows: u64 = 0;
        const drafted_toks = try runStream(gpa, io, facts, wrap.backend(), &prompt, 24, samp, &drafted_rows);
        defer gpa.free(drafted_toks);

        std.debug.print("[dory-metal T=0.8 Gumbel 2DSD R={d}] drafted_rows={d} tokens={d} exact_match={}\n", .{
            loops,
            drafted_rows,
            drafted_toks.len,
            std.mem.eql(u32, plain_toks, drafted_toks),
        });
        try testing.expect(drafted_rows > 0);
        try testing.expectEqualSlices(u32, plain_toks, drafted_toks);
    }
}

test "Dory Metal EXL3 K3/K5/mixed-bit + inst3/mcg/mul1 + EXL3-K5 lm_head + 2DSD-DFlash parity" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c = dh256Config(2);
    c.quant = .exl3;

    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed + 71);
    defer rw.deinit();

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeExl3MixedAndK5HeadCheckpoint(arena.allocator(), io, tmp.dir, c, &rw);
    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const dir_path = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });

    const m = try dory.Model.load(gpa, io, dir_path, 2);
    defer m.deinit();
    try testing.expect(m.weights.head == .exl3);
    try testing.expect(m.exl3_m3 != null);

    // 40-token prompt exercises pf (32-row tile), m16, m8, and m=1 decode bands bit-for-bit!
    var prompt40: [40]u32 = undefined;
    for (&prompt40, 0..) |*slot, i| slot.* = @intCast((i * 19 + 5) % c.vocab);

    var ref_st = try dory.ref.State.init(gpa, c, 64, .per_loop);
    defer ref_st.deinit();
    const ref_logits = try dory.ref.forward(gpa, &rw, &ref_st, &prompt40, 0, .{ .round = true });
    defer gpa.free(ref_logits);

    var c_pf = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
    defer c_pf.deinit();
    var s_pf = try dory.state.Scratch.init(m.device, c, 40, 40, m.exl3ScratchBytes(40));
    defer s_pf.deinit();
    const pf_logits = try gpa.alloc(f32, 40 * c.vocab);
    defer gpa.free(pf_logits);
    // force_decode_attn=true so attention matches decode bit-exact across m=40, m=16, m=8, m=1
    try dory.run.forward(m, &c_pf, &s_pf, &prompt40, 0, true, true, pf_logits);

    var max_abs: f64 = 0;
    var mismatches: usize = 0;
    for (0..40) |r| {
        const rr = ref_logits[r * c.vocab ..][0..c.vocab];
        const gr = pf_logits[r * c.vocab ..][0..c.vocab];
        if (argmaxF64(rr) != argmaxF32(gr)) mismatches += 1;
        for (rr, gr) |rv, gv| {
            try testing.expect(std.math.isFinite(gv));
            const diff = @abs(rv - @as(f64, gv));
            if (diff > max_abs) max_abs = diff;
        }
    }
    std.debug.print("[dory-metal EXL3 K3/K5/mixed+K5-head m=40] max_abs_vs_ref={e:.3} argmax_mismatches={d}\n", .{ max_abs, mismatches });
    try testing.expectEqual(@as(usize, 0), mismatches);
    try testing.expect(max_abs <= 1.2e-2);

    // Bit-for-bit 0-ULP across m=40.
    var c_chk = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
    defer c_chk.deinit();
    const chk8 = try gpa.alloc(f32, 8 * c.vocab);
    defer gpa.free(chk8);
    const chk16a = try gpa.alloc(f32, 16 * c.vocab);
    defer gpa.free(chk16a);
    const chk16b = try gpa.alloc(f32, 16 * c.vocab);
    defer gpa.free(chk16b);
    try dory.run.forward(m, &c_chk, &s_pf, prompt40[0..8], 0, true, true, chk8);
    try dory.run.forward(m, &c_chk, &s_pf, prompt40[8..24], 8, true, true, chk16a);
    try dory.run.forward(m, &c_chk, &s_pf, prompt40[24..40], 24, true, true, chk16b);
    if (m.exl3_nax == null) {
        for (pf_logits[0 .. 8 * c.vocab], chk8) |w_v, g_v| try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
        for (pf_logits[8 * c.vocab .. 24 * c.vocab], chk16a) |w_v, g_v| try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
        for (pf_logits[24 * c.vocab .. 40 * c.vocab], chk16b) |w_v, g_v| try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
    } else {
        var pf_vs_chk_max: f32 = 0;
        var pf_vs_chk_mm: usize = 0;
        for (0..40) |r| {
            const want = pf_logits[r * c.vocab ..][0..c.vocab];
            const got = if (r < 8) chk8[r * c.vocab ..][0..c.vocab] else if (r < 24) chk16a[(r - 8) * c.vocab ..][0..c.vocab] else chk16b[(r - 24) * c.vocab ..][0..c.vocab];
            if (argmaxF32(want) != argmaxF32(got)) pf_vs_chk_mm += 1;
            for (want, got) |w_v, g_v| pf_vs_chk_max = @max(pf_vs_chk_max, @abs(w_v - g_v));
        }
        try testing.expectEqual(@as(usize, 0), pf_vs_chk_mm);
        try testing.expect(pf_vs_chk_max <= 5e-3);
    }

    var c_dec = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
    defer c_dec.deinit();
    var s_dec = try dory.state.Scratch.init(m.device, c, 1, 1, m.exl3ScratchBytes(1));
    defer s_dec.deinit();
    const dec_row = try gpa.alloc(f32, c.vocab);
    defer gpa.free(dec_row);
    for (prompt40[0..12], 0..) |tok, pos| {
        try dory.run.forward(m, &c_dec, &s_dec, &.{tok}, pos, true, true, dec_row);
        const want = if (m.exl3_nax == null)
            pf_logits[pos * c.vocab ..][0..c.vocab]
        else if (pos < 8)
            chk8[pos * c.vocab ..][0..c.vocab]
        else
            chk16a[(pos - 8) * c.vocab ..][0..c.vocab];
        for (want, dec_row) |w_v, g_v| try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
    }
    std.debug.print("[dory-metal EXL3 K3/K5/mixed+K5-head] 0-ULP bit-exact m=1 == m=8 == m=16 (and == m=40 on M3 / <=5e-3 on NAX 8SG-vs-4SG)\n", .{});

    // Shared-suh == unshared-suh bit-exact (0 ULP) including mixed-bit sublayers
    var c_sh = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
    defer c_sh.deinit();
    const sh_logits = try gpa.alloc(f32, 16 * c.vocab);
    defer gpa.free(sh_logits);
    try dory.run.forward(m, &c_sh, &s_pf, prompt40[0..16], 0, true, true, sh_logits);
    for (m.weights.subs) |*sub| switch (sub.*) {
        .attn => |*a_sub| a_sub.shared_qkvg_suh = false,
        .mlp => |*p_sub| p_sub.shared_gu_suh = false,
    };
    var c_un = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
    defer c_un.deinit();
    const un_logits = try gpa.alloc(f32, 16 * c.vocab);
    defer gpa.free(un_logits);
    try dory.run.forward(m, &c_un, &s_pf, prompt40[0..16], 0, true, true, un_logits);
    for (sh_logits, un_logits) |w_v, g_v| try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
    for (m.weights.subs) |*sub| switch (sub.*) {
        .attn => |*a_sub| a_sub.shared_qkvg_suh = true,
        .mlp => |*p_sub| p_sub.shared_gu_suh = true,
    };
    std.debug.print("[dory-metal EXL3 K3/K5/mixed shared-suh] bit-exact 0-ULP parity vs unshared-suh\n", .{});

    // Verify fused EXL3-K5 m=1 and m>=2.
    {
        const argmax_buf = try m.device.buffer(40 * 4, mtl.ResourceOptions.shared);
        defer argmax_buf.deinit();
        var c_am = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c_am.deinit();
        for (prompt40[0..4], 0..) |tok, pos| {
            s_dec.ids.slice(u32, 1)[0] = tok;
            const cb = m.queue.commandBuffer();
            try dory.run.encode(cb, m, &s_dec, &.{.{ .cache = &c_am, .p0 = pos, .rows = 1 }}, .{
                .head0 = 0,
                .heads = 1,
                .argmax_dst = dory.run.b(argmax_buf),
                .skip_logits = true,
                .force_decode_attn = true,
            });
            cb.commit();
            cb.wait();
            try testing.expect(cb.failure() == null);
            const want_id = argmaxF32(pf_logits[pos * c.vocab ..][0..c.vocab]);
            const got_id = argmax_buf.slice(u32, 1)[0];
            try testing.expectEqual(want_id, got_id);
        }
        for ([_]usize{ 2, 15, 16, 40 }) |nr| {
            c_am.len = 0;
            @memcpy(s_pf.ids.slice(u32, nr), prompt40[0..nr]);
            const cb = m.queue.commandBuffer();
            try dory.run.encode(cb, m, &s_pf, &.{.{ .cache = &c_am, .p0 = 0, .rows = nr }}, .{
                .head0 = 0,
                .heads = nr,
                .argmax_dst = dory.run.b(argmax_buf),
                .skip_logits = true,
                .force_decode_attn = true,
            });
            cb.commit();
            cb.wait();
            try testing.expect(cb.failure() == null);
            const got = argmax_buf.slice(u32, nr);
            for (0..nr) |r| {
                const want_id = argmaxF32(pf_logits[r * c.vocab ..][0..c.vocab]);
                try testing.expectEqual(want_id, got[r]);
            }
        }
        std.debug.print("[dory-metal EXL3-K5 head fused argmax m=1/2/15/16/40] 77/77 exact match vs full FP32 logits\n", .{});
    }

    // 2DSD-DFlash NVFP4 drafter over EXL3-K5 target + EXL3-K5 lm_head + 40-token prompt absorb (tests nvfp4_m3_pf!)
    const feature_layers = [_]usize{ 1, 2, 3, 4, 5 };
    var tmp_d = testing.tmpDir(.{});
    defer tmp_d.cleanup();
    try writeDFlash2Nvfp4Checkpoint(arena.allocator(), io, tmp_d.dir, c, 3, 16, &feature_layers, 0xDF1A5455);
    const draft_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_d.sub_path });

    const plain_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 96, .streams = 2, .budget = 2 << 30 });
    defer plain_be.deinit();
    const plain_toks = try runGreedyStream(gpa, io, plain_be.facts(), plain_be.backend(), &prompt40, 16, null);
    defer gpa.free(plain_toks);

    const dc = try dory.dflash2.Drafter.readConfig(gpa, io, draft_dir, &m.config);
    const drafter = try dory.dflash2.Drafter.init(gpa, io, m, draft_dir, dc);
    defer drafter.deinit();
    if (!m.device.tensorUnits()) {
        try testing.expect(drafter.s.exl3_head != null);
        try testing.expect(drafter.nvfp4_m3 != null);
    }

    const draft_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 96, .streams = 2, .budget = 2 << 30 });
    defer draft_be.deinit();
    var wrap = try dory.dflash2_config.wrap(gpa, draft_be.backend(), drafter.drafter());
    defer wrap.deinit();
    var drafted_rows: u64 = 0;
    const draft_toks = try runGreedyStream(gpa, io, wrap.facts(draft_be.facts()), wrap.backend(), &prompt40, 16, &drafted_rows);
    defer gpa.free(draft_toks);
    try testing.expect(drafted_rows > 0);
    try testing.expectEqualSlices(u32, plain_toks, draft_toks);
    std.debug.print("[dory-metal 2DSD-DFlash + EXL3-K5 head prompt40] drafted_rows={d} tokens={d} exact_match=true\n", .{ drafted_rows, draft_toks.len });
}
