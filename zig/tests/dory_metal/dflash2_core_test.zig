//! 2DSD-DFlash NVFP4 drafter parity across BF16, EXL3+FP8, and EXL3-K5 heads.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const bfr = tf.bf16_round;
const testing = std.testing;
const h = @import("helpers.zig");
const fx = @import("exl3_fixtures.zig");
const tinyConfig = h.tinyConfig;
const dh256Config = h.dh256Config;
const argmaxF32 = h.argmaxF32;
const argmaxF64 = h.argmaxF64;
const runStream = h.runStream;
const runGreedyStream = h.runGreedyStream;
const writeExl3Fp8Option3aCheckpoint = fx.writeExl3Fp8Option3aCheckpoint;
const writeExl3FlagshipCheckpoint = fx.writeExl3FlagshipCheckpoint;
const dfx = @import("dflash2_fixtures.zig");
const writeDFlash2Nvfp4Checkpoint = dfx.writeDFlash2Nvfp4Checkpoint;

test "Dory Metal 2DSD-DFlash NVFP4 drafter matches plain target exact token parity (EXL3+FP8 DH=256 and BF16 DH=16)" {
    const gpa = testing.allocator;
    const io = testing.io;
    const prompt = [_]u32{ 1, 7, 30, 2, 19, 4, 4, 25, 11, 0, 31, 8 };
    const feature_layers = [_]usize{ 0, 1, 3, 5, 7 };

    // Part A: Option 3a EXL3-K4 + 128x128 Block-FP8 DH=256 target + 5-layer NVFP4 2DSD-DFlash.
    {
        var c_base = dh256Config(4);
        c_base.quant = .exl3;
        var rw = try dory.ref.random(gpa, c_base, dory.ref_fixture.seed + 7);
        defer rw.deinit();

        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        var tmp_t = testing.tmpDir(.{});
        defer tmp_t.cleanup();
        try writeExl3Fp8Option3aCheckpoint(arena.allocator(), io, tmp_t.dir, c_base, &rw);
        var tmp_d = testing.tmpDir(.{});
        defer tmp_d.cleanup();
        try writeDFlash2Nvfp4Checkpoint(arena.allocator(), io, tmp_d.dir, c_base, 5, 16, &feature_layers, 0xDF1A5420);

        const cwd = try std.process.currentPathAlloc(io, arena.allocator());
        const target_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_t.sub_path });
        const draft_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_d.sub_path });

        for ([_]usize{ 2, 4 }) |loops| {
            const m = try dory.Model.load(gpa, io, target_dir, loops);
            defer m.deinit();

            const plain_be = try dory.backend.Metal.init(gpa, m, .{
                .capacity = 64,
                .streams = 2,
                .budget = 2 << 30,
            });
            defer plain_be.deinit();
            const plain_toks = try runGreedyStream(gpa, io, plain_be.facts(), plain_be.backend(), &prompt, 24, null);
            defer gpa.free(plain_toks);
            try testing.expectEqual(@as(usize, 24), plain_toks.len);

            const dc = try dory.dflash2.Drafter.readConfig(gpa, io, draft_dir, &m.config);
            try testing.expectEqual(@as(u32, 5), dc.layers);
            try testing.expectEqual(@as(u32, 16), dc.block);
            try testing.expectEqual(@as(u32, 5), dc.tap_count);
            const drafter = try dory.dflash2.Drafter.init(gpa, io, m, draft_dir, dc);
            defer drafter.deinit();
            if (m.device.tensorUnits()) {
                try testing.expect(drafter.nvfp4_nax != null);
            } else {
                try testing.expect(drafter.nvfp4_m3 != null);
            }

            const draft_be = try dory.backend.Metal.init(gpa, m, .{
                .capacity = 64,
                .streams = 2,
                .budget = 2 << 30,
            });
            defer draft_be.deinit();
            var wrap = try dory.dflash2_config.wrap(gpa, draft_be.backend(), drafter.drafter());
            defer wrap.deinit();
            try draft_be.warm();
            try testing.expect(draft_be.timed);

            var drafted_rows: u64 = 0;
            const draft_toks = try runGreedyStream(gpa, io, wrap.facts(draft_be.facts()), wrap.backend(), &prompt, 24, &drafted_rows);
            defer gpa.free(draft_toks);

            std.debug.print("[dory-metal 2DSD-DFlash EXL3+FP8 DH=256 R={d}] drafted_rows={d} tokens={d} exact_match=true\n", .{ loops, drafted_rows, draft_toks.len });
            try testing.expect(drafted_rows > 0);
            try testing.expectEqualSlices(u32, plain_toks, draft_toks);

            // Direct multi-row accept verification: verify 4 rows.
            if (loops == 4) {
                var s_acc = try tf.lanes.Stream.init(gpa, .{ .id = "dory-multi-accept", .prompt = &prompt, .max_new = 16 });
                defer s_acc.deinit(gpa);
                const wbe = wrap.backend();
                try wbe.prefill(&s_acc);
                defer wbe.release(&s_acc);
                const h0 = try wbe.first(&s_acc, prompt.len);
                const t0 = try wbe.read(h0);
                try testing.expectEqual(plain_toks[0], t0);

                // First draft absorbs last prompt row (row 11) and holds 15 drafts
                try wbe.draft(&.{.{ .stream = &s_acc, .position = prompt.len + 1, .depth = 15, .first = .{ .value = t0 }, .follow = &.{}, .rows = null, .start = 0 }});
                var held15: [15]u32 = undefined;
                try wbe.vtable.held.?(wbe.ptr, &s_acc, &held15);
                for (held15) |tok| try testing.expect(tok < m.config.vocab);

                // Verify a 4-row window using ground-truth next 3 tokens as drafts.
                const pos4 = [_]u64{ prompt.len + 1, prompt.len + 2, prompt.len + 3, prompt.len + 4 };
                var sampled4: [4]u32 = undefined;
                var drafts3: [3]u32 = undefined;
                const win = tf.lanes.backend.Window{
                    .stream = &s_acc,
                    .pending = plain_toks[0],
                    .tokens = plain_toks[1..4],
                    .held = 0,
                    .parents = null,
                    .positions = &pos4,
                };
                var ver = [_]tf.lanes.backend.Verified{.{ .sampled = &sampled4, .drafts = &drafts3 }};
                try wbe.verify(&.{win}, &ver);
                try testing.expectEqualSlices(u32, plain_toks[1..5], &sampled4);
                try wbe.keep(&.{win}, &.{&.{ 0, 1, 2, 3 }});

                // Absorb all 4 accepted rows and hold 15 next drafts
                try wbe.draft(&.{.{
                    .stream = &s_acc,
                    .position = prompt.len + 5,
                    .depth = 15,
                    .start = prompt.len,
                    .rows = &.{ 0, 1, 2, 3 },
                    .follow = plain_toks[1..5],
                }});
                try wbe.vtable.held.?(wbe.ptr, &s_acc, &held15);
                for (held15) |tok| try testing.expect(tok < m.config.vocab);
                std.debug.print("[dory-metal 2DSD-DFlash multi-row accept] 4/4 kept, 4-row tap absorb + 15-draft hold verified\n", .{});
            }
        }
    }

    // Part B: BF16 DH=16 target + 2-layer NVFP4 2DSD-DFlash.
    {
        const c_bf16 = tinyConfig(2);
        var rw = try dory.ref.random(gpa, c_bf16, dory.ref_fixture.seed + 19);
        defer rw.deinit();

        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        var tmp_d = testing.tmpDir(.{});
        defer tmp_d.cleanup();
        try writeDFlash2Nvfp4Checkpoint(arena.allocator(), io, tmp_d.dir, c_bf16, 2, 16, &feature_layers, 0xDF1A5416);
        const cwd = try std.process.currentPathAlloc(io, arena.allocator());
        const draft_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_d.sub_path });

        const m = try dory.Model.fromRef(gpa, c_bf16, &rw);
        defer m.deinit();

        const plain_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 64, .streams = 2, .budget = 1 << 30 });
        defer plain_be.deinit();
        const plain_toks = try runGreedyStream(gpa, io, plain_be.facts(), plain_be.backend(), &prompt, 16, null);
        defer gpa.free(plain_toks);

        const dc = try dory.dflash2.Drafter.readConfig(gpa, io, draft_dir, &m.config);
        const drafter = try dory.dflash2.Drafter.init(gpa, io, m, draft_dir, dc);
        defer drafter.deinit();

        const draft_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 64, .streams = 2, .budget = 1 << 30 });
        defer draft_be.deinit();
        var wrap = try dory.dflash2_config.wrap(gpa, draft_be.backend(), drafter.drafter());
        defer wrap.deinit();

        var drafted_rows: u64 = 0;
        const draft_toks = try runGreedyStream(gpa, io, wrap.facts(draft_be.facts()), wrap.backend(), &prompt, 16, &drafted_rows);
        defer gpa.free(draft_toks);

        std.debug.print("[dory-metal 2DSD-DFlash BF16 DH=16 R=2] drafted_rows={d} tokens={d} exact_match=true\n", .{ drafted_rows, draft_toks.len });
        try testing.expect(drafted_rows > 0);
        try testing.expectEqualSlices(u32, plain_toks, draft_toks);
    }
}

test "Dory Metal mixed EXL3-K3/K4 + EXL3-K3 embed + Head.exl3 K5 (folded logit_scale + DFlash2) parity vs ref.zig" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c_base = dh256Config(2);
    c_base.quant = .exl3;

    var rw = try dory.ref.random(gpa, c_base, dory.ref_fixture.seed + 33);
    defer rw.deinit();

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeExl3FlagshipCheckpoint(arena.allocator(), io, tmp.dir, c_base, &rw, false);
    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const dir_path = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });

    // Prompt of 40 tokens to exercise m16, m32 (24 rows), and pf (40 rows) across K3/K4/K5!
    var long_prompt: [40]u32 = undefined;
    for (&long_prompt, 0..) |*tok, idx| tok.* = @intCast((idx * 17 + 5) % c_base.vocab);

    for ([_]usize{ 1, 2, 4 }) |loops| {
        const c = try c_base.withLoops(loops);
        const m = try dory.Model.load(gpa, io, dir_path, loops);
        defer m.deinit();

        try testing.expectEqual(dory.config.Quant.exl3, m.config.quant);
        try testing.expect(m.weights.embed == .exl3 and m.weights.embed.exl3.halves == 6);
        try testing.expect(m.weights.head == .exl3 and m.weights.head.exl3.matrix.width.halves == 10);
        try testing.expect(m.fp8_head == null);
        if (m.device.tensorUnits()) try testing.expect(m.exl3_nax != null);

        // 1. Direct 0-ULP check of EXL3-K3 embed + Head.exl3 K5 rot_f32 vs fused rot_argmax across 1, 12, 24.
        if (loops == 1) {
            const emb = m.weights.embed.exl3;
            const ids_buf = try m.device.buffer(c.vocab * 4, mtl.ResourceOptions.shared);
            defer ids_buf.deinit();
            for (ids_buf.slice(u32, c.vocab), 0..) |*slot, tok| slot.* = @intCast(tok);
            const out_buf = try m.device.buffer(c.vocab * c.hidden * 2, mtl.ResourceOptions.shared);
            defer out_buf.deinit();
            const cb = m.queue.commandBuffer();
            const e = cb.compute(.serial);
            e.setPipeline(m.pipe(.embed_exl3));
            e.setBuffer(ids_buf, 0, 0);
            e.setBuffer(emb.trellis, emb.trellis_off, 1);
            e.setBuffer(emb.suh, emb.suh_off, 2);
            e.setBuffer(emb.svh, emb.svh_off, 3);
            const e_args = extern struct { rows: u32, width: u32, halves: u32, codebook: u32 }{
                .rows = @intCast(c.vocab),
                .width = @intCast(c.hidden),
                .halves = emb.halves,
                .codebook = emb.codebook,
            };
            e.setValue(e_args, 4);
            e.setBuffer(out_buf, 0, 5);
            e.dispatchGroups(mtl.Size.of(c.hidden / 128, c.vocab, 1), mtl.Size.of(32, 1, 1));
            e.end();
            cb.commit();
            cb.wait();
            try testing.expect(cb.failure() == null);
            var emb_ulp_diffs: usize = 0;
            for (out_buf.slice(u16, c.vocab * c.hidden), rw.embed) |g_u16, want_f64| {
                if (g_u16 != bfr.bits(@floatCast(want_f64))) emb_ulp_diffs += 1;
            }
            try testing.expectEqual(@as(usize, 0), emb_ulp_diffs);
            std.debug.print("[dory-metal EXL3-K3 embed] 0-ULP exact across all {d} BF16 elements\n", .{c.vocab * c.hidden});

            // Verify Head.exl3 K5 logits + fused tf_dory_exl3_head_rot_argmax on 1, 12, 24 (m32), 40 (pf) rows
            const rot_buf = try m.device.buffer(m.exl3ScratchBytes(40), mtl.ResourceOptions.private);
            defer rot_buf.deinit();
            const raw_buf = try m.device.buffer(40 * c.vocab * 2, mtl.ResourceOptions.private);
            defer raw_buf.deinit();
            const logits_buf = try m.device.buffer(40 * c.vocab * 4, mtl.ResourceOptions.shared);
            defer logits_buf.deinit();
            const sums_buf = try m.device.buffer(40 * c.vocab * 4, mtl.ResourceOptions.private);
            defer sums_buf.deinit();
            const argmax_buf = try m.device.buffer(40 * 4, mtl.ResourceOptions.shared);
            defer argmax_buf.deinit();

            const f_logit: f64 = 1.0 / @as(f64, @as(f32, @floatCast(c.std)));
            for ([_]usize{ 1, 12, 24, 40 }) |nr| {
                const cb2 = m.queue.commandBuffer();
                const e2 = cb2.compute(.serial);
                try dory.run.encodeHeadLogits(e2, m, dory.run.b(out_buf), dory.run.b(raw_buf), dory.run.b(logits_buf), null, nr, false, dory.run.b(rot_buf), dory.run.b(sums_buf));
                try dory.run.encodeHeadLogits(e2, m, dory.run.b(out_buf), dory.run.b(raw_buf), null, dory.run.b(argmax_buf), nr, false, dory.run.b(rot_buf), dory.run.b(sums_buf));
                e2.end();
                cb2.commit();
                cb2.wait();
                try testing.expect(cb2.failure() == null);
                const got_l = logits_buf.slice(f32, nr * c.vocab);
                const got_a = argmax_buf.slice(u32, nr);
                var max_h: f64 = 0;
                for (0..nr) |r| {
                    const row_l = got_l[r * c.vocab ..][0..c.vocab];
                    try testing.expectEqual(@as(usize, got_a[r]), argmaxF32(row_l));
                    for (0..c.vocab) |v| {
                        var dot: f64 = 0;
                        for (0..c.hidden) |k| dot += rw.embed[r * c.hidden + k] * rw.head[v * c.hidden + k];
                        const want = dot * (@as(f64, bfr.value(bfr.bits(@floatCast(rw.logit_scale[v])))) * f_logit);
                        const diff = @abs(want - @as(f64, row_l[v]));
                        if (diff > max_h) max_h = diff;
                    }
                }
                try testing.expect(max_h < 2e-2);
                if (nr == 40) {
                    std.debug.print("[dory-metal Head.exl3 K5 folded] rows=1,12,24(m32),40(pf) max_abs={e:.3} fused_argmax_mismatches=0\n", .{max_h});
                }
            }
        }

        // 2. Full forward pass vs ref.zig across 12 (m16), 24 (m32), and 40 (pf) tokens
        const test_lens: []const usize = if (loops == 2) &.{ 12, 24, 40 } else &.{12};
        for (test_lens) |tlen| {
            const toks = long_prompt[0..tlen];
            var ref_st = try dory.ref.State.init(gpa, c, tlen + 16, .per_loop);
            defer ref_st.deinit();
            const ref_logits = try dory.ref.forward(gpa, &rw, &ref_st, toks, 0, .{ .round = true });
            defer gpa.free(ref_logits);

            var cache = try dory.state.Cache.init(m.device, c, m.sched, tlen + 16, m.sliding_ring);
            defer cache.deinit();
            var scratch = try dory.state.Scratch.init(m.device, c, tlen, tlen, m.exl3ScratchBytes(tlen));
            defer scratch.deinit();
            const gpu_logits = try gpa.alloc(f32, tlen * c.vocab);
            defer gpa.free(gpu_logits);
            try dory.run.forward(m, &cache, &scratch, toks, 0, true, false, gpu_logits);

            var max_abs: f64 = 0;
            var mismatches: usize = 0;
            for (0..tlen) |r| {
                const ref_row = ref_logits[r * c.vocab ..][0..c.vocab];
                const gpu_row = gpu_logits[r * c.vocab ..][0..c.vocab];
                const ri = argmaxF64(ref_row);
                const gi = argmaxF32(gpu_row);
                if (ri != gi and (ref_row[ri] - ref_row[gi]) > 1e-2) mismatches += 1;
                for (ref_row, gpu_row) |rv, gv| {
                    try testing.expect(std.math.isFinite(gv));
                    const diff = @abs(rv - @as(f64, gv));
                    if (diff > max_abs) max_abs = diff;
                }
            }
            std.debug.print("[dory-metal mixed K3/K4 + K5 Head R={d} rows={d}] max_abs_vs_ref={e:.3} argmax_mismatches={d}\n", .{ loops, tlen, max_abs, mismatches });
            try testing.expect(max_abs < 6e-2);
            try testing.expectEqual(@as(usize, 0), mismatches);
        }
    }

    // 3. Pre-folded Head.exl3 K5 checkpoint (no lm_head.logit_scale on disk) + 2DSD-DFlash exact token parity
    {
        var rw_pf = try dory.ref.random(gpa, c_base, dory.ref_fixture.seed + 41);
        defer rw_pf.deinit();
        var tmp_pf = testing.tmpDir(.{});
        defer tmp_pf.cleanup();
        try writeExl3FlagshipCheckpoint(arena.allocator(), io, tmp_pf.dir, c_base, &rw_pf, true);
        const pf_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_pf.sub_path });

        const m = try dory.Model.load(gpa, io, pf_dir, 2);
        defer m.deinit();
        try testing.expect(m.weights.head == .exl3 and m.weights.head.exl3.matrix.width.halves == 10);

        const toks = long_prompt[0..12];
        var ref_st = try dory.ref.State.init(gpa, m.config, 32, .per_loop);
        defer ref_st.deinit();
        const ref_logits = try dory.ref.forward(gpa, &rw_pf, &ref_st, toks, 0, .{ .round = true });
        defer gpa.free(ref_logits);

        var cache = try dory.state.Cache.init(m.device, m.config, m.sched, 32, m.sliding_ring);
        defer cache.deinit();
        var scratch = try dory.state.Scratch.init(m.device, m.config, 12, 12, m.exl3ScratchBytes(12));
        defer scratch.deinit();
        const gpu_logits = try gpa.alloc(f32, 12 * m.config.vocab);
        defer gpa.free(gpu_logits);
        try dory.run.forward(m, &cache, &scratch, toks, 0, true, false, gpu_logits);

        var mismatches: usize = 0;
        for (0..12) |r| {
            const ref_row = ref_logits[r * m.config.vocab ..][0..m.config.vocab];
            const gpu_row = gpu_logits[r * m.config.vocab ..][0..m.config.vocab];
            const ri = argmaxF64(ref_row);
            const gi = argmaxF32(gpu_row);
            if (ri != gi and (ref_row[ri] - ref_row[gi]) > 1e-2) mismatches += 1;
        }
        try testing.expectEqual(@as(usize, 0), mismatches);

        // Verify 2DSD-DFlash2 drafter sharing Head.exl3 K5 target produces exact token parity
        const feature_layers = [_]usize{ 0, 1, 3, 5, 7 };
        var tmp_d = testing.tmpDir(.{});
        defer tmp_d.cleanup();
        try writeDFlash2Nvfp4Checkpoint(arena.allocator(), io, tmp_d.dir, c_base, 5, 16, &feature_layers, 0xDF1A5455);
        const draft_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_d.sub_path });

        const plain_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 64, .streams = 2, .budget = 2 << 30 });
        defer plain_be.deinit();
        const plain_toks = try runGreedyStream(gpa, io, plain_be.facts(), plain_be.backend(), toks, 24, null);
        defer gpa.free(plain_toks);

        const dc = try dory.dflash2.Drafter.readConfig(gpa, io, draft_dir, &m.config);
        const drafter = try dory.dflash2.Drafter.init(gpa, io, m, draft_dir, dc);
        defer drafter.deinit();
        const draft_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 64, .streams = 2, .budget = 2 << 30 });
        defer draft_be.deinit();
        var wrap = try dory.dflash2_config.wrap(gpa, draft_be.backend(), drafter.drafter());
        defer wrap.deinit();
        try draft_be.warm();

        var drafted_rows: u64 = 0;
        const draft_toks = try runGreedyStream(gpa, io, wrap.facts(draft_be.facts()), wrap.backend(), toks, 24, &drafted_rows);
        defer gpa.free(draft_toks);
        try testing.expect(drafted_rows > 0);
        try testing.expectEqualSlices(u32, plain_toks, draft_toks);
        std.debug.print("[dory-metal pre-folded Head.exl3 K5 + 2DSD-DFlash R=2] drafted_rows={d} tokens={d} exact_match=true\n", .{ drafted_rows, draft_toks.len });

        // Verify Head.exl3 K5 + GPU zero-readback sampling (T=1.0, top_p=0.95): plain == dflash bit-exact
        const samp_k5: tf.lanes.Sampling = .{ .seed = 42, .temperature = 1.0, .top_k = 0, .top_p = 0.95 };
        const plain_samp = try runStream(gpa, io, plain_be.facts(), plain_be.backend(), toks, 24, samp_k5, null);
        defer gpa.free(plain_samp);
        var drafted_samp_rows: u64 = 0;
        const draft_samp = try runStream(gpa, io, wrap.facts(draft_be.facts()), wrap.backend(), toks, 24, samp_k5, &drafted_samp_rows);
        defer gpa.free(draft_samp);
        try testing.expect(drafted_samp_rows > 0);
        try testing.expectEqualSlices(u32, plain_samp, draft_samp);
        std.debug.print("[dory-metal pre-folded Head.exl3 K5 + GPU sample T=1.0 top_p=0.95] drafted_rows={d} tokens={d} exact_match=true\n", .{ drafted_samp_rows, draft_samp.len });
    }
}
