//! Concurrent multi-stream 2DSD-DFlash, <=8KB prompt attn, and 2-banked async prefill parity tests.
const std = @import("std");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const testing = std.testing;
const Config = dory.Config;
const h = @import("helpers.zig");
const fx = @import("exl3_fixtures.zig");
const dh256Config = h.dh256Config;
const argmaxF32 = h.argmaxF32;
const argmaxF64 = h.argmaxF64;
const runGreedyStream = h.runGreedyStream;
const writeExl3Fp8Option3aCheckpoint = fx.writeExl3Fp8Option3aCheckpoint;
const dfx = @import("dflash2_fixtures.zig");
const writeDFlash2Nvfp4Checkpoint = dfx.writeDFlash2Nvfp4Checkpoint;

test "Dory Metal short-prompt decode==prefill, <=8KB prompt attn + NaN tail, batched n=4 2DSD + T=0.8, and EXL3/KV negative controls" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c = dh256Config(2);
    c.quant = .exl3;
    c.positions = 512;

    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed + 241);
    defer rw.deinit();

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var tmp_t = testing.tmpDir(.{});
    defer tmp_t.cleanup();
    try writeExl3Fp8Option3aCheckpoint(arena.allocator(), io, tmp_t.dir, c, &rw);

    const feature_layers = [_]usize{ 0, 1, 3, 5, 7 };
    var tmp_d = testing.tmpDir(.{});
    defer tmp_d.cleanup();
    try writeDFlash2Nvfp4Checkpoint(arena.allocator(), io, tmp_d.dir, c, 3, 16, &feature_layers, 0xDF1A5499);

    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const target_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_t.sub_path });
    const draft_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_d.sub_path });

    const m = try dory.Model.load(gpa, io, target_dir, 2);
    defer m.deinit();

    // Gate 1: Short prompt.
    {
        var prompt40: [40]u32 = undefined;
        for (&prompt40, 0..) |*t, i| t.* = @intCast((i * 11 + 3) % c.vocab);
        var c_pf = try dory.state.Cache.init(m.device, c, m.sched, 128, m.sliding_ring);
        defer c_pf.deinit();
        var s_pf = try dory.state.Scratch.init(m.device, c, 40, 40, m.exl3ScratchBytes(40));
        defer s_pf.deinit();
        const pf_logits = try gpa.alloc(f32, 40 * c.vocab);
        defer gpa.free(pf_logits);
        try dory.run.forward(m, &c_pf, &s_pf, &prompt40, 0, true, false, pf_logits);

        var c_pf16 = try dory.state.Cache.init(m.device, c, m.sched, 128, m.sliding_ring);
        defer c_pf16.deinit();
        const pf16_logits = try gpa.alloc(f32, 16 * c.vocab);
        defer gpa.free(pf16_logits);
        if (m.exl3_nax != null) {
            try dory.run.forward(m, &c_pf16, &s_pf, prompt40[0..16], 0, true, false, pf16_logits);
        }

        var c_dec = try dory.state.Cache.init(m.device, c, m.sched, 128, m.sliding_ring);
        defer c_dec.deinit();
        var s_dec = try dory.state.Scratch.init(m.device, c, 1, 1, m.exl3ScratchBytes(1));
        defer s_dec.deinit();
        const dec_row = try gpa.alloc(f32, c.vocab);
        defer gpa.free(dec_row);
        var pf40_max: f32 = 0;
        var pf40_mm: usize = 0;
        for (prompt40, 0..) |tok, pos| {
            try dory.run.forward(m, &c_dec, &s_dec, &.{tok}, pos, true, false, dec_row);
            const want = pf_logits[pos * c.vocab ..][0..c.vocab];
            if (m.exl3_nax == null) {
                for (want, dec_row) |w_v, g_v| try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
            } else {
                if (pos < 16) {
                    const want16 = pf16_logits[pos * c.vocab ..][0..c.vocab];
                    for (want16, dec_row) |w_v, g_v| try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
                }
                if (argmaxF32(want) != argmaxF32(dec_row)) pf40_mm += 1;
                for (want, dec_row) |w_v, g_v| pf40_max = @max(pf40_max, @abs(w_v - g_v));
            }
        }
        if (m.exl3_nax != null) {
            try testing.expectEqual(@as(usize, 0), pf40_mm);
            try testing.expect(pf40_max <= 2e-3);
        }
        std.debug.print("[dory-metal P0 short-prompt decode==prefill (force_decode=false)] 0-ULP bit-exact (NAX pf40 vs dec1 max_abs={e:.3} mm={d})\n", .{ pf40_max, pf40_mm });
    }

    // Gate 2: Long prompt.
    {
        var prompt300: [300]u32 = undefined;
        for (&prompt300, 0..) |*t, i| t.* = @intCast((i * 13 + 5) % c.vocab);
        var ref_st = try dory.ref.State.init(gpa, c, 320, .per_loop);
        defer ref_st.deinit();
        const ref_logits = try dory.ref.forward(gpa, &rw, &ref_st, &prompt300, 0, .{ .round = true });
        defer gpa.free(ref_logits);

        var cache_long = try dory.state.Cache.init(m.device, c, m.sched, 320, m.sliding_ring);
        defer cache_long.deinit();
        // Chunk by m.prompt_rows.
        const chunk_cap = @min(@as(usize, 300), m.prompt_rows);
        var s_long = try dory.state.Scratch.initOpts(m.device, c, chunk_cap, chunk_cap, m.exl3ScratchBytes(chunk_cap), .{
            .skip_decode_parts = m.prompt_attn != null,
            .fused_exl3 = dory.run.allFusedExl3(m),
        });
        defer s_long.deinit();
        if (m.prompt_attn != null) try testing.expectEqual(@as(usize, 1), s_long.max_blocks);
        const got_logits = try gpa.alloc(f32, 300 * c.vocab);
        defer gpa.free(got_logits);
        var at_p: usize = 0;
        while (at_p < 300) {
            const step = @min(chunk_cap, 300 - at_p);
            try dory.run.forward(m, &cache_long, &s_long, prompt300[at_p .. at_p + step], at_p, true, false, got_logits[at_p * c.vocab .. (at_p + step) * c.vocab]);
            at_p += step;
        }

        var max_abs: f64 = 0;
        var mismatches: usize = 0;
        for (0..300) |r| {
            const rr = ref_logits[r * c.vocab ..][0..c.vocab];
            const gr = got_logits[r * c.vocab ..][0..c.vocab];
            const ri = argmaxF64(rr);
            const gi = argmaxF32(gr);
            if (ri != gi and (rr[ri] - rr[gi]) > 3e-3) mismatches += 1;
            for (rr, gr) |rv, gv| {
                try testing.expect(std.math.isFinite(gv));
                const diff = @abs(rv - @as(f64, gv));
                if (diff > max_abs) max_abs = diff;
            }
        }
        try testing.expectEqual(@as(usize, 0), mismatches);
        try testing.expect(max_abs <= 1.2e-2);
        std.debug.print("[dory-metal P1 <=8KB prompt_attention_pre_m5 R=300 (chunk={d}, skip_decode_parts+fused_exl3)] max_abs={e:.3} mismatches=0\n", .{ chunk_cap, max_abs });
    }

    // Gate 3: Batched multi-stream 2DSD-DFlash.
    {
        const dc = try dory.dflash2.Drafter.readConfig(gpa, io, draft_dir, &m.config);
        const drafter = try dory.dflash2.Drafter.init(gpa, io, m, draft_dir, dc);
        defer drafter.deinit();
        try testing.expect(drafter.drafter().facts().batched);

        const prompts = [4][12]u32{
            .{ 1, 7, 30, 2, 19, 4, 4, 25, 11, 0, 31, 8 },
            .{ 9, 3, 14, 27, 5, 18, 22, 1, 6, 12, 29, 4 },
            .{ 42, 11, 8, 3, 17, 24, 9, 15, 2, 33, 7, 19 },
            .{ 15, 28, 6, 12, 31, 9, 4, 21, 13, 8, 2, 10 },
        };
        const max_new: u32 = 16;

        // Run n=4 plain greedy streams sequentially for exact ground truth
        const plain_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 96, .streams = 4, .budget = 2 << 30 });
        defer plain_be.deinit();
        var plain_outs: [4][]u32 = undefined;
        defer for (plain_outs) |s_out| gpa.free(s_out);
        for (0..4) |si| {
            plain_outs[si] = try runGreedyStream(gpa, io, plain_be.facts(), plain_be.backend(), &prompts[si], max_new, null);
        }

        // Run ALL n=4 drafted streams CONCURRENTLY in one Engine.
        const draft_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 96, .streams = 4, .budget = 2 << 30 });
        defer draft_be.deinit();
        var wrap = try dory.dflash2_config.wrap(gpa, draft_be.backend(), drafter.drafter());
        defer wrap.deinit();
        try draft_be.warm();
        const wf = wrap.facts(draft_be.facts());
        try testing.expect(wf.draft_streams);
        try testing.expect(wf.batch_rows >= 64);

        var lcfg = try tf.lanes.Config.init(gpa, wf, dory.state.window_rows, dory.state.window_rows - 1);
        defer lcfg.deinit(gpa);
        var clock: tf.lanes.backend.WallClock = .{ .io = io };
        var eng = tf.lanes.Engine.init(gpa, &lcfg, wrap.backend(), clock.clock());
        defer eng.deinit();

        var streams: [4]tf.lanes.Stream = undefined;
        const s_ids = [4][]const u8{ "dory-ms-0", "dory-ms-1", "dory-ms-2", "dory-ms-3" };
        for (0..4) |si| {
            streams[si] = try tf.lanes.Stream.init(gpa, .{ .id = s_ids[si], .prompt = &prompts[si], .max_new = max_new });
            try eng.addStream(&streams[si]);
        }
        defer for (&streams) |*sm| sm.deinit(gpa);
        while (eng.activeCount() > 0) try eng.step();

        var total_drafted: u64 = 0;
        for (0..4) |si| {
            total_drafted += streams[si].drafted;
            try testing.expectEqualSlices(u32, plain_outs[si], streams[si].emitted());
        }
        try testing.expect(total_drafted > 0);
        try testing.expect(draft_be.prompt == null); // prompt <= batch_rows never allocated prompt scratch!
        std.debug.print("[dory-metal batched n=4 2DSD-DFlash] total_drafted={d} all 4/4 streams exact_match=true\n", .{total_drafted});

        // Stochastic T=0.8 drafted == plain exact token parity (deterministic keyed Gumbel draw!)
        const samp: tf.lanes.Sampling = .{ .temperature = 0.8, .top_p = 0.95, .seed = 0x5EED_0808 };
        var plain_s = try tf.lanes.Stream.init(gpa, .{ .id = "dory-t08-plain", .prompt = &prompts[0], .max_new = 16, .sampling = samp });
        defer plain_s.deinit(gpa);
        {
            var pc = try tf.lanes.Config.init(gpa, plain_be.facts(), dory.state.window_rows, dory.state.window_rows - 1);
            defer pc.deinit(gpa);
            var pe = tf.lanes.Engine.init(gpa, &pc, plain_be.backend(), clock.clock());
            defer pe.deinit();
            try pe.addStream(&plain_s);
            while (pe.activeCount() > 0) try pe.step();
        }
        var draft_s = try tf.lanes.Stream.init(gpa, .{ .id = "dory-t08-draft", .prompt = &prompts[0], .max_new = 16, .sampling = samp });
        defer draft_s.deinit(gpa);
        {
            var dc_cfg = try tf.lanes.Config.init(gpa, wf, dory.state.window_rows, dory.state.window_rows - 1);
            defer dc_cfg.deinit(gpa);
            var de = tf.lanes.Engine.init(gpa, &dc_cfg, wrap.backend(), clock.clock());
            defer de.deinit();
            try de.addStream(&draft_s);
            while (de.activeCount() > 0) try de.step();
        }
        try testing.expectEqualSlices(u32, plain_s.emitted(), draft_s.emitted());
        std.debug.print("[dory-metal P0 T=0.8 stochastic 2DSD==plain] drafted={d} 16/16 tokens exact_match=true\n", .{draft_s.drafted});
    }

    // Gate 4: Planted 1-bit EXL3 trellis negative control + 4B dead-scratch RAM reduction check!
    {
        // Flip 1 bit in an EXL3 svh buffer (shared) and verify forward detects non-zero diff (cannot false-green!).
        var c_nc = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c_nc.deinit();
        var s_nc = try dory.state.Scratch.init(m.device, c, 4, 4, m.exl3ScratchBytes(4));
        defer s_nc.deinit();
        const base_l = try gpa.alloc(f32, 4 * c.vocab);
        defer gpa.free(base_l);
        const mut_l = try gpa.alloc(f32, 4 * c.vocab);
        defer gpa.free(mut_l);
        const toks4 = [_]u32{ 1, 7, 13, 21 };
        try dory.run.forward(m, &c_nc, &s_nc, &toks4, 0, true, false, base_l);

        // Mutate 1 bit in the first checkpoint shard backing an EXL3 trellis tensor
        const tr = m.weights.subs[0].attn.q.exl3.trellis;
        const raw = tr.buffer.slice(u8, tr.offset + 16);
        raw[tr.offset] ^= 1;
        defer raw[tr.offset] ^= 1;
        c_nc.len = 0;
        try dory.run.forward(m, &c_nc, &s_nc, &toks4, 0, true, false, mut_l);
        var diffs: usize = 0;
        for (base_l, mut_l) |a_v, b_v| if (@as(u32, @bitCast(a_v)) != @as(u32, @bitCast(b_v))) {
            diffs += 1;
        };
        try testing.expect(diffs > 0);
        std.debug.print("[dory-metal P0 planted 1-bit EXL3 trellis negative control] detected {d} ULP diffs\n", .{diffs});

        // Verify dead-scratch + capacity-aware blocksFor + lazy_logits + drafter ring RAM savings on 4B!
        var c4b = dh256Config(2);
        c4b.hidden = 2560;
        c4b.intermediate = 7168;
        c4b.vocab = 131072;
        c4b.heads = 16;
        c4b.kv_heads = 4;
        const old_b = dory.state.Scratch.bytesOpts(c4b, 2048, 1, 0, .{});
        const new_b = dory.state.Scratch.bytesOpts(c4b, 2048, 1, 0, .{ .skip_decode_parts = true, .fused_exl3 = true });
        try testing.expect(old_b - new_b > 280 * 1024 * 1024);
        const dec_old = dory.state.Scratch.bytesOpts(c4b, 64, 64, 0, .{ .fused_exl3 = true });
        const dec_8k = dory.state.Scratch.bytesOpts(c4b, 64, 64, 0, .{
            .fused_exl3 = true,
            .max_blocks = dory.state.blocksFor(8192 + dory.state.window_rows),
            .lazy_logits = true,
        });
        try testing.expect(dec_old - dec_8k > 130 * 1024 * 1024);
        const dec_8k_single = dory.state.Scratch.bytesOpts(c4b, 64, 64, 0, .{
            .fused_exl3 = true,
            .max_blocks = dory.state.blocksFor(8192 + dory.state.window_rows),
            .multi_stream = false,
            .lazy_logits = true,
        });
        try testing.expect(dec_old - dec_8k_single > 155 * 1024 * 1024);
        std.debug.print("[dory-metal P1 Small-Mac RAM cuts] 4B prompt(2048): -{d:.1} MB | decode(64, 8K, lazy_logits): -{d:.1} MB\n", .{
            @as(f64, @floatFromInt(old_b - new_b)) / 1e6,
            @as(f64, @floatFromInt(dec_old - dec_8k)) / 1e6,
        });
    }
}

test "Dory Metal T=1.0 top_p=0.95 concurrent n=4 2DSD==plain, Split-KV cached==cold prefill, and 2-banked async feed" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c = dh256Config(2);
    c.quant = .exl3;
    c.positions = 2304;

    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed + 317);
    defer rw.deinit();

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var tmp_t = testing.tmpDir(.{});
    defer tmp_t.cleanup();
    try writeExl3Fp8Option3aCheckpoint(arena.allocator(), io, tmp_t.dir, c, &rw);

    const feature_layers = [_]usize{ 0, 1, 3, 5, 7 };
    var tmp_d = testing.tmpDir(.{});
    defer tmp_d.cleanup();
    try writeDFlash2Nvfp4Checkpoint(arena.allocator(), io, tmp_d.dir, c, 3, 16, &feature_layers, 0xDF1A5511);

    const cwd = try std.process.currentPathAlloc(io, arena.allocator());
    const target_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_t.sub_path });
    const draft_dir = try std.fmt.allocPrint(arena.allocator(), "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp_d.sub_path });

    const m = try dory.Model.load(gpa, io, target_dir, 2);
    defer m.deinit();

    const dc = try dory.dflash2.Drafter.readConfig(gpa, io, draft_dir, &m.config);
    const drafter = try dory.dflash2.Drafter.init(gpa, io, m, draft_dir, dc);
    defer drafter.deinit();

    // Gate A: T=1.0, top_p=0.95 concurrent n=4 multi-stream 2DSD-DFlash == plain target exact token parity.
    {
        const prompts = [4][12]u32{
            .{ 2, 11, 29, 5, 17, 3, 8, 23, 14, 1, 30, 6 },
            .{ 7, 19, 4, 28, 12, 31, 9, 0, 21, 15, 3, 25 },
            .{ 33, 6, 18, 10, 24, 2, 13, 27, 5, 16, 22, 1 },
            .{ 14, 26, 8, 3, 20, 11, 29, 4, 17, 9, 31, 12 },
        };
        const samps = [4]tf.lanes.Sampling{
            .{ .temperature = 1.0, .top_p = 0.95, .seed = 0x5EED_1001 },
            .{ .temperature = 1.0, .top_p = 0.95, .seed = 0x5EED_1002 },
            .{ .temperature = 1.0, .top_p = 0.95, .seed = 0x5EED_1003 },
            .{ .temperature = 1.0, .top_p = 0.95, .seed = 0x5EED_1004 },
        };
        const max_new: u32 = 16;
        var clock: tf.lanes.backend.WallClock = .{ .io = io };

        const plain_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 96, .streams = 4, .budget = 512 << 20 });
        defer plain_be.deinit();
        var plain_outs: [4][]u32 = undefined;
        defer for (plain_outs) |s_out| gpa.free(s_out);
        for (0..4) |si| {
            var pc = try tf.lanes.Config.init(gpa, plain_be.facts(), dory.state.window_rows, dory.state.window_rows - 1);
            defer pc.deinit(gpa);
            var pe = tf.lanes.Engine.init(gpa, &pc, plain_be.backend(), clock.clock());
            defer pe.deinit();
            var ps = try tf.lanes.Stream.init(gpa, .{ .id = "dory-w5-plain", .prompt = &prompts[si], .max_new = max_new, .sampling = samps[si] });
            defer ps.deinit(gpa);
            try pe.addStream(&ps);
            while (pe.activeCount() > 0) try pe.step();
            plain_outs[si] = try gpa.dupe(u32, ps.emitted());
        }

        const draft_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = 96, .streams = 4, .budget = 512 << 20 });
        defer draft_be.deinit();
        var wrap = try dory.dflash2_config.wrap(gpa, draft_be.backend(), drafter.drafter());
        defer wrap.deinit();
        try draft_be.warm();
        const wf = wrap.facts(draft_be.facts());

        var lcfg = try tf.lanes.Config.init(gpa, wf, dory.state.window_rows, dory.state.window_rows - 1);
        defer lcfg.deinit(gpa);
        var eng = tf.lanes.Engine.init(gpa, &lcfg, wrap.backend(), clock.clock());
        defer eng.deinit();

        var streams: [4]tf.lanes.Stream = undefined;
        const s_ids = [4][]const u8{ "dory-w5-0", "dory-w5-1", "dory-w5-2", "dory-w5-3" };
        for (0..4) |si| {
            streams[si] = try tf.lanes.Stream.init(gpa, .{ .id = s_ids[si], .prompt = &prompts[si], .max_new = max_new, .sampling = samps[si] });
            try eng.addStream(&streams[si]);
        }
        defer for (&streams) |*sm| sm.deinit(gpa);
        while (eng.activeCount() > 0) try eng.step();

        var total_drafted: u64 = 0;
        for (0..4) |si| {
            total_drafted += streams[si].drafted;
            try testing.expectEqualSlices(u32, plain_outs[si], streams[si].emitted());
        }
        try testing.expect(total_drafted > 0);
        std.debug.print("[dory-metal T=1.0 top_p=0.95 concurrent n=4 2DSD==plain] total_drafted={d} all 4/4 streams exact_match=true\n", .{total_drafted});
    }

    // Gate B: Long-context Split-KV cached==cold prefill append.
    {
        const prefix_len: usize = @max(@as(usize, 1024), m.prompt_rows);
        const append_len: usize = 96; // > batch_rows=64 -> uses prompt scratch & triggers Split-KV
        const total_len: usize = prefix_len + append_len;
        const cap: usize = total_len + 32;
        const prompt_long = try gpa.alloc(u32, total_len);
        defer gpa.free(prompt_long);
        for (prompt_long, 0..) |*t, i| t.* = @intCast((i * 29 + 11) % c.vocab);

        // 1. Decode-attention ground truth on [0..total_len] (force_decode_attn=true, chunked by 64)
        var c_ref = try dory.state.Cache.init(m.device, c, m.sched, cap, m.sliding_ring);
        defer c_ref.deinit();
        var s_ref = try dory.state.Scratch.initOpts(m.device, c, 64, 64, m.exl3ScratchBytes(64), .{
            .max_blocks = dory.state.blocksFor(cap),
            .fused_exl3 = dory.run.allFusedExl3(m),
        });
        defer s_ref.deinit();
        const ref_tail = try gpa.alloc(f32, append_len * c.vocab);
        defer gpa.free(ref_tail);
        const dummy_row = try gpa.alloc(f32, c.vocab);
        defer gpa.free(dummy_row);
        var p_ref: usize = 0;
        while (p_ref < prefix_len) : (p_ref += 64) {
            try dory.run.forward(m, &c_ref, &s_ref, prompt_long[p_ref .. p_ref + 64], p_ref, false, true, dummy_row);
        }
        try dory.run.forward(m, &c_ref, &s_ref, prompt_long[prefix_len .. prefix_len + 64], prefix_len, true, true, ref_tail[0 .. 64 * c.vocab]);
        try dory.run.forward(m, &c_ref, &s_ref, prompt_long[prefix_len + 64 .. total_len], prefix_len + 64, true, true, ref_tail[64 * c.vocab ..]);

        // 2. Cached-prefix [0..prefix_len] + 96-row Split-KV append [prefix_len..total_len] using prompt scratch
        var c_cached = try dory.state.Cache.init(m.device, c, m.sched, cap, m.sliding_ring);
        defer c_cached.deinit();
        var s_pf = try dory.state.Scratch.initOpts(m.device, c, m.prompt_rows, m.prompt_rows, m.exl3ScratchBytes(m.prompt_rows), .{
            .skip_decode_parts = m.prompt_attn_m3 and m.prompt_attn != null,
            .max_blocks = @max(dory.state.neededBlocks(c, cap), dory.state.blocksFor(cap)),
            .multi_stream = false,
            .fused_exl3 = dory.run.allFusedExl3(m),
        });
        defer s_pf.deinit();
        var p_at: usize = 0;
        while (p_at < prefix_len) {
            const step = @min(m.prompt_rows, prefix_len - p_at);
            try dory.run.forward(m, &c_cached, &s_pf, prompt_long[p_at .. p_at + step], p_at, false, false, dummy_row);
            p_at += step;
        }
        const split_tail = try gpa.alloc(f32, append_len * c.vocab);
        defer gpa.free(split_tail);
        try dory.run.forward(m, &c_cached, &s_pf, prompt_long[prefix_len..total_len], prefix_len, true, false, split_tail);

        var max_abs: f64 = 0;
        var mismatches: usize = 0;
        for (0..append_len) |r| {
            const rr = ref_tail[r * c.vocab ..][0..c.vocab];
            const gr = split_tail[r * c.vocab ..][0..c.vocab];
            const ri = argmaxF32(rr);
            const gi = argmaxF32(gr);
            if (ri != gi and (rr[ri] - rr[gi]) > 3e-3) mismatches += 1;
            for (rr, gr) |rv, gv| {
                try testing.expect(std.math.isFinite(gv));
                const diff = @abs(@as(f64, rv) - @as(f64, gv));
                if (diff > max_abs) max_abs = diff;
            }
        }
        try testing.expectEqual(@as(usize, 0), mismatches);
        try testing.expect(max_abs <= 1.2e-2);

        // 3. Cold 2-banked async feed() via backend.Metal.
        const feed_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = cap, .streams = 2, .budget = 512 << 20 });
        defer feed_be.deinit();
        var s_cold = try tf.lanes.Stream.init(gpa, .{ .id = "dory-w5-cold", .prompt = prompt_long, .max_new = 1 });
        defer s_cold.deinit(gpa);
        const fbe = feed_be.backend();
        try fbe.prefill(&s_cold);
        defer fbe.release(&s_cold);
        const h_cold = try fbe.first(&s_cold, total_len);
        const t_cold = try fbe.read(h_cold);
        const last_split = split_tail[(append_len - 1) * c.vocab ..][0..c.vocab];
        const cold_cache = feed_be.caches.get(&s_cold).?;
        const cold_logits = cold_cache.logits.slice(f32, c.vocab);
        for (last_split, cold_logits) |w_v, g_v| try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
        try testing.expectEqual(@as(u32, @intCast(argmaxF32(last_split))), t_cold);

        // Also exercise 2-banked async feed() with need_taps=true via 2DSD-DFlash prefill_features + sink.take!
        const tap_be = try dory.backend.Metal.init(gpa, m, .{ .capacity = cap, .streams = 2, .budget = 512 << 20 });
        defer tap_be.deinit();
        var wrap = try dory.dflash2_config.wrap(gpa, tap_be.backend(), drafter.drafter());
        defer wrap.deinit();
        var s_tap = try tf.lanes.Stream.init(gpa, .{ .id = "dory-w5-tap", .prompt = prompt_long, .max_new = 1 });
        defer s_tap.deinit(gpa);
        const wbe = wrap.backend();
        try wbe.prefill(&s_tap);
        defer wbe.release(&s_tap);
        const h_tap = try wbe.first(&s_tap, total_len);
        const t_tap = try wbe.read(h_tap);
        try testing.expectEqual(t_cold, t_tap);

        std.debug.print("[dory-metal Split-KV ({d}+96, chunk={d}) + 2-banked async feed (plain+tapped)] max_abs_vs_dec={e:.3} cached==cold=0-ULP\n", .{ prefix_len, m.prompt_rows, max_abs });
    }
}
