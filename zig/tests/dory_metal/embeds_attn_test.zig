//! Vision splice embeds, short-prompt decode==prefill, batched decode attention, and Split-KV parity tests.
const std = @import("std");
const tf = @import("tensorfold");
const dory = tf.dory_metal;
const testing = std.testing;
const h = @import("helpers.zig");
const fx = @import("exl3_fixtures.zig");
const dh256Config = h.dh256Config;
const writeExl3Fp8Option3aCheckpoint = fx.writeExl3Fp8Option3aCheckpoint;

test "Dory Metal precomputed --inputs-embeds vision span splice matches full embeds and token forward bit-for-bit" {
    const gpa = testing.allocator;
    const c = dh256Config(2);
    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed + 89);
    defer rw.deinit();

    const m = try dory.Model.fromRef(gpa, c, &rw);
    defer m.deinit();

    const n: usize = 12;
    const d = c.hidden;
    // True token sequence where positions 3..6 represent visual span tokens
    const full_toks = [_]u32{ 4, 11, 27, 81, 92, 103, 114, 19, 31, 45, 62, 73 };
    // Text tokens with placeholder ID 0 on visual span 3..6
    const masked_toks = [_]u32{ 4, 11, 27, 0, 0, 0, 0, 19, 31, 45, 62, 73 };
    const vis_mask = [_]u8{ 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0 };

    // Build full BF16 embedding matrix matching full_toks, plus poisoned matrix for unmasked rows
    const full_embeds = try gpa.alloc(u16, n * d);
    defer gpa.free(full_embeds);
    const splice_embeds = try gpa.alloc(u16, n * d);
    defer gpa.free(splice_embeds);
    const synth_embeds = try gpa.alloc(u16, n * d);
    defer gpa.free(synth_embeds);
    const synth_full = try gpa.alloc(u16, n * d);
    defer gpa.free(synth_full);

    const bf16Of = struct {
        fn conv(v: f64) u16 {
            const f: f32 = @floatCast(v);
            const bits: u32 = @bitCast(f);
            const lsb = (bits >> 16) & 1;
            return @truncate((bits +% 0x7fff +% lsb) >> 16);
        }
    }.conv;

    for (0..n) |r| {
        const tid = full_toks[r];
        for (0..d) |j| {
            const eb = bf16Of(rw.embed[tid * d + j]);
            full_embeds[r * d + j] = eb;
            // Poison unmasked rows with NaN (0x7fc0) in splice_embeds to prove unmasked rows never read embeds_src
            splice_embeds[r * d + j] = if (vis_mask[r] != 0) eb else 0x7fc0;
            // Synthetic non-vocab visual embeddings on masked rows 3..6
            const synth_val: f64 = @sin(@as(f64, @floatFromInt((r + 1) * 13 + j))) / @sqrt(@as(f64, @floatFromInt(d)));
            const sb = bf16Of(synth_val);
            synth_full[r * d + j] = if (vis_mask[r] != 0) sb else eb;
            synth_embeds[r * d + j] = if (vis_mask[r] != 0) sb else 0x7fc0;
        }
    }

    var scratch = try dory.state.Scratch.init(m.device, c, n, n, 0);
    defer scratch.deinit();

    const out_tok = try gpa.alloc(f32, n * c.vocab);
    defer gpa.free(out_tok);
    const out_full = try gpa.alloc(f32, n * c.vocab);
    defer gpa.free(out_full);
    const out_splice = try gpa.alloc(f32, n * c.vocab);
    defer gpa.free(out_splice);
    const out_sfull = try gpa.alloc(f32, n * c.vocab);
    defer gpa.free(out_sfull);
    const out_ssplice = try gpa.alloc(f32, n * c.vocab);
    defer gpa.free(out_ssplice);

    // 1. Token forward on full_toks
    {
        var cache = try dory.state.Cache.init(m.device, c, m.sched, 32, m.sliding_ring);
        defer cache.deinit();
        try dory.run.forward(m, &cache, &scratch, &full_toks, 0, true, false, out_tok);
    }
    // 2. Full precomputed embeds (mask == null)
    {
        var cache = try dory.state.Cache.init(m.device, c, m.sched, 32, m.sliding_ring);
        defer cache.deinit();
        try dory.run.forwardWithEmbeds(m, &cache, &scratch, &masked_toks, full_embeds, null, 0, true, false, out_full);
    }
    // 3. Spliced embeds (mask marks visual span 3..6; unmasked rows poisoned in splice_embeds)
    {
        var cache = try dory.state.Cache.init(m.device, c, m.sched, 32, m.sliding_ring);
        defer cache.deinit();
        try dory.run.forwardWithEmbeds(m, &cache, &scratch, &masked_toks, splice_embeds, &vis_mask, 0, true, false, out_splice);
    }
    // 4 & 5. Synthetic non-vocab visual embeddings: full vs spliced must match bit-for-bit
    {
        var cache = try dory.state.Cache.init(m.device, c, m.sched, 32, m.sliding_ring);
        defer cache.deinit();
        try dory.run.forwardWithEmbeds(m, &cache, &scratch, &masked_toks, synth_full, null, 0, true, false, out_sfull);
    }
    {
        var cache = try dory.state.Cache.init(m.device, c, m.sched, 32, m.sliding_ring);
        defer cache.deinit();
        try dory.run.forwardWithEmbeds(m, &cache, &scratch, &masked_toks, synth_embeds, &vis_mask, 0, true, false, out_ssplice);
    }

    var diff_tok_full: usize = 0;
    var diff_tok_splice: usize = 0;
    var diff_synth: usize = 0;
    for (0..out_tok.len) |i| {
        if (@as(u32, @bitCast(out_tok[i])) != @as(u32, @bitCast(out_full[i]))) diff_tok_full += 1;
        if (@as(u32, @bitCast(out_tok[i])) != @as(u32, @bitCast(out_splice[i]))) diff_tok_splice += 1;
        if (@as(u32, @bitCast(out_sfull[i])) != @as(u32, @bitCast(out_ssplice[i]))) diff_synth += 1;
    }
    // Also verify synthetic visual embeddings actually changed the output vs pure token forward
    var changed: usize = 0;
    for (out_tok, out_sfull) |a, b| if (@abs(a - b) > 1e-4) {
        changed += 1;
    };
    std.debug.print("[dory-metal --inputs-embeds splice] bit_diffs(tok_vs_full)={d} bit_diffs(tok_vs_splice)={d} bit_diffs(synth_full_vs_splice)={d} synth_changed={d}/{d}\n", .{
        diff_tok_full,
        diff_tok_splice,
        diff_synth,
        changed,
        out_tok.len,
    });
    try testing.expectEqual(@as(usize, 0), diff_tok_full);
    try testing.expectEqual(@as(usize, 0), diff_tok_splice);
    try testing.expectEqual(@as(usize, 0), diff_synth);
    try testing.expect(changed > out_tok.len / 2);
}

test "Dory Metal short-prompt (rows=12,40) decode==prefill 0-ULP parity, planted 1-bit negative control, and rows=300 deq-once FP16 NAX + GQA prompt_attn + allFusedExl3 scratch" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c = dh256Config(2);
    c.quant = .exl3;
    c.positions = 512;

    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed + 101);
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
    if (m.device.tensorUnits()) try testing.expect(m.allFusedExl3());

    const fused = m.allFusedExl3();
    const cap_blocks = dory.state.neededBlocks(c, 512);
    try testing.expect(cap_blocks < dory.state.max_blocks);

    // 1. Short-prompt (rows=40 <= 256) must match force_decode_attn=true bit-for-bit (0-ULP).
    var prompt40: [40]u32 = undefined;
    for (&prompt40, 0..) |*slot, i| slot.* = @intCast((i * 19 + 5) % c.vocab);
    {
        var c_auto = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c_auto.deinit();
        var c_dec = try dory.state.Cache.init(m.device, c, m.sched, 64, m.sliding_ring);
        defer c_dec.deinit();
        var sc = try dory.state.Scratch.initWith(
            m.device,
            c,
            40,
            40,
            m.exl3ScratchBytes(40),
            .{ .fused_exl3 = fused, .max_blocks = cap_blocks, .multi_stream = false },
        );
        defer sc.deinit();
        const out_auto = try gpa.alloc(f32, 40 * c.vocab);
        defer gpa.free(out_auto);
        const out_dec = try gpa.alloc(f32, 40 * c.vocab);
        defer gpa.free(out_dec);
        try dory.run.forward(m, &c_auto, &sc, &prompt40, 0, true, false, out_auto);
        try dory.run.forward(m, &c_dec, &sc, &prompt40, 0, true, true, out_dec);
        var bit_diffs: usize = 0;
        for (out_auto, out_dec) |a, b| {
            if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) bit_diffs += 1;
        }
        std.debug.print("[dory-metal short-prompt rows=40 auto==force_decode] bit_diffs={d}/{d}\n", .{ bit_diffs, out_auto.len });
        try testing.expectEqual(@as(usize, 0), bit_diffs);
    }

    // 2. Long-prompt.
    var prompt300: [300]u32 = undefined;
    for (&prompt300, 0..) |*slot, i| slot.* = @intCast((i * 31 + 7) % c.vocab);
    {
        var ref_st = try dory.ref.State.init(gpa, c, 384, .per_loop);
        defer ref_st.deinit();
        const ref_logits = try dory.ref.forward(gpa, &rw, &ref_st, &prompt300, 0, .{ .round = true });
        defer gpa.free(ref_logits);

        var cache = try dory.state.Cache.init(m.device, c, m.sched, 384, m.sliding_ring);
        defer cache.deinit();
        const chunk_cap = @min(@as(usize, 300), m.prompt_rows);
        var sc = try dory.state.Scratch.initWith(
            m.device,
            c,
            chunk_cap,
            chunk_cap,
            m.exl3ScratchBytes(chunk_cap),
            .{ .fused_exl3 = fused, .max_blocks = cap_blocks, .multi_stream = false },
        );
        defer sc.deinit();
        const gpu_logits = try gpa.alloc(f32, 300 * c.vocab);
        defer gpa.free(gpu_logits);
        var at_p: usize = 0;
        while (at_p < 300) {
            const step = @min(chunk_cap, 300 - at_p);
            try dory.run.forward(m, &cache, &sc, prompt300[at_p .. at_p + step], at_p, true, false, gpu_logits[at_p * c.vocab .. (at_p + step) * c.vocab]);
            at_p += step;
        }

        var max_abs: f64 = 0;
        var mismatches: usize = 0;
        for (0..300) |row| {
            const rrow = ref_logits[row * c.vocab ..][0..c.vocab];
            const grow = gpu_logits[row * c.vocab ..][0..c.vocab];
            var ra: usize = 0;
            var ga: usize = 0;
            for (0..c.vocab) |j| {
                const d = @abs(@as(f64, grow[j]) - rrow[j]);
                if (d > max_abs) max_abs = d;
                if (rrow[j] > rrow[ra]) ra = j;
                if (grow[j] > grow[ga]) ga = j;
            }
            if (ra != ga and (rrow[ra] - rrow[ga]) > 1e-2) mismatches += 1;
        }
        std.debug.print("[dory-metal prefill300 deq+fp16_gemm+gqa_pa] max_abs_vs_ref={e:.3} argmax_mismatches={d}/300 fused_scratch={}\n", .{ max_abs, mismatches, fused });
        try testing.expect(max_abs <= 5e-3);
        try testing.expectEqual(@as(usize, 0), mismatches);
    }

    // 3. Planted 1-bit negative control: flip 1 bit of a layer-0 EXL3 trellis weight in the checkpoint and assert.
    {
        var base_cache = try dory.state.Cache.init(m.device, c, m.sched, 32, m.sliding_ring);
        defer base_cache.deinit();
        var sc = try dory.state.Scratch.initWith(
            m.device,
            c,
            12,
            12,
            m.exl3ScratchBytes(12),
            .{ .fused_exl3 = fused, .max_blocks = cap_blocks, .multi_stream = false },
        );
        defer sc.deinit();
        const good_out = try gpa.alloc(f32, 12 * c.vocab);
        defer gpa.free(good_out);
        try dory.run.forward(m, &base_cache, &sc, prompt40[0..12], 0, true, false, good_out);

        const q_mat = m.weights.subs[0].attn.q.exl3;
        const trel_bytes = q_mat.trellis.buffer.slice(u8, q_mat.trellis.offset + 64);
        trel_bytes[q_mat.trellis.offset + 17] ^= 0x01;
        defer trel_bytes[q_mat.trellis.offset + 17] ^= 0x01;

        var bad_cache = try dory.state.Cache.init(m.device, c, m.sched, 32, m.sliding_ring);
        defer bad_cache.deinit();
        const bad_out = try gpa.alloc(f32, 12 * c.vocab);
        defer gpa.free(bad_out);
        try dory.run.forward(m, &bad_cache, &sc, prompt40[0..12], 0, true, false, bad_out);

        var max_diff: f32 = 0;
        for (good_out, bad_out) |a, b| max_diff = @max(max_diff, @abs(a - b));
        std.debug.print("[dory-metal planted 1-bit trellis flip control] max_diff={e:.3} (RED as expected)\n", .{max_diff});
        try testing.expect(max_diff > 1e-4);
    }
}

test "Dory Metal batched multi-segment decode attention 0-ULP parity, planted 1-bit negative control, and poolCappedLanes" {
    const gpa = testing.allocator;
    const io = testing.io;
    var c = dh256Config(2);
    c.quant = .exl3;
    c.positions = 640;

    var rw = try dory.ref.random(gpa, c, dory.ref_fixture.seed + 131);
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

    // 1. Batched n=4 multi-segment decode.
    const cap: usize = 320;
    const s_ring: usize = 384;
    var caches_seq: [4]dory.state.Cache = undefined;
    var caches_bat: [4]dory.state.Cache = undefined;
    for (0..4) |i| {
        caches_seq[i] = try dory.state.Cache.init(m.device, c, m.sched, cap, s_ring);
        caches_bat[i] = try dory.state.Cache.init(m.device, c, m.sched, cap, s_ring);
    }
    defer for (0..4) |i| {
        caches_seq[i].deinit();
        caches_bat[i].deinit();
    };

    var s_one = try dory.state.Scratch.init(m.device, c, 32, 32, m.exl3ScratchBytes(32));
    defer s_one.deinit();
    var s_bat = try dory.state.Scratch.init(m.device, c, 32, 32, m.exl3ScratchBytes(32));
    defer s_bat.deinit();

    // Seed 4 streams with different prefix lengths.
    const pref_lens = [_]usize{ 5, 11, 260, 264 };
    var pbuf: [264]u32 = undefined;
    for (&pbuf, 0..) |*t, i| t.* = @intCast((i * 23 + 7) % c.vocab);
    const dummy = try gpa.alloc(f32, c.vocab);
    defer gpa.free(dummy);
    for (0..4) |si| {
        var pos: usize = 0;
        while (pos < pref_lens[si]) {
            const n = @min(@as(usize, 16), pref_lens[si] - pos);
            try dory.run.forward(m, &caches_seq[si], &s_one, pbuf[pos .. pos + n], pos, false, true, dummy);
            try dory.run.forward(m, &caches_bat[si], &s_one, pbuf[pos .. pos + n], pos, false, true, dummy);
            pos += n;
        }
    }

    // Step A: n=4 single-row batched decode.
    const step_toks = [_]u32{ 3, 17, 41, 9 };
    const seq_logits = try gpa.alloc(f32, 4 * c.vocab);
    defer gpa.free(seq_logits);
    for (0..4) |si| {
        try dory.run.forward(m, &caches_seq[si], &s_one, &.{step_toks[si]}, pref_lens[si], true, true, seq_logits[si * c.vocab ..][0..c.vocab]);
    }
    {
        @memcpy(s_bat.ids.slice(u32, 4), &step_toks);
        var segs: [4]dory.run.Segment = undefined;
        for (0..4) |si| segs[si] = .{ .cache = &caches_bat[si], .p0 = pref_lens[si], .rows = 1 };
        const cb = m.queue.commandBuffer();
        try dory.run.encode(cb, m, &s_bat, &segs, .{ .head0 = 0, .heads = 4, .force_decode_attn = true });
        cb.commit();
        cb.wait();
        try testing.expect(cb.failure() == null);
        const got = s_bat.logits.slice(f32, 4 * c.vocab);
        for (seq_logits, got) |w_v, g_v| try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
    }

    // Step B: n=4 multi-row verify.
    const ver_toks = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const seq_v = try gpa.alloc(f32, 12 * c.vocab);
    defer gpa.free(seq_v);
    for (0..4) |si| {
        try dory.run.forward(m, &caches_seq[si], &s_one, ver_toks[si * 3 ..][0..3], pref_lens[si] + 1, true, true, seq_v[si * 3 * c.vocab ..][0 .. 3 * c.vocab]);
    }
    {
        @memcpy(s_bat.ids.slice(u32, 12), &ver_toks);
        var segs: [4]dory.run.Segment = undefined;
        for (0..4) |si| segs[si] = .{ .cache = &caches_bat[si], .p0 = pref_lens[si] + 1, .rows = 3 };
        const cb = m.queue.commandBuffer();
        try dory.run.encode(cb, m, &s_bat, &segs, .{ .head0 = 0, .heads = 12, .force_decode_attn = true });
        cb.commit();
        cb.wait();
        try testing.expect(cb.failure() == null);
        const got = s_bat.logits.slice(f32, 12 * c.vocab);
        for (seq_v, got) |w_v, g_v| try testing.expectEqual(@as(u32, @bitCast(w_v)), @as(u32, @bitCast(g_v)));
    }
    std.debug.print("[dory-metal batched multi-segment n=4] 0-ULP bit-exact (mixed blocks=1/2, single-row GQA + multi-row verify)\n", .{});

    // 2. Planted 1-bit negative control: flip 1 bit in logit_eff and verify parity check detects non-zero diff.
    {
        const eff_u32 = m.weights.logit_eff.slice(u32, c.vocab);
        eff_u32[0] ^= 0x0080_0000; // flip 1 exponent LSB on vocab[0]
        defer eff_u32[0] ^= 0x0080_0000;
        const mut_row = try gpa.alloc(f32, c.vocab);
        defer gpa.free(mut_row);
        try dory.run.forward(m, &caches_seq[0], &s_one, &.{step_toks[0]}, pref_lens[0], true, true, mut_row);
        var diffs: usize = 0;
        for (seq_logits[0..c.vocab], mut_row) |w_v, g_v| {
            if (@as(u32, @bitCast(w_v)) != @as(u32, @bitCast(g_v))) diffs += 1;
        }
        try testing.expect(diffs > 0);
        std.debug.print("[dory-metal planted 1-bit negative control] detected {d} ULP diff(s) as expected\n", .{diffs});
    }

    // 3. P0 #4 poolCappedLanes (no double-added window_rows + includes draft_lane_bytes) and RAM-aware prompt_rows.
    {
        const cap_full: usize = 64 + dory.state.window_rows;
        const one_stream = dory.state.cacheBytes(c, m.sched, cap_full, m.sliding_ring);
        const draft_bytes: u64 = 4 << 20;
        const be = try dory.backend.Metal.init(gpa, m, .{
            .capacity = cap_full,
            .streams = 8,
            .budget = (one_stream + draft_bytes) * 2 + 1024,
            .draft_lane_bytes = draft_bytes,
        });
        defer be.deinit();
        try testing.expectEqual(@as(u32, 2), be.facts().max_streams);
        try testing.expect(be.prompt == null); // lazy prompt scratch: 0 bytes allocated before long prefill!
        try testing.expect(m.prompt_rows >= 128 and m.prompt_rows <= dory.state.prompt_rows);
        std.debug.print("[dory-metal small-Mac safety] prompt_rows={d} batch_rows={d} poolCappedLanes(req=8, budget=2x+draft)={d} lazy_prompt=true\n", .{ m.prompt_rows, m.batch_rows, be.facts().max_streams });
    }
}

test "Dory Metal NAX partSlots/neededBlocks ReleaseFast sizing and Split-KV grid.z cached==cold parity" {
    const gpa = testing.allocator;
    const c_full = dh256Config(2);

    // 1. Regression check for ReleaseFast narrow-integer @min overflow in partSlots and >128K monotonicity in.
    const caps = [_]usize{ 128, 2223, 8192, 32768, 49168, 65552, 131072, 140000, 262144 };
    var prev_nb: usize = 0;
    for (caps) |cap| {
        const nb = dory.state.neededBlocks(c_full, cap);
        try testing.expect(nb >= prev_nb);
        prev_nb = nb;
        const ps_prompt = dory.state.Scratch.partSlots(2048, .{ .max_blocks = nb, .multi_stream = false });
        try testing.expectEqual(dory.state.window_rows * nb, ps_prompt);
        const ps_decode = dory.state.Scratch.partSlots(128, .{ .max_blocks = nb, .multi_stream = true });
        try testing.expect(ps_decode >= ps_prompt);
    }

    // 2. Split-KV grid.z full prompt attention.
    var c1 = dh256Config(1);
    c1.sublayers = 1;
    c1.input = 1;
    c1.recurrent = 0;
    c1.output = 0;
    c1.positions = 8192;
    c1.kinds[0] = .full;
    var rw = try dory.ref.random(gpa, c1, dory.ref_fixture.seed + 251);
    defer rw.deinit();
    const m = try dory.Model.fromRef(gpa, c1, &rw);
    defer m.deinit();
    if (!m.device.tensorUnits()) return;
    try testing.expect(m.prompt_attn_split != null);
    try testing.expect(m.prompt_attn_merge != null);

    const total_len: usize = 4160;
    const ids = try gpa.alloc(u32, total_len);
    defer gpa.free(ids);
    for (ids, 0..) |*t, i| t.* = @intCast((i * 29 + 7) % c1.vocab);

    const cap: usize = 4224;
    const nb = dory.state.neededBlocks(c1, cap);
    var sc = try dory.state.Scratch.initWith(m.device, c1, 2048, 64, 0, .{ .max_blocks = nb, .multi_stream = false });
    defer sc.deinit();

    const scratch_last = try gpa.alloc(f32, c1.vocab);
    defer gpa.free(scratch_last);

    // Path A: prefix 0..2048, 2048..4096 (2x-M prompt_attn), then append 4096..4160 (Split-KV grid.z).
    var cache_skv = try dory.state.Cache.init(m.device, c1, m.sched, cap, m.sliding_ring);
    defer cache_skv.deinit();
    try dory.run.forward(m, &cache_skv, &sc, ids[0..2048], 0, false, false, scratch_last);
    try dory.run.forward(m, &cache_skv, &sc, ids[2048..4096], 2048, false, false, scratch_last);
    const out_skv = try gpa.alloc(f32, 64 * c1.vocab);
    defer gpa.free(out_skv);
    try dory.run.forward(m, &cache_skv, &sc, ids[4096..4160], 4096, true, false, out_skv);

    // Path B: same prefix, append 4096..4160 with force_decode_attn (FP32 decode_vec_gqa reference).
    var cache_dec = try dory.state.Cache.init(m.device, c1, m.sched, cap, m.sliding_ring);
    defer cache_dec.deinit();
    try dory.run.forward(m, &cache_dec, &sc, ids[0..2048], 0, false, false, scratch_last);
    try dory.run.forward(m, &cache_dec, &sc, ids[2048..4096], 2048, false, false, scratch_last);
    const out_dec = try gpa.alloc(f32, 64 * c1.vocab);
    defer gpa.free(out_dec);
    try dory.run.forward(m, &cache_dec, &sc, ids[4096..4160], 4096, true, true, out_dec);

    var max_abs: f32 = 0;
    var argmax_mm: usize = 0;
    for (0..64) |r| {
        const a = out_skv[r * c1.vocab ..][0..c1.vocab];
        const b = out_dec[r * c1.vocab ..][0..c1.vocab];
        var ba: usize = 0;
        var bb: usize = 0;
        for (0..c1.vocab) |j| {
            max_abs = @max(max_abs, @abs(a[j] - b[j]));
            if (a[j] > a[ba]) ba = j;
            if (b[j] > b[bb]) bb = j;
        }
        if (ba != bb) argmax_mm += 1;
    }

    // Path C: 2-banked async Metal.feed() over full 4160 tokens matches cached prefix + Split-KV append bit-exact.
    const be = try dory.backend.Metal.init(gpa, m, .{ .capacity = cap, .streams = 1, .budget = 2 << 30 });
    defer be.deinit();
    var cache_cold = try dory.state.Cache.init(m.device, c1, m.sched, cap, m.sliding_ring);
    defer cache_cold.deinit();
    try be.feed(&cache_cold, ids, null);
    const cold_last = cache_cold.logits.slice(f32, c1.vocab);
    const skv_last = out_skv[63 * c1.vocab ..][0..c1.vocab];
    var bit_diffs: usize = 0;
    for (cold_last, skv_last) |a, b| {
        if (@as(u32, @bitCast(a)) != @as(u32, @bitCast(b))) bit_diffs += 1;
    }

    std.debug.print("[dory-metal Split-KV p0=4096 rows=64] max_abs_vs_decode={e:.3} argmax_mm={d}/64 cold_vs_cached_bit_diffs={d}/{d}\n", .{
        max_abs,
        argmax_mm,
        bit_diffs,
        c1.vocab,
    });
    try testing.expect(max_abs < 3e-3);
    try testing.expectEqual(@as(usize, 0), argmax_mm);
    try testing.expectEqual(@as(usize, 0), bit_diffs);
}
