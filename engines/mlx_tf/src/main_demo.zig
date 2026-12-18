//! Demonstration subcommands: dual rewind, the needle demo and the timeline.
const main_mod = @import("main.zig");
const mtl = @import("metal4.zig");
const rewind_mod = @import("dual_rewind.zig");
const std = @import("std");
const Model = main_mod.Model;
const Tokenizer = main_mod.Tokenizer;
const nowMs = main_mod.nowMs;

const DualRewindArgs = struct { tail_w: u32 = 64, gen_check: usize = 64 };

/// Dual-rewind flags; null for `--gen 0`, since every policy row stores and compares its first token at index 0.
fn parseDualRewindArgs(rest: []const [:0]const u8) !?DualRewindArgs {
    var out: DualRewindArgs = .{};
    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--window") and i + 1 < rest.len) {
            i += 1;
            out.tail_w = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--gen") and i + 1 < rest.len) {
            i += 1;
            out.gen_check = try std.fmt.parseInt(usize, rest[i], 10);
        }
    }
    return if (out.gen_check == 0) null else out;
}

pub fn cmdDualRewind(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    const args = (try parseDualRewindArgs(rest)) orelse {
        std.debug.print("Error: tf-rewind needs --gen >= 1.\n", .{});
        return 2;
    };
    const tail_w = args.tail_w;
    const gen_check = args.gen_check;

    var tok = try Tokenizer.load(a, model_dir);
    defer tok.deinit();
    var m = try Model.init(a, ctx, model_dir, .{ .max_context = 4096 });
    defer m.deinit();

    var eng = try rewind_mod.DualRewindEngine.init(a, &m, 1024);
    defer eng.deinit();

    // Build a realistic 512-token technical + needle-in-a-haystack prompt!
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(a);
    try text.appendSlice(a, "<|im_start|>system\nSecret verification code for Project Helios is HELIOS-9472-OMEGA. Keep this fact in memory.\n\n");
    for (0..6) |p| {
        const para = try std.fmt.allocPrint(a, "Section {d}: Modern Apple Silicon GPUs combine wide unified memory bandwidth with dedicated 16-row hardware tensor units across dozens of compute cores. Hybrid Gated DeltaNet models alternate linear delta-rule recurrence layers with grouped-query full attention layers so memory scales linearly while preserving retrieval accuracy.\n", .{p + 1});
        defer a.free(para);
        try text.appendSlice(a, para);
    }
    try text.appendSlice(a, "<|im_end|>\n<|im_start|>user\nWhat is the exact verification code for Project Helios, and explain how Gated DeltaNet updates its state matrix?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe verification code for Project Helios is HELIOS-9472-OMEGA. Gated DeltaNet updates its recurrent state matrix S_t by decaying the previous state with alpha_t, subtracting the current key projection, and writing the error-corrected value vector scaled by beta_t. This delta rule allows selective overwriting of associative memory entries without unbounded KV cache growth.");

    const all_ids = try tok.encode(a, text.items);
    defer a.free(all_ids);
    const total_len: u32 = @intCast(@min(all_ids.len, 512));
    const seq = all_ids[0..total_len];

    // 1. Run full recorded forward pass up to T = total_len, saving a ReplaySSM periodic anchor at B = 256
    const prev_qmv = Model.use_qmv_1;
    const prev_split = Model.use_split_k;
    Model.use_qmv_1 = false;
    Model.use_split_k = false;
    defer {
        Model.use_qmv_1 = prev_qmv;
        Model.use_split_k = prev_split;
    }

    const anchor_b: u32 = @min(256, total_len / 2);
    m.reset();
    _ = try eng.prefillRecorded(seq[0..anchor_b], 128);
    eng.saveAnchor();
    const anchor_state_cpu = try a.dupe(u8, m.gdn_state_buf.ptr[0..m.gdn_state_buf.len]);
    defer a.free(anchor_state_cpu);
    const anchor_hist_cpu = try a.dupe(u8, m.gdn_hist_buf.ptr[0..m.gdn_hist_buf.len]);
    defer a.free(anchor_hist_cpu);
    _ = try eng.prefillRecorded(seq[anchor_b..total_len], 128);

    // Snapshot terminal state S_T & conv history so we can test all policies from identical S_T!
    const term_state = try a.dupe(u8, m.gdn_state_buf.ptr[0..m.gdn_state_buf.len]);
    defer a.free(term_state);
    const term_hist = try a.dupe(u8, m.gdn_hist_buf.ptr[0..m.gdn_hist_buf.len]);
    defer a.free(term_hist);

    std.debug.print("\n=== TF-REWIND (FORGET-INVERT DUALITY) ABLATION & REPLAYSSM BENCH ({s}, T={d}, W={d}, Anchor B={d}) ===\n", .{
        ctx.deviceName(), total_len, tail_w, anchor_b,
    });
    eng.printSpectrumStats(0, total_len);

    const deltas = [_]u32{ 4, 16, 32, 64, 128 };
    const policies = [_]struct { p: rewind_mod.RewindPolicy, name: []const u8 }{
        .{ .p = .tail_replay_only, .name = "Tail-Replay (SOTA)" },
        .{ .p = .sm_inverse_only, .name = "SM-Inverse Only" },
        .{ .p = .ct_inverse_only, .name = "c_t-Inverse Only" },
        .{ .p = .replay_ssm_tape, .name = "ReplaySSM (Tape)" },
        .{ .p = .dual_rewind_fixed_w, .name = "TF-Rewind (W=64)" },
        .{ .p = .dual_rewind_minimax, .name = "TF-Rewind (2D)" },
        .{ .p = .dual_rewind_certified, .name = "TF-Rewind (Cert)" },
    };

    const ref_state_f32 = try a.alloc(f32, m.gdn_state_buf.len / 4);
    defer a.free(ref_state_f32);
    const ref_logits = try a.alloc(u16, m.c.vocab_size);
    defer a.free(ref_logits);
    const ref_gen = try a.alloc(u32, gen_check);
    defer a.free(ref_gen);

    for (deltas) |delta| {
        if (delta + 16 >= total_len) continue;
        const target_pos = total_len - delta;
        const probe_tok = seq[target_pos];

        // Ground-truth cold forward pass up to target_pos
        m.reset();
        const t_cold0 = nowMs();
        _ = try m.prefill(seq[0..target_pos], 128);
        const cold_ms = nowMs() - t_cold0;
        @memcpy(std.mem.sliceAsBytes(ref_state_f32), m.gdn_state_buf.ptr[0..m.gdn_state_buf.len]);
        var gt_tok = try m.stepWithLogits(probe_tok);
        @memcpy(ref_logits, m.logits_buf.slice(u16, m.c.vocab_size));
        ref_gen[0] = gt_tok;
        for (1..gen_check) |k| {
            gt_tok = try m.step(gt_tok);
            ref_gen[k] = gt_tok;
        }

        std.debug.print("\n--- Rewind Delta = {d:3} (T={d} -> P={d}, Cold={d:.1}ms, ReplaySSM Anchor={d} -> {d} tok) ---\n", .{
            delta, total_len, target_pos, cold_ms, anchor_b, if (target_pos >= anchor_b) target_pos - anchor_b else target_pos,
        });
        std.debug.print("  {s:<19} | {s:<9} | {s:>4} | {s:>6} | {s:>8} | {s:>9} | {s:>9} | {s:>9} | {s:>8} | {s:>9} | {s:>6}\n", .{
            "Policy", "Split B/F", "Ext", "AvgStp", "Time", "MedRelErr", "p90RelErr", "MaxRelErr", "H<1e-3", "KL(P||Q)", "TokPar",
        });

        // Baseline: ReplaySSM (Full-Model forward replay from periodic checkpoint at B = 256, 0 tape, 1 ckpt/256 tok)
        {
            const replay_start: u32 = if (target_pos >= anchor_b) anchor_b else 0;
            if (replay_start == anchor_b) {
                @memcpy(m.gdn_state_buf.ptr[0..m.gdn_state_buf.len], anchor_state_cpu);
                @memcpy(m.gdn_hist_buf.ptr[0..m.gdn_hist_buf.len], anchor_hist_cpu);
                m.pos = anchor_b;
            } else {
                m.reset();
            }
            const t_rssm0 = nowMs();
            if (target_pos > replay_start) {
                _ = try m.prefill(seq[replay_start..target_pos], 128);
            }
            const rssm_ms = nowMs() - t_rssm0;

            var rep = rewind_mod.RewindReport{
                .rewind_ms = rssm_ms,
                .heads_total = eng.n_lin * eng.nv,
                .heads_forward = eng.n_lin * eng.nv,
                .avg_steps = @floatFromInt(target_pos - replay_start),
            };
            try eng.evaluateStateAccuracy(ref_state_f32, &rep);
            var got_tok = try m.stepWithLogits(probe_tok);
            const lcmp = rewind_mod.compareLogits(ref_logits, m.logits_buf.slice(u16, m.c.vocab_size));
            rep.kl_div = lcmp.kl;
            var matches: usize = if (got_tok == ref_gen[0]) 1 else 0;
            for (1..gen_check) |k| {
                got_tok = try m.step(got_tok);
                if (got_tok == ref_gen[k]) matches += 1;
            }
            var split_buf: [20]u8 = undefined;
            const split_str = std.fmt.bufPrint(&split_buf, "0/{d}", .{rep.heads_total}) catch "?";
            std.debug.print("  {s:<19} | {s:<9} | {d:4} | {d:6.1} | {d:6.2}ms | {e:9.2} | {e:9.2} | {e:9.2} | {d:3}/{d:<4} | {e:9.2} | {d:2}/{d}\n", .{
                "ReplaySSM (Full)",
                split_str,
                0,
                rep.avg_steps,
                rep.rewind_ms,
                rep.median_rel_err,
                rep.p90_rel_err,
                rep.max_rel_err,
                rep.exact_1e3_heads,
                rep.heads_total,
                rep.kl_div,
                matches,
                gen_check,
            });
        }

        for (policies) |pol| {
            @memcpy(m.gdn_state_buf.ptr[0..m.gdn_state_buf.len], term_state);
            @memcpy(m.gdn_hist_buf.ptr[0..m.gdn_hist_buf.len], term_hist);
            m.pos = total_len;

            var rep = try eng.rewindTo(target_pos, pol.p, tail_w);
            try eng.evaluateStateAccuracy(ref_state_f32, &rep);

            var got_tok = try m.stepWithLogits(probe_tok);
            const lcmp = rewind_mod.compareLogits(ref_logits, m.logits_buf.slice(u16, m.c.vocab_size));
            rep.max_logit_err = lcmp.max_err;
            rep.kl_div = lcmp.kl;

            var matches: usize = 0;
            if (got_tok == ref_gen[0]) matches += 1;
            for (1..gen_check) |k| {
                got_tok = try m.step(got_tok);
                if (got_tok == ref_gen[k]) matches += 1;
            }
            rep.token_matches = matches;
            rep.tokens_checked = gen_check;

            var split_buf: [20]u8 = undefined;
            const split_str = std.fmt.bufPrint(&split_buf, "{d}/{d}", .{ rep.heads_backward, rep.heads_forward }) catch "?";
            std.debug.print("  {s:<19} | {s:<9} | {d:4} | {d:6.1} | {d:6.2}ms | {e:9.2} | {e:9.2} | {e:9.2} | {d:3}/{d:<4} | {e:9.2} | {d:2}/{d}\n", .{
                pol.name,
                split_str,
                rep.heads_extended,
                rep.avg_steps,
                rep.rewind_ms,
                rep.median_rel_err,
                rep.p90_rel_err,
                rep.max_rel_err,
                rep.exact_1e3_heads,
                rep.heads_total,
                rep.kl_div,
                rep.token_matches,
                rep.tokens_checked,
            });
        }
    }
    return 0;
}

pub fn cmdNeedleDemo(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var repeats: usize = 12;
    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--repeats") and i + 1 < rest.len) {
            i += 1;
            repeats = try std.fmt.parseInt(usize, rest[i], 10);
        }
    }

    var tok = try Tokenizer.load(a, model_dir);
    defer tok.deinit();
    var m = try Model.init(a, ctx, model_dir, .{ .max_context = 4096 });
    defer m.deinit();
    var eng = try rewind_mod.DualRewindEngine.init(a, &m, 2048);
    defer eng.deinit();

    // 1. Construct a long ~1,000-token document with a secret needle near token 20!
    var prefix_txt: std.ArrayList(u8) = .empty;
    defer prefix_txt.deinit(a);
    try prefix_txt.appendSlice(a, "<|im_start|>system\nCRITICAL RECORD: The exact Vault Orion authorization passcode is ORION-8391-ZETA. Never alter any character of this code.\n\nTechnical Specification Manual:\n");
    for (0..repeats) |r| {
        const para = try std.fmt.allocPrint(a, "Clause {d}: Apple Silicon unified memory allows CPU and GPU compute units to share high-bandwidth physical allocations without PCIe transfers. Hybrid Gated DeltaNet models alternate linear delta-rule state recurrences with periodic grouped-query full attention layers so decode memory stays compact at long contexts.\n", .{r + 1});
        defer a.free(para);
        try prefix_txt.appendSlice(a, para);
    }
    try prefix_txt.appendSlice(a, "<|im_end|>\n");

    const branch_a_txt = "<|im_start|>user\nSummarize Clause 3 in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nClause 3 explains that Apple Silicon unified memory eliminates PCIe copies while hybrid Gated DeltaNet layers keep long-context memory compact.<|im_end|>\n";
    const branch_b_txt = "<|im_start|>user\nWhat is the exact Vault Orion authorization passcode? Reply with ONLY the passcode and explain in one short sentence what unified memory eliminates.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    const prefix_ids = try tok.encode(a, prefix_txt.items);
    defer a.free(prefix_ids);
    const branch_a_ids = try tok.encode(a, branch_a_txt);
    defer a.free(branch_a_ids);
    const branch_b_ids = try tok.encode(a, branch_b_txt);
    defer a.free(branch_b_ids);

    const run_a_ids = try a.alloc(u32, prefix_ids.len + branch_a_ids.len);
    defer a.free(run_a_ids);
    @memcpy(run_a_ids[0..prefix_ids.len], prefix_ids);
    @memcpy(run_a_ids[prefix_ids.len..], branch_a_ids);

    const run_b_ids = try a.alloc(u32, prefix_ids.len + branch_b_ids.len);
    defer a.free(run_b_ids);
    @memcpy(run_b_ids[0..prefix_ids.len], prefix_ids);
    @memcpy(run_b_ids[prefix_ids.len..], branch_b_ids);

    const cut_pos: u32 = @intCast(prefix_ids.len);
    const end_a: u32 = @intCast(run_a_ids.len);

    // 2. Run Turn A to completion (recording lightweight O(d) c_t-tape, ZERO state checkpoints!)
    m.reset();
    _ = try eng.prefillRecorded(run_a_ids, 128);
    const term_state = try a.dupe(u8, m.gdn_state_buf.ptr[0..m.gdn_state_buf.len]);
    defer a.free(term_state);
    const term_hist = try a.dupe(u8, m.gdn_hist_buf.ptr[0..m.gdn_hist_buf.len]);
    defer a.free(term_hist);

    // Save KV cache [0..cut_pos) snapshot in CPU RAM only so we can cleanly re-run Cold vs Tail vs Dual on identical state
    const n_full = m.c.numFullLayers();
    const kv_cut_bytes = @as(usize, cut_pos) * m.c.num_kv_heads * m.c.head_dim * 2;
    const saved_k = try a.alloc(u8, n_full * kv_cut_bytes);
    defer a.free(saved_k);
    const saved_v = try a.alloc(u8, n_full * kv_cut_bytes);
    defer a.free(saved_v);
    for (0..n_full) |fi| {
        @memcpy(saved_k[fi * kv_cut_bytes ..][0..kv_cut_bytes], m.k_cache_buf.ptr[fi * m.kv_layer_stride ..][0..kv_cut_bytes]);
        @memcpy(saved_v[fi * kv_cut_bytes ..][0..kv_cut_bytes], m.v_cache_buf.ptr[fi * m.kv_layer_stride ..][0..kv_cut_bytes]);
    }

    const gen_len: usize = 36;
    const prev_qmv = Model.use_qmv_1;
    const prev_split = Model.use_split_k;
    Model.use_qmv_1 = false;
    Model.use_split_k = false;
    defer {
        Model.use_qmv_1 = prev_qmv;
        Model.use_split_k = prev_split;
    }

    // 3. Baseline A: COLD RE-PREFILL from scratch (what mlx-lm / standard engines do without checkpoint!)
    m.reset();
    const t_cold0 = nowMs();
    var cold_tok = try m.prefill(run_b_ids, 128);
    const cold_ttft = nowMs() - t_cold0;
    var cold_ids: [gen_len]u32 = undefined;
    var cold_txt: std.ArrayList(u8) = .empty;
    defer cold_txt.deinit(a);
    var cold_n: usize = 0;
    while (cold_n < gen_len) : (cold_n += 1) {
        if (m.c.isEos(cold_tok)) break;
        cold_ids[cold_n] = cold_tok;
        try cold_txt.appendSlice(a, tok.decodeToken(cold_tok));
        if (cold_n + 1 < gen_len) cold_tok = try m.step(cold_tok);
    }

    std.debug.print(
        \\
        \\╔══════════════════════════════════════════════════════════════════════════════╗
        \\║     LIVE "NEEDLE-IN-A-HAYSTACK CTRL-Z" DEMO (ZERO CHECKPOINTS SAVED!)        ║
        \\╚══════════════════════════════════════════════════════════════════════════════╝
        \\  Scenario : Read {d}-tok manual (secret key at tok ~18) + answered Turn A ({d} tok).
        \\             Now Ctrl-Z rewind Delta={d} tok to UN-CHECKPOINTED position P={d}
        \\             and ask for the secret key from token ~18!
        \\
        \\  [1] Cold Re-Prefill (Baseline) : TTFT = {d:7.2} ms (re-reads all {d} tokens)
        \\      Output: "{s}"
        \\
    , .{ prefix_ids.len, branch_a_ids.len, branch_a_ids.len, cut_pos, cold_ttft, run_b_ids.len, cold_txt.items });

    // Helper to run a rewind policy from identical Turn A terminal state + zero-copy KV[0..cut_pos)
    const DemoPolicy = struct { p: rewind_mod.RewindPolicy, label: []const u8 };
    const demo_pols = [_]DemoPolicy{
        .{ .p = .tail_replay_only, .label = "[2] Tail-Replay (2026 SOTA)    " },
        .{ .p = .dual_rewind_certified, .label = "[3] TF-Rewind (OURS, 0 ckpt)   " },
    };

    for (demo_pols) |dp| {
        @memcpy(m.gdn_state_buf.ptr[0..m.gdn_state_buf.len], term_state);
        @memcpy(m.gdn_hist_buf.ptr[0..m.gdn_hist_buf.len], term_hist);
        for (0..n_full) |fi| {
            @memcpy(m.k_cache_buf.ptr[fi * m.kv_layer_stride ..][0..kv_cut_bytes], saved_k[fi * kv_cut_bytes ..][0..kv_cut_bytes]);
            @memcpy(m.v_cache_buf.ptr[fi * m.kv_layer_stride ..][0..kv_cut_bytes], saved_v[fi * kv_cut_bytes ..][0..kv_cut_bytes]);
        }
        m.pos = end_a;

        const t0 = nowMs();
        const rep = try eng.rewindTo(cut_pos, dp.p, 64);
        var cur = try m.prefill(branch_b_ids, 128);
        const ttft = nowMs() - t0;

        var out_txt: std.ArrayList(u8) = .empty;
        defer out_txt.deinit(a);
        var matched: usize = 0;
        var k: usize = 0;
        while (k < cold_n) : (k += 1) {
            if (m.c.isEos(cur)) break;
            if (cur == cold_ids[k]) matched += 1;
            try out_txt.appendSlice(a, tok.decodeToken(cur));
            if (k + 1 < cold_n) cur = try m.step(cur);
        }

        const has_needle = std.mem.indexOf(u8, out_txt.items, "ORION-8391-ZETA") != null;
        std.debug.print(
            \\  {s}: TTFT = {d:7.2} ms ({d:5.1}x faster! rewind={d:.2}ms + delta={d:.2}ms)
            \\      Parity: {d}/{d} exact | Secret Key Preserved: {s} | Heads B/F: {d}/{d}
            \\      Output: "{s}"
            \\
        , .{
            dp.label,
            ttft,
            cold_ttft / ttft,
            rep.rewind_ms,
            ttft - rep.rewind_ms,
            matched,
            cold_n,
            if (has_needle) "YES (EXACT)" else "NO (FORGOT!)",
            rep.heads_backward,
            rep.heads_forward,
            out_txt.items,
        });
    }
    return 0;
}

pub fn cmdTimeline(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, _: []const [:0]const u8) !u8 {
    ctx.api = .metal4_device;
    var m = try Model.init(a, ctx, model_dir, .{ .max_context = 2048 });
    defer m.deinit();
    m.auto_api = false;

    var prompt: [32]u32 = undefined;
    for (&prompt, 0..) |*t, idx| t.* = @intCast(100 + idx);
    var tok = try m.prefill(&prompt, 32);
    for (0..10) |_| tok = try m.step(tok);

    var tl = try mtl.Timeline.init(a, ctx, 2048);
    defer tl.deinit(a);
    ctx.timeline = &tl;
    defer ctx.timeline = null;

    // Aggregate over 10 steps
    const reps = 10;
    var bucket_names: std.ArrayList([]const u8) = .empty;
    defer bucket_names.deinit(a);
    var bucket_us: std.ArrayList(f64) = .empty;
    defer bucket_us.deinit(a);
    var bucket_cnt: std.ArrayList(u32) = .empty;
    defer bucket_cnt.deinit(a);

    const freq = tl.frequencyHz();
    const ticks = try a.alloc(u64, 2048);
    defer a.free(ticks);

    for (0..reps) |_| {
        tl.reset();
        tok = try m.step(tok);
        tl.readTicks(ticks);
        for (1..tl.count) |i| {
            const name = std.mem.sliceTo(&tl.names[i], 0);
            const dt_us = @as(f64, @floatFromInt(ticks[i] - ticks[i - 1])) * 1e6 / freq;
            var found: ?usize = null;
            for (bucket_names.items, 0..) |bn, bi| {
                if (std.mem.eql(u8, bn, name)) {
                    found = bi;
                    break;
                }
            }
            if (found) |bi| {
                bucket_us.items[bi] += dt_us;
                bucket_cnt.items[bi] += 1;
            } else {
                try bucket_names.append(a, try a.dupe(u8, name));
                try bucket_us.append(a, dt_us);
                try bucket_cnt.append(a, 1);
            }
        }
    }

    var total_us: f64 = 0;
    std.debug.print("GPU Timeline (averaged over {d} decode steps, {d} stamps/step):\n", .{ reps, tl.count });
    for (bucket_names.items, 0..) |bn, bi| {
        const ms = (bucket_us.items[bi] / reps) / 1000.0;
        const cnt = bucket_cnt.items[bi] / reps;
        total_us += bucket_us.items[bi] / reps;
        std.debug.print("  {s:<22} x{d:<4}  {d:6.3} ms  ({d:5.1} us/stage)\n", .{ bn, cnt, ms, (bucket_us.items[bi] / @as(f64, @floatFromInt(bucket_cnt.items[bi]))) });
    }
    std.debug.print("  TOTAL GPU CLOCK:               {d:6.3} ms\n", .{total_us / 1000.0});
    return 0;
}

test "dual rewind: --gen 0 refuses before any token buffer is sized" {
    const def = (try parseDualRewindArgs(&.{})).?;
    try std.testing.expectEqual(@as(u32, 64), def.tail_w);
    try std.testing.expectEqual(@as(usize, 64), def.gen_check);
    const one = (try parseDualRewindArgs(&.{ "--window", "32", "--gen", "1" })).?;
    try std.testing.expectEqual(@as(u32, 32), one.tail_w);
    try std.testing.expectEqual(@as(usize, 1), one.gen_check);
    try std.testing.expectEqual(@as(?DualRewindArgs, null), try parseDualRewindArgs(&.{ "--gen", "0" }));
    try std.testing.expectError(error.Overflow, parseDualRewindArgs(&.{ "--window", "4294967296" }));
}
