//! Drafter subcommands: the DFlash check and the target/drafter cross-check.
const main_mod = @import("main.zig");
const cross_mod = @import("cross_draft.zig");
const draft_mod = @import("drafter.zig");
const mtl = @import("metal4.zig");
const samp_mod = @import("sampler.zig");
const std = @import("std");
const Model = main_mod.Model;
const Tokenizer = main_mod.Tokenizer;
const nowMs = main_mod.nowMs;

pub fn cmdDflashCheck(a: std.mem.Allocator, ctx: *mtl.Context, target_dir: []const u8, drafter_dir: []const u8) !u8 {
    const t0 = nowMs();
    var tok = try Tokenizer.load(a, target_dir);
    defer tok.deinit();
    var m = try Model.init(a, ctx, target_dir, .{ .max_context = 4096, .capture_taps = true });
    defer m.deinit();
    const t_target = nowMs() - t0;

    const td_load0 = nowMs();
    var dr = try draft_mod.Drafter.init(a, ctx, &m, drafter_dir);
    defer dr.deinit();
    const t_draft = nowMs() - td_load0;
    std.debug.print("Loaded 27B ({d:.0} ms) + DFlash2 4-bit ({d:.0} ms) on {s}\n", .{ t_target, t_draft, ctx.deviceName() });

    var dec = try draft_mod.HybridDFlashDecoder.init(a, &dr, 15);
    defer dec.deinit();

    const Case = struct { name: []const u8, prompt: []const u8, max_toks: usize, check_exact: bool };
    const cases = [_]Case{
        .{
            .name = "open_prose",
            .prompt = "Explain how a GPU tensor core multiplies two matrices in clear, concise technical terms.",
            .max_toks = 96,
            .check_exact = true,
        },
        .{
            .name = "greenfield_code",
            .prompt = "Write a clean, idiomatic TypeScript ring buffer class with push, pop, peek, length, and iterator support.",
            .max_toks = 128,
            .check_exact = false,
        },
        .{
            .name = "copy_passage",
            .prompt = "Repeat the following technical passage word for word without changing a single word or punctuation mark:\n\nModern Apple Silicon GPUs execute matrix multiplications on dedicated hardware tensor units arranged in sixteen-row blocks across forty compute cores. When a language model decodes one token at a time, fifteen of those sixteen hardware rows remain completely idle while the entire weight matrix streams from unified memory. By verifying sixteen to sixty-four candidate tokens simultaneously in a single forward pass, a bare Metal engine converts wasted hardware rows directly into lossless token throughput without altering a single output bit.",
            .max_toks = 110,
            .check_exact = true,
        },
    };

    var all_ok = true;
    for (cases) |cs| {
        const chat = try Tokenizer.formatChatPrompt(a, cs.prompt, false);
        defer a.free(chat);
        const ids = try tok.encode(a, chat);
        defer a.free(ids);

        var spec_ids: std.ArrayList(u32) = .empty;
        defer spec_ids.deinit(a);
        const stats = try dec.generate(ids, cs.max_toks, true, &spec_ids, a, null, null);

        if (cs.check_exact) {
            // Compare against plain c=1 using qk_16 for bit-exact reduction order
            const prev_qmv = Model.use_qmv_1;
            Model.use_qmv_1 = false;
            defer Model.use_qmv_1 = prev_qmv;

            m.reset();
            var ref_ids: std.ArrayList(u32) = .empty;
            defer ref_ids.deinit(a);
            const t_p0 = nowMs();
            var cur = try m.prefill(ids, 128);
            const t_d0 = nowMs();
            if (!m.c.isEos(cur)) {
                try ref_ids.append(a, cur);
                while (ref_ids.items.len < cs.max_toks) {
                    cur = try m.step(cur);
                    if (m.c.isEos(cur)) break;
                    try ref_ids.append(a, cur);
                }
            }
            const ref_ms = nowMs() - t_d0;
            _ = t_p0;
            const ref_tps = @as(f64, @floatFromInt(ref_ids.items.len)) / (ref_ms / 1e3);

            var exact = (ref_ids.items.len == spec_ids.items.len);
            var match_cnt: usize = 0;
            for (0..@min(ref_ids.items.len, spec_ids.items.len)) |k| {
                if (ref_ids.items[k] == spec_ids.items[k]) match_cnt += 1 else exact = false;
            }
            if (!exact) all_ok = false;
            std.debug.print("  [{s:<16}] DFlash2+Copy: {d:6.1} tok/s ({d:.2} tok/rnd, {d} rnds, last draft {d:.2} ms) vs Plain: {d:5.1} tok/s -> {d:.2}x | Parity: {d}/{d} ({s})\n", .{
                cs.name,
                stats.tokPerSec(),
                stats.avgTokensPerRound(),
                stats.rounds,
                dr.last_draft_ms,
                ref_tps,
                stats.tokPerSec() / ref_tps,
                match_cnt,
                ref_ids.items.len,
                if (exact) "100% BIT-EXACT" else "DIFF",
            });
        } else {
            std.debug.print("  [{s:<16}] DFlash2+Copy: {d:6.1} tok/s ({d:.2} tok/rnd, {d} rnds, last draft {d:.2} ms, {d} tok)\n", .{
                cs.name,
                stats.tokPerSec(),
                stats.avgTokensPerRound(),
                stats.rounds,
                dr.last_draft_ms,
                stats.tokens_generated,
            });
        }
    }
    return if (all_ok) 0 else 1;
}

pub fn cmdCrossCheck(a: std.mem.Allocator, ctx: *mtl.Context, target_dir: []const u8, draft_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var k_steps: usize = 5;
    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--k") and i + 1 < rest.len) {
            i += 1;
            k_steps = try std.fmt.parseInt(usize, rest[i], 10);
        }
    }

    const t0 = nowMs();
    var tok = try Tokenizer.load(a, target_dir);
    defer tok.deinit();
    var target = try Model.init(a, ctx, target_dir, .{ .max_context = 4096 });
    defer target.deinit();
    const t_target = nowMs() - t0;

    const td0 = nowMs();
    var draft = try Model.init(a, ctx, draft_dir, .{ .max_context = 4096 });
    defer draft.deinit();
    const t_draft = nowMs() - td0;
    std.debug.print("Loaded target ({d:.1} MiB, {d:.0} ms) + draft ({d:.1} MiB, {d:.0} ms) on {s} (K={d})\n", .{
        @as(f64, @floatFromInt(target.w.total_bytes)) / (1024.0 * 1024.0),
        t_target,
        @as(f64, @floatFromInt(draft.w.total_bytes)) / (1024.0 * 1024.0),
        t_draft,
        ctx.deviceName(),
        k_steps,
    });

    var dec = try cross_mod.CrossModelDecoder.init(a, &target, &draft, k_steps);
    defer dec.deinit();

    const Case = struct { name: []const u8, prompt: []const u8, max_toks: usize };
    const cases = [_]Case{
        .{
            .name = "open_prose",
            .prompt = "Explain how a GPU tensor core multiplies two matrices in clear, concise technical terms.",
            .max_toks = 128,
        },
        .{
            .name = "greenfield_code",
            .prompt = "Write a clean, idiomatic TypeScript ring buffer class with push, pop, peek, length, and iterator support.",
            .max_toks = 128,
        },
        .{
            .name = "copy_passage",
            .prompt = "Repeat the following technical passage word for word without changing a single word or punctuation mark:\n\nModern Apple Silicon GPUs execute matrix multiplications on dedicated hardware tensor units arranged in sixteen-row blocks across forty compute cores. When a language model decodes one token at a time, fifteen of those sixteen hardware rows remain completely idle while the entire weight matrix streams from unified memory. By verifying sixteen to sixty-four candidate tokens simultaneously in a single forward pass, a bare Metal engine converts wasted hardware rows directly into lossless token throughput without altering a single output bit.",
            .max_toks = 110,
        },
    };

    var all_ok = true;
    for (cases) |cs| {
        const chat = try Tokenizer.formatChatPrompt(a, cs.prompt, false);
        defer a.free(chat);
        const ids = try tok.encode(a, chat);
        defer a.free(ids);

        // Warmup first case once
        var spec_ids: std.ArrayList(u32) = .empty;
        defer spec_ids.deinit(a);
        const stats = try dec.generate(ids, cs.max_toks, true, &spec_ids, a, null, null);

        // Plain c=1 reference (with qk_16 for bit-exact fp32 parity verification, plus timed with qmv_1!)
        const prev_qmv = Model.use_qmv_1;
        Model.use_qmv_1 = false;
        target.reset();
        var ref_ids: std.ArrayList(u32) = .empty;
        defer ref_ids.deinit(a);
        var cur = try target.prefill(ids, 128);
        if (!target.c.isEos(cur)) {
            try ref_ids.append(a, cur);
            while (ref_ids.items.len < cs.max_toks) {
                cur = try target.step(cur);
                if (target.c.isEos(cur)) break;
                try ref_ids.append(a, cur);
            }
        }
        Model.use_qmv_1 = prev_qmv;

        // Timed plain c=1 with qmv_1
        target.reset();
        var cur2 = try target.prefill(ids, 128);
        const t_ref0 = nowMs();
        var n_ref: usize = 0;
        if (!target.c.isEos(cur2)) {
            n_ref = 1;
            while (n_ref < cs.max_toks) {
                cur2 = try target.step(cur2);
                if (target.c.isEos(cur2)) break;
                n_ref += 1;
            }
        }
        const ref_ms = nowMs() - t_ref0;
        const ref_tps = @as(f64, @floatFromInt(n_ref)) / (ref_ms / 1e3);

        var exact = (ref_ids.items.len == spec_ids.items.len);
        var match_cnt: usize = 0;
        for (0..@min(ref_ids.items.len, spec_ids.items.len)) |k| {
            if (ref_ids.items[k] == spec_ids.items[k]) match_cnt += 1 else exact = false;
        }
        if (!exact) all_ok = false;

        std.debug.print("  [{s:<16}] CrossDraft: {d:6.1} tok/s ({d:.2} tok/rnd, {d}/{d} acc) vs Plain c=1: {d:5.1} tok/s -> {d:.2}x | Parity: {d}/{d} ({s})\n", .{
            cs.name,
            stats.tokPerSec(),
            stats.avgTokensPerRound(),
            stats.drafts_accepted,
            stats.drafts_proposed,
            ref_tps,
            stats.tokPerSec() / ref_tps,
            match_cnt,
            ref_ids.items.len,
            if (exact) "100% BIT-EXACT" else "DIFF",
        });
    }

    // 4. Verify Exact Leviathan/Chen Rejection Sampling Math (200k Monte Carlo TVD) + Live temp=0.7 top_p=0.9 run!
    const tvd = try samp_mod.verifyRejectionExactness(a);
    const samp_prompt = try Tokenizer.formatChatPrompt(a, "Explain how a GPU tensor core multiplies two matrices in clear, concise technical terms.", false);
    defer a.free(samp_prompt);
    const samp_ids = try tok.encode(a, samp_prompt);
    defer a.free(samp_ids);
    const sp = samp_mod.SamplingParams{ .temperature = 0.7, .top_p = 0.9, .min_p = 0.05, .seed = 42 };
    const s_stats = try dec.generateSampled(samp_ids, 128, true, sp, null, a, null, null);
    std.debug.print("  [rejection_math  ] Leviathan/Chen 200k-draw TVD = {d:.5} ({s})\n", .{ tvd, if (tvd < 0.005) "EXACT PASS" else "FAIL" });
    std.debug.print("  [sampled T=0.7   ] CrossDraft: {d:6.1} tok/s ({d:.2} tok/rnd, {d}/{d} acc, {d} tok)\n", .{
        s_stats.tokPerSec(), s_stats.avgTokensPerRound(), s_stats.drafts_accepted, s_stats.drafts_proposed, s_stats.tokens_generated,
    });
    if (tvd >= 0.005) all_ok = false;

    return if (all_ok) 0 else 1;
}
