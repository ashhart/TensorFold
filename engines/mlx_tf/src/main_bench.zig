//! Benchmark subcommands: decode/prefill bench, wave bench, cache bench and the roofline.
const main_mod = @import("main.zig");
const batch_mod = @import("batch.zig");
const mtl = @import("metal4.zig");
const pcache_mod = @import("prefix_cache.zig");
const std = @import("std");
const weights = @import("weights.zig");
const Model = main_mod.Model;
const Tokenizer = main_mod.Tokenizer;
const nowMs = main_mod.nowMs;

pub fn cmdBench(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var prompt_len: usize = 128;
    var gen_tokens: usize = 128;
    var warmup: usize = 16;
    var chunk_size: u32 = 128;
    var sweep_apis = false;

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--prompt-len") and i + 1 < rest.len) {
            i += 1;
            prompt_len = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--tokens") and i + 1 < rest.len) {
            i += 1;
            gen_tokens = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--warmup") and i + 1 < rest.len) {
            i += 1;
            warmup = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--chunk") and i + 1 < rest.len) {
            i += 1;
            chunk_size = try std.fmt.parseInt(u32, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--sweep-apis")) {
            sweep_apis = true;
        } else if (std.mem.eql(u8, rest[i], "--no-qmv")) {
            Model.use_qmv_1 = false;
        } else if (std.mem.eql(u8, rest[i], "--no-fused")) {
            Model.use_fused_1 = false;
        } else if (std.mem.eql(u8, rest[i], "--prefill-nosplit")) {
            Model.use_nosplit = true;
        } else if (std.mem.eql(u8, rest[i], "--prefill-batched-moe")) {
            Model.use_batched_moe = true;
        }
    }

    var m = try Model.init(a, ctx, model_dir, .{ .max_context = @intCast(prompt_len + gen_tokens + 256), .max_rows = if (chunk_size == 0) 0 else @max(128, chunk_size) });
    defer m.deinit();

    const prompt = try a.alloc(u32, prompt_len);
    defer a.free(prompt);
    for (prompt, 0..) |*t, idx| t.* = @intCast((idx * 131 + 42) % 30000);

    if (sweep_apis) {
        m.auto_api = false;
        const apis = [_]mtl.BackendApi{ .metal4_device, .metal4_none, .metal3_serial, .metal3_concurrent };
        for (apis) |api| {
            ctx.api = api;
            m.reset();
            var t_w = try m.prefill(prompt, 128);
            for (0..8) |_| t_w = try m.step(t_w);
            m.reset();
            const tp0 = nowMs();
            var tok = try m.prefill(prompt, 128);
            const pp_ms = nowMs() - tp0;
            const td0 = nowMs();
            for (0..gen_tokens) |_| tok = try m.step(tok);
            const tg_ms = nowMs() - td0;
            std.debug.print("API {s:<18}: pp {d:6.1} tok/s ({d:5.2} ms) | tg {d:6.1} tok/s ({d:5.2} ms/tok) last={d}\n", .{
                @tagName(api),
                @as(f64, @floatFromInt(prompt_len)) / (pp_ms / 1e3),
                pp_ms,
                @as(f64, @floatFromInt(gen_tokens)) / (tg_ms / 1e3),
                tg_ms / @as(f64, @floatFromInt(gen_tokens)),
                tok,
            });
        }
        return 0;
    }

    // Warmup
    var tok = try m.prefill(prompt, chunk_size);
    for (0..warmup) |_| tok = try m.step(tok);

    // Timed run
    m.reset();
    const tp0 = nowMs();
    tok = try m.prefill(prompt, chunk_size);
    const pp_ms = nowMs() - tp0;

    const td0 = nowMs();
    for (0..gen_tokens) |_| tok = try m.step(tok);
    const tg_ms = nowMs() - td0;

    std.debug.print("Device : {s} ({d:.1} MiB weights)\n", .{ ctx.deviceName(), @as(f64, @floatFromInt(m.w.total_bytes)) / (1024.0 * 1024.0) });
    std.debug.print("Prefill: {d} tok in {d:.2} ms ({d:.1} tok/s)\n", .{ prompt_len, pp_ms, @as(f64, @floatFromInt(prompt_len)) / (pp_ms / 1e3) });
    std.debug.print("Decode : {d} tok in {d:.2} ms ({d:.1} tok/s, {d:.2} ms/tok)\n", .{
        gen_tokens, tg_ms, @as(f64, @floatFromInt(gen_tokens)) / (tg_ms / 1e3), tg_ms / @as(f64, @floatFromInt(gen_tokens)),
    });
    return 0;
}

pub fn cmdWaveBench(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var n_streams: usize = 16;
    var gen_tokens: usize = 128;

    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if ((std.mem.eql(u8, rest[i], "--streams") or std.mem.eql(u8, rest[i], "-n")) and i + 1 < rest.len) {
            i += 1;
            n_streams = try std.fmt.parseInt(usize, rest[i], 10);
        } else if ((std.mem.eql(u8, rest[i], "--tokens") or std.mem.eql(u8, rest[i], "-m")) and i + 1 < rest.len) {
            i += 1;
            gen_tokens = try std.fmt.parseInt(usize, rest[i], 10);
        }
    }
    try batch_mod.host.admit(0, n_streams);

    const t0 = nowMs();
    var tok = try Tokenizer.load(a, model_dir);
    defer tok.deinit();
    var m = try Model.init(a, ctx, model_dir, .{ .max_context = 4096 });
    defer m.deinit();
    var fe = try batch_mod.ForkBatchEngine.init(a, &m, n_streams, 512);
    defer fe.deinit();
    std.debug.print("Loaded model + {d}-stream zero-copy fork pool on {s} in {d:.0} ms ({d:.1} MiB weights)\n", .{
        n_streams, ctx.deviceName(), nowMs() - t0, @as(f64, @floatFromInt(m.w.total_bytes)) / (1024.0 * 1024.0),
    });

    const shared_context =
        \\<|im_start|>system
        \\You are an expert Apple Silicon GPU systems architect and compiler engineer. Answer concisely, accurately, and directly based on the technical document below.
        \\
        \\Document: Modern Apple Silicon GPUs combine wide unified memory bandwidth with dedicated 16-row hardware tensor units across dozens of compute cores. Hybrid language models alternate gated delta-net linear recurrence layers with grouped-query full attention layers. Linear recurrence layers maintain a fixed-size state matrix per head, making their memory footprint O(1) in sequence length, while full attention layers store key-value pairs only on every fourth layer. When multiple requests share a large system prompt or codebase context, prefilling the shared prefix once into read-only key-value buffers and forking only the small recurrent states eliminates redundant prefill work and unlocks full 16-row tensor utilization across concurrent decode streams.
        \\<|im_end|>
        \\<|im_start|>user
        \\
    ;
    const questions = [_][]const u8{
        "1. Summarize why hybrid models reduce KV cache memory.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "2. Explain what happens when decoding one token at a time.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "3. How does prefix forking save prefill compute?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "4. Compare recurrent state size versus KV cache growth.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "5. List three key hardware traits mentioned in the document.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "6. Why do 16 concurrent streams saturate tensor units?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "7. Rewrite the main idea in two crisp bullet points.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "8. What fraction of layers use full attention in this architecture?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "9. Give a one-paragraph executive overview.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "10. What data structures are shared read-only across streams?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "11. What state must be cloned per forked stream?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "12. Explain the trade-off between latency and throughput.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "13. Draft a concise API docstring for prefix-forked batching.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "14. Describe the memory complexity of gated delta-net layers.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "15. Why is unified memory important for Apple Silicon LLMs?\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "16. Provide a short checklist for benchmarking batched decode.\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    };

    const shared_ids = try tok.encode(a, shared_context);
    defer a.free(shared_ids);

    const delta_ids = try a.alloc([]u32, n_streams);
    @memset(delta_ids, &.{});
    defer {
        for (delta_ids) |d| a.free(d);
        a.free(delta_ids);
    }
    const specs = try a.alloc(batch_mod.StreamSpec, n_streams);
    defer a.free(specs);
    for (0..n_streams) |s| {
        delta_ids[s] = try tok.encode(a, questions[s % questions.len]);
        specs[s] = .{ .delta_tokens = delta_ids[s], .max_tokens = gen_tokens, .sampling = .{} };
    }

    // 1. Standalone parity reference for stream 0 (using qk_16 so reduction order matches batched decode)
    const full0 = try a.alloc(u32, shared_ids.len + delta_ids[0].len);
    defer a.free(full0);
    @memcpy(full0[0..shared_ids.len], shared_ids);
    @memcpy(full0[shared_ids.len..], delta_ids[0]);

    const prev_qmv = Model.use_qmv_1;
    const prev_split = Model.use_split_k;
    Model.use_qmv_1 = false;
    Model.use_split_k = false;
    m.reset();
    var ref0: std.ArrayList(u32) = .empty;
    defer ref0.deinit(a);
    var cur = try m.prefill(full0, 128);
    if (!m.c.isEos(cur)) {
        try ref0.append(a, cur);
        while (ref0.items.len < gen_tokens) {
            cur = try m.step(cur);
            if (m.c.isEos(cur)) break;
            try ref0.append(a, cur);
        }
    }
    Model.use_qmv_1 = prev_qmv;
    Model.use_split_k = prev_split;

    // Solo c=1 speed baseline (with qmv_1 enabled)
    m.reset();
    var cur_s = try m.prefill(full0, 128);
    const t_solo0 = nowMs();
    var solo_cnt: usize = 0;
    if (!m.c.isEos(cur_s)) {
        solo_cnt = 1;
        while (solo_cnt < gen_tokens) {
            cur_s = try m.step(cur_s);
            if (m.c.isEos(cur_s)) break;
            solo_cnt += 1;
        }
    }
    const solo_ms = nowMs() - t_solo0;
    const solo_tps = @as(f64, @floatFromInt(solo_cnt)) / (solo_ms / 1e3);

    Model.use_qmv_1 = false;
    const wave_outs = try a.alloc(std.ArrayList(u32), n_streams);
    @memset(wave_outs, .empty);
    defer {
        for (wave_outs) |*o| o.deinit(a);
        a.free(wave_outs);
    }

    var ws = try fe.runWave(shared_ids, specs[0..n_streams], wave_outs[0..n_streams], a, null, null);
    defer ws.deinit(a);
    Model.use_qmv_1 = prev_qmv;

    var match_cnt: usize = 0;
    var exact = (ref0.items.len == wave_outs[0].items.len);
    var first_diff: ?usize = null;
    for (0..@min(ref0.items.len, wave_outs[0].items.len)) |k| {
        if (ref0.items[k] == wave_outs[0].items[k]) {
            match_cnt += 1;
        } else {
            exact = false;
            if (first_diff == null) first_diff = k;
        }
    }

    std.debug.print("Stream 0 Forked Parity : {d}/{d} ({s})", .{
        match_cnt, ref0.items.len, if (exact) "100% BIT-EXACT" else "DIFF",
    });
    if (first_diff) |fd| {
        std.debug.print(" [first diff step {d}: got {d} '{s}' vs ref {d} '{s}']", .{
            fd,
            wave_outs[0].items[fd],
            tok.decodeToken(wave_outs[0].items[fd]),
            ref0.items[fd],
            tok.decodeToken(ref0.items[fd]),
        });
    }
    std.debug.print("\n", .{});
    std.debug.print("Solo c=1 Decode        : {d} tok in {d:.2} ms ({d:.1} tok/s)\n", .{
        solo_cnt, solo_ms, solo_tps,
    });
    std.debug.print("Forked {d}-Stream Wave  : {d} total tok ({d} steps) in {d:.2} ms -> {d:.1} tok/s aggregate ({d:.2}x solo!)\n", .{
        n_streams, ws.total_generated, ws.decode_steps, ws.decode_ms, ws.decodeTokPerSec(), ws.decodeTokPerSec() / solo_tps,
    });
    std.debug.print("  Prefix: {d} tok in {d:.2} ms | Fork GDN: {d:.2} ms | Delta prefill ({d} streams): {d:.2} ms | Saved cached_tokens: {d}\n", .{
        ws.prefix_tokens, ws.prefill_ms, ws.fork_ms, n_streams, ws.delta_prefill_ms, ws.cached_tokens,
    });
    std.debug.print("  E2E aggregate        : {d:.1} tok/s\n", .{ws.e2eTokPerSec()});

    return if (exact) 0 else 1;
}

pub fn cmdCacheBench(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    var repeats: usize = 8; // repeats of technical doc to create ~1,200-token shared system prompt
    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--repeats") and i + 1 < rest.len) {
            i += 1;
            repeats = try std.fmt.parseInt(usize, rest[i], 10);
        }
    }

    var tok = try Tokenizer.load(a, model_dir);
    defer tok.deinit();
    var m = try Model.init(a, ctx, model_dir, .{ .max_context = 8192 });
    defer m.deinit();

    var im_end_id: u32 = 0;
    if (tok.encode(a, "<|im_end|>")) |ids| {
        defer a.free(ids);
        if (ids.len == 1) im_end_id = ids[0];
    } else |_| {}

    var pcache = try pcache_mod.HybridPrefixCache.init(a, &m, 4, im_end_id);
    defer pcache.deinit();

    // Build a realistic large system prompt (~1,200 tokens)
    var sys_buf: std.ArrayList(u8) = .empty;
    defer sys_buf.deinit(a);
    try sys_buf.appendSlice(a, "You are a senior Apple Silicon GPU architect. Reference manual:\n");
    for (0..repeats) |r| {
        const para = try std.fmt.allocPrint(a, "Section {d}: Modern Apple Silicon GPUs combine wide unified memory bandwidth with dedicated 16-row hardware tensor units across dozens of compute cores. Hybrid Gated DeltaNet layers maintain an O(1) recurrent matrix per head while full GQA layers store KV pairs on every fourth layer. Caching recurrent GDN state checkpoints alongside zero-copy KV prefixes eliminates redundant prefill compute across multi-turn conversations and sibling agent queries.\n", .{r + 1});
        defer a.free(para);
        try sys_buf.appendSlice(a, para);
    }

    const turn1_msgs = [_]Tokenizer.ChatMessage{
        .{ .role = "system", .content = sys_buf.items },
        .{ .role = "user", .content = "In one crisp sentence, why does hybrid prefix caching need GDN checkpoints?" },
    };
    const sibling_msgs = [_]Tokenizer.ChatMessage{
        .{ .role = "system", .content = sys_buf.items },
        .{ .role = "user", .content = "In one crisp sentence, why are KV slots zero-copy during prefix hits?" },
    };
    const p1_str = try Tokenizer.formatChatMessages(a, &turn1_msgs, true, false);
    defer a.free(p1_str);
    const p2_str = try Tokenizer.formatChatMessages(a, &sibling_msgs, true, false);
    defer a.free(p2_str);

    const p1_ids = try tok.encode(a, p1_str);
    defer a.free(p1_ids);
    const p2_ids = try tok.encode(a, p2_str);
    defer a.free(p2_ids);

    // 1. Cold baseline for sibling query (no cache)
    const prev_qmv = Model.use_qmv_1;
    const prev_split = Model.use_split_k;
    Model.use_qmv_1 = false;
    Model.use_split_k = false;
    m.reset();
    const t_cold0 = nowMs();
    var ref_tok = try m.prefill(p2_ids, 128);
    const cold_ttft = nowMs() - t_cold0;
    var ref_out: [48]u32 = undefined;
    ref_out[0] = ref_tok;
    for (1..48) |k| {
        ref_tok = try m.step(ref_tok);
        ref_out[k] = ref_tok;
    }

    // 2. Turn 1 (cold miss -> auto-checkpoints system prompt at `<|im_end|>`)
    pcache.invalidate();
    const r1 = try pcache.prefillCached(p1_ids, 128, false);
    var t1_gen: [24]u32 = undefined;
    t1_gen[0] = r1.next_tok;
    for (1..24) |k| t1_gen[k] = try m.step(t1_gen[k - 1]);
    try pcache.commitGenerated(&t1_gen, t1_gen[23]);

    // 3. Sibling query sharing the same ~1,200-token system prompt -> INSTANT GDN+KV PREFIX HIT!
    const t_hit0 = nowMs();
    const r2 = try pcache.prefillCached(p2_ids, 128, false);
    const hit_ttft = nowMs() - t_hit0;
    var hit_out: [48]u32 = undefined;
    hit_out[0] = r2.next_tok;
    for (1..48) |k| hit_out[k] = try m.step(hit_out[k - 1]);

    Model.use_qmv_1 = prev_qmv;
    Model.use_split_k = prev_split;

    var matched: usize = 0;
    for (0..48) |k| {
        if (ref_out[k] == hit_out[k]) matched += 1;
    }

    std.debug.print("Hybrid KV+GDN Prefix Cache Benchmark ({s}, {d}-tok prompt):\n", .{ ctx.deviceName(), p2_ids.len });
    std.debug.print("  Turn 1 (cold)   : cached={d:4} prefilled={d:4} | prefill={d:6.2} ms\n", .{ r1.cached_tokens, r1.prefilled_tokens, r1.prefill_ms });
    std.debug.print("  Sibling (CACHED): cached={d:4} prefilled={d:4} | restore={d:5.2} ms + delta={d:6.2} ms = {d:6.2} ms TTFT\n", .{
        r2.cached_tokens, r2.prefilled_tokens, r2.restore_ms, r2.prefill_ms, hit_ttft,
    });
    std.debug.print("  Cold Baseline   : {d:6.2} ms TTFT -> {d:.2}x TTFT speedup!\n", .{ cold_ttft, cold_ttft / hit_ttft });
    std.debug.print("  Token Parity    : {d}/48 ({s})\n", .{ matched, if (matched == 48) "100% BIT-EXACT" else "DIFF" });

    return if (matched == 48 and r2.cached_tokens > 0) 0 else 1;
}

const RooflineArgs = struct { decode_toks: usize = 64, prefill_toks: usize = 512, max_context: u32 = 832 };

/// Roofline flags; null when the 64-token warmup prefill, one timed decode step or a u32 context cannot be met.
fn parseRooflineArgs(rest: []const [:0]const u8) !?RooflineArgs {
    var out: RooflineArgs = .{};
    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--tokens") and i + 1 < rest.len) {
            i += 1;
            out.decode_toks = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--prefill") and i + 1 < rest.len) {
            i += 1;
            out.prefill_toks = try std.fmt.parseInt(usize, rest[i], 10);
        }
    }
    if (out.prefill_toks < 64 or out.decode_toks == 0) return null;
    const ctx_len = std.math.add(usize, out.prefill_toks, out.decode_toks) catch return null;
    out.max_context = std.math.cast(u32, std.math.add(usize, ctx_len, 256) catch return null) orelse return null;
    return out;
}

pub fn cmdRoofline(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, rest: []const [:0]const u8) !u8 {
    const args = (try parseRooflineArgs(rest)) orelse {
        std.debug.print("Error: roofline needs --prefill >= 64 and --tokens >= 1 within a u32 context.\n", .{});
        return 2;
    };
    const decode_toks = args.decode_toks;
    const prefill_toks = args.prefill_toks;

    var m = try Model.init(a, ctx, model_dir, .{ .max_context = args.max_context });
    defer m.deinit();

    // 1. Live Bare-Metal Unified Memory DRAM Bandwidth Calibration (2 x 256 MiB = 512 MiB > SLC!)
    const CopyParams = extern struct { count: u32 };
    const buf_bytes: usize = 256 * 1024 * 1024;
    const u4_cnt: u32 = @intCast(buf_bytes / 16);
    const src_b = try ctx.allocBuffer(buf_bytes);
    defer src_b.deinit();
    const dst_b = try ctx.allocBuffer(buf_bytes);
    defer dst_b.deinit();
    ctx.commitResidency();
    @memset(src_b.ptr[0..buf_bytes], 0x5A);

    // Warmup 2 copies, time best-of-8 copies
    for (0..2) |_| {
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(m.p.copy_u4);
        enc.setBuffer(src_b, 0, 0);
        enc.setBuffer(dst_b, 0, 1);
        enc.setValue(CopyParams{ .count = u4_cnt }, 2);
        enc.dispatchThreads(.{ .width = u4_cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
    }
    var best_copy_ms: f64 = 1e9;
    var sum_copy_ms: f64 = 0.0;
    const copy_reps: usize = 8;
    for (0..copy_reps) |_| {
        const t0 = nowMs();
        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(m.p.copy_u4);
        enc.setBuffer(src_b, 0, 0);
        enc.setBuffer(dst_b, 0, 1);
        enc.setValue(CopyParams{ .count = u4_cnt }, 2);
        enc.dispatchThreads(.{ .width = u4_cnt, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();
        const dt = nowMs() - t0;
        if (dt < best_copy_ms) best_copy_ms = dt;
        sum_copy_ms += dt;
    }
    const mean_copy_ms = sum_copy_ms / @as(f64, @floatFromInt(copy_reps));
    const total_copy_gb = (2.0 * @as(f64, @floatFromInt(buf_bytes))) / 1e9; // 536.87 MB decimal GB
    const peak_bw_gbs = total_copy_gb / (best_copy_ms / 1e3);
    const mean_bw_gbs = total_copy_gb / (mean_copy_ms / 1e3);

    const embed_bytes: usize = m.c.vocab_size * (m.c.hidden_size / 2 + (m.c.hidden_size / 64) * 4);
    const active_weight_bytes: usize = if (m.w.total_bytes > embed_bytes) m.w.total_bytes - embed_bytes else m.w.total_bytes;
    const gdn_rw_bytes: usize = if (m.c.numLinearLayers() > 0) 2 * m.gdn_state_buf.len else 0;
    const bytes_per_tok: f64 = @floatFromInt(active_weight_bytes + gdn_rw_bytes);
    const sol_tps = (peak_bw_gbs * 1e9) / bytes_per_tok;

    // 3. Measure Prefill (512 tok), c=1 Decode (super-fused), and M=16 Tensor-Unit Verify!
    const prompt = try a.alloc(u32, prefill_toks);
    defer a.free(prompt);
    for (prompt, 0..) |*t, idx| t.* = @intCast((idx * 131 + 42) % 30000);

    // Warmup
    var tok = try m.prefill(prompt[0..64], 64);
    for (0..8) |_| tok = try m.step(tok);

    // Timed Prefill
    m.reset();
    const tp0 = nowMs();
    tok = try m.prefill(prompt, 128);
    const pp_ms = nowMs() - tp0;
    const pp_tps = @as(f64, @floatFromInt(prefill_toks)) / (pp_ms / 1e3);

    // Timed c=1 Decode (track median/best + average!)
    var step_times = try a.alloc(f64, decode_toks);
    defer a.free(step_times);
    const td0 = nowMs();
    for (0..decode_toks) |si| {
        const ts0 = nowMs();
        tok = try m.step(tok);
        step_times[si] = nowMs() - ts0;
    }
    const tg_ms = nowMs() - td0;
    const mean_tps = @as(f64, @floatFromInt(decode_toks)) / (tg_ms / 1e3);
    std.mem.sort(f64, step_times, {}, std.sort.asc(f64));
    const p10_ms = step_times[decode_toks / 10];
    const p50_ms = step_times[decode_toks / 2];
    const p10_tps = 1000.0 / p10_ms;

    // Timed M=16 hardware tensor-unit verify step
    var verify16: [16]u32 = undefined;
    for (&verify16, 0..) |*v, k| v.* = @intCast(100 + k);
    var best_v16_ms: f64 = 1e9;
    for (0..6) |_| {
        const tv0 = nowMs();
        _ = try m.verifyChain(&verify16);
        const dt = nowMs() - tv0;
        if (dt < best_v16_ms) best_v16_ms = dt;
    }

    // Approximate active MACs per token = 2 * active_4bit_params (each 4-bit weight ~ 0.5625 bytes)
    const active_params: f64 = @as(f64, @floatFromInt(active_weight_bytes)) / 0.5625;
    const pp_tflops = (2.0 * active_params * @as(f64, @floatFromInt(prefill_toks))) / ((pp_ms / 1e3) * 1e12);
    const eff_bw_mean = (bytes_per_tok * mean_tps) / 1e9;
    const eff_bw_p10 = (bytes_per_tok * p10_tps) / 1e9;
    const sol_pct_mean = (eff_bw_mean / peak_bw_gbs) * 100.0;
    const sol_pct_p10 = (eff_bw_p10 / peak_bw_gbs) * 100.0;

    std.debug.print(
        \\
        \\╔══════════════════════════════════════════════════════════════════════════════╗
        \\║                m4lm HARDWARE ROOFLINE & SPEED-OF-LIGHT REPORT                ║
        \\╠══════════════════════════════════════════════════════════════════════════════╣
        \\║ Device                     : {s:<47} ║
        \\║ Live DRAM Copy (512 MiB)   : {d:6.1} GB/s peak  ({d:6.1} GB/s mean)              ║
        \\║ Active Traffic / Token     : {d:7.1} MiB weights + {d:5.1} MiB GDN R/W          ║
        \\║ Speed-of-Light Ceiling     : {d:6.1} tok/s (at {d:5.1} GB/s live DRAM)         ║
        \\╠══════════════════════════════════════════════════════════════════════════════╣
        \\║ c=1 Decode (mean)          : {d:6.1} tok/s ({d:5.2} ms) -> {d:5.1} GB/s ({d:5.1}% SOL) ║
        \\║ c=1 Decode (p10 / p50)     : {d:6.1} tok/s ({d:5.2}/{d:5.2} ms) -> {d:5.1} GB/s ({d:5.1}% SOL)║
        \\║ Prefill ({d:3} tok)          : {d:7.1} tok/s ({d:7.2} ms) -> {d:5.2} TFLOPS          ║
        \\║ M=16 Tensor Verify (best)  : {d:6.2} ms ({d:4.2}x of p10 c=1 -> {d:5.1}x eff!)     ║
        \\╚══════════════════════════════════════════════════════════════════════════════╝
        \\
    , .{
        ctx.deviceName(),
        peak_bw_gbs,
        mean_bw_gbs,
        @as(f64, @floatFromInt(active_weight_bytes)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(gdn_rw_bytes)) / (1024.0 * 1024.0),
        sol_tps,
        peak_bw_gbs,
        mean_tps,
        tg_ms / @as(f64, @floatFromInt(decode_toks)),
        eff_bw_mean,
        sol_pct_mean,
        p10_tps,
        p10_ms,
        p50_ms,
        eff_bw_p10,
        sol_pct_p10,
        prefill_toks,
        pp_tps,
        pp_ms,
        pp_tflops,
        best_v16_ms,
        best_v16_ms / p10_ms,
        16.0 / (best_v16_ms / p10_ms),
    });
    return 0;
}

test "roofline: refuse a prefill below the warmup, zero decode tokens and a context past u32" {
    const ok = (try parseRooflineArgs(&.{})).?;
    try std.testing.expectEqual(@as(usize, 64), ok.decode_toks);
    try std.testing.expectEqual(@as(usize, 512), ok.prefill_toks);
    try std.testing.expectEqual(@as(u32, 832), ok.max_context);
    const min = (try parseRooflineArgs(&.{ "--prefill", "64", "--tokens", "1" })).?;
    try std.testing.expectEqual(@as(u32, 321), min.max_context);
    try std.testing.expectEqual(@as(?RooflineArgs, null), try parseRooflineArgs(&.{ "--prefill", "63" }));
    try std.testing.expectEqual(@as(?RooflineArgs, null), try parseRooflineArgs(&.{ "--tokens", "0" }));
    try std.testing.expectEqual(@as(?RooflineArgs, null), try parseRooflineArgs(&.{ "--prefill", "4294967040" }));
    try std.testing.expectError(error.InvalidCharacter, parseRooflineArgs(&.{ "--tokens", "x" }));
}
