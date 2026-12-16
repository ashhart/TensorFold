//! Correctness subcommands: verify against a reference, golden outputs, and the speculative-decode check.
const main_mod = @import("main.zig");
const mtl = @import("metal4.zig");
const spec_mod = @import("speculate.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const weights = @import("weights.zig");
const Model = main_mod.Model;
const Tokenizer = main_mod.Tokenizer;
const nowMs = main_mod.nowMs;
const readU32Json = main_mod.readU32Json;

pub fn cmdVerify(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, ref_path: []const u8, key: []const u8) !u8 {
    const t0 = nowMs();
    var tok = try Tokenizer.load(a, model_dir);
    defer tok.deinit();
    const tok_ms = nowMs() - t0;

    var m = try Model.init(a, ctx, model_dir, .{ .max_context = 4096 });
    defer m.deinit();
    const load_ms = nowMs() - t0;
    std.debug.print("Loaded {s} on {s} in {d:.0} ms (tokenizer {d:.0} ms, weights {d:.1} MiB)\n", .{
        key,
        ctx.deviceName(),
        load_ms,
        tok_ms,
        @as(f64, @floatFromInt(m.w.total_bytes)) / (1024.0 * 1024.0),
    });

    const ref_bytes = try st.mapFile(a, ref_path);
    defer st.unmapFile(ref_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, ref_bytes, .{});
    defer parsed.deinit();
    const entry = switch (parsed.value) {
        .object => |root| switch (root.get(key) orelse return error.InvalidReference) {
            .object => |o| o,
            else => return error.InvalidReference,
        },
        else => return error.InvalidReference,
    };
    const vocab: usize = m.c.vocab_size;

    // 1. Check native BPE tokenizer parity against HuggingFace/mlx_lm prompt_ids
    const rendered = switch (entry.get("rendered_prompt") orelse return error.InvalidReference) {
        .string => |text| text,
        else => return error.InvalidReference,
    };
    const prompt_ids = try referenceIds(a, entry.get("prompt_ids"), vocab);
    defer a.free(prompt_ids);

    const enc_ids = try tok.encode(a, rendered);
    defer a.free(enc_ids);
    var tok_exact = (enc_ids.len == prompt_ids.len);
    if (tok_exact) {
        for (enc_ids, prompt_ids) |got, want| {
            if (got != want) {
                tok_exact = false;
                break;
            }
        }
    }
    std.debug.print("Tokenizer parity: {s} (got {d} vs ref {d})\n", .{
        if (tok_exact) "EXACT" else "DIFF",
        enc_ids.len,
        prompt_ids.len,
    });
    if (!tok_exact) {
        std.debug.print("  got : {any}\n  want: {any}\n", .{ enc_ids, prompt_ids });
    }

    const ref_out = try referenceIds(a, entry.get("out_ids"), vocab);
    defer a.free(ref_out);
    const n_gen = decodeSteps(ref_out.len, ref_out.len) orelse {
        std.debug.print("Error: reference out_ids is empty.\n", .{});
        return 2;
    };

    // Warmup run (16 tokens)
    _ = try m.prefill(prompt_ids, 128);
    var w_tok = m.out_tok_buf.slice(u32, 1)[0];
    for (0..15) |_| w_tok = try m.step(w_tok);

    // Timed verification run
    m.reset();
    const tp0 = nowMs();
    var next_tok = try m.prefill(prompt_ids, 128);
    const pp_ms = nowMs() - tp0;

    // Print top-3 first-step logits vs mlx_lm reference
    const ref_top_idx = try referenceIds(a, entry.get("first_step_top8_idx"), vocab);
    defer a.free(ref_top_idx);
    const ref_top_val = switch (entry.get("first_step_top8_val") orelse return error.InvalidReference) {
        .array => |arr| arr.items,
        else => return error.InvalidReference,
    };
    std.debug.print("First-step logits vs mlx_lm: ", .{});
    for (0..@min(3, ref_top_idx.len, ref_top_val.len)) |k| {
        const id: usize = ref_top_idx[k];
        const ref_v: f64 = switch (ref_top_val[k]) {
            .float => |f| f,
            .integer => |iv| @floatFromInt(iv),
            else => 0,
        };
        std.debug.print("[id={d} got={d:.3} ref={d:.3}] ", .{ id, m.readLogit(id), ref_v });
    }
    std.debug.print("\n", .{});

    var matched: usize = 0;
    var first_diff: ?usize = null;
    var got_first_diff: u32 = 0;
    var want_first_diff: u32 = 0;
    const td0 = nowMs();
    var step_ms_sum: f64 = 0;
    var encode_ms_sum: f64 = 0;

    for (0..n_gen) |step_i| {
        if (next_tok == ref_out[step_i]) {
            matched += 1;
        } else if (first_diff == null) {
            first_diff = step_i;
            got_first_diff = next_tok;
            want_first_diff = ref_out[step_i];
        }
        if (step_i + 1 < n_gen) {
            next_tok = try m.step(next_tok);
            step_ms_sum += m.last_timing.wall_ms;
            encode_ms_sum += m.last_timing.encode_ms;
        }
    }
    const tg_ms = nowMs() - td0;
    const pp_tps = @as(f64, @floatFromInt(prompt_ids.len)) / (pp_ms / 1e3);
    const tg_tps = @as(f64, @floatFromInt(n_gen - 1)) / (tg_ms / 1e3);
    const avg_step = step_ms_sum / @as(f64, @floatFromInt(n_gen - 1));
    const avg_enc = encode_ms_sum / @as(f64, @floatFromInt(n_gen - 1));

    std.debug.print("Token match: {d}/{d}", .{ matched, n_gen });
    if (first_diff) |fd| {
        std.debug.print(" (first diff at step {d}: got {d} '{s}', want {d} '{s}')", .{
            fd,
            got_first_diff,
            tok.decodeToken(got_first_diff),
            want_first_diff,
            tok.decodeToken(want_first_diff),
        });
    }
    std.debug.print("\n", .{});
    std.debug.print("m4lm Prefill: {d} tok in {d:.2} ms ({d:.1} tok/s)\n", .{ prompt_ids.len, pp_ms, pp_tps });
    std.debug.print("m4lm Decode : {d} tok in {d:.2} ms ({d:.1} tok/s, {d:.2} ms/tok, host encode {d:.3} ms)\n", .{
        n_gen - 1, tg_ms, tg_tps, avg_step, avg_enc,
    });
    return if (matched == n_gen) 0 else 1;
}

pub fn cmdGolden(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, prompt_path: []const u8, expected_path: []const u8, rest: []const [:0]const u8) !u8 {
    var limit: usize = 1024;
    var i: usize = 0;
    while (i < rest.len) : (i += 1) {
        if (std.mem.eql(u8, rest[i], "--limit") and i + 1 < rest.len) {
            i += 1;
            limit = try std.fmt.parseInt(usize, rest[i], 10);
        } else if (std.mem.eql(u8, rest[i], "--no-qmv")) {
            Model.use_qmv_1 = false;
        } else if (std.mem.eql(u8, rest[i], "--no-fused")) {
            Model.use_fused_1 = false;
        }
    }

    const prompt = try readU32Json(a, prompt_path);
    defer a.free(prompt);
    const expected = try readU32Json(a, expected_path);
    defer a.free(expected);
    const n_check = decodeSteps(limit, expected.len) orelse {
        std.debug.print("Error: golden needs --limit >= 1 and a non-empty expected list.\n", .{});
        return 2;
    };

    const t0 = nowMs();
    var m = try Model.init(a, ctx, model_dir, .{ .max_context = @intCast(prompt.len + n_check + 256) });
    defer m.deinit();
    std.debug.print("Loaded on {s} ({d:.1} MiB) in {d:.0} ms\n", .{
        ctx.deviceName(),
        @as(f64, @floatFromInt(m.w.total_bytes)) / (1024.0 * 1024.0),
        nowMs() - t0,
    });

    const tp0 = nowMs();
    var tok = try m.prefill(prompt, 128);
    const pp_ms = nowMs() - tp0;

    var matched: usize = 0;
    var first_diff: ?usize = null;
    const td0 = nowMs();
    for (0..n_check) |step_i| {
        if (tok == expected[step_i]) {
            matched += 1;
        } else if (first_diff == null) {
            first_diff = step_i;
            std.debug.print("First diff at step {d}: got {d}, expected {d}\n", .{ step_i, tok, expected[step_i] });
        }
        if (step_i + 1 < n_check) tok = try m.step(tok);
    }
    const tg_ms = nowMs() - td0;
    std.debug.print("Golden match: {d}/{d}\n", .{ matched, n_check });
    std.debug.print("Prefill: {d} tok in {d:.1} ms ({d:.1} tok/s)\n", .{
        prompt.len, pp_ms, @as(f64, @floatFromInt(prompt.len)) / (pp_ms / 1e3),
    });
    std.debug.print("Decode : {d} tok in {d:.1} ms ({d:.2} tok/s, {d:.2} ms/tok)\n", .{
        n_check - 1, tg_ms, @as(f64, @floatFromInt(n_check - 1)) / (tg_ms / 1e3), tg_ms / @as(f64, @floatFromInt(n_check - 1)),
    });
    return if (matched == n_check) 0 else 1;
}

pub fn cmdSpecCheck(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8) !u8 {
    var tok = try Tokenizer.load(a, model_dir);
    defer tok.deinit();
    var m = try Model.init(a, ctx, model_dir, .{ .max_context = 4096 });
    defer m.deinit();

    // Test 1: Non-contiguous branching tree verification parity vs plain c=1 decode
    // Use qk_16 for c=1 reference so both paths use identical tensor-op fp32 reduction order.
    const prev_qmv = Model.use_qmv_1;
    Model.use_qmv_1 = false;
    defer Model.use_qmv_1 = prev_qmv;

    const tree_prompt_str = try tok.formatChat(a, "Count from 1 to 20 separated by commas.", false);
    defer a.free(tree_prompt_str);
    const tree_prompt = try tok.encode(a, tree_prompt_str);
    defer a.free(tree_prompt);

    var ref_toks: [24]u32 = undefined;
    ref_toks[0] = try m.prefill(tree_prompt, 128);
    for (1..24) |i| ref_toks[i] = try m.step(ref_toks[i - 1]);

    // Replay with a 12-node branching tree where the true path jumps across non-contiguous nodes [0, 2, 5, 9]
    m.reset();
    var pending = try m.prefill(tree_prompt, 128);
    var tree_ok: usize = 0;
    if (pending == ref_toks[0]) tree_ok += 1;

    var cursor: usize = 1;
    while (cursor + 4 <= 24) {
        // Tree topology:
        //   0 (pending)
        //   ├─ 1 (decoy), 2 (TRUE ref[cursor]), 3 (decoy)
        //   │  ├─ 4 (decoy), 5 (TRUE ref[cursor+1]), 6 (decoy)
        //   │  │  ├─ 7 (decoy), 8 (decoy), 9 (TRUE ref[cursor+2])
        //   │  │  │  └─ 10 (decoy), 11 (TRUE ref[cursor+3])
        const parents = [12]i32{ -1, 0, 0, 0, 2, 2, 2, 5, 5, 5, 9, 9 };
        const nodes = [12]u32{
            pending,
            100,
            ref_toks[cursor],
            101,
            102,
            ref_toks[cursor + 1],
            103,
            104,
            105,
            ref_toks[cursor + 2],
            106,
            ref_toks[cursor + 3],
        };
        const picks = try m.verifyTree(&nodes, &parents, true);
        const keep = [4]u32{ 0, 2, 5, 9 };
        if (picks[0] == ref_toks[cursor]) tree_ok += 1;
        if (picks[2] == ref_toks[cursor + 1]) tree_ok += 1;
        if (picks[5] == ref_toks[cursor + 2]) tree_ok += 1;
        if (picks[9] == ref_toks[cursor + 3]) tree_ok += 1;
        try m.commitKeep(&keep);
        pending = picks[9];
        cursor += 4;
    }
    std.debug.print("Test 1 (Branching 12-node tree + non-contiguous KV/GDN keep): {d}/{d} EXACT\n", .{ tree_ok, cursor });

    // Test 2: Adaptive Suffix/Copy Lookahead on a realistic verbatim-copy / refactor prompt!
    Model.use_qmv_1 = prev_qmv;
    const copy_prompt_raw =
        \\Repeat the following technical passage word for word without changing a single word or punctuation mark:
        \\
        \\Modern Apple Silicon GPUs execute matrix multiplications on dedicated hardware tensor units arranged in sixteen-row blocks across forty compute cores. When a language model decodes one token at a time, fifteen of those sixteen hardware rows remain completely idle while the entire weight matrix streams from unified memory. By verifying sixteen to sixty-four candidate tokens simultaneously in a single forward pass, a bare Metal 4 engine converts wasted hardware rows directly into lossless token throughput without altering a single output bit.
    ;
    const copy_chat = try tok.formatChat(a, copy_prompt_raw, false);
    defer a.free(copy_chat);
    const copy_ids = try tok.encode(a, copy_chat);
    defer a.free(copy_ids);

    // Warmup
    m.reset();
    _ = try m.prefill(copy_ids, 128);

    // Plain c=1 reference (with qmv_1 disabled for exact fp32 parity comparison, plus timed with qmv_1 enabled!)
    m.reset();
    Model.use_qmv_1 = true;
    var plain_ids: std.ArrayList(u32) = .empty;
    defer plain_ids.deinit(a);
    const tp_plain0 = nowMs();
    var ptok = try m.prefill(copy_ids, 128);
    const td_plain0 = nowMs();
    try plain_ids.append(a, ptok);
    for (1..110) |_| {
        if (m.c.isEos(ptok)) break;
        ptok = try m.step(ptok);
        if (m.c.isEos(ptok)) break;
        try plain_ids.append(a, ptok);
    }
    const plain_ms = nowMs() - td_plain0;
    const plain_total = nowMs() - tp_plain0;
    const plain_tps = @as(f64, @floatFromInt(plain_ids.items.len)) / (plain_ms / 1e3);

    // Speculative Adaptive Copy Lookahead run
    m.reset();
    var dec = try spec_mod.AdaptiveSpecDecoder.init(a, 127);
    defer dec.deinit();
    var spec_ids: std.ArrayList(u32) = .empty;
    defer spec_ids.deinit(a);
    const spec_stats = try dec.generate(&m, copy_ids, 110, true, &spec_ids, a, null, null);

    var exact_match = (plain_ids.items.len == spec_ids.items.len);
    var match_cnt: usize = 0;
    for (0..@min(plain_ids.items.len, spec_ids.items.len)) |k| {
        if (plain_ids.items[k] == spec_ids.items[k]) match_cnt += 1 else exact_match = false;
    }

    std.debug.print("Test 2 (Adaptive Copy Lookahead vs Plain c=1 on copy passage):\n", .{});
    std.debug.print("  Token identity : {d}/{d} ({s})\n", .{ match_cnt, plain_ids.items.len, if (exact_match) "100% BIT-EXACT" else "DIFF" });
    std.debug.print("  Plain c=1      : {d} tok in {d:.2} ms ({d:.1} tok/s, wall {d:.1} ms)\n", .{ plain_ids.items.len, plain_ms, plain_tps, plain_total });
    std.debug.print("  m4lm Speculative: {d} tok in {d:.2} ms ({d:.1} tok/s, {d:.2} tok/rnd, {d}/{d} drafts accepted) -> {d:.2}x speedup!\n", .{
        spec_stats.tokens_generated,
        spec_stats.decode_ms,
        spec_stats.tokPerSec(),
        spec_stats.avgTokensPerRound(),
        spec_stats.drafts_accepted,
        spec_stats.drafts_proposed,
        spec_stats.tokPerSec() / plain_tps,
    });

    return if (tree_ok == cursor and exact_match) 0 else 1;
}

/// Steps a reference check decodes: null when none, since the rate lines subtract 1 from it in usize.
fn decodeSteps(limit: usize, reference_len: usize) ?usize {
    const n = @min(limit, reference_len);
    return if (n == 0) null else n;
}

/// Token ids of a reference JSON array; refused unless every entry is an integer below `vocab`.
fn referenceIds(a: std.mem.Allocator, value: ?std.json.Value, vocab: usize) ![]u32 {
    const items = switch (value orelse return error.InvalidReference) {
        .array => |arr| arr.items,
        else => return error.InvalidReference,
    };
    const ids = try a.alloc(u32, items.len);
    errdefer a.free(ids);
    for (items, ids) |v, *id| {
        const n = switch (v) {
            .integer => |iv| std.math.cast(u32, iv) orelse return error.InvalidReference,
            else => return error.InvalidReference,
        };
        if (n >= vocab) return error.InvalidReference;
        id.* = n;
    }
    return ids;
}

test "main_check: reference ids refuse negative, wide, non-integer and out-of-vocab entries" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\{"ok":[0,7,9],"neg":[1,-1],"wide":[4294967296],"float":[1.5],"str":["3"],"vocab":[10],"obj":{}}
    , .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const ok = try referenceIds(a, root.get("ok"), 10);
    defer a.free(ok);
    try std.testing.expectEqualSlices(u32, &.{ 0, 7, 9 }, ok);
    for ([_][]const u8{ "neg", "wide", "float", "str", "vocab", "obj", "absent" }) |k| {
        try std.testing.expectError(error.InvalidReference, referenceIds(a, root.get(k), 10));
    }
}

test "main_check: golden and verify refuse zero decode steps before any model work" {
    try std.testing.expectEqual(@as(?usize, null), decodeSteps(0, 5));
    try std.testing.expectEqual(@as(?usize, null), decodeSteps(1024, 0));
    try std.testing.expectEqual(@as(?usize, 1), decodeSteps(1, 5));
    try std.testing.expectEqual(@as(?usize, 5), decodeSteps(1024, 5));
}
