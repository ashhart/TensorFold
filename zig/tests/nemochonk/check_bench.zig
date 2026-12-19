//! Throughput and NAX prefill parity benchmarks for tf-nemochonk-check.
const std = @import("std");
const mtl = @import("metal");
const nc = @import("nemochonk");

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

const Parity = struct { cos: f64, max_abs: f32, rmse: f64 };

fn compareF32(a: []const f32, b: []const f32) Parity {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var se: f64 = 0;
    var ma: f32 = 0;
    for (a, b) |x, y| {
        const xf: f64 = x;
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        const d = xf - yf;
        se += d * d;
        const ad: f32 = @abs(x - y);
        if (ad > ma) ma = ad;
    }
    return .{ .cos = dot / @sqrt(na * nb), .max_abs = ma, .rmse = @sqrt(se / @as(f64, @floatFromInt(a.len))) };
}

fn compareBf16ToF32(bf: []const u16, ref: []const f32) Parity {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    var se: f64 = 0;
    var ma: f32 = 0;
    for (bf, ref) |bits, y| {
        const x = bf16ToF32(bits);
        const xf: f64 = x;
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        const d = xf - yf;
        se += d * d;
        const ad: f32 = @abs(x - y);
        if (ad > ma) ma = ad;
    }
    return .{ .cos = dot / @sqrt(na * nb), .max_abs = ma, .rmse = @sqrt(se / @as(f64, @floatFromInt(bf.len))) };
}

pub fn runCmd(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("GPU command buffer failed: {s}\n", .{msg});
        return error.MetalCommandFailed;
    }
}

pub fn nowNs(io: std.Io) i128 {
    return std.Io.Clock.awake.now(io).nanoseconds;
}

pub fn benchPrompt(
    gpa: std.mem.Allocator,
    io: std.Io,
    label: []const u8,
    prompt_ids: []const u32,
    decode_tokens: u32,
    model: *const nc.weights.Model,
    k: *const nc.kernels.Kernels,
    state: *nc.state.State,
    sc: *nc.round.Scratch,
    queue: mtl.Queue,
) !void {
    const H: usize = model.c.hidden;

    // 1. Plain autoregressive decode (1 token per CB).
    state.reset(0);
    try sc.load(state, &.{.{ .slot = 0, .rows = @intCast(prompt_ids.len), .commit = true }}, prompt_ids);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 1 });
        enc.end();
        try runCmd(cb);
    }
    state.advance(0, @intCast(prompt_ids.len), true, @intCast(prompt_ids.len));
    const first_tok = sc.tokens.slice(u32, 1)[0];

    const plain_out = try gpa.alloc(u32, decode_tokens);
    defer gpa.free(plain_out);
    plain_out[0] = first_tok;

    const t_dec0 = nowNs(io);
    for (1..decode_tokens) |step| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const prev = [_]u32{plain_out[step - 1]};
        try sc.load(state, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &prev);
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 1 });
        enc.end();
        try runCmd(cb);
        state.advance(0, 1, true, 1);
        plain_out[step] = sc.tokens.slice(u32, 1)[0];
    }
    const dec_s = @as(f64, @floatFromInt(nowNs(io) - t_dec0)) / 1e9;
    std.debug.print("[MEASURED] [{s}] Plain decode ({d} tok): {d:.1} ms ({d:.2} tok/s, {d:.2} ms/tok)\n", .{
        label,
        decode_tokens - 1,
        dec_s * 1e3,
        @as(f64, @floatFromInt(decode_tokens - 1)) / dec_s,
        dec_s * 1e3 / @as(f64, @floatFromInt(decode_tokens - 1)),
    });

    // 2. Fused Single-CB 3-token MTP speculative decode (1 CB per round of 1..4 tokens!).
    if (model.mtp != null) {
        state.reset(0);
        try sc.load(state, &.{.{ .slot = 0, .rows = @intCast(prompt_ids.len), .commit = true }}, prompt_ids);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 1 });
            enc.end();
            try runCmd(cb);
        }
        state.advance(0, @intCast(prompt_ids.len), true, @intCast(prompt_ids.len));
        const t0 = sc.tokens.slice(u32, 1)[0];

        const mtp_out = try gpa.alloc(u32, decode_tokens);
        defer gpa.free(mtp_out);
        mtp_out[0] = t0;

        const plen: u32 = @intCast(prompt_ids.len);
        const mtp_prefill_ids = try gpa.alloc(u32, plen);
        defer gpa.free(mtp_prefill_ids);
        for (0..plen - 1) |i| mtp_prefill_ids[i] = prompt_ids[i + 1];
        mtp_prefill_ids[plen - 1] = t0;
        @memcpy(sc.mtp_sync_ids.slice(u32, plen), mtp_prefill_ids);
        const pmr = sc.mtp_mrows.slice(nc.kernels.DsaRow, plen);
        for (0..plen) |i| pmr[i] = .{ .slot = 0, .pos = @intCast(i) };
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            nc.forward.encodeMtpEx(model, k, state, sc, enc, sc.ref("mtp_sync_ids"), sc.ref("h_final"), sc.ref("mtp_mrows"), sc.ref("mtp_h_out"), sc.ref("ids").at(4), plen, plen - 1);
            enc.end();
            try runCmd(cb);
        }
        if (plen > 1) {
            const mh = sc.mtp_h_out.slice(u16, @as(usize, plen) * H);
            @memcpy(mh[0..H], mh[@as(usize, plen - 1) * H .. @as(usize, plen) * H]);
        }
        sc.ids.slice(u32, 1)[0] = t0;

        var mtp_pos: u32 = plen;
        var n_emit: u32 = 1;
        var rounds: u32 = 0;
        var total_accepted_drafts: u32 = 0;
        var total_drafted: u32 = 0;
        var prev_sync_rows: u32 = 0;

        const t_mtp0 = nowNs(io);
        while (n_emit < decode_tokens) {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();

            const mr = sc.mtp_mrows.slice(nc.kernels.DsaRow, prev_sync_rows + 2);
            for (0..prev_sync_rows) |j| mr[j] = .{ .slot = 0, .pos = mtp_pos + @as(u32, @intCast(j)) };
            mr[prev_sync_rows] = .{ .slot = 0, .pos = mtp_pos + prev_sync_rows };
            mr[prev_sync_rows + 1] = .{ .slot = 0, .pos = mtp_pos + prev_sync_rows + 1 };

            _ = try sc.loadMeta(state, &.{.{ .slot = 0, .rows = 4, .commit = false }});

            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            nc.forward.encodeFusedMtpVerify(model, k, state, sc, enc, prev_sync_rows, mtp_pos);
            enc.end();
            try runCmd(cb);

            mtp_pos += prev_sync_rows;

            const drafted = sc.ids.slice(u32, 4);
            const preds = sc.tokens.slice(u32, 4);
            var n_acc: u32 = 0;
            if (preds[0] == drafted[1]) {
                n_acc = 1;
                if (preds[1] == drafted[2]) {
                    n_acc = 2;
                    if (preds[2] == drafted[3]) n_acc = 3;
                }
            }
            const k_land: u32 = n_acc + 1;
            state.advance(0, 4, false, k_land);
            rounds += 1;
            total_accepted_drafts += n_acc;
            total_drafted += 3;

            const sync_dst = sc.mtp_sync_ids.slice(u32, 4);
            for (0..n_acc) |j| {
                const tok = drafted[j + 1];
                sync_dst[j] = tok;
                if (n_emit < decode_tokens) {
                    mtp_out[n_emit] = tok;
                    n_emit += 1;
                }
            }
            const bonus = preds[n_acc];
            sync_dst[n_acc] = bonus;
            if (n_emit < decode_tokens) {
                mtp_out[n_emit] = bonus;
                n_emit += 1;
            }
            sc.ids.slice(u32, 1)[0] = bonus;
            prev_sync_rows = k_land;
        }
        const mtp_s = @as(f64, @floatFromInt(nowNs(io) - t_mtp0)) / 1e9;
        var exact_match: u32 = 0;
        for (0..decode_tokens) |i| if (mtp_out[i] == plain_out[i]) {
            exact_match += 1;
        };
        std.debug.print("[MEASURED] [{s}] 3-tok Fused-CB MTP ({d} tok, {d} rounds, mean={d:.2} tok/rnd, acc={d:.1}%, {d:.2} ms/rnd): {d:.1} ms ({d:.2} tok/s) | vs_plain={d}/{d}\n", .{
            label,
            decode_tokens - 1,
            rounds,
            @as(f64, @floatFromInt(decode_tokens - 1)) / @as(f64, @floatFromInt(rounds)),
            100.0 * @as(f64, @floatFromInt(total_accepted_drafts)) / @as(f64, @floatFromInt(total_drafted)),
            mtp_s * 1e3 / @as(f64, @floatFromInt(rounds)),
            mtp_s * 1e3,
            @as(f64, @floatFromInt(decode_tokens - 1)) / mtp_s,
            exact_match,
            decode_tokens,
        });
        std.debug.print("  first 16 tok: {any}\n", .{plain_out[0..@min(plain_out.len, 16)]});

        // 3. Per-token confidence-pruned Dynamic Tree-MTP sweep (r=8, r=12, r=16, Uniform ASCII_64K)!
        for ([_]nc.backend_tree.TreeCfg{
            .{ .max_nodes = 7, .max_depth = 7, .beam_w0 = 6, .beam_w = 4, .stop_thresh = 0.08, .node_prune = 0.015, .deep_vocab = 32768 },
            .{ .max_nodes = 11, .max_depth = 7, .beam_w0 = 6, .beam_w = 4, .stop_thresh = 0.08, .node_prune = 0.015, .deep_vocab = 32768 },
            .{ .max_nodes = 11, .max_depth = 6, .beam_w0 = 6, .beam_w = 4, .stop_thresh = 0.08, .node_prune = 0.015, .deep_vocab = 65536 },
            .{ .max_nodes = 15, .max_depth = 7, .beam_w0 = 6, .beam_w = 4, .stop_thresh = 0.08, .node_prune = 0.015, .deep_vocab = 65536 },
        }) |tcfg| {
            state.reset(0);
            try sc.load(state, &.{.{ .slot = 0, .rows = @intCast(prompt_ids.len), .commit = true }}, prompt_ids);
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const enc = cb.compute(.concurrent);
                nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 1 });
                enc.end();
                try runCmd(cb);
            }
            state.advance(0, @intCast(prompt_ids.len), true, @intCast(prompt_ids.len));
            const t0_tr = sc.tokens.slice(u32, 1)[0];
            const tree_out = try gpa.alloc(u32, decode_tokens);
            defer gpa.free(tree_out);
            tree_out[0] = t0_tr;

            // Prefill MTP on prompt_ids[1..] + t0_tr (copy last prompt h_final row to h_final[0..plen-1] already.
            @memcpy(sc.mtp_sync_ids.slice(u32, plen), mtp_prefill_ids);
            var tr_sync_rows: u32 = plen;
            var tr_mtp_pos: u32 = 0;
            var tr_pending: u32 = t0_tr;
            var tr_emit: u32 = 1;
            var tr_rounds: u32 = 0;
            var tr_levels: u32 = 0;
            var tr_rows_sum: u32 = 0;
            var ns_draft: i128 = 0;
            var ns_verify: i128 = 0;
            var ns_commit: i128 = 0;
            const h_saved = try gpa.alloc(u8, 16 * H * 2);
            defer gpa.free(h_saved);

            // Include initial sync+draft inside loop to match live serving.
            const t_tr0 = nowNs(io);
            while (tr_emit < decode_tokens) {
                const td0 = nowNs(io);
                const tree = try nc.backend_tree.growDynamicTree(model, k, state, sc, queue, 0, tr_sync_rows, tr_mtp_pos, tcfg, null);
                ns_draft += nowNs(io) - td0;
                tr_mtp_pos += tr_sync_rows;
                tr_levels += tree.levels;

                const n_rows: usize = 1 + tree.count;
                var w_toks: [16]u32 = undefined;
                var w_pars: [16]i32 = undefined;
                w_toks[0] = tr_pending;
                w_pars[0] = -1;
                for (0..tree.count) |i| {
                    w_toks[1 + i] = tree.tokens[i];
                    w_pars[1 + i] = tree.parents[i] + 1;
                }
                const tv0 = nowNs(io);
                try sc.loadTree(state, 0, w_toks[0..n_rows], w_pars[0..n_rows]);
                {
                    const pool = mtl.objc.Pool.push();
                    defer pool.pop();
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.concurrent);
                    nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = @intCast(n_rows), .logits_only_argmax = true });
                    enc.end();
                    try runCmd(cb);
                }
                ns_verify += nowNs(io) - tv0;
                const preds = sc.tokens.slice(u32, n_rows);
                // Walk accepted path through the tree!
                var path: [16]u32 = undefined;
                var path_len: usize = 0;
                var cur: usize = 0;
                path[0] = 0;
                path_len = 1;
                var bonus: u32 = preds[0];
                while (true) {
                    var matched: ?usize = null;
                    for (1..n_rows) |c_idx| {
                        if (w_pars[c_idx] == @as(i32, @intCast(cur)) and w_toks[c_idx] == bonus) {
                            matched = c_idx;
                            break;
                        }
                    }
                    const nxt = matched orelse break;
                    path[path_len] = @intCast(nxt);
                    path_len += 1;
                    cur = nxt;
                    bonus = preds[nxt];
                }
                // Commit winning path in O(0)!
                const tc0 = nowNs(io);
                @memcpy(sc.tree_accept_ids.slice(u32, path_len), path[0..path_len]);
                {
                    const pool = mtl.objc.Pool.push();
                    defer pool.pop();
                    const cb = queue.commandBuffer();
                    const enc = cb.compute(.concurrent);
                    nc.forward.encodeTreeCommit(model, k, state, sc, enc, 0, state.streams[0].pos, @intCast(path[path_len - 1]), @intCast(path_len));
                    enc.end();
                    try runCmd(cb);
                }
                ns_commit += nowNs(io) - tc0;
                state.streams[0].pos += @intCast(path_len);
                state.streams[0].kept = 0;
                tr_rounds += 1;
                tr_rows_sum += @intCast(n_rows);

                // Pack accepted path hidden states & following tokens for next round MTP sync!
                const hf_all = sc.h_final.slice(u8, n_rows * H * 2);
                @memcpy(h_saved[0 .. n_rows * H * 2], hf_all);
                const sync_ids = sc.mtp_sync_ids.slice(u32, path_len);
                for (0..path_len) |j| {
                    const node = path[j];
                    @memcpy(hf_all[j * H * 2 ..][0 .. H * 2], h_saved[node * H * 2 ..][0 .. H * 2]);
                    const tok = if (j + 1 < path_len) w_toks[path[j + 1]] else bonus;
                    sync_ids[j] = tok;
                    if (tr_emit < decode_tokens) {
                        tree_out[tr_emit] = tok;
                        tr_emit += 1;
                    }
                }
                tr_pending = bonus;
                tr_sync_rows = @intCast(path_len);
            }
            const tr_s = @as(f64, @floatFromInt(nowNs(io) - t_tr0)) / 1e9;
            var tr_match: u32 = 0;
            for (0..decode_tokens) |i| if (tree_out[i] == plain_out[i]) {
                tr_match += 1;
            };
            const rn_f = @as(f64, @floatFromInt(tr_rounds));
            std.debug.print("[MEASURED] [{s}] Dyn{d}(dv={d}) Tree-MTP ({d} tok, {d} rnd, mean={d:.2} t/r, rows={d:.1}, lvl={d:.2} | d={d:.2}ms v={d:.2}ms c={d:.2}ms tot={d:.2}ms): {d:.2} tok/s | vs_plain={d}/{d}\n", .{
                label,
                tcfg.max_nodes + 1,
                tcfg.deep_vocab / 1024,
                decode_tokens - 1,
                tr_rounds,
                @as(f64, @floatFromInt(decode_tokens - 1)) / rn_f,
                @as(f64, @floatFromInt(tr_rows_sum)) / rn_f,
                @as(f64, @floatFromInt(tr_levels)) / rn_f,
                @as(f64, @floatFromInt(ns_draft)) / 1e6 / rn_f,
                @as(f64, @floatFromInt(ns_verify)) / 1e6 / rn_f,
                @as(f64, @floatFromInt(ns_commit)) / 1e6 / rn_f,
                tr_s * 1e3 / rn_f,
                @as(f64, @floatFromInt(decode_tokens - 1)) / tr_s,
                tr_match,
                decode_tokens,
            });
        }
    }
}

pub fn checkPrefillNaxParity(
    gpa: std.mem.Allocator,
    model: *const nc.weights.Model,
    k: *const nc.kernels.Kernels,
    state: *nc.state.State,
    sc: *nc.round.Scratch,
    queue: mtl.Queue,
) !void {
    const rows: u32 = 64;
    const H: usize = model.c.hidden;
    const V: usize = model.c.vocab;
    var ptoks: [64]u32 = undefined;
    const seed = [_]u32{ 1, 3, 19089, 1263, 19553, 2663, 1376, 9953, 131187, 10329, 1046, 4 };
    for (&ptoks, 0..) |*t, i| t.* = seed[i % seed.len];

    // 1. Reference path: sequential GDP + rp4 MoE
    sc.force_seq_gdp = true;
    sc.force_rp4_moe = true;
    state.reset(0);
    try sc.load(state, &.{.{ .slot = 0, .rows = rows, .commit = true }}, &ptoks);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 1 });
        enc.end();
        try runCmd(cb);
    }
    const ref_h = try gpa.alloc(f32, H);
    defer gpa.free(ref_h);
    const hf_raw = sc.h_final.slice(u16, rows * H)[(rows - 1) * H .. rows * H];
    for (hf_raw, 0..) |b, i| ref_h[i] = bf16ToF32(b);
    const ref_l = try gpa.dupe(f32, sc.logits.slice(f32, V));
    defer gpa.free(ref_l);
    const ref_top1 = sc.tokens.slice(u32, 1)[0];

    // Also run 1 decode token after prefill to verify final GDP S & conv state!
    state.advance(0, rows, true, rows);
    const next_t = [_]u32{ref_top1};
    try sc.load(state, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &next_t);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 1 });
        enc.end();
        try runCmd(cb);
    }
    const ref_l2 = try gpa.dupe(f32, sc.logits.slice(f32, V));
    defer gpa.free(ref_l2);
    const ref_top2 = sc.tokens.slice(u32, 1)[0];

    // Single-block isolation: Block 0 (GDP) and Block 3 (DSA + first MoE)
    for ([_]struct { bi: u32, name: []const u8 }{ .{ .bi = 0, .name = "blk0_gdp" }, .{ .bi = 3, .name = "blk3_moe" } }) |blk_t| {
        sc.force_seq_gdp = true;
        sc.force_rp4_moe = true;
        state.reset(0);
        try sc.load(state, &.{.{ .slot = 0, .rows = rows, .commit = true }}, &ptoks);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 0, .stop_after_block = blk_t.bi });
            enc.end();
            try runCmd(cb);
        }
        const ref_st = try gpa.alloc(f32, rows * 3 * H);
        defer gpa.free(ref_st);
        const st_raw = sc.streams.slice(u16, rows * 3 * H);
        for (st_raw, 0..) |b, idx| ref_st[idx] = bf16ToF32(b);

        sc.force_seq_gdp = (blk_t.bi == 3);
        sc.force_rp4_moe = (blk_t.bi == 0);
        state.reset(0);
        try sc.load(state, &.{.{ .slot = 0, .rows = rows, .commit = true }}, &ptoks);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 0, .stop_after_block = blk_t.bi });
            enc.end();
            try runCmd(cb);
        }
        const ps_all = compareBf16ToF32(sc.streams.slice(u16, rows * 3 * H), ref_st);
        const ps_r0 = compareBf16ToF32(sc.streams.slice(u16, rows * 3 * H)[0 .. 3 * H], ref_st[0 .. 3 * H]);
        const ps_last = compareBf16ToF32(sc.streams.slice(u16, rows * 3 * H)[(rows - 1) * 3 * H .. rows * 3 * H], ref_st[(rows - 1) * 3 * H .. rows * 3 * H]);
        std.debug.print("  [{s}] all64_cos={d:.6} (max={d:.4}) | r0_cos={d:.6} | r63_cos={d:.6} (max={d:.4})\n", .{
            blk_t.name, ps_all.cos, ps_all.max_abs, ps_r0.cos, ps_last.cos, ps_last.max_abs,
        });
    }

    // 2a. Only MoE NAX (seq GDP)
    sc.force_seq_gdp = true;
    sc.force_rp4_moe = false;
    state.reset(0);
    try sc.load(state, &.{.{ .slot = 0, .rows = rows, .commit = true }}, &ptoks);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 1 });
        enc.end();
        try runCmd(cb);
    }
    const pm_only = compareF32(sc.logits.slice(f32, V), ref_l);
    std.debug.print("  [only_moe_nax] logits_cos={d:.6} max_abs={d:.4} top1={d} vs {d}\n", .{ pm_only.cos, pm_only.max_abs, sc.tokens.slice(u32, 1)[0], ref_top1 });

    // 2b. Only GDP NAX (rp4 MoE)
    sc.force_seq_gdp = false;
    sc.force_rp4_moe = true;
    state.reset(0);
    try sc.load(state, &.{.{ .slot = 0, .rows = rows, .commit = true }}, &ptoks);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 1 });
        enc.end();
        try runCmd(cb);
    }
    const pg_only = compareF32(sc.logits.slice(f32, V), ref_l);
    std.debug.print("  [only_gdp_nax] logits_cos={d:.6} max_abs={d:.4} top1={d} vs {d}\n", .{ pg_only.cos, pg_only.max_abs, sc.tokens.slice(u32, 1)[0], ref_top1 });

    // 2c. Both NAX
    sc.force_seq_gdp = false;
    sc.force_rp4_moe = false;
    state.reset(0);
    try sc.load(state, &.{.{ .slot = 0, .rows = rows, .commit = true }}, &ptoks);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 1 });
        enc.end();
        try runCmd(cb);
    }
    const nax_h = sc.h_final.slice(u16, rows * H)[(rows - 1) * H .. rows * H];
    const ph = compareBf16ToF32(nax_h, ref_h);
    const pl = compareF32(sc.logits.slice(f32, V), ref_l);
    const nax_top1 = sc.tokens.slice(u32, 1)[0];

    state.advance(0, rows, true, rows);
    try sc.load(state, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &next_t);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 1 });
        enc.end();
        try runCmd(cb);
    }
    const pl2 = compareF32(sc.logits.slice(f32, V), ref_l2);
    const nax_top2 = sc.tokens.slice(u32, 1)[0];

    std.debug.print("\n--- Prefill NAX vs Sequential Parity (rows={d} + 1 decode step) ---\n", .{rows});
    std.debug.print("  prefill_last: h_cos={d:.6}  logits_cos={d:.6}  max_abs={d:.4}  top1={d} vs {d} ({s})\n", .{
        ph.cos, pl.cos, pl.max_abs, nax_top1, ref_top1, if (nax_top1 == ref_top1) "MATCH" else "DIFF",
    });
    std.debug.print("  after_state:  logits_cos={d:.6}  max_abs={d:.4}  top2={d} vs {d} ({s})\n", .{
        pl2.cos, pl2.max_abs, nax_top2, ref_top2, if (nax_top2 == ref_top2) "MATCH" else "DIFF",
    });
}
