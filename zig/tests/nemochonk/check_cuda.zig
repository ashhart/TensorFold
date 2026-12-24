// Live NemoChonk-95B 100% exact BF16 + native MXFP4 CUDA SM12.1 parity check and benchmark runner.
const std = @import("std");
const cuda = @import("cuda");
const nc = @import("nemochonk_cuda");
const st = @import("selftest_cuda.zig");
const prof = @import("profile_cuda.zig");

const compareF32 = st.compareF32;
const compareBf16ToF32 = st.compareBf16ToF32;
const readU32 = st.readU32;
const readF32Slice = st.readF32Slice;
const nowNs = st.nowNs;
const runKernelSelfTest = st.runKernelSelfTest;

fn benchPrompt(
    gpa: std.mem.Allocator,
    io: std.Io,
    label: []const u8,
    prompt_ids: []const u32,
    decode_tokens: u32,
    model: *const nc.weights.Model,
    k: *const nc.kernels.Kernels,
    state: *nc.state.State,
    sc: *nc.round.Scratch,
    graphs: *nc.forward.GraphCache,
    stream: cuda.Stream,
    df2: ?*nc.dflash2.Drafter,
    tstore: ?*nc.backend_taps.TapStore,
) !void {
    const H: usize = model.c.hidden;

    try state.reset(0, stream.handle);
    try sc.load(state, &.{.{ .slot = 0, .rows = @intCast(prompt_ids.len), .commit = true }}, prompt_ids, stream);
    try nc.forward.encodeTarget(model, k, state, sc, stream, .{ .logits_rows = 1 });
    try stream.synchronize();
    state.advance(0, @intCast(prompt_ids.len), true, @intCast(prompt_ids.len));
    var first_tok: u32 = 0;
    try sc.tokens.download(0, std.mem.asBytes(&first_tok));

    const plain_out = try gpa.alloc(u32, decode_tokens);
    defer gpa.free(plain_out);
    plain_out[0] = first_tok;

    {
        const prev = [_]u32{plain_out[0]};
        try sc.load(state, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &prev, stream);
        try graphs.runTargetDecode1(model, k, state, sc, stream, true, null, .{});
        try stream.synchronize();
        state.advance(0, 1, true, 1);
        try sc.tokens.download(0, std.mem.asBytes(&plain_out[1]));
    }

    const t_dec0 = nowNs(io);
    for (2..decode_tokens) |step_i| {
        const prev = [_]u32{plain_out[step_i - 1]};
        try sc.load(state, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &prev, stream);
        try graphs.runTargetDecode1(model, k, state, sc, stream, true, null, .{});
        const tok_dst = sc.h_tokens.slice(u32)[0..1];
        try sc.d.check(sc.d.api.cuMemcpyDtoHAsync_v2(tok_dst.ptr, sc.tokens.ptr, 4, stream.handle), "cuMemcpyDtoHAsync");
        try stream.synchronize();
        state.advance(0, 1, true, 1);
        plain_out[step_i] = tok_dst[0];
    }
    const dec_s = @as(f64, @floatFromInt(nowNs(io) - t_dec0)) / 1e9;
    const n_timed = decode_tokens - 2;
    std.debug.print("[MEASURED] [{s}] Plain decode ({d} tok, graphs={}): {d:.1} ms ({d:.2} tok/s, {d:.2} ms/tok)\n", .{
        label,                                    n_timed,                                        graphs.enabled, dec_s * 1e3,
        @as(f64, @floatFromInt(n_timed)) / dec_s, dec_s * 1e3 / @as(f64, @floatFromInt(n_timed)),
    });

    if (model.mtp != null) for ([_]u32{32768}) |dv| {
        sc.draft_vocab = dv;
        graphs.deinit();
        for ([_]u32{ 2, 3, 4 }) |depth| {
            const width = depth + 1;
            try state.reset(0, stream.handle);
            try sc.load(state, &.{.{ .slot = 0, .rows = @intCast(prompt_ids.len), .commit = true }}, prompt_ids, stream);
            try nc.forward.encodeTarget(model, k, state, sc, stream, .{ .logits_rows = 1 });
            try stream.synchronize();
            state.advance(0, @intCast(prompt_ids.len), true, @intCast(prompt_ids.len));
            var t0: u32 = 0;
            try sc.tokens.download(0, std.mem.asBytes(&t0));

            const mtp_out = try gpa.alloc(u32, decode_tokens);
            defer gpa.free(mtp_out);
            mtp_out[0] = t0;

            const plen: u32 = @intCast(prompt_ids.len);
            const mtp_prefill_ids = try gpa.alloc(u32, plen);
            defer gpa.free(mtp_prefill_ids);
            for (0..plen - 1) |i| mtp_prefill_ids[i] = prompt_ids[i + 1];
            mtp_prefill_ids[plen - 1] = t0;
            const pmr = sc.h_mtp_mrows.slice(nc.kernels.DsaRow)[0..plen];
            for (0..plen) |i| pmr[i] = .{ .slot = 0, .pos = @intCast(i) };
            try sc.uploadMtpMeta(mtp_prefill_ids, pmr, stream);
            try nc.forward.encodeMtpEx(model, k, state, sc, stream, sc.ref("mtp_sync_ids"), sc.ref("h_final"), sc.ref("mtp_mrows"), sc.ref("mtp_h_out"), sc.ref("ids").at(4), plen, plen - 1, .{});
            if (plen > 1) {
                try sc.mtp_h_out.copyFrom(0, try sc.mtp_h_out.at(@as(usize, plen - 1) * H * 2), H * 2, stream.handle);
            }
            try sc.ids.upload(0, std.mem.asBytes(&t0));
            try stream.synchronize();

            var mtp_pos: u32 = plen;
            var n_emit: u32 = 1;
            var rounds: u32 = 0;
            var total_accepted_drafts: u32 = 0;
            var total_drafted: u32 = 0;
            var prev_sync_rows: u32 = 0;
            var sync_ids_host: [8]u32 = @splat(0);

            const t_mtp0 = nowNs(io);
            while (n_emit < decode_tokens) {
                const extra_mr = depth - 1;
                const mr = sc.h_mtp_mrows.slice(nc.kernels.DsaRow)[0 .. prev_sync_rows + extra_mr];
                for (0..prev_sync_rows) |j| mr[j] = .{ .slot = 0, .pos = mtp_pos + @as(u32, @intCast(j)) };
                for (0..extra_mr) |j| mr[prev_sync_rows + j] = .{ .slot = 0, .pos = mtp_pos + prev_sync_rows + @as(u32, @intCast(j)) };
                try sc.uploadMtpMeta(sync_ids_host[0..prev_sync_rows], mr, stream);

                _ = try sc.loadMeta(state, &.{.{ .slot = 0, .rows = width, .commit = false }}, stream);
                try graphs.runFusedMtpVerifyEx(model, k, state, sc, stream, prev_sync_rows, depth, mtp_pos, .{});

                const drafted = sc.h_ids.slice(u32)[0..width];
                const preds = sc.h_tokens.slice(u32)[0..width];
                try sc.d.check(sc.d.api.cuMemcpyDtoHAsync_v2(drafted.ptr, sc.ids.ptr, width * 4, stream.handle), "cuMemcpyDtoHAsync");
                try sc.d.check(sc.d.api.cuMemcpyDtoHAsync_v2(preds.ptr, sc.tokens.ptr, width * 4, stream.handle), "cuMemcpyDtoHAsync");
                try stream.synchronize();

                mtp_pos += prev_sync_rows;

                var n_acc: u32 = 0;
                while (n_acc < depth and preds[n_acc] == drafted[n_acc + 1]) : (n_acc += 1) {}
                const k_land: u32 = n_acc + 1;
                state.advance(0, width, false, k_land);
                rounds += 1;
                total_accepted_drafts += n_acc;
                total_drafted += depth;

                for (0..n_acc) |j| {
                    const tok = drafted[j + 1];
                    sync_ids_host[j] = tok;
                    if (n_emit < decode_tokens) {
                        mtp_out[n_emit] = tok;
                        n_emit += 1;
                    }
                }
                const bonus = preds[n_acc];
                sync_ids_host[n_acc] = bonus;
                if (n_emit < decode_tokens) {
                    mtp_out[n_emit] = bonus;
                    n_emit += 1;
                }
                const bonus_arr = [_]u32{bonus};
                try sc.d.check(sc.d.api.cuMemcpyHtoDAsync_v2(sc.ids.ptr, &bonus_arr, 4, stream.handle), "cuMemcpyHtoDAsync");
                prev_sync_rows = k_land;
            }
            const mtp_s = @as(f64, @floatFromInt(nowNs(io) - t_mtp0)) / 1e9;

            var exact: u32 = 0;
            for (plain_out, mtp_out) |a_tok, b_tok| if (a_tok == b_tok) {
                exact += 1;
            };
            const avg_land = @as(f64, @floatFromInt(decode_tokens - 1)) / @as(f64, @floatFromInt(rounds));
            const acc_pct = 100.0 * @as(f64, @floatFromInt(total_accepted_drafts)) / @as(f64, @floatFromInt(total_drafted));
            std.debug.print("[MEASURED] [{s}] Fused d={d} dv={d} MTP ({d} tok, {d} rd, avg={d:.2}, acc={d:.1}%, exact={d}/{d}): {d:.1} ms ({d:.2} tok/s, {d:.2} ms/rd)\n", .{
                label,                                              depth,                                         dv, decode_tokens - 1, rounds, avg_land, acc_pct, exact, decode_tokens, mtp_s * 1e3,
                @as(f64, @floatFromInt(decode_tokens - 1)) / mtp_s, mtp_s * 1e3 / @as(f64, @floatFromInt(rounds)),
            });
        }

        // Adaptive Cost-Pruned Speculative Tree-MTP (exact 32K UTF-8 shortlist + CUDA-graphed absorb+tree verify).
        const tree_cfgs = [_]nc.tree_draft.TreeConfig{
            .{ .max_nodes = 7, .beam0 = 4, .beam = 3, .max_depth = 3, .expand_max = 2, .stop_thresh = 0.22, .use_cost_prune = true },
            .{ .max_nodes = 7, .beam0 = 4, .beam = 2, .max_depth = 4, .expand_max = 1, .stop_thresh = 0.22, .use_cost_prune = true },
        };
        const plen: u32 = @intCast(prompt_ids.len);
        const H_sz: usize = model.c.hidden;
        const tree_out = try gpa.alloc(u32, decode_tokens);
        defer gpa.free(tree_out);
        var saved_h = try cuda.DeviceBuffer.alloc(sc.d, 16 * H_sz * 2);
        defer saved_h.free();
        for (tree_cfgs) |tcfg| {
            graphs.deinit();
            try state.reset(0, stream.handle);
            try sc.load(state, &.{.{ .slot = 0, .rows = plen, .commit = true }}, prompt_ids, stream);
            try nc.forward.encodeTarget(model, k, state, sc, stream, .{ .logits_rows = 1 });
            try stream.synchronize();
            state.advance(0, plen, true, plen);

            var t0: u32 = 0;
            try sc.tokens.download(0, std.mem.asBytes(&t0));
            tree_out[0] = t0;

            // Absorb prompt[0..plen-2] into permanent MTP KV, then grow initial tree rooted at (t0, h_final[plen-1]).
            const init_ids = try gpa.alloc(u32, plen);
            defer gpa.free(init_ids);
            for (0..plen - 1) |i| init_ids[i] = prompt_ids[i + 1];
            init_ids[plen - 1] = t0;
            var plan = try nc.tree_draft.absorbAndDraftTree(model, k, state, sc, stream, 0, init_ids, 0, tcfg, graphs, .{});
            var mtp_pos: u32 = plen;

            var n_emit: u32 = 1;
            var rounds: u32 = 0;
            var total_acc: u32 = 0;
            var total_nodes: u32 = 0;
            var cur_pending: u32 = t0;

            const t_tree0 = nowNs(io);
            while (n_emit < decode_tokens) {
                var w_toks: [16]u32 = undefined;
                var w_pars: [16]i32 = undefined;
                const w_rows: u32 = 1 + plan.len;
                w_toks[0] = cur_pending;
                w_pars[0] = -1;
                for (0..plan.len) |i| {
                    w_toks[i + 1] = plan.tokens[i];
                    w_pars[i + 1] = if (plan.parents[i] < 0) 0 else plan.parents[i] + 1;
                }
                const base_pos = state.streams[0].pos;
                try sc.loadTree(state, 0, w_toks[0..w_rows], w_pars[0..w_rows], stream);
                try graphs.runVerifySingle(model, k, state, sc, stream, w_rows, true, null, .{});
                try saved_h.copyFrom(0, sc.h_final.ptr, w_rows * H_sz * 2, stream.handle);

                const preds = sc.h_tokens.slice(u32)[0..w_rows];
                try sc.d.check(sc.d.api.cuMemcpyDtoHAsync_v2(preds.ptr, sc.tokens.ptr, w_rows * 4, stream.handle), "cuMemcpyDtoHAsync");
                try stream.synchronize();

                // Exact greedy acceptance walk down the tree from row 0.
                var path: [16]u32 = undefined;
                var follow: [16]u32 = undefined;
                var p_len: usize = 0;
                path[0] = 0;
                p_len = 1;
                while (true) {
                    const at = path[p_len - 1];
                    const want = preds[at];
                    follow[p_len - 1] = want;
                    var next_r: ?u32 = null;
                    for (1..w_rows) |r| {
                        if (w_pars[r] == @as(i32, @intCast(at)) and w_toks[r] == want) {
                            next_r = @intCast(r);
                            break;
                        }
                    }
                    if (next_r) |nr| {
                        path[p_len] = nr;
                        p_len += 1;
                    } else break;
                }

                const packed_path = state.advancePath(0, path[0..p_len]);
                try nc.tree_draft.compactDsaPath(model, k, state, stream, 0, base_pos, path[0..p_len], packed_path);

                for (0..p_len) |j| {
                    if (n_emit < decode_tokens) {
                        tree_out[n_emit] = follow[j];
                        n_emit += 1;
                    }
                }
                cur_pending = follow[p_len - 1];
                rounds += 1;
                total_acc += @intCast(p_len - 1);
                total_nodes += plan.len;

                if (n_emit < decode_tokens) {
                    for (0..p_len) |j| {
                        try sc.h_final.copyFrom(j * H_sz * 2, saved_h.ptr + @as(usize, path[j]) * H_sz * 2, H_sz * 2, stream.handle);
                    }
                    plan = try nc.tree_draft.absorbAndDraftTree(model, k, state, sc, stream, 0, follow[0..p_len], mtp_pos, tcfg, graphs, .{});
                    mtp_pos += @intCast(p_len);
                }
            }
            const tree_s = @as(f64, @floatFromInt(nowNs(io) - t_tree0)) / 1e9;
            var exact: u32 = 0;
            for (plain_out, tree_out) |a_tok, b_tok| if (a_tok == b_tok) {
                exact += 1;
            };
            const avg_land = @as(f64, @floatFromInt(decode_tokens - 1)) / @as(f64, @floatFromInt(rounds));
            const avg_m = @as(f64, @floatFromInt(total_nodes)) / @as(f64, @floatFromInt(rounds));
            std.debug.print("[MEASURED] [{s}] TreeCP M={d} exp={d} d={d} ({d} tok, {d} rd, avg_M={d:.1}, avg={d:.2}, exact={d}/{d}): {d:.1} ms ({d:.2} tok/s, {d:.2} ms/rd)\n", .{
                label,        tcfg.max_nodes,                                      tcfg.expand_max,                                tcfg.max_depth, decode_tokens - 1, rounds, avg_m, avg_land, exact, decode_tokens,
                tree_s * 1e3, @as(f64, @floatFromInt(decode_tokens - 1)) / tree_s, tree_s * 1e3 / @as(f64, @floatFromInt(rounds)),
            });
        }
    };
    if (df2) |drafter| if (tstore) |ts| {
        graphs.deinit();
        const plen: u32 = @intCast(prompt_ids.len);
        const tc = ts.encodeCtx(k.df2.tap);
        var lane = nc.dflash2_state.Lane{};
        try lane.makeRings(sc.d, &drafter.loaded.config);
        defer lane.deinit();

        try state.reset(0, stream.handle);
        try sc.load(state, &.{.{ .slot = 0, .rows = plen, .commit = true }}, prompt_ids, stream);
        try nc.forward.encodeTarget(model, k, state, sc, stream, .{ .logits_rows = 1, .taps = tc });
        try stream.synchronize();
        state.advance(0, plen, true, plen);
        var t0_tok: u32 = 0;
        try sc.tokens.download(0, std.mem.asBytes(&t0_tok));

        // Absorb prompt taps [0..plen) into DFlash2 K/V rings.
        try drafter.absorbRows(&lane, nc.kernels.Ref.fromBuf(ts.scratch_buf), 0, plen);
        lane.from = 0;
        lane.end = plen;
        try stream.synchronize();

        const df_out = try gpa.alloc(u32, decode_tokens);
        defer gpa.free(df_out);
        df_out[0] = t0_tok;
        const n_blk: u32 = drafter.loaded.config.block;
        const slots_d: u32 = n_blk - 1;
        var cur_pending: u32 = t0_tok;
        var n_emit: u32 = 1;
        var rounds: u32 = 0;
        var total_acc: u32 = 0;

        const t_df0 = nowNs(io);
        while (n_emit < decode_tokens) {
            try drafter.encodeBlock(&lane, cur_pending, lane.end, 1.0);
            const h_seq = drafter.scratch.h_seq.slice(u32)[0..n_blk];
            try sc.d.check(sc.d.api.cuMemcpyDtoHAsync_v2(h_seq.ptr, drafter.scratch.seq.ptr, n_blk * 4, stream.handle), "cuMemcpyDtoHAsync");
            try stream.synchronize();

            var w_toks: [16]u32 = undefined;
            w_toks[0] = cur_pending;
            for (0..slots_d) |i| w_toks[i + 1] = if (h_seq[i + 1] < model.c.vocab) h_seq[i + 1] else 0;
            try sc.load(state, &.{.{ .slot = 0, .rows = n_blk, .commit = false }}, w_toks[0..n_blk], stream);
            try graphs.runVerifySingle(model, k, state, sc, stream, n_blk, true, tc, .{});
            const preds = sc.h_tokens.slice(u32)[0..n_blk];
            try sc.d.check(sc.d.api.cuMemcpyDtoHAsync_v2(preds.ptr, sc.tokens.ptr, n_blk * 4, stream.handle), "cuMemcpyDtoHAsync");
            try stream.synchronize();

            var n_acc: u32 = 0;
            while (n_acc < slots_d and preds[n_acc] == w_toks[n_acc + 1]) : (n_acc += 1) {}
            const k_land: u32 = n_acc + 1;
            state.advance(0, n_blk, false, k_land);
            try drafter.absorbRows(&lane, nc.kernels.Ref.fromBuf(ts.scratch_buf), lane.end, k_land);
            lane.end += k_land;

            for (0..n_acc) |j| if (n_emit < decode_tokens) {
                df_out[n_emit] = w_toks[j + 1];
                n_emit += 1;
            };
            const bonus = preds[n_acc];
            if (n_emit < decode_tokens) {
                df_out[n_emit] = bonus;
                n_emit += 1;
            }
            cur_pending = bonus;
            rounds += 1;
            total_acc += n_acc;
        }
        try stream.synchronize();
        const df_s = @as(f64, @floatFromInt(nowNs(io) - t_df0)) / 1e9;
        var exact: u32 = 0;
        for (plain_out, df_out) |a_tok, b_tok| if (a_tok == b_tok) {
            exact += 1;
        };
        const avg_land = @as(f64, @floatFromInt(decode_tokens - 1)) / @as(f64, @floatFromInt(rounds));
        std.debug.print("[MEASURED] [{s}] DFlash2 B={d} ({d} tok, {d} rd, avg={d:.2}, exact={d}/{d}): {d:.1} ms ({d:.2} tok/s, {d:.2} ms/rd)\n", .{
            label,      n_blk,                                             decode_tokens - 1,                            rounds, avg_land, exact, decode_tokens,
            df_s * 1e3, @as(f64, @floatFromInt(decode_tokens - 1)) / df_s, df_s * 1e3 / @as(f64, @floatFromInt(rounds)),
        });
    };
    sc.draft_vocab = 32768;
    graphs.deinit();
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();
    var k = try nc.kernels.Kernels.load(gpa, &driver);
    defer k.deinit();

    if (args.len >= 2 and std.mem.eql(u8, args[1], "--selftest")) {
        try runKernelSelfTest(gpa, &driver, stream, &k);
        return;
    }

    if (args.len < 3) {
        std.debug.print("Usage:\n  tf-nemochonk-cuda-check --selftest\n  tf-nemochonk-cuda-check <model_dir> <golden.bin> [bench_toks=128]\n", .{});
        return;
    }
    const model_dir = args[1];
    const golden_path = args[2];
    const bench_toks: u32 = if (args.len > 3) try std.fmt.parseInt(u32, args[3], 10) else 128;
    const dflash2_dir: ?[]const u8 = if (args.len > 4) args[4] else null;

    const t0 = nowNs(io);
    var sh = try nc.shards.Shards.open(gpa, io, model_dir);
    defer sh.deinit();
    var model = try nc.weights.Model.load(gpa, io, &driver, stream, &k, sh.cfg, &sh, .{ .load_mtp = true });
    defer model.deinit();
    if (model.has_exl3) try k.loadExl3(&driver);
    const load_ms = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e6;
    std.debug.print("[MEASURED] Bit-Exact LBF11+MXFP4 Load: {d:.1} ms, weights VRAM={d:.2} GiB (cuBLAS={})\n", .{
        load_ms,
        @as(f64, @floatFromInt(model.total_vram_bytes)) / (1024.0 * 1024.0 * 1024.0),
        k.cublas != null,
    });

    var state = try nc.state.State.init(gpa, &driver, model.c, .{ .slots = 1, .log_rows = 16, .max_ctx = 16384 }, model.mtp != null);
    defer state.deinit();
    var sc = try nc.round.Scratch.initEx(&driver, &model.c, 2048, 16384, 1, model.has_exl3, false);
    defer sc.deinit();
    var graphs = nc.forward.GraphCache{ .enabled = true };
    defer graphs.deinit();

    const gbytes = try std.Io.Dir.cwd().readFileAlloc(io, golden_path, gpa, .limited(64 << 20));
    defer gpa.free(gbytes);
    var off: usize = 0;
    const prompt_len = readU32(gbytes, &off);
    const ref_greedy_len = readU32(gbytes, &off);
    const prompt = try gpa.alloc(u32, prompt_len);
    defer gpa.free(prompt);
    for (prompt) |*p| p.* = readU32(gbytes, &off);
    const ref_greedy = try gpa.alloc(u32, ref_greedy_len);
    defer gpa.free(ref_greedy);
    for (ref_greedy) |*p| p.* = readU32(gbytes, &off);
    const ref_mtp_top1 = readU32(gbytes, &off);
    _ = readU32(gbytes, &off);
    _ = readU32(gbytes, &off);
    const ref_embed = try readF32Slice(gpa, gbytes, &off);
    defer gpa.free(ref_embed);
    const tap_blocks = [_]u32{ 0, 1, 2, 3, 4, 38, 39 };
    var tap_vecs: [tap_blocks.len][]f32 = undefined;
    defer for (tap_vecs) |v| gpa.free(v);
    for (0..tap_blocks.len) |i| tap_vecs[i] = try readF32Slice(gpa, gbytes, &off);
    const ref_h_final = try readF32Slice(gpa, gbytes, &off);
    defer gpa.free(ref_h_final);
    const ref_logits = try readF32Slice(gpa, gbytes, &off);
    defer gpa.free(ref_logits);
    const ref_mtp_logits = try readF32Slice(gpa, gbytes, &off);
    defer gpa.free(ref_mtp_logits);

    std.debug.print("\n=== 100% Exact BF16 + Native MXFP4 Golden Parity Check (prompt len={d}) ===\n", .{prompt.len});
    const H: usize = model.c.hidden;
    const h_streams = try gpa.alloc(u16, prompt.len * 3 * H);
    defer gpa.free(h_streams);

    for (tap_blocks, tap_vecs) |bi, ref_vec| {
        try state.reset(0, stream.handle);
        try sc.load(&state, &.{.{ .slot = 0, .rows = @intCast(prompt.len), .commit = true }}, prompt, stream);
        try nc.forward.encodeTarget(&model, &k, &state, &sc, stream, .{ .logits_rows = 0, .stop_after_block = bi });
        try stream.synchronize();
        try sc.streams.download(0, std.mem.sliceAsBytes(h_streams));
        const last_stream = h_streams[(prompt.len - 1) * 3 * H ..][0 .. 3 * H];
        const cmp_len = @min(last_stream.len, ref_vec.len);
        const p = compareBf16ToF32(last_stream[0..cmp_len], ref_vec[0..cmp_len]);
        std.debug.print("  Block {d:>2}: cos={d:.6}, max_abs={d:.5}, rmse={d:.5}\n", .{ bi, p.cos, p.max_abs, p.rmse });
    }

    try state.reset(0, stream.handle);
    try sc.load(&state, &.{.{ .slot = 0, .rows = @intCast(prompt.len), .commit = true }}, prompt, stream);
    try nc.forward.encodeTarget(&model, &k, &state, &sc, stream, .{ .logits_rows = 1 });
    try stream.synchronize();
    state.advance(0, @intCast(prompt.len), true, @intCast(prompt.len));

    const got_hf = try gpa.alloc(u16, H);
    defer gpa.free(got_hf);
    try sc.h_final.download((prompt.len - 1) * H * 2, std.mem.sliceAsBytes(got_hf));
    const phf = compareBf16ToF32(got_hf, ref_h_final);

    const got_logits = try gpa.alloc(f32, model.c.vocab);
    defer gpa.free(got_logits);
    try sc.logits.download(0, std.mem.sliceAsBytes(got_logits));
    const plog = compareF32(got_logits, ref_logits);
    std.debug.print("  h_final: cos={d:.6}, max_abs={d:.5}, rmse={d:.5}\n", .{ phf.cos, phf.max_abs, phf.rmse });
    std.debug.print("  logits:  cos={d:.6}, max_abs={d:.5}, rmse={d:.5}\n", .{ plog.cos, plog.max_abs, plog.rmse });

    var got_greedy = try gpa.alloc(u32, ref_greedy.len);
    defer gpa.free(got_greedy);
    try sc.tokens.download(0, std.mem.asBytes(&got_greedy[0]));

    if (ref_mtp_logits.len == model.c.vocab and model.mtp != null) {
        const mtp_ids = sc.h_mtp_sync_ids.slice(u32)[0..prompt.len];
        for (0..prompt.len - 1) |idx| mtp_ids[idx] = prompt[idx + 1];
        mtp_ids[prompt.len - 1] = got_greedy[0];
        try sc.mtp_sync_ids.uploadAsync(0, std.mem.sliceAsBytes(mtp_ids), stream.handle);
        const mr = sc.h_mtp_mrows.slice(nc.kernels.DsaRow)[0..prompt.len];
        for (0..prompt.len) |idx| mr[idx] = .{ .slot = 0, .pos = @intCast(idx) };
        try sc.mtp_mrows.uploadAsync(0, std.mem.sliceAsBytes(mr), stream.handle);
        try nc.forward.encodeMtpEx(
            &model,
            &k,
            &state,
            &sc,
            stream,
            sc.ref("mtp_sync_ids"),
            sc.ref("h_final"),
            sc.ref("mtp_mrows"),
            sc.ref("mtp_h_out"),
            null,
            @intCast(prompt.len),
            @intCast(prompt.len - 1),
            .{},
        );
        const last_h = sc.ref("mtp_h_out").at((prompt.len - 1) * H * 2);
        try k.dense(stream, last_h, model.head.lm_head_lo, sc.ref("logits"), true, .{
            .K = @intCast(H),
            .N = model.head.lm_head_lo.rows(),
            .rows = 1,
            .x_stride = @intCast(H),
            .y_stride = model.c.vocab,
        });
        try k.dense(stream, last_h, model.head.lm_head_hi, sc.ref("logits").at(@as(usize, model.head.lm_head_lo.rows()) * 4), true, .{
            .K = @intCast(H),
            .N = model.head.lm_head_hi.rows(),
            .rows = 1,
            .x_stride = @intCast(H),
            .y_stride = model.c.vocab,
        });
        try k.argmaxF32(stream, sc.ref("logits"), sc.ref("argmax_part"), sc.ref("tokens"), 1, model.c.vocab);
        try stream.synchronize();
        try sc.logits.download(0, std.mem.sliceAsBytes(got_logits));
        const pmtp = compareF32(got_logits, ref_mtp_logits);
        var mtop1: u32 = 0;
        try sc.tokens.download(0, std.mem.asBytes(&mtop1));
        std.debug.print("  mtp_step1: cos={d:.6}, max_abs={d:.5}, top1={d} (ref={d}, {s})\n", .{
            pmtp.cos, pmtp.max_abs, mtop1, ref_mtp_top1, if (mtop1 == ref_mtp_top1) "MATCH" else "DIFF",
        });
    }

    for (1..ref_greedy.len) |step_i| {
        const prev = [_]u32{got_greedy[step_i - 1]};
        try sc.load(&state, &.{.{ .slot = 0, .rows = 1, .commit = true }}, &prev, stream);
        try nc.forward.encodeTarget(&model, &k, &state, &sc, stream, .{ .logits_rows = 1 });
        try stream.synchronize();
        state.advance(0, 1, true, 1);
        try sc.tokens.download(0, std.mem.asBytes(&got_greedy[step_i]));
    }
    var n_match: u32 = 0;
    for (ref_greedy, got_greedy) |r, g| if (r == g) {
        n_match += 1;
    };
    std.debug.print("  Ref greedy: {any}\n  Got greedy: {any}\n  Exact match: {d}/{d}\n", .{ ref_greedy, got_greedy, n_match, ref_greedy.len });

    {
        const pf_len: u32 = 1024;
        const pf_ids = try gpa.alloc(u32, pf_len);
        defer gpa.free(pf_ids);
        for (pf_ids, 0..) |*id, i| id.* = prompt[i % prompt.len];

        try state.reset(0, stream.handle);
        try sc.load(&state, &.{.{ .slot = 0, .rows = pf_len, .commit = true }}, pf_ids, stream);
        try nc.forward.encodeTarget(&model, &k, &state, &sc, stream, .{ .logits_rows = 1 });
        try stream.synchronize();

        try state.reset(0, stream.handle);
        const tp0 = nowNs(io);
        try sc.load(&state, &.{.{ .slot = 0, .rows = pf_len, .commit = true }}, pf_ids, stream);
        try nc.forward.encodeTarget(&model, &k, &state, &sc, stream, .{ .logits_rows = 1 });
        try stream.synchronize();
        const pf_s = @as(f64, @floatFromInt(nowNs(io) - tp0)) / 1e9;
        std.debug.print("\n[MEASURED] 1024-tok Prefill (cuBLAS + ChunkGDP + DsaMMA): {d:.1} ms ({d:.1} tok/s)\n", .{
            pf_s * 1e3, @as(f64, @floatFromInt(pf_len)) / pf_s,
        });
    }

    try prof.checkPrefillMmaParity(gpa, &model, &k, &state, &sc, stream);
    try prof.runPrefillAndVerifySuite(gpa, io, &model, &k, &state, &sc, &graphs, stream);
    if (!model.has_exl3) try prof.runComponentProfile(gpa, io, &model, &k, &state, &sc, stream);

    if (bench_toks > 2) {
        var df2: ?*nc.dflash2.Drafter = null;
        defer if (df2) |p| p.deinit();
        var tstore: ?nc.backend_taps.TapStore = null;
        defer if (tstore) |*ts| ts.deinit();
        if (dflash2_dir) |ddir| {
            const dfp = try nc.dflash2.Drafter.init(gpa, io, &driver, ctx, stream, &k, &model, ddir, .{
                .use_shortlist = true,
                .shortlist_vocab = 65536,
                .tree_mode = false,
            });
            df2 = dfp;
            tstore = try nc.backend_taps.TapStore.init(&driver, model.c.num_blocks, model.c.hidden, 2048, 1, dfp.loaded.config.tapSlice());
            std.debug.print("[MEASURED] DFlash2 Ready: block={d}, block_ms={d:.2} ms, vram={d:.2} GiB (shortlist={})\n", .{
                dfp.loaded.config.block, dfp.block_ms, @as(f64, @floatFromInt(dfp.fixedBytes())) / (1024.0 * 1024.0 * 1024.0), dfp.use_shortlist,
            });
        }
        std.debug.print("\n=== Exact BF16 Throughput Benchmark ({d} tokens, 4 Unseen Domains, CUDA Graphs ON) ===\n", .{bench_toks});
        const p_prose = [_]u32{ 1, 3, 19089, 1263, 21867, 1044, 179567, 33329, 85249, 4087, 57282, 1292, 216596, 4781, 1586, 42378, 61721, 16717, 16820, 2959, 10692, 9047, 1413, 1327, 15039, 69071, 1044, 7754, 1327, 8992, 1398, 209936, 1044, 12878, 1045, 1854, 14446, 1044, 1413, 14505, 114151, 203992, 1046, 4, 34, 35 };
        const p_thinking = [_]u32{ 1, 3, 167498, 11564, 3223, 1907, 79084, 5750, 63427, 50798, 13493, 1376, 1032, 1051, 41057, 1032, 1052, 1044, 1413, 26787, 11564, 1327, 5303, 9031, 12210, 35750, 9371, 1476, 63427, 50798, 13493, 1376, 1032, 1049, 41057, 1032, 1052, 1046, 4, 34 };
        const p_code = [_]u32{ 1, 3, 25401, 1263, 22993, 36865, 8383, 11786, 37523, 8383, 22604, 29444, 11911, 15518, 1320, 1366, 1633, 1806, 1724, 15294, 61855, 165252, 14469, 67229, 1044, 19756, 20328, 12281, 1376, 12498, 2954, 32468, 1044, 1413, 21983, 15080, 200886, 9680, 1046, 4, 34, 35 };
        const p_tools = [_]u32{ 1, 5, 1091, 3745, 4999, 1951, 3980, 1980, 3980, 11357, 2061, 1951, 5714, 76843, 1980, 8490, 1951, 10175, 6540, 47376, 1980, 27766, 11357, 4999, 1951, 6692, 1980, 58455, 11357, 25387, 11357, 4999, 1951, 3711, 16975, 60442, 11357, 4999, 1951, 3711, 16975, 2995, 11357, 4999, 1951, 3711, 16975, 85405, 11357, 4999, 1951, 3711, 23665, 86409, 21036, 25910, 25387, 1980, 60442, 1980, 2995, 6230, 214983, 4999, 1951, 3980, 1980, 3980, 11357, 2061, 1951, 1751, 1095, 45333, 1980, 8490, 1951, 4180, 29317, 63833, 1980, 27766, 11357, 4999, 1951, 6692, 1980, 58455, 11357, 27348, 11357, 4999, 1951, 3711, 16975, 48897, 11357, 4999, 1951, 37375, 23665, 86409, 21036, 25910, 27348, 6230, 3500, 11686, 6, 3, 1073, 2062, 79002, 1848, 86101, 1376, 57907, 6259, 27638, 1044, 13824, 1032, 2147, 1044, 1320, 7944, 1921, 1046, 11969, 5117, 1476, 47376, 1413, 3216, 4351, 1327, 1032, 1053, 37267, 29317, 63833, 1476, 57907, 1046, 4, 34, 35 };
        const ts_ptr: ?*nc.backend_taps.TapStore = if (tstore != null) &tstore.? else null;
        try benchPrompt(gpa, io, "unseen-prose", &p_prose, bench_toks, &model, &k, &state, &sc, &graphs, stream, df2, ts_ptr);
        try benchPrompt(gpa, io, "thinking", &p_thinking, bench_toks, &model, &k, &state, &sc, &graphs, stream, df2, ts_ptr);
        try benchPrompt(gpa, io, "code", &p_code, bench_toks, &model, &k, &state, &sc, &graphs, stream, df2, ts_ptr);
        try benchPrompt(gpa, io, "tools", &p_tools, bench_toks, &model, &k, &state, &sc, &graphs, stream, df2, ts_ptr);
    }
}
