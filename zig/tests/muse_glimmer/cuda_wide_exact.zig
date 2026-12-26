//! Live CUDA exact-byte verifier for Muse-Glimmer-1.5 fractional_q4 wide verify (B=1..65).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const mg = @import("muse_glimmer_cuda");

fn readAllLogitsTiled(eng: *mg.forward.Engine, total_rows: usize, vocab: usize, dst: []f32) !void {
    var off: usize = 0;
    while (off < total_rows) {
        const take: usize = @min(mg.layout.logit_tile_rows, total_rows - off);
        try mg.q4_forward.projectLogitTileOnly(eng, off, take);
        try eng.readLogits(take, dst[off * vocab ..][0 .. take * vocab]);
        off += take;
    }
}

fn diffCountBytes(a: []const u8, b: []const u8) usize {
    var n: usize = 0;
    for (a, b) |x, y| {
        if (x != y) n += 1;
    }
    return n;
}

pub fn run(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, dir: []const u8, draft_dir: []const u8) !void {
    var ops = try mg.kernels.Ops.load(d);
    defer ops.unload();
    var q4_ops = try mg.q4_kernels.Q4Ops.load(d, &ops);
    defer q4_ops.unload();
    var stream = try cuda.Stream.init(d, false);
    defer stream.deinit();

    var wts = try mg.weights.loadEx(gpa, io, d, stream, &q4_ops, null, .{}, dir, false);
    defer wts.deinit();
    if (wts.q4 == null) return error.ExpectedQ4Checkpoint;
    const vocab = wts.config.vocab;

    var lin = try mg.linear.LinearRunner.open(gpa, d, wts.config.dtype, mg.layout.default_workspace_bytes);
    defer lin.deinit();
    var kv = try mg.kv.KvCache.init(gpa, d, stream, &wts.config, 320, 4, 128);
    defer kv.deinit();
    var eng = try mg.forward.Engine.init(gpa, d, stream, &ops, &wts, &kv, &lin, 128);
    defer eng.deinit();
    try eng.attachTurbo(&q4_ops, true);

    const kv_bytes: usize = @intCast(kv.plan.stream_bytes);
    std.debug.print("[WIDE-EXACT] model layers={d} hidden={d} vocab={d} kv_stream_bytes={d} logit_buf_rows={d}\n", .{
        wts.config.layers, wts.config.hidden, vocab, kv_bytes, mg.layout.logitBufferRows(&wts.config, eng.max_batch_rows),
    });

    const bad_probe = try gpa.alloc(f32, 17 * vocab);
    defer gpa.free(bad_probe);
    if (eng.readLogits(17, bad_probe)) |_| return error.ExpectedBadWindow else |err| {
        if (err != error.BadWindow) return err;
    }

    const prompt = [_]u32{ 200000, 128000, 3923, 374 };
    var seq: [65]u32 = undefined;
    for (&seq, 0..) |*tok, i| tok.* = @intCast(300 + i * 17);

    // 1. B=1 serial plain decode oracle across 65 steps (FP32 logits + 52-layer KV bytes).
    try kv.resetSlot(stream, 0);
    _ = try eng.prefill(0, 0, &prompt);
    const ref_logits = try gpa.alloc(f32, 65 * vocab);
    defer gpa.free(ref_logits);
    var ref_picks: [65]mg.forward.Pick = undefined;
    const widths = [_]usize{ 16, 19, 32, 37, 64, 65 };
    var ref_kvs: [widths.len][]u8 = undefined;
    for (&ref_kvs) |*buf| buf.* = try gpa.alloc(u8, kv_bytes);
    defer for (ref_kvs) |buf| gpa.free(buf);

    for (0..65) |i| {
        ref_picks[i] = try eng.decodeStep(0, prompt.len + i, seq[i]);
        try eng.readLogits(1, ref_logits[i * vocab ..][0..vocab]);
        for (widths, 0..) |bw, wi| {
            if (i + 1 == bw) try cuda.memory.download(d, kv.stream_bufs[0].ptr, ref_kvs[wi]);
        }
    }

    const got_logits = try gpa.alloc(f32, 65 * vocab);
    defer gpa.free(got_logits);
    const got_kv = try gpa.alloc(u8, kv_bytes);
    defer gpa.free(got_kv);
    var got_picks: [65]mg.forward.Pick = undefined;

    for (widths, 0..) |bw, wi| {
        try kv.resetSlot(stream, 1);
        _ = try eng.prefill(1, 0, &prompt);
        try eng.forwardChains(&.{.{ .slot = 1, .p0 = prompt.len, .tokens = seq[0..bw] }}, 0, bw);
        try eng.readPicks(got_picks[0..bw]);
        var pick_diffs: usize = 0;
        for (0..bw) |r| {
            if (ref_picks[r].token != got_picks[r].token or ref_picks[r].nonfinite != got_picks[r].nonfinite) pick_diffs += 1;
        }
        try readAllLogitsTiled(&eng, bw, vocab, got_logits[0 .. bw * vocab]);
        const lbytes = bw * vocab * @sizeOf(f32);
        const ldiff = diffCountBytes(std.mem.sliceAsBytes(ref_logits[0 .. bw * vocab]), std.mem.sliceAsBytes(got_logits[0 .. bw * vocab]));
        try cuda.memory.download(d, kv.stream_bufs[1].ptr, got_kv);
        const kdiff = diffCountBytes(ref_kvs[wi], got_kv);
        std.debug.print("[ENGINE B={d:2}] logit_byte_diffs={d}/{d} pick_diffs={d}/{d} kv_byte_diffs={d}/{d}\n", .{
            bw, ldiff, lbytes, pick_diffs, bw, kdiff, kv_bytes,
        });
        if (ldiff != 0 or pick_diffs != 0 or kdiff != 0) return error.ExactByteParityFailed;
    }

    // 2. MuseGlimmer backend: plain vs solo & grouped verify ([19,21], [17,22,25]), greedy & sampled.
    var backend_mg = try mg.backend.MuseGlimmer.init(gpa, d, &eng);
    defer backend_mg.deinit();
    const b = backend_mg.backend();

    const prompts = [3][4]u32{
        .{ 200000, 128000, 3923, 374 },
        .{ 200000, 128000, 1024, 512 },
        .{ 200000, 128000, 2048, 777 },
    };
    const samplings = [3]?lanes.Sampling{
        null,
        .{ .temperature = 0.8, .top_k = 40, .top_p = 0.9, .min_p = 0.0, .seed = 77 },
        .{ .temperature = 0.8, .top_k = 0, .top_p = 0.9, .min_p = 0.0, .seed = 77 },
    };
    var feeds: [3][64]u32 = undefined;
    for (0..3) |si| {
        for (0..64) |i| feeds[si][i] = @intCast(500 + si * 131 + i * 23);
    }

    var plain_first: [3]u32 = undefined;
    var plain_draws: [3][64]u32 = undefined;
    var plain_kv_64: [3][]u8 = undefined;
    var plain_kv_grp2: [2][]u8 = undefined;
    var plain_kv_grp3: [3][]u8 = undefined;
    const grp2_lens = [2]usize{ 19, 21 };
    const grp3_lens = [3]usize{ 17, 22, 25 };
    for (0..3) |si| {
        plain_kv_64[si] = try gpa.alloc(u8, kv_bytes);
        plain_kv_grp3[si] = try gpa.alloc(u8, kv_bytes);
    }
    for (0..2) |si| plain_kv_grp2[si] = try gpa.alloc(u8, kv_bytes);
    defer {
        for (0..3) |si| {
            gpa.free(plain_kv_64[si]);
            gpa.free(plain_kv_grp3[si]);
        }
        for (0..2) |si| gpa.free(plain_kv_grp2[si]);
    }

    for (0..3) |si| {
        for (0..4) |sl| try kv.resetSlot(stream, sl);
        var st = try lanes.Stream.init(gpa, .{ .id = "p", .prompt = &prompts[si], .max_new = 128, .sampling = samplings[si] });
        defer st.deinit(gpa);
        try b.vtable.prefill(b.ptr, &st);
        const slot = backend_mg.lanes_map.getPtr(&st).?.slot;
        plain_first[si] = try b.vtable.read(b.ptr, try b.vtable.first(b.ptr, &st, prompts[si].len));
        for (0..64) |step| {
            const h = try b.vtable.queue(b.ptr, &st, .{ .value = feeds[si][step] }, prompts[si].len + 1 + step);
            plain_draws[si][step] = try b.vtable.read(b.ptr, h);
            if (si < 2 and step + 1 == grp2_lens[si]) try cuda.memory.download(d, kv.stream_bufs[slot].ptr, plain_kv_grp2[si]);
            if (step + 1 == grp3_lens[si]) try cuda.memory.download(d, kv.stream_bufs[slot].ptr, plain_kv_grp3[si]);
        }
        try cuda.memory.download(d, kv.stream_bufs[slot].ptr, plain_kv_64[si]);
        b.vtable.release(b.ptr, &st);
    }

    var pos_buf: [64]u64 = undefined;
    var path_buf: [64]u32 = undefined;
    for (0..64) |i| path_buf[i] = @intCast(i);
    const mode_names = [3][]const u8{ "greedy", "sampled_topk40", "sampled_host_full" };

    for (0..3) |si| {
        for ([_]usize{ 16, 32, 37, 64 }) |bw| {
            for (0..4) |sl| try kv.resetSlot(stream, sl);
            var st = try lanes.Stream.init(gpa, .{ .id = "w", .prompt = &prompts[si], .max_new = 128, .sampling = samplings[si] });
            defer st.deinit(gpa);
            try b.vtable.prefill(b.ptr, &st);
            const slot = backend_mg.lanes_map.getPtr(&st).?.slot;
            const f0 = try b.vtable.read(b.ptr, try b.vtable.first(b.ptr, &st, prompts[si].len));
            if (f0 != plain_first[si]) return error.FirstTokenMismatch;
            for (0..bw) |r| pos_buf[r] = prompts[si].len + 1 + r;
            var sampled_out: [64]u32 = undefined;
            var drafts_out: [63]u32 = undefined;
            var ver = [_]lanes.backend.Verified{.{ .sampled = sampled_out[0..bw], .drafts = drafts_out[0 .. bw - 1] }};
            const win = [_]lanes.backend.Window{.{
                .stream = &st,
                .pending = feeds[si][0],
                .held = 0,
                .tokens = feeds[si][1..bw],
                .parents = null,
                .positions = pos_buf[0..bw],
            }};
            try b.vtable.verify(b.ptr, &win, &ver);
            if (!std.mem.eql(u32, plain_draws[si][0..bw], sampled_out[0..bw])) return error.VerifyDrawMismatch;
            try b.vtable.keep(b.ptr, &win, &.{path_buf[0..bw]});
            if (bw == 64) {
                try cuda.memory.download(d, kv.stream_bufs[slot].ptr, got_kv);
                const kdiff = diffCountBytes(plain_kv_64[si], got_kv);
                std.debug.print("[VERIFY-SOLO mode={s:17} B=64] token_diffs=0/64 kv_byte_diffs={d}/{d}\n", .{ mode_names[si], kdiff, kv_bytes });
                if (kdiff != 0) return error.VerifyKvMismatch;
            }
            b.vtable.release(b.ptr, &st);
        }
    }

    // Grouped 2-stream [19, 21] (total=40) and 3-stream [17, 22, 25] (total=64) wide verify.
    {
        for (0..4) |sl| try kv.resetSlot(stream, sl);
        var sts: [2]lanes.Stream = undefined;
        var sts_n: usize = 0;
        defer for (sts[0..sts_n]) |*s_i| s_i.deinit(gpa);
        var g_pos: [2][21]u64 = undefined;
        var g_samp: [2][21]u32 = undefined;
        var g_drf: [2][20]u32 = undefined;
        var g_wins: [2]lanes.backend.Window = undefined;
        var g_vers: [2]lanes.backend.Verified = undefined;
        var g_paths: [2][]const u32 = undefined;
        for (0..2) |si| {
            sts[si] = try lanes.Stream.init(gpa, .{ .id = "g2", .prompt = &prompts[si], .max_new = 128, .sampling = samplings[si] });
            sts_n += 1;
            try b.vtable.prefill(b.ptr, &sts[si]);
            _ = try b.vtable.read(b.ptr, try b.vtable.first(b.ptr, &sts[si], prompts[si].len));
            const n = grp2_lens[si];
            for (0..n) |r| g_pos[si][r] = prompts[si].len + 1 + r;
            g_wins[si] = .{ .stream = &sts[si], .pending = feeds[si][0], .held = 0, .tokens = feeds[si][1..n], .parents = null, .positions = g_pos[si][0..n] };
            g_vers[si] = .{ .sampled = g_samp[si][0..n], .drafts = g_drf[si][0 .. n - 1] };
            g_paths[si] = path_buf[0..n];
        }
        try b.vtable.verify(b.ptr, &g_wins, &g_vers);
        try b.vtable.keep(b.ptr, &g_wins, &g_paths);
        for (0..2) |si| {
            const n = grp2_lens[si];
            if (!std.mem.eql(u32, plain_draws[si][0..n], g_samp[si][0..n])) return error.Grouped2DrawMismatch;
            const slot = backend_mg.lanes_map.getPtr(&sts[si]).?.slot;
            try cuda.memory.download(d, kv.stream_bufs[slot].ptr, got_kv);
            const kdiff = diffCountBytes(plain_kv_grp2[si], got_kv);
            std.debug.print("[VERIFY-GROUPED [19,21] slot={d} ({s}) rows={d}] token_diffs=0/{d} kv_byte_diffs={d}/{d}\n", .{ si, mode_names[si], n, n, kdiff, kv_bytes });
            if (kdiff != 0) return error.Grouped2KvMismatch;
            b.vtable.release(b.ptr, &sts[si]);
        }
    }
    {
        for (0..4) |sl| try kv.resetSlot(stream, sl);
        var sts: [3]lanes.Stream = undefined;
        var sts_n: usize = 0;
        defer for (sts[0..sts_n]) |*s_i| s_i.deinit(gpa);
        var g_pos: [3][25]u64 = undefined;
        var g_samp: [3][25]u32 = undefined;
        var g_drf: [3][24]u32 = undefined;
        var g_wins: [3]lanes.backend.Window = undefined;
        var g_vers: [3]lanes.backend.Verified = undefined;
        var g_paths: [3][]const u32 = undefined;
        for (0..3) |si| {
            sts[si] = try lanes.Stream.init(gpa, .{ .id = "g3", .prompt = &prompts[si], .max_new = 128, .sampling = samplings[si] });
            sts_n += 1;
            try b.vtable.prefill(b.ptr, &sts[si]);
            _ = try b.vtable.read(b.ptr, try b.vtable.first(b.ptr, &sts[si], prompts[si].len));
            const n = grp3_lens[si];
            for (0..n) |r| g_pos[si][r] = prompts[si].len + 1 + r;
            g_wins[si] = .{ .stream = &sts[si], .pending = feeds[si][0], .held = 0, .tokens = feeds[si][1..n], .parents = null, .positions = g_pos[si][0..n] };
            g_vers[si] = .{ .sampled = g_samp[si][0..n], .drafts = g_drf[si][0 .. n - 1] };
            g_paths[si] = path_buf[0..n];
        }
        try b.vtable.verify(b.ptr, &g_wins, &g_vers);
        try b.vtable.keep(b.ptr, &g_wins, &g_paths);
        for (0..3) |si| {
            const n = grp3_lens[si];
            if (!std.mem.eql(u32, plain_draws[si][0..n], g_samp[si][0..n])) return error.Grouped3DrawMismatch;
            const slot = backend_mg.lanes_map.getPtr(&sts[si]).?.slot;
            try cuda.memory.download(d, kv.stream_bufs[slot].ptr, got_kv);
            const kdiff = diffCountBytes(plain_kv_grp3[si], got_kv);
            std.debug.print("[VERIFY-GROUPED [17,22,25] slot={d} ({s}) rows={d}] token_diffs=0/{d} kv_byte_diffs={d}/{d}\n", .{ si, mode_names[si], n, n, kdiff, kv_bytes });
            if (kdiff != 0) return error.Grouped3KvMismatch;
            b.vtable.release(b.ptr, &sts[si]);
        }
    }
    if (draft_dir.len > 0) {
        const dr = try mg.dflash2.Drafter.open(gpa, io, d, stream, &ops, &q4_ops, &lin, null, &wts, draft_dir, 2, 128);
        defer dr.deinit();
        try kv.resetSlot(stream, 0);
        eng.drafter = null;
        _ = try eng.prefill(0, 0, &prompt);
        eng.drafter = dr;
        defer eng.drafter = null;
        try eng.forwardChains(&.{.{ .slot = 0, .p0 = prompt.len, .tokens = seq[0..64] }}, 0, 64);
        try dr.encodeContextUpdate(stream, 0, 64, eng.sc.positions);
        for (0..64) |r| try dr.encodeContextUpdateAt(stream, 1, @intCast(r), 1, eng.sc.positions);
        try stream.synchronize();
        const slot_bytes: usize = @as(usize, dr.ring_size) * @as(usize, dr.c.kvDim()) * 2;
        const s0 = try gpa.alloc(u8, slot_bytes);
        defer gpa.free(s0);
        const s1 = try gpa.alloc(u8, slot_bytes);
        defer gpa.free(s1);
        var df_diffs: usize = 0;
        for (0..dr.c.layers) |li| {
            try cuda.memory.download(d, dr.kc[li], s0);
            try cuda.memory.download(d, dr.kc[li] + slot_bytes, s1);
            df_diffs += diffCountBytes(s0, s1);
            try cuda.memory.download(d, dr.vc[li], s0);
            try cuda.memory.download(d, dr.vc[li] + slot_bytes, s1);
            df_diffs += diffCountBytes(s0, s1);
        }
        std.debug.print("[DFLASH2 CTX B=64 vs 64x B=1] kv_byte_diffs={d}/{d}\n", .{ df_diffs, dr.c.layers * 2 * slot_bytes });
        if (df_diffs != 0) return error.DrafterWideContextMismatch;
    }
    std.debug.print("[WIDE-EXACT] ALL 52-LAYER REAL-GPU LOGIT, TOKEN, AND KV BYTE CHECKS PASSED (0 DIFFS)\n", .{});
}
