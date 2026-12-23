//! Adversarial lossless 1M-context DSA score-byte + top-k parity & timing check and long-context model parity.
const std = @import("std");
const mtl = @import("metal");
const nc = @import("nemochonk");
const bench = @import("check_bench.zig");

const max_ctx: u32 = 1048576;
const max_rows: u32 = 64;
const max_ix_heads: u32 = 8;
const ix_dim: u32 = 128;
const topk: u32 = 2048;

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn nextRng(st: *u64) u64 {
    st.* = st.* *% 6364136223846793005 +% 1442695040888963407;
    return st.*;
}

/// Adversarial BF16 spanning exponents 2^-8..2^8 with full 7-bit mantissas and both signs.
fn advBf16(st: *u64) u16 {
    const r = nextRng(st) >> 32;
    const sign: u16 = @intCast((r & 1) << 15);
    const exp: u16 = @intCast((119 + ((r >> 1) % 17)) << 7);
    const mant: u16 = @intCast((r >> 8) & 0x7F);
    return sign | exp | mant;
}

fn checkNaxDynamicHeads(
    gpa: std.mem.Allocator,
    queue: mtl.Queue,
    k: *const nc.kernels.Kernels,
    q_ix: mtl.Buffer,
    w_ix: mtl.Buffer,
    ix_bf16: mtl.Buffer,
    mrows: mtl.Buffer,
    scores: mtl.Buffer,
) !void {
    if (k.dsa_ix_scores_nax == null) return;
    const m_rows: u32 = 64;
    const kv_len: u32 = 2112;
    const s_stride: u32 = (kv_len + 15) & ~@as(u32, 15);
    const mr_s = mrows.slice(nc.kernels.DsaRow, m_rows);
    for (0..m_rows) |r| mr_s[r] = .{ .slot = 0, .pos = kv_len - 1 };

    const qs = q_ix.slice(u16, @as(usize, m_rows) * max_ix_heads * ix_dim);
    const ws = w_ix.slice(u16, @as(usize, m_rows) * max_ix_heads);
    const ks = ix_bf16.slice(u16, @as(usize, kv_len) * ix_dim);
    _ = gpa;
    for ([_]u32{ 4, 8 }) |ih| {
        const w_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ix_dim * ih)));
        const da = nc.kernels.DsaArgs{
            .rows = m_rows,
            .slot_keys = max_ctx,
            .topk = topk,
            .use_sparse = 1,
            .splits = 1,
            .qkv_stride = 4736,
            .has_ix = 1,
            .scores_stride = s_stride,
            .n_heads = if (ih == 8) 32 else 16,
            .ix_heads = ih,
            .ix_w_scale = w_scale,
        };
        const sc_slice = scores.slice(f32, @as(usize, m_rows) * s_stride);
        @memset(sc_slice, 0);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.serial);
            k.dsaIxScores(enc, .{ .buf = q_ix }, .{ .buf = w_ix }, .{ .buf = ix_bf16 }, .{ .buf = mrows }, .{ .buf = scores }, kv_len, true, true, da);
            enc.end();
            try bench.runCmd(cb);
        }
        var max_rel: f64 = 0;
        for ([_]usize{ 0, 17, 63 }) |r| {
            for ([_]usize{ 0, 63, 64, 1023, kv_len - 1 }) |j| {
                var want: f64 = 0;
                var mag: f64 = 0;
                for (0..ih) |h| {
                    var dot: f64 = 0;
                    var dm: f64 = 0;
                    for (0..ix_dim) |d| {
                        const p = @as(f64, bf16ToF32(qs[(r * ih + h) * ix_dim + d])) * @as(f64, bf16ToF32(ks[j * ix_dim + d]));
                        dot += p;
                        dm += @abs(p);
                    }
                    const wh = @as(f64, bf16ToF32(ws[r * ih + h])) * @as(f64, w_scale);
                    if (dot > 0) {
                        want += wh * dot;
                        mag += @abs(wh) * dm;
                    }
                }
                const got: f64 = sc_slice[r * s_stride + j];
                const rel = @abs(got - want) / @max(mag, 1.0);
                if (rel > max_rel) max_rel = rel;
                if (rel > 1e-4) return error.NaxDynamicHeadsMismatch;
            }
        }
        std.debug.print("long [nax64 prefill ih={d}] kv={d} M={d}: fp64_ok=true max_rel={e:.2}\n", .{ ih, kv_len, m_rows, max_rel });
    }
}

pub fn runLongDsaCheck(
    gpa: std.mem.Allocator,
    io: std.Io,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const nc.kernels.Kernels,
) !void {
    const shared = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const priv = mtl.ResourceOptions.private | mtl.ResourceOptions.untracked;

    std.debug.print("\n=== Lossless 1M-Context DSA Adversarial Score-Byte & Synchronized Top-K Check ===\n", .{});
    const q_ix = try device.buffer(@as(usize, max_rows) * max_ix_heads * ix_dim * 2, shared);
    defer q_ix.deinit();
    const w_ix = try device.buffer(@as(usize, max_rows) * max_ix_heads * 2, shared);
    defer w_ix.deinit();
    const ix_bf16 = try device.buffer(@as(usize, max_ctx) * ix_dim * 2, shared);
    defer ix_bf16.deinit();
    const scores_ref = try device.buffer(@as(usize, 16) * max_ctx * 4, shared);
    defer scores_ref.deinit();
    const scores_got = try device.buffer(@as(usize, 16) * max_ctx * 4, shared);
    defer scores_got.deinit();
    const mrows = try device.buffer(@as(usize, max_rows) * @sizeOf(nc.kernels.DsaRow), shared);
    defer mrows.deinit();
    const topk_ref = try device.buffer(@as(usize, max_rows) * topk * 4, shared);
    defer topk_ref.deinit();
    const topk_got = try device.buffer(@as(usize, max_rows) * topk * 4, shared);
    defer topk_got.deinit();
    const dsa_hist = try device.buffer(@as(usize, max_rows) * 256 * 4, priv);
    defer dsa_hist.deinit();
    const dsa_state = try device.buffer(@as(usize, max_rows) * 10 * 4, priv);
    defer dsa_state.deinit();
    const dsa_blk_cnt = try device.buffer(@as(usize, max_rows) * 80 * 8, priv);
    defer dsa_blk_cnt.deinit();

    const bufs = [_]mtl.Buffer{ q_ix, w_ix, ix_bf16, scores_ref, scores_got, mrows, topk_ref, topk_got, dsa_hist, dsa_state, dsa_blk_cnt };
    const res = device.residencySet(bufs.len) catch null;
    defer if (res) |r| {
        queue.removeResidencySet(r);
        r.deinit();
    };
    if (res) |r| {
        for (bufs) |b| r.add(b);
        r.commit();
        r.requestResidency();
        queue.addResidencySet(r);
    }

    var rng: u64 = 0x1234_5678_9ABC_DEF0;
    const qs = q_ix.slice(u16, @as(usize, max_rows) * max_ix_heads * ix_dim);
    for (qs) |*dst| dst.* = advBf16(&rng);
    const ws = w_ix.slice(u16, @as(usize, max_rows) * max_ix_heads);
    for (ws, 0..) |*dst, i| dst.* = f32ToBf16(0.5 + @as(f32, @floatFromInt((i * 7 + 3) % 17)) / 16.0);
    const ks = ix_bf16.slice(u16, @as(usize, max_ctx) * ix_dim);
    for (ks) |*dst| dst.* = advBf16(&rng);

    try checkNaxDynamicHeads(gpa, queue, k, q_ix, w_ix, ix_bf16, mrows, scores_got);

    const ts = nc.kernels.DsaTopkScratch{
        .hist = .{ .buf = dsa_hist },
        .state = .{ .buf = dsa_state },
        .blk_cnt = .{ .buf = dsa_blk_cnt },
    };
    const mr_s = mrows.slice(nc.kernels.DsaRow, max_rows);

    for ([_]u32{ 4, 8 }) |ih| {
        const w_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ix_dim * ih)));
        for ([_]u32{ 32769, 65536, 262144, 1048576 }) |kv_len| {
            for ([_]u32{ 1, 4, 8, 16 }) |m_rows| {
                for (0..m_rows) |r| mr_s[r] = .{ .slot = 0, .pos = kv_len - m_rows + @as(u32, @intCast(r)) };
                try runOneCase(io, queue, k, ih, w_scale, kv_len, m_rows, true, "seq ", q_ix, w_ix, ix_bf16, mrows, scores_ref, scores_got, topk_ref, topk_got, ts);
            }
        }
        // Tree-verify (all rows share prefix_len - 1) and multi-slot (single_slot = false) exact checks.
        for (0..16) |r| mr_s[r] = .{ .slot = 0, .pos = 65535 };
        try runOneCase(io, queue, k, ih, w_scale, 65536, 16, true, "tree", q_ix, w_ix, ix_bf16, mrows, scores_ref, scores_got, topk_ref, topk_got, ts);
        for (0..4) |r| mr_s[r] = .{ .slot = @intCast(r), .pos = 65535 - @as(u32, @intCast(r * 7)) };
        try runOneCase(io, queue, k, ih, w_scale, 65536, 4, false, "mslt", q_ix, w_ix, ix_bf16, mrows, scores_ref, scores_got, topk_ref, topk_got, ts);
    }
}

fn runOneCase(
    io: std.Io,
    queue: mtl.Queue,
    k: *const nc.kernels.Kernels,
    ih: u32,
    w_scale: f32,
    kv_len: u32,
    m_rows: u32,
    single_slot: bool,
    kind: []const u8,
    q_ix: mtl.Buffer,
    w_ix: mtl.Buffer,
    ix_bf16: mtl.Buffer,
    mrows: mtl.Buffer,
    scores_ref: mtl.Buffer,
    scores_got: mtl.Buffer,
    topk_ref: mtl.Buffer,
    topk_got: mtl.Buffer,
    ts: nc.kernels.DsaTopkScratch,
) !void {
    const s_stride: u32 = (kv_len + 15) & ~@as(u32, 15);
    const slot_keys: u32 = if (single_slot) max_ctx else max_ctx / 4;
    const da = nc.kernels.DsaArgs{
        .rows = m_rows,
        .slot_keys = slot_keys,
        .topk = topk,
        .use_sparse = 1,
        .splits = 1,
        .qkv_stride = 4736,
        .has_ix = 1,
        .scores_stride = s_stride,
        .n_heads = if (ih == 8) 32 else 16,
        .ix_heads = ih,
        .ix_w_scale = w_scale,
    };

    const n_sc: usize = @as(usize, m_rows) * s_stride;
    const n_tk: usize = @as(usize, m_rows) * topk;
    @memset(scores_ref.slice(u32, n_sc), 0);
    @memset(scores_got.slice(u32, n_sc), 0);
    @memset(topk_ref.slice(u32, n_tk), 0);
    @memset(topk_got.slice(u32, n_tk), 0);

    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        k.dsaIxScoresScalar(enc, .{ .buf = q_ix }, .{ .buf = w_ix }, .{ .buf = ix_bf16 }, .{ .buf = mrows }, .{ .buf = scores_ref }, kv_len, da);
        k.dsaIxTopkSingle(enc, .{ .buf = scores_ref }, .{ .buf = mrows }, .{ .buf = topk_ref }, da);
        enc.end();
        try bench.runCmd(cb);
    }
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        k.dsaIxScores(enc, .{ .buf = q_ix }, .{ .buf = w_ix }, .{ .buf = ix_bf16 }, .{ .buf = mrows }, .{ .buf = scores_got }, kv_len, single_slot, false, da);
        enc.barrier();
        k.dsaIxTopk(enc, .{ .buf = scores_got }, .{ .buf = mrows }, .{ .buf = topk_got }, kv_len, ts, da);
        enc.end();
        try bench.runCmd(cb);
    }

    const mr_s = mrows.slice(nc.kernels.DsaRow, m_rows);
    const sr_u32 = scores_ref.slice(u32, n_sc);
    const sg_u32 = scores_got.slice(u32, n_sc);
    var score_mm: usize = 0;
    for (0..m_rows) |r| {
        const c_end: usize = mr_s[r].pos + 1;
        const off = r * s_stride;
        for (0..c_end) |j| if (sr_u32[off + j] != sg_u32[off + j]) {
            score_mm += 1;
        };
    }
    var topk_mm: usize = 0;
    for (topk_ref.slice(u32, n_tk), topk_got.slice(u32, n_tk)) |rv, gv| if (rv != gv) {
        topk_mm += 1;
    };

    const reps: usize = if (kv_len >= 1000000) 3 else if (kv_len >= 200000) 4 else 6;
    const t_r0 = bench.nowNs(io);
    for (0..reps) |_| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        k.dsaIxScoresScalar(enc, .{ .buf = q_ix }, .{ .buf = w_ix }, .{ .buf = ix_bf16 }, .{ .buf = mrows }, .{ .buf = scores_ref }, kv_len, da);
        k.dsaIxTopkSingle(enc, .{ .buf = scores_ref }, .{ .buf = mrows }, .{ .buf = topk_ref }, da);
        enc.end();
        try bench.runCmd(cb);
    }
    const ref_ms = @as(f64, @floatFromInt(bench.nowNs(io) - t_r0)) / 1e6 / @as(f64, @floatFromInt(reps));

    const t_f0 = bench.nowNs(io);
    for (0..reps) |_| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        k.dsaIxScores(enc, .{ .buf = q_ix }, .{ .buf = w_ix }, .{ .buf = ix_bf16 }, .{ .buf = mrows }, .{ .buf = scores_got }, kv_len, single_slot, false, da);
        enc.barrier();
        k.dsaIxTopk(enc, .{ .buf = scores_got }, .{ .buf = mrows }, .{ .buf = topk_got }, kv_len, ts, da);
        enc.end();
        try bench.runCmd(cb);
    }
    const fast_ms = @as(f64, @floatFromInt(bench.nowNs(io) - t_f0)) / 1e6 / @as(f64, @floatFromInt(reps));
    std.debug.print("long [bf16 ih={d} {s}] kv={d:7} M={d:2}: score_mm={d} topk_mm={d} | base={d:.3}ms fast={d:.3}ms ({d:.2}x)\n", .{
        ih, kind, kv_len, m_rows, score_mm, topk_mm, ref_ms, fast_ms, ref_ms / @max(fast_ms, 1e-6),
    });
    if (score_mm != 0 or topk_mm != 0) return error.LongDsaMismatch;
}

/// Real-checkpoint long-context verification parity (> 32,768 keys): proves M=1..16 linear & tree parity with M=1.
pub fn runModelLongParity(
    gpa: std.mem.Allocator,
    model: *const nc.weights.Model,
    k: *const nc.kernels.Kernels,
    state: *nc.state.State,
    sc: *nc.round.Scratch,
    queue: mtl.Queue,
    prefix_len: u32,
) !void {
    const maximum: u32 = 16;
    const hidden: usize = model.c.hidden;
    const vocab: usize = model.c.vocab;
    const ptoks = try gpa.alloc(u32, prefix_len);
    defer gpa.free(ptoks);
    const seed_toks = [_]u32{ 1, 3, 19089, 1263, 19553, 2663, 1376, 9953, 131187, 10329, 1046, 4, 2599, 9056, 1398, 10188 };
    for (ptoks, 0..) |*t, idx| t.* = seed_toks[(idx * 7 + (idx >> 4)) % seed_toks.len];

    // Prefill the long prefix once, then snapshot so every verify width starts from identical long-context state.
    state.reset(0);
    var pos: u32 = 0;
    while (pos < prefix_len) {
        const chunk = @min(sc.rows_max, prefix_len - pos);
        try sc.load(state, &.{.{ .slot = 0, .rows = chunk, .commit = true }}, ptoks[pos .. pos + chunk]);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = if (pos + chunk == prefix_len) 1 else 0 });
        enc.end();
        try bench.runCmd(cb);
        state.advance(0, chunk, true, chunk);
        pos += chunk;
    }
    const h_last = sc.h_final.slice(u8, @as(usize, sc.rows) * hidden * 2)[@as(usize, sc.rows - 1) * hidden * 2 ..][0 .. hidden * 2];
    const snap = try nc.snapshot.save(gpa, state, 0, prefix_len, h_last, sc.logits.slice(f32, vocab), sc.tokens.slice(u32, 1)[0]);
    defer snap.deinit(gpa);

    const ref_h = try gpa.alloc(u16, maximum * hidden);
    defer gpa.free(ref_h);
    const ref_l = try gpa.alloc(f32, maximum * vocab);
    defer gpa.free(ref_l);
    var ref_t: [maximum]u32 = undefined;
    var input: [maximum]u32 = undefined;
    var parents: [maximum]i32 = undefined;
    const h_tmp = try gpa.alloc(u8, hidden * 2);
    defer gpa.free(h_tmp);
    const l_tmp = try gpa.alloc(f32, vocab);
    defer gpa.free(l_tmp);

    // 1. Baseline serial M=1 rollout using scalar nc_dsa_ix_scores + single-TG nc_dsa_ix_topk.
    sc.force_scalar_dsa = true;
    defer sc.force_scalar_dsa = false;
    try nc.snapshot.restore(state, 0, snap, h_tmp, l_tmp);
    var cur_tok = snap.last_argmax;
    for (0..maximum) |r| {
        input[r] = cur_tok;
        parents[r] = @as(i32, @intCast(r)) - 1;
        try sc.load(state, &.{.{ .slot = 0, .rows = 1, .commit = true }}, input[r..][0..1]);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 1 });
        enc.end();
        try bench.runCmd(cb);
        state.advance(0, 1, true, 1);
        @memcpy(ref_h[r * hidden ..][0..hidden], sc.h_final.slice(u16, hidden));
        @memcpy(ref_l[r * vocab ..][0..vocab], sc.logits.slice(f32, vocab));
        ref_t[r] = sc.tokens.slice(u32, 1)[0];
        cur_tok = ref_t[r];
    }

    // 2. Candidate serial M=1 rollout (nc_dsa_ix_scores_m1 + parallel top-k) must match baseline bit-for-bit.
    sc.force_scalar_dsa = false;
    try nc.snapshot.restore(state, 0, snap, h_tmp, l_tmp);
    for (0..maximum) |r| {
        try sc.load(state, &.{.{ .slot = 0, .rows = 1, .commit = true }}, input[r..][0..1]);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = 1 });
        enc.end();
        try bench.runCmd(cb);
        state.advance(0, 1, true, 1);
        if (!std.mem.eql(u16, ref_h[r * hidden ..][0..hidden], sc.h_final.slice(u16, hidden)) or
            !std.mem.eql(u8, std.mem.sliceAsBytes(ref_l[r * vocab ..][0..vocab]), std.mem.sliceAsBytes(sc.logits.slice(f32, vocab))) or
            ref_t[r] != sc.tokens.slice(u32, 1)[0])
        {
            std.debug.print("long-context M=1 baseline vs fast mismatch at prefix={d} step={d}\n", .{ prefix_len, r });
            return error.LongContextParityMismatch;
        }
    }

    // 3. Candidate linear verify M=1,2,4,8,12,16 must match baseline serial M=1 hidden states, logits, and tokens.
    for ([_]u32{ 1, 2, 4, 8, 12, 16 }) |width| {
        try nc.snapshot.restore(state, 0, snap, h_tmp, l_tmp);
        try sc.load(state, &.{.{ .slot = 0, .rows = width, .commit = false }}, input[0..width]);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = width });
        enc.end();
        try bench.runCmd(cb);
        const n: usize = width;
        if (!std.mem.eql(u16, ref_h[0 .. n * hidden], sc.h_final.slice(u16, n * hidden)) or
            !std.mem.eql(u8, std.mem.sliceAsBytes(ref_l[0 .. n * vocab]), std.mem.sliceAsBytes(sc.logits.slice(f32, n * vocab))) or
            !std.mem.eql(u32, ref_t[0..n], sc.tokens.slice(u32, n)))
        {
            std.debug.print("long-context linear parity mismatch at prefix={d} width={d}\n", .{ prefix_len, width });
            return error.LongContextParityMismatch;
        }
    }

    // 4. Baseline tree(16) (scalar scores + single-TG top-k) vs candidate tree(1,2,4,8,12,16) bit-for-bit!
    sc.force_scalar_dsa = true;
    try nc.snapshot.restore(state, 0, snap, h_tmp, l_tmp);
    try sc.loadTree(state, 0, input[0..maximum], parents[0..maximum]);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = maximum });
        enc.end();
        try bench.runCmd(cb);
    }
    @memcpy(ref_h, sc.h_final.slice(u16, maximum * hidden));
    @memcpy(ref_l, sc.logits.slice(f32, maximum * vocab));
    @memcpy(ref_t[0..maximum], sc.tokens.slice(u32, maximum));
    sc.force_scalar_dsa = false;
    for ([_]u32{ 1, 2, 4, 8, 12, 16 }) |width| {
        try nc.snapshot.restore(state, 0, snap, h_tmp, l_tmp);
        try sc.loadTree(state, 0, input[0..width], parents[0..width]);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        nc.forward.encodeTarget(model, k, state, sc, enc, .{ .logits_rows = width });
        enc.end();
        try bench.runCmd(cb);
        const n: usize = width;
        if (!std.mem.eql(u16, ref_h[0 .. n * hidden], sc.h_final.slice(u16, n * hidden)) or
            !std.mem.eql(u8, std.mem.sliceAsBytes(ref_l[0 .. n * vocab]), std.mem.sliceAsBytes(sc.logits.slice(f32, n * vocab))) or
            !std.mem.eql(u32, ref_t[0..n], sc.tokens.slice(u32, n)))
        {
            std.debug.print("long-context tree parity mismatch at prefix={d} width={d}\n", .{ prefix_len, width });
            return error.LongContextParityMismatch;
        }
    }
    std.debug.print("long-context model parity (prefix={d}): scalar+singleTG baseline vs fast M=1 rollout, linear M=1..16, and tree M=1..16 100% bit-identical!\n", .{prefix_len});
}
