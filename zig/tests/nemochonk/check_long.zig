//! Synthetic 1M-context DSA parity & latency check (NAX scores + 80-part parallel top-k, BF16 & INT8 ix_cache).
const std = @import("std");
const mtl = @import("metal");
const nc = @import("nemochonk");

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

fn runCmd(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("GPU FAILURE: {s}\n", .{msg});
        return error.GpuFailed;
    }
}

fn nowNs(io: std.Io) i128 {
    return std.Io.Clock.awake.now(io).nanoseconds;
}

fn nextRng(st: *u32) u32 {
    st.* = st.* *% 1664525 +% 1013904223;
    return st.*;
}

fn checkKvIxWriteQ8(device: mtl.Device, queue: mtl.Queue, k: *const nc.kernels.Kernels) !void {
    const rows: u32 = 16;
    const n_heads: u32 = 16;
    const q_dim: u32 = n_heads * 256;
    const stride: u32 = q_dim + 512 + ix_dim;
    const shared = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

    const qkv = try device.buffer(@as(usize, rows) * stride * 2, shared);
    defer qkv.deinit();
    const kv = try device.buffer(@as(usize, rows) * 512 * 2, shared);
    defer kv.deinit();
    const ln_w = try device.buffer(ix_dim * 2, shared);
    defer ln_w.deinit();
    const ln_b = try device.buffer(ix_dim * 2, shared);
    defer ln_b.deinit();
    const ix_q8 = try device.buffer(@as(usize, rows) * ix_dim, shared);
    defer ix_q8.deinit();
    const ix_sc = try device.buffer(@as(usize, rows) * 4, shared);
    defer ix_sc.deinit();
    const mrows = try device.buffer(@as(usize, rows) * @sizeOf(nc.kernels.DsaRow), shared);
    defer mrows.deinit();

    var rng: u32 = 0x51A7_900D;
    const qkv_s = qkv.slice(u16, @as(usize, rows) * stride);
    for (0..rows) |r| {
        const base = r * stride + q_dim + 512;
        for (0..ix_dim) |d| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(nextRng(&rng) >> 24)) - 128)) / 64.0;
            qkv_s[base + d] = f32ToBf16(v);
        }
    }
    const lw_s = ln_w.slice(u16, ix_dim);
    const lb_s = ln_b.slice(u16, ix_dim);
    for (0..ix_dim) |d| {
        lw_s[d] = f32ToBf16(0.75 + @as(f32, @floatFromInt(d % 16)) / 32.0);
        lb_s[d] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(d % 9)) - 4)) / 16.0);
    }
    const mr_s = mrows.slice(nc.kernels.DsaRow, rows);
    for (0..rows) |r| mr_s[r] = .{ .slot = 0, .pos = @intCast(r) };

    const da = nc.kernels.DsaArgs{
        .rows = rows,
        .slot_keys = rows,
        .topk = topk,
        .use_sparse = 0,
        .splits = 1,
        .qkv_stride = stride,
        .has_ix = 1,
        .n_heads = n_heads,
        .ix_heads = 4,
    };
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        k.dsaKvIxWrite(enc, .{ .buf = qkv }, .{ .buf = kv }, .{ .buf = ln_w }, .{ .buf = ln_b }, .{ .buf = ix_q8 }, .{ .buf = ix_sc }, .{ .buf = mrows }, da);
        enc.end();
        try runCmd(cb);
    }

    const got_q = ix_q8.slice(i8, @as(usize, rows) * ix_dim);
    const got_s = ix_sc.slice(f32, rows);
    var max_err: f32 = 0;
    for (0..rows) |r| {
        var mean: f32 = 0;
        var xs: [ix_dim]f32 = undefined;
        for (0..ix_dim) |d| {
            xs[d] = bf16ToF32(qkv_s[r * stride + q_dim + 512 + d]);
            mean += xs[d];
        }
        mean /= 128.0;
        var vari: f32 = 0;
        for (0..ix_dim) |d| {
            const df = xs[d] - mean;
            vari += df * df;
        }
        vari /= 128.0;
        const rstd = 1.0 / @sqrt(vari + 1e-6);
        var am: f32 = 0;
        var ys: [ix_dim]f32 = undefined;
        for (0..ix_dim) |d| {
            ys[d] = (xs[d] - mean) * rstd * bf16ToF32(lw_s[d]) + bf16ToF32(lb_s[d]);
            am = @max(am, @abs(ys[d]));
        }
        const sc_ref = if (am > 0) am / 127.0 else 0.0;
        if (@abs(got_s[r] - sc_ref) > 1e-5) return error.LongQ8QuantMismatch;
        for (0..ix_dim) |d| {
            const deq = @as(f32, @floatFromInt(got_q[r * ix_dim + d])) * got_s[r];
            max_err = @max(max_err, @abs(deq - ys[d]));
        }
    }
    std.debug.print("long [kv_ix_write_q8] rows={d}: exact=true max_deq_err={d:.5}\n", .{ rows, max_err });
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

    std.debug.print("\n=== 1M-Context DSA NAX Scores & 80-Part Parallel Top-K Check ===\n", .{});
    std.debug.print("  pipelines: nax64={} nax16={} nax8={} q8_nax16={} q8_i8_16={} q8_i8_8={}\n", .{
        k.dsa_ix_scores_nax != null,
        k.dsa_long.ix_scores_nax16 != null,
        k.dsa_long.ix_scores_nax8 != null,
        k.dsa_long.ix_scores_nax_q8_16 != null,
        k.dsa_long.ix_scores_nax_q8_i8_16 != null,
        k.dsa_long.ix_scores_nax_q8_i8_8 != null,
    });

    try checkKvIxWriteQ8(device, queue, k);

    const q_ix = try device.buffer(@as(usize, max_rows) * max_ix_heads * ix_dim * 2, shared);
    defer q_ix.deinit();
    const w_ix = try device.buffer(@as(usize, max_rows) * max_ix_heads * 2, shared);
    defer w_ix.deinit();
    const ix_bf16 = try device.buffer(@as(usize, max_ctx) * ix_dim * 2, shared);
    defer ix_bf16.deinit();
    const ix_q8 = try device.buffer(@as(usize, max_ctx) * ix_dim, priv);
    defer ix_q8.deinit();
    const ix_scale = try device.buffer(@as(usize, max_ctx) * 4, priv);
    defer ix_scale.deinit();
    const scores = try device.buffer(@as(usize, 16) * max_ctx * 4, priv);
    defer scores.deinit();
    const mrows = try device.buffer(@as(usize, max_rows) * @sizeOf(nc.kernels.DsaRow), shared);
    defer mrows.deinit();
    const topk_ref = try device.buffer(@as(usize, max_rows) * topk * 4, shared);
    defer topk_ref.deinit();
    const topk_got = try device.buffer(@as(usize, max_rows) * topk * 4, shared);
    defer topk_got.deinit();
    const dsa_hist = try device.buffer(@as(usize, max_rows) * 256 * 4, priv);
    defer dsa_hist.deinit();
    const dsa_state = try device.buffer(@as(usize, max_rows) * 2 * 4, priv);
    defer dsa_state.deinit();
    const dsa_blk_cnt = try device.buffer(@as(usize, max_rows) * 80 * 8, priv);
    defer dsa_blk_cnt.deinit();

    const bufs = [_]mtl.Buffer{ q_ix, w_ix, ix_bf16, ix_q8, ix_scale, scores, mrows, topk_ref, topk_got, dsa_hist, dsa_state, dsa_blk_cnt };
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

    var lut_q: [65]u16 = undefined;
    for (0..65) |idx| lut_q[idx] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(idx)) - 32)) / 32.0);
    var lut_k: [97]u16 = undefined;
    for (0..97) |idx| lut_k[idx] = f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(idx)) - 48)) / 32.0);

    var rng: u32 = 0x1234_5678;
    const qs = q_ix.slice(u16, @as(usize, max_rows) * max_ix_heads * ix_dim);
    for (qs) |*dst| dst.* = lut_q[nextRng(&rng) % 65];
    const ws = w_ix.slice(u16, @as(usize, max_rows) * max_ix_heads);
    for (ws, 0..) |*dst, i| dst.* = f32ToBf16(0.5 + @as(f32, @floatFromInt((i * 7 + 3) % 17)) / 16.0);

    const ks = ix_bf16.slice(u16, @as(usize, max_ctx) * ix_dim);
    for (0..max_ctx) |j| {
        const amp: u32 = 16 + @as(u32, @intCast(j % 33));
        const span: u32 = 2 * amp + 1;
        const base_off: u32 = 48 - amp;
        const row_off = j * ix_dim;
        for (0..ix_dim) |d| ks[row_off + d] = lut_k[base_off + (nextRng(&rng) % span)];
    }

    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        k.dsaIkQuant(enc, .{ .buf = ix_bf16 }, .{ .buf = ix_q8 }, .{ .buf = ix_scale }, max_ctx);
        enc.end();
        try runCmd(cb);
    }

    const ts = nc.kernels.DsaTopkScratch{
        .hist = .{ .buf = dsa_hist },
        .state = .{ .buf = dsa_state },
        .blk_cnt = .{ .buf = dsa_blk_cnt },
    };
    const mr_s = mrows.slice(nc.kernels.DsaRow, max_rows);

    for ([_]bool{ false, true }) |use_q8| {
        const mode_tag: []const u8 = if (use_q8) "int8" else "bf16";
        const ix_ref: nc.kernels.Ref = .{ .buf = if (use_q8) ix_q8 else ix_bf16 };
        const sc_ref: ?nc.kernels.Ref = if (use_q8) .{ .buf = ix_scale } else null;

        for ([_]u32{ 4, 8 }) |ih| {
            const w_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ix_dim * ih)));
            for ([_]u32{ 16384, 262144, 1048576 }) |kv_len| {
                const ms: []const u32 = if (kv_len == 16384) &.{ 1, 4, 8, 16, 64 } else &.{ 1, 4, 8, 16 };
                for (ms) |m_rows| {
                    for (0..m_rows) |r| mr_s[r] = .{ .slot = 0, .pos = kv_len - m_rows + @as(u32, @intCast(r)) };
                    try runOneCase(gpa, io, queue, k, mode_tag, ih, w_scale, kv_len, m_rows, false, q_ix, w_ix, ix_ref, sc_ref, mrows, scores, topk_ref, topk_got, ts);
                }
            }
            for (0..16) |r| mr_s[r] = .{ .slot = 0, .pos = 16383 };
            try runOneCase(gpa, io, queue, k, mode_tag, ih, w_scale, 16384, 16, true, q_ix, w_ix, ix_ref, sc_ref, mrows, scores, topk_ref, topk_got, ts);
        }
    }
}

fn runOneCase(
    _: std.mem.Allocator,
    io: std.Io,
    queue: mtl.Queue,
    k: *const nc.kernels.Kernels,
    mode_tag: []const u8,
    ih: u32,
    w_scale: f32,
    kv_len: u32,
    m_rows: u32,
    is_tree: bool,
    q_ix: mtl.Buffer,
    w_ix: mtl.Buffer,
    ix_ref: nc.kernels.Ref,
    sc_ref: ?nc.kernels.Ref,
    mrows: mtl.Buffer,
    scores: mtl.Buffer,
    topk_ref: mtl.Buffer,
    topk_got: mtl.Buffer,
    ts: nc.kernels.DsaTopkScratch,
) !void {
    const s_stride: u32 = (kv_len + 15) & ~@as(u32, 15);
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

    const n_tot: usize = @as(usize, m_rows) * topk;
    @memset(topk_ref.slice(u32, n_tot), 0);
    @memset(topk_got.slice(u32, n_tot), 0);

    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        k.dsaIxScoresScalar(enc, .{ .buf = q_ix }, .{ .buf = w_ix }, ix_ref, sc_ref, .{ .buf = mrows }, .{ .buf = scores }, kv_len, da);
        k.dsaIxTopkSingle(enc, .{ .buf = scores }, .{ .buf = mrows }, .{ .buf = topk_ref }, da);
        enc.end();
        try runCmd(cb);
    }
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        k.dsaIxScores(enc, .{ .buf = q_ix }, .{ .buf = w_ix }, ix_ref, sc_ref, .{ .buf = mrows }, .{ .buf = scores }, kv_len, true, da);
        enc.barrier();
        k.dsaIxTopk(enc, .{ .buf = scores }, .{ .buf = mrows }, .{ .buf = topk_got }, kv_len, ts, da);
        enc.end();
        try runCmd(cb);
    }

    const r_slice = topk_ref.slice(u32, n_tot);
    const g_slice = topk_got.slice(u32, n_tot);
    var mm: usize = 0;
    for (r_slice, g_slice) |rv, gv| if (rv != gv) {
        mm += 1;
    };

    const reps: usize = if (kv_len >= 1000000) 3 else if (kv_len >= 200000) 5 else 8;
    const t_r0 = nowNs(io);
    for (0..reps) |_| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.serial);
        k.dsaIxScoresScalar(enc, .{ .buf = q_ix }, .{ .buf = w_ix }, ix_ref, sc_ref, .{ .buf = mrows }, .{ .buf = scores }, kv_len, da);
        k.dsaIxTopkSingle(enc, .{ .buf = scores }, .{ .buf = mrows }, .{ .buf = topk_ref }, da);
        enc.end();
        try runCmd(cb);
    }
    const ref_ms = @as(f64, @floatFromInt(nowNs(io) - t_r0)) / 1e6 / @as(f64, @floatFromInt(reps));

    const t_f0 = nowNs(io);
    for (0..reps) |_| {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        k.dsaIxScores(enc, .{ .buf = q_ix }, .{ .buf = w_ix }, ix_ref, sc_ref, .{ .buf = mrows }, .{ .buf = scores }, kv_len, true, da);
        enc.barrier();
        k.dsaIxTopk(enc, .{ .buf = scores }, .{ .buf = mrows }, .{ .buf = topk_got }, kv_len, ts, da);
        enc.end();
        try runCmd(cb);
    }
    const fast_ms = @as(f64, @floatFromInt(nowNs(io) - t_f0)) / 1e6 / @as(f64, @floatFromInt(reps));
    const kind: []const u8 = if (is_tree) "tree" else "seq ";
    std.debug.print("long [{s} ih={d} {s}] kv={d:7} M={d:2}: exact={} mm={d} | scalar={d:.3}ms nax+par={d:.3}ms speedup={d:.2}x\n", .{
        mode_tag, ih, kind, kv_len, m_rows, mm == 0, mm, ref_ms, fast_ms, ref_ms / @max(fast_ms, 1e-6),
    });
    if (mm != 0) return error.LongDsaMismatch;
}
