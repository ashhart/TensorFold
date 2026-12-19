//! Persistent GPU workspace and shared sampling/dispatch helpers for EXL3 Metal g-scale search.
const std = @import("std");
const mtl = @import("metal");
const params = @import("params.zig");
const metal_pipelines = @import("metal_pipelines.zig");
const md = @import("metal_dispatch.zig");

/// Persistent reusable Metal buffers eliminating per-layer allocations during g-scale search and probing.
pub const Workspace = struct {
    in_buf: ?mtl.Buffer = null,
    out_buf: ?mtl.Buffer = null,
    trel_buf: ?mtl.Buffer = null,
    orig_buf: ?mtl.Buffer = null,
    tile_w_buf: ?mtl.Buffer = null,
    inv_g_buf: ?mtl.Buffer = null,
    mse_buf: ?mtl.Buffer = null,
    rw_samp_buf: ?mtl.Buffer = null,
    sg_scratch_buf: ?mtl.Buffer = null,

    pub fn deinit(self: *Workspace) void {
        const bufs = [_]?mtl.Buffer{
            self.in_buf,   self.out_buf,     self.trel_buf,
            self.orig_buf, self.tile_w_buf,  self.inv_g_buf,
            self.mse_buf,  self.rw_samp_buf, self.sg_scratch_buf,
        };
        for (bufs) |opt| if (opt) |b| b.deinit();
        self.* = .{};
    }

    fn ensureBuf(device: mtl.Device, slot: *?mtl.Buffer, bytes: usize, opts: usize) !mtl.Buffer {
        const alloc_bytes = @max(bytes, 256);
        if (slot.*) |b| if (b.length() >= alloc_bytes) return b;
        if (slot.*) |b| b.deinit();
        slot.* = null;
        const b = try device.buffer(alloc_bytes, opts);
        slot.* = b;
        return b;
    }

    pub fn ensure(
        self: *Workspace,
        device: mtl.Device,
        f32_elems: usize,
        strip_elems: usize,
        trel_words: usize,
        m_tot: usize,
        cand_groups: usize,
        max_cands: usize,
    ) !void {
        _ = try ensureBuf(device, &self.in_buf, f32_elems * @sizeOf(f32), mtl.ResourceOptions.shared);
        _ = try ensureBuf(device, &self.out_buf, f32_elems * @sizeOf(f32), mtl.ResourceOptions.shared);
        _ = try ensureBuf(device, &self.trel_buf, trel_words * @sizeOf(i16), mtl.ResourceOptions.private);
        _ = try ensureBuf(device, &self.orig_buf, strip_elems * @sizeOf(f32), mtl.ResourceOptions.shared);
        _ = try ensureBuf(device, &self.tile_w_buf, m_tot * @sizeOf(f32), mtl.ResourceOptions.shared);
        _ = try ensureBuf(device, &self.inv_g_buf, cand_groups * @sizeOf(f32), mtl.ResourceOptions.shared);
        _ = try ensureBuf(device, &self.mse_buf, cand_groups * @sizeOf(f32), mtl.ResourceOptions.shared);
        _ = try ensureBuf(device, &self.rw_samp_buf, max_cands * params.tile_dim * @sizeOf(f32), mtl.ResourceOptions.shared);
    }

    pub fn ensureSgScratch(self: *Workspace, device: mtl.Device, tiles: usize) !mtl.Buffer {
        return ensureBuf(device, &self.sg_scratch_buf, tiles * 64 * @sizeOf(f32), mtl.ResourceOptions.private);
    }
};

fn ldlqDriftTable(w: params.Width) f32 {
    return switch (w.halves) {
        2 => 1.08,
        3 => 1.035,
        4 => 1.018,
        5 => 1.009,
        6 => 1.004,
        else => 1.0,
    };
}

pub fn resolveDrift(ldlq_active: bool, drift_opt: f32, width: params.Width) f32 {
    if (!ldlq_active) return 1.0;
    if (std.math.isFinite(drift_opt) and drift_opt > 0.0) return drift_opt;
    return ldlqDriftTable(width);
}

pub fn tileWeight(row_diag: ?[]const f32, tk: usize) f32 {
    const rd = row_diag orelse return 1.0;
    var sum: f64 = 0.0;
    const r0 = tk * params.tile_dim;
    for (0..params.tile_dim) |dr| sum += rd[r0 + dr];
    return @floatCast(@max(sum / @as(f64, params.tile_dim), 1.0e-6));
}

/// Parabolic quadratic interpolation around the fine-grid winner (clamped strictly inside winning bracket).
pub fn refineQuadratic(gs: []const f32, mses: []const f32) f32 {
    var best_i: usize = 0;
    var best_m: f64 = std.math.inf(f64);
    for (mses, 0..) |m, i| {
        const mf: f64 = m;
        if (std.math.isFinite(mf) and mf < best_m) {
            best_m = mf;
            best_i = i;
        }
    }
    var best_g: f32 = gs[best_i];
    if (best_i > 0 and best_i + 1 < gs.len) {
        const g_l: f64 = gs[best_i - 1];
        const g_0: f64 = gs[best_i];
        const g_r: f64 = gs[best_i + 1];
        const dl = g_0 - g_l;
        const dr = g_r - g_0;
        if (dl > 1.0e-4 and dr > 1.0e-4 and @abs(dl - dr) < 1.0e-3) {
            const y_l: f64 = mses[best_i - 1];
            const y_0: f64 = mses[best_i];
            const y_r: f64 = mses[best_i + 1];
            const denom = y_l - 2.0 * y_0 + y_r;
            if (std.math.isFinite(denom) and denom > 1.0e-18) {
                const delta = 0.5 * (y_l - y_r) / denom;
                if (std.math.isFinite(delta) and @abs(delta) <= 0.5) {
                    best_g = @floatCast(std.math.clamp(g_0 + delta * dl, g_l, g_r));
                }
            }
        }
    }
    return best_g;
}

pub fn fillRowWeightProfile(dst_buf: mtl.Buffer, prof_sum: [16]f64, w_tot: f64, n_cands: usize) void {
    var prof: [16]f32 = @splat(1.0);
    if (w_tot > 1.0e-12) {
        for (0..16) |dr| {
            const v = prof_sum[dr] / w_tot;
            prof[dr] = if (std.math.isFinite(v)) @floatCast(std.math.clamp(v, 0.25, 4.0)) else 1.0;
        }
    }
    const dst = dst_buf.slice(f32, n_cands * 16);
    for (0..n_cands) |ci| @memcpy(dst[ci * 16 ..][0..16], &prof);
}

fn computeMaxDispatchTiles(
    pred_buf: mtl.Buffer,
    cost_a_buf: ?mtl.Buffer,
    q_stride: usize,
    opts: params.Options,
) usize {
    const raw_q_bytes = q_stride >> @intCast(md.predPackShift(opts.width));
    const q_stride_bytes: usize = if (opts.fast_sram and opts.width.halves >= 4 and opts.width.halves <= 10) @max(raw_q_bytes, 2048) else raw_q_bytes;
    const pred_cap = pred_buf.length() / (256 * @max(q_stride_bytes, 1));
    var cap = pred_cap;
    if (!opts.fast_sram and !md.hasSramExact(opts.width.halves)) {
        if (cost_a_buf) |ca| {
            const cost_cap = ca.length() / (params.num_states * md.costElemBytes(opts.width));
            cap = @min(cap, cost_cap);
        }
    }
    return @max(@as(usize, 1), cap);
}

/// Runs all `n_cands * m_tot` candidate tiles (chunked to buffer capacity) + GPU `gsearch_mse` in ONE command buffer.
pub fn runFusedCandidatesAndMse(
    ws: *Workspace,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: *const metal_pipelines.Pipelines,
    lut_buf: mtl.Buffer,
    cost_a_buf: ?mtl.Buffer,
    cost_b_buf: ?mtl.Buffer,
    pred_buf: mtl.Buffer,
    rw_buf_opt: ?mtl.Buffer,
    n_cands: usize,
    n_groups: usize,
    m_per_g: usize,
    n_samp: usize,
    q_stride: usize,
    opts: params.Options,
    wide_gpu: bool,
) !bool {
    const m_tot = n_groups * m_per_g;
    const total_tiles = n_cands * m_tot;
    const max_disp = @min(total_tiles, computeMaxDispatchTiles(pred_buf, cost_a_buf, q_stride, opts));
    const sg_buf_opt: ?mtl.Buffer = if (md.needsSgScratch(opts.width.halves, opts.fast_sram))
        try ws.ensureSgScratch(device, max_disp)
    else
        null;

    const cb_id = md.codebookId(opts.codebook);
    const pshift = md.predPackShift(opts.width);
    const cmd = queue.commandBuffer();
    const enc = cmd.compute(.serial);
    var t0: usize = 0;
    while (t0 < total_tiles) {
        const cnt = @min(max_disp, total_tiles - t0);
        md.dispatchViterbi(pipes, lut_buf, cost_a_buf, cost_b_buf, pred_buf, sg_buf_opt, rw_buf_opt, enc, ws.in_buf.?, ws.out_buf.?, ws.trel_buf.?, .{
            .n = @intCast(n_samp),
            .strip_row = 0xFFFF_FFFF,
            .hat_row = 0,
            .tile_n_start = 0,
            .batch_tiles = @intCast(cnt),
            .halves = opts.width.halves,
            .q_stride = @intCast(q_stride),
            .trellis_base = @intCast(t0),
            .write_deq = 1,
            .codebook = cb_id,
            .pred_pack_shift = pshift,
        }, opts.fast_sram, wide_gpu);
        t0 += cnt;
    }
    md.encodeGsearchMseAt(
        pipes,
        enc,
        .{ .buf = ws.orig_buf.? },
        .{ .buf = ws.out_buf.? },
        .{ .buf = ws.tile_w_buf.? },
        .{ .buf = ws.inv_g_buf.? },
        .{ .buf = ws.mse_buf.? },
        n_cands,
        n_groups,
        m_per_g,
        n_samp,
    );
    enc.end();
    cmd.commit();
    cmd.wait();
    return cmd.failure() == null;
}
