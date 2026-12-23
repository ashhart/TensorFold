//! Persistent CUDA workspace for global/per-128-col-group Hessian-weighted g-scale search and distortion probing.
const std = @import("std");
const cuda = @import("cuda");
const params = @import("params.zig");
const cuda_pipelines = @import("cuda_pipelines.zig");
const cd = @import("cuda_dispatch.zig");

const DevPtr = cuda.abi.DevicePtr;

/// Reusable CUDA device and host buffers eliminating per-layer allocations during g-search and probing.
pub const Workspace = struct {
    in_dev: ?cuda.DeviceBuffer = null,
    out_dev: ?cuda.DeviceBuffer = null,
    trel_dev: ?cuda.DeviceBuffer = null,
    in_host: []f32 = &.{},
    out_host: []f32 = &.{},

    pub fn deinit(self: *Workspace, gpa: std.mem.Allocator) void {
        if (self.in_dev) |*b| b.free();
        if (self.out_dev) |*b| b.free();
        if (self.trel_dev) |*b| b.free();
        if (self.in_host.len > 0) gpa.free(self.in_host);
        if (self.out_host.len > 0) gpa.free(self.out_host);
        self.* = .{};
    }

    fn ensureDev(d: *const cuda.Driver, slot: *?cuda.DeviceBuffer, bytes: usize) !DevPtr {
        if (slot.*) |b| if (b.len >= bytes) return b.ptr;
        if (slot.*) |*b| b.free();
        slot.* = null;
        const b = try cuda.DeviceBuffer.alloc(d, bytes);
        slot.* = b;
        return b.ptr;
    }

    pub fn ensure(self: *Workspace, d: *const cuda.Driver, gpa: std.mem.Allocator, f32_elems: usize, trel_words: usize) !void {
        _ = try ensureDev(d, &self.in_dev, f32_elems * @sizeOf(f32));
        _ = try ensureDev(d, &self.out_dev, f32_elems * @sizeOf(f32));
        _ = try ensureDev(d, &self.trel_dev, trel_words * @sizeOf(i16));
        if (self.in_host.len < f32_elems) {
            if (self.in_host.len > 0) gpa.free(self.in_host);
            self.in_host = &.{};
            self.in_host = try gpa.alloc(f32, f32_elems);
        }
        if (self.out_host.len < f32_elems) {
            if (self.out_host.len > 0) gpa.free(self.out_host);
            self.out_host = &.{};
            self.out_host = try gpa.alloc(f32, f32_elems);
        }
    }
};

fn ldlqDrift(w: params.Width) f32 {
    return switch (w.halves) {
        2 => 1.08,
        3 => 1.035,
        4 => 1.018,
        5 => 1.009,
        6 => 1.004,
        else => 1.0,
    };
}

fn tileWeight(row_diag: ?[]const f32, tk: usize) f64 {
    const rd = row_diag orelse return 1.0;
    var sum: f64 = 0.0;
    const r0 = tk * params.tile_dim;
    for (0..params.tile_dim) |dr| sum += rd[r0 + dr];
    return @max(sum / @as(f64, params.tile_dim), 1.0e-6);
}

fn refineQuadratic(gs: []const f32, mses: []const f64) f32 {
    var best_i: usize = 0;
    var best_m: f64 = std.math.inf(f64);
    for (mses, 0..) |m, i| {
        if (std.math.isFinite(m) and m < best_m) {
            best_m = m;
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
            const denom = mses[best_i - 1] - 2.0 * mses[best_i] + mses[best_i + 1];
            if (std.math.isFinite(denom) and denom > 1.0e-18) {
                const delta = 0.5 * (mses[best_i - 1] - mses[best_i + 1]) / denom;
                if (std.math.isFinite(delta) and @abs(delta) <= 0.5) {
                    best_g = @floatCast(std.math.clamp(g_0 + delta * dl, g_l, g_r));
                }
            }
        }
    }
    return best_g;
}

/// Fast CUDA global trellis scale search with reusable buffers and optional Hessian-diagonal tile weighting.
pub fn searchOptimalGScale(
    gpa: std.mem.Allocator,
    ws: *Workspace,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    pipes: *const cuda_pipelines.Pipelines,
    lut_ptr: DevPtr,
    pred_ptr: DevPtr,
    w_rot: []const f32,
    row_diag: ?[]const f32,
    k_pad: usize,
    n_pad: usize,
    batch_max: usize,
    opts: params.Options,
    ldlq_active: bool,
) !f32 {
    const tiles_k = k_pad / params.tile_dim;
    const tiles_n = n_pad / params.tile_dim;
    const m = @min(@min(tiles_k * tiles_n, 96), @max(batch_max, 1));
    if (m == 0) return 1.0;
    const n_samp = m * params.tile_dim;
    const strip_elems = params.tile_dim * n_samp;
    const max_cands: usize = 7;

    try ws.ensure(d, gpa, max_cands * strip_elems, max_cands * m * opts.width.tileWords());
    const drift: f32 = if (ldlq_active) ldlqDrift(opts.width) else 1.0;
    var orig_copy: [16 * 96 * 16]f32 = undefined;
    var tile_w: [96]f64 = undefined;
    const k_step = @max(@as(usize, 1), tiles_k / m);
    const n_step = @max(@as(usize, 1), tiles_n / m);
    for (0..m) |ti| {
        const tk = (ti * k_step + ti) % tiles_k;
        const tn = (ti * n_step + ti * 3) % tiles_n;
        tile_w[ti] = tileWeight(row_diag, tk);
        const r0 = tk * params.tile_dim;
        const c0 = tn * params.tile_dim;
        for (0..params.tile_dim) |dr| {
            const src = w_rot[(r0 + dr) * n_pad + c0 ..][0..params.tile_dim];
            const dst = orig_copy[dr * n_samp + ti * params.tile_dim ..][0..params.tile_dim];
            for (dst, src) |*dp, s| dp.* = s * drift;
        }
    }

    const evalGrid = struct {
        fn run(
            w: *Workspace,
            st: cuda.Stream,
            p_ref: *const cuda_pipelines.Pipelines,
            lut: DevPtr,
            pr: DevPtr,
            orig: []const f32,
            tw: []const f64,
            n_s: usize,
            m_t: usize,
            o: params.Options,
            scales: []const f32,
        ) !f32 {
            const se = params.tile_dim * n_s;
            const tot_elems = scales.len * se;
            const in_s = w.in_host[0..tot_elems];
            for (scales, 0..) |g, idx| {
                const dst = in_s[idx * se ..][0..se];
                for (dst, orig) |*dp, v| dp.* = v * g;
            }
            try w.in_dev.?.uploadAsync(0, std.mem.sliceAsBytes(in_s), st.handle);
            for (0..scales.len) |idx| {
                const row_off: u32 = @intCast(idx * params.tile_dim);
                try cd.launchViterbiStrip(p_ref, st, lut, pr, null, w.in_dev.?.ptr, w.out_dev.?.ptr, w.trel_dev.?.ptr, n_s, row_off, row_off, idx * m_t, m_t, o.width, o.codebook, true, o.fast_sram);
            }
            const out_s = w.out_host[0..tot_elems];
            try w.out_dev.?.downloadAsync(0, std.mem.sliceAsBytes(out_s), st.handle);
            try st.synchronize();

            var mses: [7]f64 = @splat(std.math.inf(f64));
            for (scales, 0..) |g, idx| {
                const inv_g: f64 = 1.0 / @as(f64, g);
                const q_s = out_s[idx * se ..][0..se];
                var mse: f64 = 0.0;
                for (0..m_t) |ti| {
                    var t_err: f64 = 0.0;
                    const c0 = ti * params.tile_dim;
                    for (0..params.tile_dim) |dr| {
                        const off = dr * n_s + c0;
                        for (orig[off..][0..params.tile_dim], q_s[off..][0..params.tile_dim]) |ov, qv| {
                            const diff = @as(f64, ov) - @as(f64, qv) * inv_g;
                            t_err += diff * diff;
                        }
                    }
                    mse += tw[ti] * t_err;
                }
                mses[idx] = mse;
            }
            if (scales.len == 5) return refineQuadratic(scales, mses[0..scales.len]);
            var best_g: f32 = scales[0];
            var best_mse: f64 = std.math.inf(f64);
            for (scales, mses[0..scales.len]) |g, mse| {
                if (mse < best_mse) {
                    best_mse = mse;
                    best_g = g;
                }
            }
            return best_g;
        }
    }.run;

    const coarse = [7]f32{ 0.72, 0.84, 0.96, 1.08, 1.20, 1.32, 1.44 };
    const g1 = try evalGrid(ws, stream, pipes, lut_ptr, pred_ptr, orig_copy[0..strip_elems], tile_w[0..m], n_samp, m, opts, &coarse);
    const fine = [5]f32{ @max(0.55, g1 - 0.06), @max(0.55, g1 - 0.03), g1, g1 + 0.03, g1 + 0.06 };
    return evalGrid(ws, stream, pipes, lut_ptr, pred_ptr, orig_copy[0..strip_elems], tile_w[0..m], n_samp, m, opts, &fine);
}

/// Per-128-column-group CUDA trellis scale search minimizing Hessian-weighted MSE independently per group.
pub fn searchOptimalGScalePerGroup(
    gpa: std.mem.Allocator,
    ws: *Workspace,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    pipes: *const cuda_pipelines.Pipelines,
    lut_ptr: DevPtr,
    pred_ptr: DevPtr,
    w_rot: []const f32,
    row_diag: ?[]const f32,
    k_pad: usize,
    n_pad: usize,
    batch_max: usize,
    opts: params.Options,
    ldlq_active: bool,
    out_scales: []f32,
) !void {
    const n_groups = n_pad / params.hadamard_dim;
    std.debug.assert(out_scales.len == n_groups);
    if (n_groups <= 1) {
        out_scales[0] = try searchOptimalGScale(gpa, ws, d, stream, pipes, lut_ptr, pred_ptr, w_rot, row_diag, k_pad, n_pad, batch_max, opts, ldlq_active);
        return;
    }

    const tiles_k = k_pad / params.tile_dim;
    const cap_tiles = @min(@max(batch_max, 64), 512);
    const m_cap = @max(@as(usize, 1), @min(@min(tiles_k * 8, 16), @max(batch_max, 1)));
    const m_per_g = std.math.clamp(cap_tiles / n_groups, @min(@as(usize, 2), m_cap), m_cap);
    const max_groups_per_chunk = @max(@as(usize, 1), @min(n_groups, @max(batch_max, 1) / m_per_g));
    const chunk_m = max_groups_per_chunk * m_per_g;
    const max_cands: usize = 7;

    try ws.ensure(d, gpa, max_cands * params.tile_dim * chunk_m * params.tile_dim, max_cands * chunk_m * opts.width.tileWords());
    const orig_buf = try gpa.alloc(f32, params.tile_dim * chunk_m * params.tile_dim);
    defer gpa.free(orig_buf);
    const tile_w = try gpa.alloc(f64, chunk_m);
    defer gpa.free(tile_w);

    const drift: f32 = if (ldlq_active) ldlqDrift(opts.width) else 1.0;
    const coarse = [7]f32{ 0.72, 0.84, 0.96, 1.08, 1.20, 1.32, 1.44 };
    const fine_off = [5]f32{ -0.06, -0.03, 0.0, 0.03, 0.06 };
    const k_step = @max(@as(usize, 1), tiles_k / m_per_g);

    var g0: usize = 0;
    while (g0 < n_groups) : (g0 += max_groups_per_chunk) {
        const g_cnt = @min(max_groups_per_chunk, n_groups - g0);
        const m_tot = g_cnt * m_per_g;
        const n_samp = m_tot * params.tile_dim;
        const strip_elems = params.tile_dim * n_samp;

        for (0..g_cnt) |gi| {
            const grp = g0 + gi;
            const tn_base = grp * 8;
            for (0..m_per_g) |j| {
                const ti = gi * m_per_g + j;
                const tk = (j * k_step + grp + j) % tiles_k;
                const tn = tn_base + ((j * 3 + grp) & 7);
                tile_w[ti] = tileWeight(row_diag, tk);
                const r0 = tk * params.tile_dim;
                const c0 = tn * params.tile_dim;
                for (0..params.tile_dim) |dr| {
                    const src = w_rot[(r0 + dr) * n_pad + c0 ..][0..params.tile_dim];
                    const dst = orig_buf[dr * n_samp + ti * params.tile_dim ..][0..params.tile_dim];
                    for (dst, src) |*dp, s| dp.* = s * drift;
                }
            }
        }

        // Pass 1: 7 coarse candidates across all g_cnt groups.
        const in_c = ws.in_host[0 .. coarse.len * strip_elems];
        for (coarse, 0..) |g, idx| {
            const dst = in_c[idx * strip_elems ..][0..strip_elems];
            for (dst, orig_buf[0..strip_elems]) |*dp, v| dp.* = v * g;
        }
        try ws.in_dev.?.uploadAsync(0, std.mem.sliceAsBytes(in_c), stream.handle);
        for (0..coarse.len) |idx| {
            const row_off: u32 = @intCast(idx * params.tile_dim);
            try cd.launchViterbiStrip(pipes, stream, lut_ptr, pred_ptr, null, ws.in_dev.?.ptr, ws.out_dev.?.ptr, ws.trel_dev.?.ptr, n_samp, row_off, row_off, idx * m_tot, m_tot, opts.width, opts.codebook, true, opts.fast_sram);
        }
        const out_c = ws.out_host[0 .. coarse.len * strip_elems];
        try ws.out_dev.?.downloadAsync(0, std.mem.sliceAsBytes(out_c), stream.handle);
        try stream.synchronize();

        for (0..g_cnt) |gi| {
            var best_g: f32 = coarse[0];
            var best_mse: f64 = std.math.inf(f64);
            for (coarse, 0..) |g, idx| {
                const inv_g: f64 = 1.0 / @as(f64, g);
                const q_s = out_c[idx * strip_elems ..][0..strip_elems];
                var mse: f64 = 0.0;
                for (0..m_per_g) |j| {
                    const ti = gi * m_per_g + j;
                    var t_err: f64 = 0.0;
                    const c0 = ti * params.tile_dim;
                    for (0..params.tile_dim) |dr| {
                        const off = dr * n_samp + c0;
                        for (orig_buf[off..][0..params.tile_dim], q_s[off..][0..params.tile_dim]) |ov, qv| {
                            const diff = @as(f64, ov) - @as(f64, qv) * inv_g;
                            t_err += diff * diff;
                        }
                    }
                    mse += tile_w[ti] * t_err;
                }
                if (mse < best_mse) {
                    best_mse = mse;
                    best_g = g;
                }
            }
            out_scales[g0 + gi] = best_g;
        }

        // Pass 2: 5 fine candidates centered independently around each group's coarse winner.
        const in_f = ws.in_host[0 .. fine_off.len * strip_elems];
        for (fine_off, 0..) |delta, idx| {
            const dst = in_f[idx * strip_elems ..][0..strip_elems];
            for (0..g_cnt) |gi| {
                const g = @max(@as(f32, 0.55), out_scales[g0 + gi] + delta);
                const col_begin = gi * m_per_g * params.tile_dim;
                const col_len = m_per_g * params.tile_dim;
                for (0..params.tile_dim) |dr| {
                    const off = dr * n_samp + col_begin;
                    for (dst[off..][0..col_len], orig_buf[off..][0..col_len]) |*dp, v| dp.* = v * g;
                }
            }
        }
        try ws.in_dev.?.uploadAsync(0, std.mem.sliceAsBytes(in_f), stream.handle);
        for (0..fine_off.len) |idx| {
            const row_off: u32 = @intCast(idx * params.tile_dim);
            try cd.launchViterbiStrip(pipes, stream, lut_ptr, pred_ptr, null, ws.in_dev.?.ptr, ws.out_dev.?.ptr, ws.trel_dev.?.ptr, n_samp, row_off, row_off, idx * m_tot, m_tot, opts.width, opts.codebook, true, opts.fast_sram);
        }
        const out_f = ws.out_host[0 .. fine_off.len * strip_elems];
        try ws.out_dev.?.downloadAsync(0, std.mem.sliceAsBytes(out_f), stream.handle);
        try stream.synchronize();

        for (0..g_cnt) |gi| {
            const g_center = out_scales[g0 + gi];
            var gs: [5]f32 = undefined;
            var mses: [5]f64 = undefined;
            for (fine_off, 0..) |delta, idx| {
                const g = @max(@as(f32, 0.55), g_center + delta);
                gs[idx] = g;
                const inv_g: f64 = 1.0 / @as(f64, g);
                const q_s = out_f[idx * strip_elems ..][0..strip_elems];
                var mse: f64 = 0.0;
                for (0..m_per_g) |j| {
                    const ti = gi * m_per_g + j;
                    var t_err: f64 = 0.0;
                    const c0 = ti * params.tile_dim;
                    for (0..params.tile_dim) |dr| {
                        const off = dr * n_samp + c0;
                        for (orig_buf[off..][0..params.tile_dim], q_s[off..][0..params.tile_dim]) |ov, qv| {
                            const diff = @as(f64, ov) - @as(f64, qv) * inv_g;
                            t_err += diff * diff;
                        }
                    }
                    mse += tile_w[ti] * t_err;
                }
                mses[idx] = mse;
            }
            out_scales[g0 + gi] = refineQuadratic(&gs, &mses);
        }
    }
}

/// Fast sampled-tile distortion probe measuring empirical Hessian-weighted proxy error across candidate widths.
pub fn probeWidthsSampled(
    gpa: std.mem.Allocator,
    ws: *Workspace,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    pipes: *const cuda_pipelines.Pipelines,
    lut_ptr: DevPtr,
    pred_ptr: DevPtr,
    w_rot: []const f32,
    row_diag: ?[]const f32,
    k_pad: usize,
    n_pad: usize,
    batch_max: usize,
    widths: []const u16,
    codebook: params.Codebook,
    fast_sram: bool,
    out_proxy: []f64,
    out_snr: []f64,
) !void {
    std.debug.assert(widths.len == out_proxy.len and widths.len == out_snr.len);
    const tiles_k = k_pad / params.tile_dim;
    const tiles_n = n_pad / params.tile_dim;
    const m = @min(@min(tiles_k * tiles_n, 64), @max(batch_max, 1));
    if (m == 0) {
        @memset(out_proxy, 0.0);
        @memset(out_snr, 99.0);
        return;
    }
    const n_samp = m * params.tile_dim;
    const strip_elems = params.tile_dim * n_samp;
    var max_tw: usize = 0;
    for (widths) |h| max_tw = @max(max_tw, (params.Width{ .halves = h }).tileWords());
    try ws.ensure(d, gpa, strip_elems, m * max_tw);

    const in_s = ws.in_host[0..strip_elems];
    var tile_w: [64]f64 = undefined;
    const k_step = @max(@as(usize, 1), tiles_k / m);
    const n_step = @max(@as(usize, 1), tiles_n / m);
    var sig_w: f64 = 0.0;
    var sig_plain: f64 = 0.0;
    for (0..m) |ti| {
        const tk = (ti * k_step + ti) % tiles_k;
        const tn = (ti * n_step + ti * 3) % tiles_n;
        const tw = tileWeight(row_diag, tk);
        tile_w[ti] = tw;
        const r0 = tk * params.tile_dim;
        const c0 = tn * params.tile_dim;
        var t_sig: f64 = 0.0;
        for (0..params.tile_dim) |dr| {
            const src = w_rot[(r0 + dr) * n_pad + c0 ..][0..params.tile_dim];
            const dst = in_s[dr * n_samp + ti * params.tile_dim ..][0..params.tile_dim];
            for (dst, src) |*dp, s| {
                dp.* = s;
                t_sig += @as(f64, s) * @as(f64, s);
            }
        }
        sig_plain += t_sig;
        sig_w += tw * t_sig;
    }
    try ws.in_dev.?.uploadAsync(0, std.mem.sliceAsBytes(in_s), stream.handle);

    const q_s = ws.out_host[0..strip_elems];
    for (widths, 0..) |halves, wi| {
        const w: params.Width = .{ .halves = halves };
        try cd.launchViterbiStrip(pipes, stream, lut_ptr, pred_ptr, null, ws.in_dev.?.ptr, ws.out_dev.?.ptr, ws.trel_dev.?.ptr, n_samp, 0, 0, 0, m, w, codebook, true, fast_sram);
        try ws.out_dev.?.downloadAsync(0, std.mem.sliceAsBytes(q_s), stream.handle);
        try stream.synchronize();

        var err_w: f64 = 0.0;
        var err_plain: f64 = 0.0;
        for (0..m) |ti| {
            var t_err: f64 = 0.0;
            const c0 = ti * params.tile_dim;
            for (0..params.tile_dim) |dr| {
                const off = dr * n_samp + c0;
                for (in_s[off..][0..params.tile_dim], q_s[off..][0..params.tile_dim]) |ov, qv| {
                    const diff = @as(f64, ov) - @as(f64, qv);
                    t_err += diff * diff;
                }
            }
            err_plain += t_err;
            err_w += tile_w[ti] * t_err;
        }
        out_proxy[wi] = if (sig_w > 1.0e-30) @sqrt(err_w / sig_w) else 0.0;
        out_snr[wi] = if (err_plain > 1.0e-30 and sig_plain > 1.0e-30) 10.0 * @log10(sig_plain / err_plain) else 99.0;
    }
}
