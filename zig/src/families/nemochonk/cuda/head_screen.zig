//! Certified-lossless 0-ULP 4-bit Shadow Proxy LM Head + exact min_p cutoff for NemoChonk CUDA.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const lanes = @import("lanes");
const kt = @import("kernel_types.zig");

const Stream = cuda.Stream;
const Module = cuda.Module;
const Function = cuda.Function;
const Args = cuda.Args;
pub const launch = cuda.launch.launch;

pub const Ref = kt.Ref;
pub const DenseWeight = kt.DenseWeight;

pub const blk_rows: u32 = 32;
pub const max_rows: u32 = 16;
pub const cap_blocks: u32 = 512; // 512 * 32 = 16,384 max rescored rows before fail-closed fallback
pub const sample_cap: u32 = 4096; // max compacted min_p survivors per row before fail-closed fallback
pub const fallback_parts: u32 = 1024;
pub const rescore_grid: u32 = 256;
pub const scan_grid_cap: u32 = 2048;
pub const never_span: f32 = lanes.gpu_full.never;

pub fn numBlocks(vocab: u32) u32 {
    return (vocab + blk_rows - 1) / blk_rows;
}

pub fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

/// Device scratch layout for certified LM-head screening (single contiguous slab slice).
pub const Layout = struct {
    nb: u32,
    rows_max: u32,
    off_xnorm: usize,
    off_b_proxy: usize,
    off_b_seed: usize,
    off_b_ub: usize,
    off_seed_val: usize,
    off_lo_scaled: usize,
    off_best_u64: usize,
    off_row_fb: usize,
    off_fb_any: usize,
    off_ucount: usize,
    off_uni: usize,
    off_umask: usize,
    off_inv_t: usize,
    off_min_log: usize,
    off_sample_cnt: usize,
    off_sample_ids: usize,
    off_sample_vals: usize,
    total_bytes: usize,

    pub fn compute(vocab: u32, rows_cap: u32) Layout {
        const nb = @max(numBlocks(vocab), 1);
        const rm: usize = @max(@min(rows_cap, max_rows), 1);
        const nb_u: usize = nb;
        var off: usize = 0;
        const off_xnorm = off;
        off = align256(off + rm * 4);
        const off_b_proxy = off;
        off = align256(off + rm * nb_u * 4);
        const off_b_seed = off;
        off = align256(off + rm * nb_u * 4);
        const off_b_ub = off;
        off = align256(off + rm * nb_u * 4);
        const off_seed_val = off;
        off = align256(off + rm * 4);
        const off_lo_scaled = off;
        off = align256(off + rm * 4);
        const off_best_u64 = off;
        off = align256(off + rm * 8);
        const off_row_fb = off;
        off = align256(off + rm * 4);
        const off_fb_any = off;
        off = align256(off + 16);
        const off_ucount = off;
        off = align256(off + 16);
        const off_uni = off;
        off = align256(off + @as(usize, cap_blocks) * 4);
        const off_umask = off;
        off = align256(off + @as(usize, cap_blocks) * 4);
        const off_inv_t = off;
        off = align256(off + rm * 4);
        const off_min_log = off;
        off = align256(off + rm * 4);
        const off_sample_cnt = off;
        off = align256(off + rm * 4);
        const off_sample_ids = off;
        off = align256(off + rm * sample_cap * 4);
        const off_sample_vals = off;
        off = align256(off + rm * sample_cap * 4);
        return .{
            .nb = nb,
            .rows_max = @intCast(rm),
            .off_xnorm = off_xnorm,
            .off_b_proxy = off_b_proxy,
            .off_b_seed = off_b_seed,
            .off_b_ub = off_b_ub,
            .off_seed_val = off_seed_val,
            .off_lo_scaled = off_lo_scaled,
            .off_best_u64 = off_best_u64,
            .off_row_fb = off_row_fb,
            .off_fb_any = off_fb_any,
            .off_ucount = off_ucount,
            .off_uni = off_uni,
            .off_umask = off_umask,
            .off_inv_t = off_inv_t,
            .off_min_log = off_min_log,
            .off_sample_cnt = off_sample_cnt,
            .off_sample_ids = off_sample_ids,
            .off_sample_vals = off_sample_vals,
            .total_bytes = off,
        };
    }

    pub fn ptr(_: Layout, base: Ref, off: usize) u64 {
        return base.ptr + off;
    }
};

/// Read-only 4-bit shadow proxy weights & certified per-row error norms owned by `Model.owned`.
pub const Proxy = struct {
    q4: Ref = .{},
    sb: Ref = .{},
    err_norm: Ref = .{},
    vocab: u32 = 0,
    hidden: u32 = 0,
    lo_rows: u32 = 0,
    is_bf16: bool = false,
    bytes: usize = 0,
};

pub fn pdlSupported(cap: u32) bool {
    return cap >= 90;
}

pub const Funcs = struct {
    pack_lbf11: Function,
    pack_bf16: Function,
    xnorm: Function,
    scan_r1: Function,
    scan_mr: Function,
    scan_r8: Function,
    seed_lbf11: Function,
    seed_bf16: Function,
    filter_compact: Function,
    rescore_lbf11: Function,
    rescore_bf16: Function,
    fallback_lbf11: Function,
    fallback_bf16: Function,
    finalize: Function,
    pdl: bool = false,

    pub fn load(mod: Module) !Funcs {
        const pdl = if (builtin.is_test) false else pdlSupported(mod.d.currentCapability() catch 0);
        return .{
            .pack_lbf11 = try mod.function("nc_hs_pack_lbf11"),
            .pack_bf16 = try mod.function("nc_hs_pack_bf16"),
            .xnorm = try mod.function("nc_hs_xnorm"),
            .scan_r1 = try mod.function("nc_hs_scan_r1"),
            .scan_mr = try mod.function("nc_hs_scan_mr"),
            .scan_r8 = try mod.function("nc_hs_scan_r8"),
            .seed_lbf11 = try mod.function("nc_hs_seed_lbf11"),
            .seed_bf16 = try mod.function("nc_hs_seed_bf16"),
            .filter_compact = try mod.function("nc_hs_filter_compact"),
            .rescore_lbf11 = try mod.function("nc_hs_rescore_lbf11"),
            .rescore_bf16 = try mod.function("nc_hs_rescore_bf16"),
            .fallback_lbf11 = try mod.function("nc_hs_fallback_lbf11"),
            .fallback_bf16 = try mod.function("nc_hs_fallback_bf16"),
            .finalize = try mod.function("nc_hs_finalize"),
            .pdl = pdl,
        };
    }
};

/// True iff this sampled request can use the certified `min_p` shadow screen with strict 0-ULP parity
const hs_sample = @import("head_screen_sample.zig");
pub const canScreenSample = hs_sample.canScreenSample;
pub const sampleFromCompacted = hs_sample.sampleFromCompacted;
pub const encodeSampleMinP = hs_sample.encodeSampleMinP;

pub fn packFromWeights(
    f: *const Funcs,
    stream: Stream,
    owned: anytype,
    lo: DenseWeight,
    hi: ?DenseWeight,
    vocab: u32,
    hidden: u32,
    bound_scale: f32,
) !?Proxy {
    if (vocab == 0 or hidden == 0 or hidden % 256 != 0) return null;
    const lo_n = lo.rows();
    const hi_n: u32 = if (hi) |h| h.rows() else 0;
    if (lo_n + hi_n != vocab) return null;

    const is_bf16 = switch (lo) {
        .bf16 => true,
        .lbf11 => false,
        .exl3 => return null,
    };
    if (hi) |h| {
        const hi_bf16 = switch (h) {
            .bf16 => true,
            .lbf11 => false,
            .exl3 => return null,
        };
        if (hi_bf16 != is_bf16) return null;
    }

    const q4_bytes = @as(usize, vocab) * (hidden / 2);
    const sb_bytes = @as(usize, vocab) * (hidden / 64) * 4;
    const en_bytes = @as(usize, vocab) * 4;

    const q4_sl = try owned.allocSlice(q4_bytes);
    const sb_sl = try owned.allocSlice(sb_bytes);
    const en_sl = try owned.allocSlice(en_bytes);

    try launchPackHalf(f, stream, lo, hidden, 0, bound_scale, q4_sl.ptr, sb_sl.ptr, en_sl.ptr);
    if (hi) |h| {
        try launchPackHalf(f, stream, h, hidden, lo_n, bound_scale, q4_sl.ptr, sb_sl.ptr, en_sl.ptr);
    }
    try stream.synchronize();

    return .{
        .q4 = .{ .ptr = q4_sl.ptr },
        .sb = .{ .ptr = sb_sl.ptr },
        .err_norm = .{ .ptr = en_sl.ptr },
        .vocab = vocab,
        .hidden = hidden,
        .lo_rows = lo_n,
        .is_bf16 = is_bf16,
        .bytes = q4_bytes + sb_bytes + en_bytes,
    };
}

fn launchPackHalf(
    f: *const Funcs,
    stream: Stream,
    w: DenseWeight,
    hidden: u32,
    dst_row_off: u32,
    bound_scale: f32,
    q4_ptr: u64,
    sb_ptr: u64,
    en_ptr: u64,
) !void {
    const n = w.rows();
    if (n == 0) return;
    const grid = (n + 3) / 4;
    var a = Args{};
    switch (w) {
        .lbf11 => |p| {
            a.add(p.sm.ptr);
            a.add(p.bp.ptr);
            a.add(p.esc_off.ptr);
            a.add(p.esc.ptr);
            a.add(p.e_base);
            a.add(n);
            a.add(hidden);
            a.add(dst_row_off);
            a.add(bound_scale);
            a.add(q4_ptr);
            a.add(sb_ptr);
            a.add(en_ptr);
            try launch(f.pack_lbf11, .{ .grid = .{ .x = grid }, .block = .{ .x = 128 } }, stream, &a);
        },
        .bf16 => |p| {
            a.add(p.w.ptr);
            a.add(n);
            a.add(hidden);
            a.add(dst_row_off);
            a.add(bound_scale);
            a.add(q4_ptr);
            a.add(sb_ptr);
            a.add(en_ptr);
            try launch(f.pack_bf16, .{ .grid = .{ .x = grid }, .block = .{ .x = 128 } }, stream, &a);
        },
        .exl3 => unreachable,
    }
}

/// Fixed-shape, CUDA-graph-safe 0-ULP greedy screened LM head (`rows = 1..16`).
pub fn encodeGreedy(
    f: *const Funcs,
    stream: Stream,
    proxy: Proxy,
    lo: DenseWeight,
    hi: ?DenseWeight,
    x: Ref,
    x_stride: u32,
    rows: u32,
    hs_buf: Ref,
    layout: Layout,
    parts: Ref,
    out_tok: Ref,
    out_val: ?Ref,
    cap_override: ?u32,
) !void {
    std.debug.assert(rows >= 1 and rows <= max_rows);
    const nb = numBlocks(proxy.vocab);
    const scan_grid = @min(nb, scan_grid_cap);
    const cap_b = cap_override orelse cap_blocks;

    // 1. Outward-rounded row L2 norm + step metadata reset.
    {
        var a = Args{};
        a.add(x.ptr);
        a.add(proxy.hidden);
        a.add(x_stride);
        a.add(rows);
        a.add(layout.ptr(hs_buf, layout.off_xnorm));
        a.add(layout.ptr(hs_buf, layout.off_row_fb));
        a.add(layout.ptr(hs_buf, layout.off_fb_any));
        a.add(layout.ptr(hs_buf, layout.off_ucount));
        a.add(layout.ptr(hs_buf, layout.off_best_u64));
        a.add(@as(u64, 0));
        try launch(f.xnorm, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, stream, &a);
    }

    // 2. 4-bit shadow proxy scan over all V rows.
    if (rows == 1) {
        var a = Args{};
        a.add(x.ptr);
        a.add(proxy.q4.ptr);
        a.add(proxy.sb.ptr);
        a.add(proxy.err_norm.ptr);
        a.add(layout.ptr(hs_buf, layout.off_xnorm));
        a.add(proxy.vocab);
        a.add(proxy.hidden);
        a.add(layout.ptr(hs_buf, layout.off_b_proxy));
        a.add(layout.ptr(hs_buf, layout.off_b_seed));
        a.add(layout.ptr(hs_buf, layout.off_b_ub));
        try launch(f.scan_r1, .{ .grid = .{ .x = scan_grid }, .block = .{ .x = 128 }, .pdl = f.pdl }, stream, &a);
    } else {
        var a = Args{};
        a.add(x.ptr);
        a.add(proxy.q4.ptr);
        a.add(proxy.sb.ptr);
        a.add(proxy.err_norm.ptr);
        a.add(layout.ptr(hs_buf, layout.off_xnorm));
        a.add(proxy.vocab);
        a.add(proxy.hidden);
        a.add(x_stride);
        a.add(rows);
        a.add(layout.ptr(hs_buf, layout.off_b_proxy));
        a.add(layout.ptr(hs_buf, layout.off_b_seed));
        a.add(layout.ptr(hs_buf, layout.off_b_ub));
        try launch(if (rows <= 4) f.scan_mr else f.scan_r8, .{ .grid = .{ .x = scan_grid }, .block = .{ .x = 128 }, .pdl = f.pdl }, stream, &a);
    }

    // 3. Fused top-1 seed selection + exact LBF11/BF16 seed evaluation.
    try launchSeed(f, stream, proxy, lo, hi, x, x_stride, rows, nb, hs_buf, layout);

    // 4. Certified filter + ascending block compaction + fail-closed cap check.
    {
        var a = Args{};
        a.add(layout.ptr(hs_buf, layout.off_b_ub));
        a.add(layout.ptr(hs_buf, layout.off_seed_val));
        a.add(@as(u64, 0)); // inv_t = 1.0
        a.add(@as(u64, 0)); // min_log = 0.0
        a.add(nb);
        a.add(rows);
        a.add(cap_b);
        a.add(never_span);
        a.add(layout.ptr(hs_buf, layout.off_row_fb));
        a.add(layout.ptr(hs_buf, layout.off_fb_any));
        a.add(layout.ptr(hs_buf, layout.off_lo_scaled));
        a.add(layout.ptr(hs_buf, layout.off_uni));
        a.add(layout.ptr(hs_buf, layout.off_umask));
        a.add(layout.ptr(hs_buf, layout.off_ucount));
        try launch(f.filter_compact, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } }, stream, &a);
    }

    // 5. Exact rescore on compacted suspect blocks (greedy mode = 0).
    try launchRescore(f, stream, proxy, lo, hi, x, x_stride, hs_buf, layout, 0, 0);

    // 6. Fixed-shape fail-closed full-LM-head fallback (no-op when *fallback_any == 0).
    try launchFallback(f, stream, proxy, lo, hi, x, x_stride, rows, hs_buf, layout, parts);

    // 7. Finalize winning token (and optional bit-exact winning logit).
    {
        var a = Args{};
        a.add(layout.ptr(hs_buf, layout.off_best_u64));
        a.add(layout.ptr(hs_buf, layout.off_row_fb));
        a.add(parts.ptr);
        a.add(fallback_parts);
        a.add(rows);
        a.add(out_tok.ptr);
        a.add(if (out_val) |ov| ov.ptr else @as(u64, 0));
        try launch(f.finalize, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, stream, &a);
    }
}

/// Certified `min_p` screened LM head (`rows = 1..16`): compacts exact surviving `(id, logit)` pairs
pub fn launchSeed(
    f: *const Funcs,
    stream: Stream,
    proxy: Proxy,
    lo: DenseWeight,
    hi: ?DenseWeight,
    x: Ref,
    x_stride: u32,
    rows: u32,
    nb: u32,
    hs_buf: Ref,
    layout: Layout,
) !void {
    var a = Args{};
    a.add(x.ptr);
    if (proxy.is_bf16) {
        const p0 = lo.bf16;
        const hi_ptr: u64 = if (hi) |h| h.bf16.w.ptr else p0.w.ptr;
        a.add(p0.w.ptr);
        a.add(proxy.lo_rows);
        a.add(hi_ptr);
    } else {
        const p0 = lo.lbf11;
        const p1 = if (hi) |h| h.lbf11 else p0;
        a.add(p0.sm.ptr);
        a.add(p0.bp.ptr);
        a.add(p0.esc_off.ptr);
        a.add(p0.esc.ptr);
        a.add(p0.e_base);
        a.add(proxy.lo_rows);
        a.add(p1.sm.ptr);
        a.add(p1.bp.ptr);
        a.add(p1.esc_off.ptr);
        a.add(p1.esc.ptr);
        a.add(p1.e_base);
    }
    a.add(layout.ptr(hs_buf, layout.off_b_proxy));
    a.add(layout.ptr(hs_buf, layout.off_b_seed));
    a.add(nb);
    a.add(proxy.hidden);
    a.add(x_stride);
    a.add(rows);
    a.add(layout.ptr(hs_buf, layout.off_seed_val));
    a.add(layout.ptr(hs_buf, layout.off_best_u64));
    a.add(layout.ptr(hs_buf, layout.off_row_fb));
    a.add(layout.ptr(hs_buf, layout.off_fb_any));
    try launch(if (proxy.is_bf16) f.seed_bf16 else f.seed_lbf11, .{ .grid = .{ .x = rows }, .block = .{ .x = 256 } }, stream, &a);
}

pub fn launchRescore(
    f: *const Funcs,
    stream: Stream,
    proxy: Proxy,
    lo: DenseWeight,
    hi: ?DenseWeight,
    x: Ref,
    x_stride: u32,
    hs_buf: Ref,
    layout: Layout,
    sample_mode: u32,
    s_cap: u32,
) !void {
    var a = Args{};
    a.add(x.ptr);
    if (proxy.is_bf16) {
        const p0 = lo.bf16;
        const hi_ptr: u64 = if (hi) |h| h.bf16.w.ptr else p0.w.ptr;
        a.add(p0.w.ptr);
        a.add(proxy.lo_rows);
        a.add(hi_ptr);
    } else {
        const p0 = lo.lbf11;
        const p1 = if (hi) |h| h.lbf11 else p0;
        a.add(p0.sm.ptr);
        a.add(p0.bp.ptr);
        a.add(p0.esc_off.ptr);
        a.add(p0.esc.ptr);
        a.add(p0.e_base);
        a.add(proxy.lo_rows);
        a.add(p1.sm.ptr);
        a.add(p1.bp.ptr);
        a.add(p1.esc_off.ptr);
        a.add(p1.esc.ptr);
        a.add(p1.e_base);
    }
    a.add(layout.ptr(hs_buf, layout.off_uni));
    a.add(layout.ptr(hs_buf, layout.off_umask));
    a.add(layout.ptr(hs_buf, layout.off_ucount));
    a.add(if (sample_mode != 0) layout.ptr(hs_buf, layout.off_inv_t) else @as(u64, 0));
    a.add(layout.ptr(hs_buf, layout.off_lo_scaled));
    a.add(proxy.vocab);
    a.add(proxy.hidden);
    a.add(x_stride);
    a.add(sample_mode);
    a.add(s_cap);
    a.add(layout.ptr(hs_buf, layout.off_best_u64));
    a.add(layout.ptr(hs_buf, layout.off_sample_ids));
    a.add(layout.ptr(hs_buf, layout.off_sample_vals));
    a.add(layout.ptr(hs_buf, layout.off_sample_cnt));
    a.add(layout.ptr(hs_buf, layout.off_row_fb));
    a.add(layout.ptr(hs_buf, layout.off_fb_any));
    try launch(if (proxy.is_bf16) f.rescore_bf16 else f.rescore_lbf11, .{ .grid = .{ .x = rescore_grid }, .block = .{ .x = 128 } }, stream, &a);
}

fn launchFallback(
    f: *const Funcs,
    stream: Stream,
    proxy: Proxy,
    lo: DenseWeight,
    hi: ?DenseWeight,
    x: Ref,
    x_stride: u32,
    rows: u32,
    hs_buf: Ref,
    layout: Layout,
    parts: Ref,
) !void {
    var a = Args{};
    a.add(x.ptr);
    if (proxy.is_bf16) {
        const p0 = lo.bf16;
        const hi_ptr: u64 = if (hi) |h| h.bf16.w.ptr else p0.w.ptr;
        a.add(p0.w.ptr);
        a.add(proxy.lo_rows);
        a.add(hi_ptr);
    } else {
        const p0 = lo.lbf11;
        const p1 = if (hi) |h| h.lbf11 else p0;
        a.add(p0.sm.ptr);
        a.add(p0.bp.ptr);
        a.add(p0.esc_off.ptr);
        a.add(p0.esc.ptr);
        a.add(p0.e_base);
        a.add(proxy.lo_rows);
        a.add(p1.sm.ptr);
        a.add(p1.bp.ptr);
        a.add(p1.esc_off.ptr);
        a.add(p1.esc.ptr);
        a.add(p1.e_base);
    }
    a.add(layout.ptr(hs_buf, layout.off_fb_any));
    a.add(layout.ptr(hs_buf, layout.off_row_fb));
    a.add(proxy.vocab);
    a.add(proxy.hidden);
    a.add(x_stride);
    a.add(rows);
    a.add(parts.ptr);
    try launch(if (proxy.is_bf16) f.fallback_bf16 else f.fallback_lbf11, .{ .grid = .{ .x = fallback_parts }, .block = .{ .x = 128 } }, stream, &a);
}

test {
    _ = hs_sample;
    _ = @import("cublas.zig");
    _ = @import("head_screen_test.zig");
}
