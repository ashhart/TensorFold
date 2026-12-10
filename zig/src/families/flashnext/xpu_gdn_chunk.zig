//! Opt-in chunked-WY DPAS3 GDN prefill (`XPU_GDN_CHUNK=1`, rows >= 64) for Flash Next XPU.
const std = @import("std");
const ze = @import("ze");
const kbin = @import("xpu_flashnext_kernels");
const geometry = @import("xpu_shape.zig");

pub const chunk_rows: usize = 64;
pub const vcols: usize = 32;
pub const vtiles: u32 = 128 / vcols;
pub const wg_prep: u32 = 128;
pub const wg_scan: u32 = 128;
pub const wg_front_fast: u32 = 128;
pub const wg_norm_fast: u32 = 128;

pub fn chunkCount(rows: usize) usize {
    return (rows + chunk_rows - 1) / chunk_rows;
}

pub fn frontGridX(rows: usize) u32 {
    return @intCast((rows + 15) / 16);
}

pub fn frontGridY(nk: usize, nv: usize) u32 {
    return @intCast((2 * nk + nv + 7) / 8);
}

pub fn normGridX(rows: usize) u32 {
    return @intCast((rows + 31) / 32);
}

pub const Kernels = struct {
    prep: ze.H,
    scan: ze.H,
    front_fast: ze.H,
    norm_fast: ze.H,
};

pub const Scratch = struct {
    wt: *anyopaque, // [ch][8 row tiles][8 k tiles][hi, lo][8][16] bf16: W = T diag(beta gamma) K
    ut: *anyopaque, // [ch][64][128] f32: U = T diag(beta) V
    qkt: *anyopaque, // [ch][8 row tiles][4 j tiles][hi, lo][8][16] bf16: QKc = D . tril(Q K^T)
    dv: *anyopaque, // [ch][gamma[64], D[63][0..63]] f32
    bytes: Bytes,

    pub const Bytes = struct {
        wt: usize,
        ut: usize,
        qkt: usize,
        dv: usize,

        pub fn total(b: Bytes) usize {
            return b.wt + b.ut + b.qkt + b.dv;
        }
    };

    /// Per-slot element counts matching `WT_CH`, `UT_CH`, `QKT_CH`, `DV_CH` in `fn_gdn_chunk.cl`.
    pub const wt_slot: usize = 8 * 8 * 2 * 128;
    pub const ut_slot: usize = chunk_rows * 128;
    pub const qkt_slot: usize = 8 * 4 * 2 * 128;
    pub const dv_slot: usize = 2 * chunk_rows;

    pub fn bytesFor(nv: usize, chunk_cap: usize) Bytes {
        const n = chunkCount(chunk_cap) * nv;
        return .{
            .wt = n * wt_slot * 2,
            .ut = n * ut_slot * 4,
            .qkt = n * qkt_slot * 2,
            .dv = n * dv_slot * 4,
        };
    }

    pub fn alloc(d: anytype, nv: usize, chunk_cap: usize) !Scratch {
        const b = bytesFor(nv, chunk_cap);
        const wt = try d.allocBuf(b.wt);
        errdefer d.freeBuf(wt, b.wt);
        const ut = try d.allocBuf(b.ut);
        errdefer d.freeBuf(ut, b.ut);
        const qkt = try d.allocBuf(b.qkt);
        errdefer d.freeBuf(qkt, b.qkt);
        const dv = try d.allocBuf(b.dv);
        return .{ .wt = wt, .ut = ut, .qkt = qkt, .dv = dv, .bytes = b };
    }

    pub fn free(s: Scratch, d: anytype) void {
        d.freeBuf(s.dv, s.bytes.dv);
        d.freeBuf(s.qkt, s.bytes.qkt);
        d.freeBuf(s.ut, s.bytes.ut);
        d.freeBuf(s.wt, s.bytes.wt);
    }
};

/// Chunked-WY GDN prefill works on both MLX Q4 and FP8 checkpoints; TFQ uses its own ultra module.
pub fn shouldLoad(opt_in: bool, model: geometry.Shape) bool {
    return opt_in and model.format != .tfq;
}

fn loadOne(d: anytype, m: ze.H, name: [*:0]const u8, wg: u32) !ze.H {
    const k = try d.g.kernel(m, name);
    try ze.check(d.g.api.zeKernelSetGroupSize(k, wg, 1, 1));
    try d.g.indirect(k);
    return k;
}

pub fn loadIfEnabled(d: anytype, opt_in: bool) !void {
    if (!shouldLoad(opt_in, d.model)) return;
    const mc = try d.g.module(&kbin.flashnext_gdnchunk);
    d.kf_gdn_chunk = .{
        .prep = try loadOne(d, mc, "fn_gdn_chunk_prep", wg_prep),
        .scan = try loadOne(d, mc, "fn_gdn_chunk_scan", wg_scan),
        .front_fast = try loadOne(d, d.base_mod, "fn_gdn_front_fast", wg_front_fast),
        .norm_fast = try loadOne(d, d.base_mod, "fn_gdn_norm_fast", wg_norm_fast),
    };
}

pub fn loadRunner(r: anytype) !void {
    errdefer deinitRunner(r);
    for (0..r.tp) |rk| {
        try loadIfEnabled(&r.devs[rk], true);
        if (r.devs[rk].kf_gdn_chunk != null and r.acts[rk].gdn_chunk == null) {
            r.acts[rk].gdn_chunk = try Scratch.alloc(&r.devs[rk], r.shp.nv, r.chunk_cap);
        }
        r.gpus[rk] = r.devs[rk].g;
    }
}

pub fn deinitRunner(r: anytype) void {
    for (0..r.tp) |rk| {
        if (r.acts[rk].gdn_chunk) |sc| {
            sc.free(&r.devs[rk]);
            r.acts[rk].gdn_chunk = null;
        }
        r.devs[rk].kf_gdn_chunk = null;
        r.gpus[rk] = r.devs[rk].g;
    }
}

/// Runs fast GDN front + chunked-WY DPAS3 prep/scan + fast norm (+ shift_window if inplace) for rows >= 64.
pub fn run(
    d: anytype,
    a: anytype,
    shp: anytype,
    lw: anytype,
    proj_dst: *anyopaque,
    conv: *anyopaque,
    st_in: *anyopaque,
    st_out: *anyopaque,
    eps: f32,
    rows: usize,
    inplace: bool,
) !bool {
    const kc = d.kf_gdn_chunk orelse return false;
    if (rows < chunk_rows) return false;
    const sc = a.gdn_chunk orelse return false;
    const nk_i: i32 = @intCast(shp.nk);
    const nv_i: i32 = @intCast(shp.nv);
    const r_i: i32 = @intCast(rows);

    try d.launch(kc.front_fast, .{ .x = frontGridX(rows), .y = frontGridY(shp.nk, shp.nv) }, .{
        proj_dst, conv, lw.cw.?, lw.a_log.?, lw.dt.?, a.gq, a.gk, a.gv, a.ggb, r_i, nk_i, nv_i,
    });
    try d.launch(kc.prep, .{ .x = @intCast(chunkCount(rows)), .y = @intCast(shp.nv) }, .{
        a.gq, a.gk, a.gv, a.ggb, sc.wt, sc.ut, sc.qkt, sc.dv, r_i, nk_i, nv_i,
    });
    try d.launch(kc.scan, .{ .x = vtiles, .y = @intCast(shp.nv) }, .{
        a.gq, a.gk, sc.wt, sc.ut, sc.qkt, sc.dv, st_in, st_out, r_i, a.ys, nk_i, nv_i,
    });
    try d.launch(kc.norm_fast, .{ .x = normGridX(rows), .y = @intCast(shp.nv) }, .{
        a.ys, proj_dst, lw.norm.?, eps, a.gout, r_i, nk_i, nv_i,
    });
    if (inplace) {
        try d.launch(d.k.shift_window, .{ .x = @intCast((shp.gdn_conv + 255) / 256) }, .{
            conv, proj_dst, @as(i64, @intCast(shp.gdn_pw)), r_i, @as(i32, 3), @as(i32, @intCast(shp.gdn_conv)),
        });
    }
    return true;
}
