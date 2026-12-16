//! AGX Thor's (sm_110) prompt DeltaNet block on tcgen05 (thor_gdn.cu): the chunked delta rule (64-row chunks, the state's
//! GEMMs on tcgen05 with fp16 hi + lo state, the rest fp16 operands with fp32 sums), the front and the gated norm fused,
//! one CTA a value head, after tf_thor_gdn_qk (a pre-pass: q and k of every key head once, into the q rows' scratch the
//! fused path leaves unused). It takes fn_gdn_fused's launches (a lone stream's pass of 64 rows or more) with the same
//! inputs and outputs, so nothing else changes. The default on compute capability 11.0 (gated: G-A on real activations and the
//! served quality rule); TF_THOR_GDN=0, any other GPU or build keeps fn_gdn_fused. It changes bits (fp16 operands, the
//! chunked sums).
const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const fused = @import("cuda_gdn_fused.zig");
const recover = @import("cuda_gdn_recover.zig");
const sizes = @import("cuda_seq_bytes.zig");
const eps = @import("cuda_prompt_wt.zig").eps;

/// Compact GDN state conversion context when `seq.gdn_state_fmt != .f32` (V13-F4 FP16/BF16 state S).
/// Ensures FP32 GDN kernels NEVER write 2 MiB FP32 state directly into a 1 MiB compact snapshot cut slot.
pub const CompactCut = struct {
    rec: recover.RecoverSsm,
    fmt: sizes.GdnStateFmt,
};

/// Pure deterministic execution plan for `launchCutsMx8` (CPU-testable across arbitrary 0/1/2 cut positions).
pub const Mx8Op = union(enum) {
    /// Copy 3-row causal conv window immediately preceding `row` (`row >= 3`) from `in.proj` into `conv_tmp`.
    conv_tmp: usize,
    /// Run `launchMx8` on `[start .. stop)` (`(start & 127) == 0`, `(stop - start) >= 64`, and `(stop & 127) == 0 or stop == rows`).
    mx8: struct { start: usize, stop: usize, use_conv_tmp: bool, cut_idx: ?usize },
    /// Run BF16 (`launch` if len >= 64 else `fused.launch`) on `[start .. stop)` into `out_bf16`.
    bf16: struct { start: usize, stop: usize, use_conv_tmp: bool, cut_idx: ?usize },
    /// Duplicate cut at `row` where `start == stop` (save/convert current state directly).
    dup_cut: struct { cut_idx: usize },
    /// Quantize contiguous BF16 rows `[start .. stop)` (`(start & 127) == 0`, `(stop & 127) == 0 or stop == rows`) into `(out_q, out_sf)`.
    quant_mx8: struct { start: usize, stop: usize },
};

pub const Mx8Plan = struct {
    ops: [16]Mx8Op = undefined,
    len: usize = 0,
    active: [2]fused.Cut = .{ .{}, .{} },
    nc: usize = 0,

    fn push(self: *Mx8Plan, op: Mx8Op) void {
        std.debug.assert(self.len < self.ops.len);
        self.ops[self.len] = op;
        self.len += 1;
    }

    pub fn slice(self: *const Mx8Plan) []const Mx8Op {
        return self.ops[0..self.len];
    }
};

/// Plan 128-row SfAtom-aligned direct `launchMx8` segments + minimal BF16/quantMx8 tail tiles for 0, 1, or 2 cuts.
pub fn planMx8Segments(rows: usize, raw_cuts: [2]fused.Cut) !Mx8Plan {
    var p: Mx8Plan = .{};
    for (raw_cuts) |c| {
        if (c.row == 0) continue;
        if (c.conv == 0 or c.state == 0 or c.row > rows) return error.UnexpectedTensor;
        p.active[p.nc] = c;
        p.nc += 1;
    }
    if (p.nc == 2 and p.active[1].row < p.active[0].row) std.mem.swap(fused.Cut, &p.active[0], &p.active[1]);

    var start: usize = 0;
    var bf16_tile_start: ?usize = null;
    var conv_is_tmp = false;

    const total_stops = p.nc + 1;
    for (0..total_stops) |si| {
        const is_cut = si < p.nc;
        const stop: usize = if (is_cut) p.active[si].row else rows;
        const cut_idx: ?usize = if (is_cut) si else null;

        if (stop == start) {
            if (is_cut) {
                p.push(.{ .dup_cut = .{ .cut_idx = si } });
                conv_is_tmp = false;
            }
            continue;
        }

        // Case 2: currently inside an unaligned BF16 tile starting at 128-aligned `t0`.
        if (bf16_tile_start) |t0| {
            const next_128 = (start + 127) & ~@as(usize, 127);
            if (stop <= next_128 or stop - next_128 < 128) {
                p.push(.{ .bf16 = .{ .start = start, .stop = stop, .use_conv_tmp = conv_is_tmp, .cut_idx = cut_idx } });
                start = stop;
                conv_is_tmp = false;
                if (start == rows or (start & 127) == 0) {
                    p.push(.{ .quant_mx8 = .{ .start = t0, .stop = start } });
                    bf16_tile_start = null;
                }
                continue;
            }
            // Close the current 128-row BF16 tile at `next_128`, flush `quantMx8`, then let `[next_128 .. stop)` use `launchMx8`!
            p.push(.{ .bf16 = .{ .start = start, .stop = next_128, .use_conv_tmp = conv_is_tmp, .cut_idx = null } });
            p.push(.{ .quant_mx8 = .{ .start = t0, .stop = next_128 } });
            p.push(.{ .conv_tmp = next_128 });
            bf16_tile_start = null;
            start = next_128;
            conv_is_tmp = true;
        }

        // Case 1: `bf16_tile_start == null`, guaranteed `(start & 127) == 0`.
        std.debug.assert((start & 127) == 0);
        const len = stop - start;
        if (!is_cut and len >= 64) {
            // Final segment [start .. rows): `launchMx8` handles arbitrary len >= 64 and 0x7F-pads the final SfAtom tile.
            p.push(.{ .mx8 = .{ .start = start, .stop = stop, .use_conv_tmp = conv_is_tmp, .cut_idx = null } });
            start = stop;
            conv_is_tmp = false;
        } else if (len >= 128) {
            const mx_len = len & ~@as(usize, 127);
            if (mx_len == len) {
                p.push(.{ .mx8 = .{ .start = start, .stop = stop, .use_conv_tmp = conv_is_tmp, .cut_idx = cut_idx } });
                start = stop;
                conv_is_tmp = false;
            } else {
                const mid = start + mx_len;
                p.push(.{ .mx8 = .{ .start = start, .stop = mid, .use_conv_tmp = conv_is_tmp, .cut_idx = null } });
                p.push(.{ .conv_tmp = mid });
                bf16_tile_start = mid;
                p.push(.{ .bf16 = .{ .start = mid, .stop = stop, .use_conv_tmp = true, .cut_idx = cut_idx } });
                start = stop;
                conv_is_tmp = false;
            }
        } else {
            // len < 128 (and either is_cut or len < 64): open a BF16 tile at 128-aligned `start`.
            bf16_tile_start = start;
            p.push(.{ .bf16 = .{ .start = start, .stop = stop, .use_conv_tmp = conv_is_tmp, .cut_idx = cut_idx } });
            start = stop;
            conv_is_tmp = false;
            if (start == rows or (start & 127) == 0) {
                p.push(.{ .quant_mx8 = .{ .start = bf16_tile_start.?, .stop = start } });
                bf16_tile_start = null;
            }
        }
    }

    if (bf16_tile_start) |t0| {
        p.push(.{ .quant_mx8 = .{ .start = t0, .stop = rows } });
    }
    return p;
}

pub const env = "TF_THOR_GDN";
pub const cuts_env = "TF_THOR_GDN_CUTS";
pub const v13_env = "TF_THOR_V13";
pub const v13_persist_env = "TF_THOR_V13_F2_GDN";
pub const v13_fast_t_env = "TF_THOR_V13_GDN_FAST_T";
pub const v13_fast_tu_env = "TF_THOR_V13_GDN_FAST_TU";
pub const v15_env = "TF_THOR_V15";
pub const v15_2cta_env = "TF_THOR_V15_GDN_2CTA";
pub const fast_u_env = "TF_THOR_GDN_FAST_U";
pub const strip_env = "TF_THOR_GDN_STRIP";
pub const strip_chunks_env = "TF_THOR_GDN_STRIP_CHUNKS";
pub const pingpong_env = "TF_THOR_GDN_PINGPONG";
pub const s_fp16_env = "TF_THOR_GDN_S_FP16";
pub const tf32_1term_env = "TF_THOR_GDN_TF32_1TERM";
pub const skip_xs_env = "TF_THOR_GDN_SKIP_XS";
pub const capability = 110;
/// Four chain warps (a thread a state row) and eight prep warps.
pub const threads = 384;
/// thor_gdn.cu's legacy 1-head shared bytes: two 80 KiB operand stages, prep scratch, read-outs, gates and barriers.
pub const smem: u32 = 222320;
/// V13-F2 persistent 16-CTA GDN (1 K-head + 2 V-heads/CTA, 1 CTA/SM, S permanently resident in 448/512 TMEM cols):
/// exact 220.00 KiB (225,280 B <= 227 KiB Thor opt-in cap); zero qk pre-pass, zero strip scratch!
pub const persist_grid_x: u32 = gdn.nk;
pub const persist_threads: u32 = 384;
pub const persist_smem: u32 = 225280;
pub const persist_tmem_cols: u32 = 448;
/// V15-P4 32-CTA 2-CTA/SM persistent GDN (1 V-head/CTA, 2 CTAs/SM -> 160% SM occupancy, 106 KiB SMEM, 256 TMEM cols/CTA).
pub const v15_2cta_grid_x: u32 = gdn.nv;
pub const v15_2cta_threads: u32 = 256;
pub const v15_2cta_smem: u32 = 108544;
pub const v15_2cta_tmem_cols: u32 = 256;
/// 2-stage L2-hot macro-strip constants (NV = 32, NK = 16):
/// Stage 1 = 54.5 KiB (4 CTAs/SM = 80 CTAs/wave @ 228 KiB carveout), Stage 2 = 112.125 KiB (2 CTAs/SM = 1 wave, K=64).
/// Serial single-buffer default = 5 chunks/strip (80 CTAs = 1.000 exact wave, 12.5 MiB << 32 MiB Thor L2; 0 tail!).
pub const strip_max_chunks: usize = 10;
pub const strip_default_chunks: usize = 5;
pub const strip_nv: usize = 32;
pub const strip_slot_bytes: usize = 81920;
pub const strip_prep_threads: u32 = 256;
pub const strip_prep_smem: u32 = 55808;
pub const strip_scan_threads: u32 = 128;
pub const strip_scan_smem: u32 = 114816;

/// On unless TF_THOR_GDN=0 (the kill switch: fn_gdn_fused).
pub fn wanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

/// Split marked prompt passes across tcgen05 segments unless TF_THOR_GDN_CUTS=0.
pub fn cutsWanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

/// V13-F2 single-launch persistent 16-CTA TMEM-resident GDN for nv == 32 unless TF_THOR_V13_F2_GDN=0.
pub fn v13PersistWanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

/// Opt-in fidelity-gated U_FP16 + 1-term TF32 T toggle (TF_THOR_V13_GDN_FAST_T=1, alias TF_THOR_V13_GDN_FAST_TU=1).
pub fn v13FastTWanted(v_fast_t: ?[]const u8, v_fast_tu: ?[]const u8) bool {
    if (v_fast_t) |s| return std.mem.eql(u8, s, "1");
    if (v_fast_tu) |s| return std.mem.eql(u8, s, "1");
    return false;
}

pub const V13PersistPolicy = struct {
    persist: bool,
    fast_t: bool,
};

/// Unified V13-F2 policy resolver:
/// - `TF_THOR_V13_F2_GDN=0` or `TF_THOR_V13_GDN_FAST_TU=0` cleanly falls back to `v12_strip`!
/// - Under `TF_THOR_V13=1` or `TF_THOR_V13_F2_GDN=1`, promotes `fasttu` (`persist_mx8_fasttu` / `persist_fasttu`) ON by default
///   (unless `TF_THOR_V13_GDN_FAST_T=0` explicitly selects exact 2-term `persist_mx8`).
/// - With no V13 flags set, preserves default lossless `persist` (`fast_t=false`, or `true` if `FAST_T/FAST_TU=1`).
pub fn resolveV13PersistPolicy(
    v13_master: ?[]const u8,
    f2_env: ?[]const u8,
    v_fast_t: ?[]const u8,
    v_fast_tu: ?[]const u8,
) V13PersistPolicy {
    if (f2_env) |s| if (std.mem.eql(u8, s, "0")) return .{ .persist = false, .fast_t = false };
    if (v_fast_tu) |s| if (std.mem.eql(u8, s, "0")) return .{ .persist = false, .fast_t = false };
    const f2_explicit_on = if (f2_env) |s| std.mem.eql(u8, s, "1") else false;
    const master_on = if (v13_master) |s| std.mem.eql(u8, s, "1") else false;
    const master_off = if (v13_master) |s| std.mem.eql(u8, s, "0") else false;
    if (!f2_explicit_on and master_off) return .{ .persist = false, .fast_t = false };
    const default_fast_t = f2_explicit_on or master_on;
    const fast_t = if (v_fast_t) |s|
        std.mem.eql(u8, s, "1")
    else if (v_fast_tu) |s|
        std.mem.eql(u8, s, "1")
    else
        default_fast_t;
    return .{ .persist = true, .fast_t = fast_t };
}

/// Resolve the V13-F2 persistent kernel symbol for the selected (fast_u, fast_t, mx8) mode.
pub fn persistSymbol(fast_u: bool, fast_t: bool, mx8: bool) [:0]const u8 {
    if (mx8) {
        if (fast_t) return "tf_thor_gdn_v13_persist_mx8_fasttu";
        if (fast_u) return "tf_thor_gdn_v13_persist_mx8_fastu";
        return "tf_thor_gdn_v13_persist_mx8";
    }
    if (fast_t) return "tf_thor_gdn_v13_persist_fasttu";
    if (fast_u) return "tf_thor_gdn_v13_persist_fastu";
    return "tf_thor_gdn_v13_persist";
}

/// V15-P4 32-CTA 2-CTA/SM persistent GDN toggle: TF_THOR_V15_GDN_2CTA=1 (or TF_THOR_V15=1 unless explicitly =0).
pub fn v15TwoCtaWanted(specific: ?[]const u8, master: ?[]const u8) bool {
    if (specific) |s| {
        if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) return false;
        return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
    }
    const m = master orelse return false;
    return std.mem.eql(u8, m, "1") or std.ascii.eqlIgnoreCase(m, "true") or std.ascii.eqlIgnoreCase(m, "on");
}

/// Resolve the V15-P4 32-CTA 2-CTA/SM persistent kernel symbol for the selected (fast_u, fast_t, mx8) mode.
pub fn v15TwoCtaSymbol(fast_u: bool, fast_t: bool, mx8: bool) [:0]const u8 {
    if (mx8) {
        if (fast_t) return "tf_thor_gdn_v15_2cta_mx8_fasttu";
        if (fast_u) return "tf_thor_gdn_v15_2cta_mx8_fastu";
        return "tf_thor_gdn_v15_2cta_mx8";
    }
    if (fast_t) return "tf_thor_gdn_v15_2cta_fasttu";
    if (fast_u) return "tf_thor_gdn_v15_2cta_fastu";
    return "tf_thor_gdn_v15_2cta";
}

/// Exact device buffer bytes for fused MXFP8 32-elem output emission matching thor_lane.Mx8Layout.actOnly(rows, 4096).
pub fn mx8LayoutBytes(rows: usize) struct { q_bytes: usize, sf_bytes: usize } {
    const k = gdn.value_dim;
    const cp = ((k / 32) + 3) & ~@as(usize, 3);
    const rp = (rows + 127) & ~@as(usize, 127);
    return .{ .q_bytes = rows * k, .sf_bytes = rp * cp };
}

/// Opt-in single-fp16 U^T Group-2 MMA path (TF_THOR_GDN_FAST_U=1, default off).
pub fn fastUWanted(v: ?[]const u8) bool {
    return if (v) |s| std.mem.eql(u8, s, "1") else false;
}

/// 2-stage L2-hot macro-strip WY + pure tcgen05 scan for nv == 32 unless TF_THOR_GDN_STRIP=0.
pub fn stripWanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

/// Opt-in single-FP16 S path for Stage 2 scan (TF_THOR_GDN_S_FP16=1, default off; preserves exact S_hi + S_lo).
pub fn sFp16Wanted(v: ?[]const u8) bool {
    return if (v) |s| std.mem.eql(u8, s, "1") else false;
}

/// Opt-in 1-term TF32 warp MMA in Stage 1 T = (I + A)^-1 (TF_THOR_GDN_TF32_1TERM=1, default off: 2-term exact).
pub fn tf32OneTermWanted(v: ?[]const u8) bool {
    return if (v) |s| std.mem.eql(u8, s, "1") else false;
}

/// Opt-in 2-stream ping-pong overlap (TF_THOR_GDN_PINGPONG=1, default off: single 12.5 MiB buffer wins in 32 MiB L2).
pub fn pingpongWanted(v: ?[]const u8) bool {
    return if (v) |s| std.mem.eql(u8, s, "1") else false;
}

/// Chunks per L2-hot macro-strip (default 5 = 320 tokens -> 80 CTAs = 1 exact wave, 12.5 MiB, clamped to [1, strip_max_chunks]).
pub fn stripChunks(v: ?[]const u8) usize {
    const s = v orelse return strip_default_chunks;
    const parsed = std.fmt.parseInt(usize, s, 10) catch return strip_default_chunks;
    return std.math.clamp(parsed, 1, strip_max_chunks);
}

/// Skip dead s.gxs reduction/write when TF_THOR_GDN_SKIP_XS=1, or automatically when native dense out_proj is active.
pub fn skipXsWanted(v: ?[]const u8, dense_mxfp8: ?[]const u8, exl3_native: ?[]const u8) bool {
    if (v) |s| return !std.mem.eql(u8, s, "0");
    if (dense_mxfp8) |s| if (std.mem.eql(u8, s, "1")) return true;
    if (exl3_native) |s| if (std.mem.eql(u8, s, "1")) return true;
    return false;
}

/// 256-byte aligned bytes for one slot of an L2-hot macro-strip (B1+VT+TB+KT+PM slots + g63 table, NV=32).
pub fn stripPingSlotBytes(chunks: usize) usize {
    return chunks * strip_nv * strip_slot_bytes + std.mem.alignForward(usize, chunks * strip_nv * 4, 256);
}

/// Total device bytes for the L2-hot strip scratch (1 slot serial default, 2 slots when pingpong=true).
pub fn stripScratchBytes(chunks: usize, pingpong: bool) usize {
    return (if (pingpong) @as(usize, 2) else 1) * stripPingSlotBytes(chunks);
}

/// tf_thor_gdn_qk's bytes for `rows` rows: q and k bf16 of every key head ([q | k][nk][rows][dk]); fits the scratch's
/// fp32 q rows (rows x nk x dk x 4 bytes).
pub fn qkBytes(rows: usize) usize {
    return 2 * gdn.nk * rows * gdn.dk * 2;
}

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

fn launchStripPrep(sp: cuda.Function, stream: cuda.Stream, in: fused.In, r: c_int, c0: usize, sc: usize, buf_ptr: u64, g63_ptr: u64) !void {
    var p: cuda.Args = .{};
    for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt }) |v| p.add(v);
    p.add(r);
    p.add(@as(c_int, @intCast(c0)));
    p.add(@as(c_int, @intCast(sc)));
    p.add(buf_ptr);
    p.add(g63_ptr);
    try cuda.launch.launch(sp, .{ .grid = .{ .x = @intCast(sc), .y = gdn.nk }, .block = .{ .x = strip_prep_threads }, .shared = strip_prep_smem }, stream, &p);
}

fn launchStripScan(sc_fn: cuda.Function, stream: cuda.Stream, in: fused.In, st_in: u64, r: c_int, c0: usize, sc: usize, out: u64, eff_xs: u64, buf_ptr: u64, g63_ptr: u64) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ in.proj, st_in, in.state_out }) |v| a.add(v);
    a.add(r);
    a.add(@as(c_int, @intCast(c0)));
    a.add(@as(c_int, @intCast(sc)));
    a.add(in.norm);
    a.add(eps);
    for ([_]u64{ out, eff_xs, buf_ptr, g63_ptr }) |v| a.add(v);
    try cuda.launch.launch(sc_fn, .{ .grid = .{ .x = gdn.nv }, .block = .{ .x = strip_scan_threads }, .shared = strip_scan_smem }, stream, &a);
}

pub const ThorGdn = struct {
    mod: cuda.Module,
    f: cuda.Function,
    qk: cuda.Function,
    cuts_on: bool = true,
    grid_x: u32 = gdn.nv,
    shared_bytes: u32 = smem,
    persist: ?cuda.Function = null,
    persist_mx8: ?cuda.Function = null,
    persist_grid: u32 = persist_grid_x,
    persist_block: u32 = persist_threads,
    persist_shared: u32 = persist_smem,
    strip_prep: ?cuda.Function = null,
    strip_scan: ?cuda.Function = null,
    strip_buf: ?cuda.DeviceBuffer = null,
    prep_stream: ?cuda.Stream = null,
    ev_start: ?cuda.Event = null,
    ev_prep: [2]?cuda.Event = .{ null, null },
    ev_scan: [2]?cuda.Event = .{ null, null },
    strip_chunks: usize = strip_default_chunks,
    skip_xs: bool = false,

    /// The kernel on compute capability 11.0 unless TF_THOR_GDN=0; null otherwise.
    pub fn load(d: *const cuda.Driver) !?ThorGdn {
        if (!wanted(envSlice(env))) return null;
        if (!cuda.kernels.available or cuda.kernels.thor_gdn.len == 0) return null;
        if ((try d.capability(0)) != capability) return null;
        if (gdn.nk != 16 or (gdn.nv != 48 and gdn.nv != 32)) return null;
        const sfx: [:0]const u8 = if (gdn.nv == 32) "_v32" else "";
        var mod = try cuda.Module.load(d, cuda.kernels.thor_gdn);
        errdefer mod.unload();
        const fast_u_flag = fastUWanted(envSlice(fast_u_env));
        const v13_pol = resolveV13PersistPolicy(
            envSlice(v13_env),
            envSlice(v13_persist_env),
            envSlice(v13_fast_t_env),
            envSlice(v13_fast_tu_env),
        );
        const f = try mod.function("tf_thor_gdn" ++ sfx);
        try f.allowDynamicShared(smem);
        const grid_x: u32 = gdn.nv;
        const shared_bytes: u32 = smem;

        var persist: ?cuda.Function = null;
        var persist_mx8: ?cuda.Function = null;
        var persist_grid: u32 = persist_grid_x;
        var persist_block: u32 = persist_threads;
        var persist_shared: u32 = persist_smem;
        const v15_2cta_on = v15TwoCtaWanted(envSlice(v15_2cta_env), envSlice(v15_env));
        if (gdn.nv == 32 and v13_pol.persist) {
            if (v15_2cta_on) {
                const sym2_bf16 = v15TwoCtaSymbol(fast_u_flag, v13_pol.fast_t, false);
                if (mod.function(sym2_bf16)) |fp2| {
                    try fp2.allowDynamicShared(v15_2cta_smem);
                    try fp2.setAttribute(.preferred_shared_memory_carveout, 100);
                    persist = fp2;
                    persist_grid = v15_2cta_grid_x;
                    persist_block = v15_2cta_threads;
                    persist_shared = v15_2cta_smem;
                    const sym2_mx8 = v15TwoCtaSymbol(fast_u_flag, v13_pol.fast_t, true);
                    if (mod.function(sym2_mx8)) |fm2| {
                        try fm2.allowDynamicShared(v15_2cta_smem);
                        try fm2.setAttribute(.preferred_shared_memory_carveout, 100);
                        persist_mx8 = fm2;
                    } else |_| {}
                } else |_| {}
            }
            if (persist == null) {
                const sym_bf16 = persistSymbol(fast_u_flag, v13_pol.fast_t, false);
                if (mod.function(sym_bf16)) |fp| {
                    try fp.allowDynamicShared(persist_smem);
                    try fp.setAttribute(.preferred_shared_memory_carveout, 100);
                    persist = fp;
                    const sym_mx8 = persistSymbol(fast_u_flag, v13_pol.fast_t, true);
                    if (mod.function(sym_mx8)) |fm| {
                        try fm.allowDynamicShared(persist_smem);
                        try fm.setAttribute(.preferred_shared_memory_carveout, 100);
                        persist_mx8 = fm;
                    } else |_| {}
                } else |_| {}
            }
        }

        var strip_prep: ?cuda.Function = null;
        var strip_scan: ?cuda.Function = null;
        var strip_buf: ?cuda.DeviceBuffer = null;
        var prep_stream: ?cuda.Stream = null;
        var ev_start: ?cuda.Event = null;
        var ev_prep: [2]?cuda.Event = .{ null, null };
        var ev_scan: [2]?cuda.Event = .{ null, null };
        errdefer {
            if (prep_stream) |*s| s.deinit();
            if (ev_start) |*e| e.deinit();
            for (&ev_prep) |*e| if (e.*) |*ev| ev.deinit();
            for (&ev_scan) |*e| if (e.*) |*ev| ev.deinit();
            if (strip_buf) |*b| b.free();
        }
        const chunks = stripChunks(envSlice(strip_chunks_env));
        const use_pingpong = pingpongWanted(envSlice(pingpong_env));
        const skip_xs = skipXsWanted(envSlice(skip_xs_env), envSlice("TF_THOR_DENSE_MXFP8"), envSlice("TF_THOR_EXL3_DENSE_NATIVE"));
        // Only allocate v12 strip scratch when V13-F2 persistent kernel is disabled via TF_THOR_V13_F2_GDN=0.
        if (persist == null and gdn.nv == 32 and stripWanted(envSlice(strip_env))) {
            const s_fp16 = sFp16Wanted(envSlice(s_fp16_env));
            const tf32_1term = tf32OneTermWanted(envSlice(tf32_1term_env));
            const prep_fn_res = if (tf32_1term)
                (mod.function("tf_thor_gdn_wy_prep_strip_v32_tf1") catch mod.function("tf_thor_gdn_wy_prep_strip_v32"))
            else
                mod.function("tf_thor_gdn_wy_prep_strip_v32");
            const scan_sym: [:0]const u8 = if (s_fp16)
                "tf_thor_gdn_tc_scan_strip_v32_sfp16"
            else if (fast_u_flag)
                "tf_thor_gdn_tc_scan_strip_v32_fastu"
            else
                "tf_thor_gdn_tc_scan_strip_v32";
            if (prep_fn_res) |sp| {
                if (mod.function(scan_sym)) |sc| {
                    try sp.allowDynamicShared(strip_prep_smem);
                    try sp.setAttribute(.preferred_shared_memory_carveout, 100);
                    try sc.allowDynamicShared(strip_scan_smem);
                    try sc.setAttribute(.preferred_shared_memory_carveout, 100);
                    strip_buf = try cuda.DeviceBuffer.alloc(d, stripScratchBytes(chunks, use_pingpong));
                    if (use_pingpong) {
                        prep_stream = try cuda.Stream.init(d, true);
                        ev_start = try cuda.Event.init(d, false);
                        for (0..2) |i| {
                            ev_prep[i] = try cuda.Event.init(d, false);
                            ev_scan[i] = try cuda.Event.init(d, false);
                        }
                    }
                    strip_prep = sp;
                    strip_scan = sc;
                } else |_| {}
            } else |_| {}
        }
        const cuts_on = cutsWanted(envSlice(cuts_env));
        return .{
            .mod = mod,
            .f = f,
            .qk = try mod.function("tf_thor_gdn_qk" ++ sfx),
            .cuts_on = cuts_on,
            .grid_x = grid_x,
            .shared_bytes = shared_bytes,
            .persist = persist,
            .persist_mx8 = persist_mx8,
            .persist_grid = persist_grid,
            .persist_block = persist_block,
            .persist_shared = persist_shared,
            .strip_prep = strip_prep,
            .strip_scan = strip_scan,
            .strip_buf = strip_buf,
            .prep_stream = prep_stream,
            .ev_start = ev_start,
            .ev_prep = ev_prep,
            .ev_scan = ev_scan,
            .strip_chunks = chunks,
            .skip_xs = skip_xs,
        };
    }

    pub fn unload(t: *ThorGdn) void {
        if (t.prep_stream) |*s| s.deinit();
        if (t.ev_start) |*e| e.deinit();
        for (&t.ev_prep) |*e| if (e.*) |*ev| ev.deinit();
        for (&t.ev_scan) |*e| if (e.*) |*ev| ev.deinit();
        if (t.strip_buf) |*b| b.free();
        t.mod.unload();
    }

    /// True when a fused 32-elem MXFP8 output epilogue kernel is loaded (zero BF16 gout round-trip).
    pub fn supportsMx8(t: ThorGdn) bool {
        return t.persist_mx8 != null;
    }

    /// Fused MXFP8 GDN dispatch (V13-F2 persistent 16-CTA).
    pub fn launchMx8(t: ThorGdn, stream: cuda.Stream, in: fused.In, rows: usize, out_q: u64, out_sf: u64) !void {
        const r: c_int = @intCast(rows);
        const fm = t.persist_mx8 orelse return error.MissingThorGdnMx8;
        var a: cuda.Args = .{};
        for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt, in.state, in.state_out }) |v| a.add(v);
        a.add(r);
        a.add(in.norm);
        a.add(eps);
        a.add(out_q);
        a.add(out_sf);
        try cuda.launch.launch(fm, .{ .grid = .{ .x = t.persist_grid }, .block = .{ .x = t.persist_block }, .shared = t.persist_shared }, stream, &a);
    }

    /// fn_gdn_fused's launch (cuda_gdn_fused.launch) on tcgen05: out and xs, the state from in.state to in.state_out;
    /// qk = qkBytes(rows) of device scratch for the legacy pre-pass (unused by V13 persistent & v12 strip paths).
    pub fn launch(t: ThorGdn, stream: cuda.Stream, in: fused.In, rows: usize, out: u64, xs: u64, qk: u64) !void {
        const r: c_int = @intCast(rows);
        if (t.persist) |fp| {
            const eff_xs: u64 = if (t.skip_xs) 0 else xs;
            var a: cuda.Args = .{};
            for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt, in.state, in.state_out }) |v| a.add(v);
            a.add(r);
            a.add(in.norm);
            a.add(eps);
            a.add(out);
            a.add(eff_xs);
            try cuda.launch.launch(fp, .{ .grid = .{ .x = t.persist_grid }, .block = .{ .x = t.persist_block }, .shared = t.persist_shared }, stream, &a);
            return;
        }
        if (t.strip_prep) |sp| if (t.strip_scan) |sc| if (t.strip_buf) |sb| {
            const nc = (rows + 63) / 64;
            const g63_off = t.strip_chunks * strip_nv * strip_slot_bytes;
            const eff_xs: u64 = if (t.skip_xs) 0 else xs;

            if (t.prep_stream) |pstream| {
                const ev_start = t.ev_start.?;
                const ev_prep = [2]cuda.Event{ t.ev_prep[0].?, t.ev_prep[1].? };
                const ev_scan = [2]cuda.Event{ t.ev_scan[0].?, t.ev_scan[1].? };
                const n_strips = (nc + t.strip_chunks - 1) / t.strip_chunks;
                const slot_stride = stripPingSlotBytes(t.strip_chunks);

                // Opt-in 2-stream ping-pong (TF_THOR_GDN_PINGPONG=1): fork-join safe for CUDA graph capture.
                try ev_start.record(stream);
                try pstream.wait(ev_start);
                try launchStripPrep(sp, pstream, in, r, 0, @min(t.strip_chunks, nc), sb.ptr, sb.ptr + g63_off);
                try ev_prep[0].record(pstream);

                var s: usize = 0;
                while (s < n_strips) : (s += 1) {
                    const cur = s & 1;
                    const next = (s + 1) & 1;
                    if (s + 1 < n_strips) {
                        if (s >= 1) try pstream.wait(ev_scan[next]);
                        const next_c0 = (s + 1) * t.strip_chunks;
                        const next_sc = @min(t.strip_chunks, nc - next_c0);
                        const next_base = sb.ptr + next * slot_stride;
                        try launchStripPrep(sp, pstream, in, r, next_c0, next_sc, next_base, next_base + g63_off);
                        try ev_prep[next].record(pstream);
                    }
                    try stream.wait(ev_prep[cur]);
                    const cur_c0 = s * t.strip_chunks;
                    const cur_sc = @min(t.strip_chunks, nc - cur_c0);
                    const cur_base = sb.ptr + cur * slot_stride;
                    const st_in: u64 = if (s == 0) in.state else in.state_out;
                    try launchStripScan(sc, stream, in, st_in, r, cur_c0, cur_sc, out, eff_xs, cur_base, cur_base + g63_off);
                    if (s + 2 < n_strips) try ev_scan[cur].record(stream);
                }
                return;
            }

            // Default serial single-buffer L2-hot strip loop (10.0 MiB << 32 MiB Thor L2, zero helper stream!).
            var c0: usize = 0;
            while (c0 < nc) : (c0 += t.strip_chunks) {
                const cur_sc: usize = @min(t.strip_chunks, nc - c0);
                try launchStripPrep(sp, stream, in, r, c0, cur_sc, sb.ptr, sb.ptr + g63_off);
                const st_in: u64 = if (c0 == 0) in.state else in.state_out;
                try launchStripScan(sc, stream, in, st_in, r, c0, cur_sc, out, eff_xs, sb.ptr, sb.ptr + g63_off);
            }
            return;
        };
        var p: cuda.Args = .{};
        for ([_]u64{ in.proj, in.conv, in.cw }) |v| p.add(v);
        p.add(r);
        p.add(qk);
        const halves: u32 = @intCast(2 * ((rows + 63) / 64));
        try cuda.launch.launch(t.qk, .{ .grid = .{ .x = halves, .y = gdn.nk }, .block = .{ .x = 128 } }, stream, &p);
        var a: cuda.Args = .{};
        for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt, in.state, in.state_out }) |v| a.add(v);
        a.add(r);
        a.add(in.norm);
        a.add(eps);
        for ([_]u64{ out, xs, qk }) |v| a.add(v);
        try cuda.launch.launch(t.f, .{ .grid = .{ .x = t.grid_x }, .block = .{ .x = threads }, .shared = t.shared_bytes }, stream, &a);
    }

    fn copyConvWindow(stream: cuda.Stream, proj: u64, row: usize, dst_conv: u64) !void {
        const taps_minus_1: usize = gdn.taps - 1;
        std.debug.assert(row >= taps_minus_1);
        const row_bytes: usize = gdn.conv_dim * 2;
        for (0..taps_minus_1) |r| {
            const src = proj + (row - taps_minus_1 + r) * gdn.proj_width * 2;
            const dst = dst_conv + r * row_bytes;
            try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(dst, src, row_bytes, stream.handle), "cuMemcpyDtoDAsync(conv_tmp)");
        }
    }

    /// Run a lone prompt pass (with 0, 1, or 2 prompt-cache marks in `in.cuts`) by splitting at marks across tcgen05
    /// segments (>= 64 rows) and fn_gdn_fused tails (< 64 rows). Each mark's shifted conv window is already at `c.conv`.
    /// When `compact != null` (`seq.gdn_state_fmt != .f32`), FP32 kernels ALWAYS write to `in.state_out` (2 MiB FP32 scratch)
    /// and immediately convert FP32 -> compact FP16/BF16 into `c.state` (1 MiB), never passing `c.state` to FP32 kernels!
    pub fn launchCuts(t: ThorGdn, fallback: cuda.Function, stream: cuda.Stream, in: fused.In, rows: usize, out: u64, xs: u64, qk: u64, compact: ?CompactCut) !void {
        var active: [2]fused.Cut = undefined;
        var nc: usize = 0;
        for (in.cuts) |c| {
            if (c.row == 0) continue;
            if (c.conv == 0 or c.state == 0 or c.row > rows) {
                if (compact != null) return error.UnexpectedTensor;
                return fused.launch(fallback, stream, in, rows, out, xs);
            }
            if (!t.cuts_on) {
                if (compact) |cp| return fused.launchCompactCuts(fallback, stream, in, rows, out, xs, cp.rec, cp.fmt);
                return fused.launch(fallback, stream, in, rows, out, xs);
            }
            active[nc] = c;
            nc += 1;
        }
        if (nc == 0) {
            if (rows >= 64) return t.launch(stream, in, rows, out, xs, qk);
            return fused.launch(fallback, stream, in, rows, out, xs);
        }
        if (nc == 2 and active[1].row < active[0].row) std.mem.swap(fused.Cut, &active[0], &active[1]);
        const state_elems: usize = gdn.nv * gdn.dv * gdn.dk;
        const state_bytes: usize = state_elems * 4;
        var start: usize = 0;
        var cur_state = in.state;
        var cur_conv = in.conv;
        for (active[0..nc], 0..) |c, ci| {
            const stop: usize = c.row;
            const dup_next = ci + 1 < nc and active[ci + 1].row == stop;
            if (stop == start) {
                if (compact) |cp| {
                    try cp.rec.convertF32ToCompact(stream, cp.fmt, cur_state, c.state, state_elems);
                    if (stop < rows and !dup_next) {
                        try cp.rec.convertCompactToF32(stream, cp.fmt, c.state, in.state_out, state_elems);
                        cur_state = in.state_out;
                    }
                } else if (c.state != cur_state) {
                    try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(c.state, cur_state, state_bytes, stream.handle), "cuMemcpyDtoDAsync");
                }
                cur_conv = c.conv;
                continue;
            }
            const len = stop - start;
            var seg = in;
            seg.proj = in.proj + start * gdn.proj_width * 2;
            seg.conv = cur_conv;
            seg.state = cur_state;
            seg.state_out = if (compact != null) in.state_out else c.state;
            seg.cuts = .{ .{}, .{} };
            const o_off = out + start * gdn.value_dim * 2;
            const x_off = xs + start * (gdn.value_dim / 32) * 4;
            if (len >= 64) try t.launch(stream, seg, len, o_off, x_off, qk) else try fused.launch(fallback, stream, seg, len, o_off, x_off);
            if (compact) |cp| {
                try cp.rec.convertF32ToCompact(stream, cp.fmt, in.state_out, c.state, state_elems);
                if (stop < rows and !dup_next) {
                    try cp.rec.convertCompactToF32(stream, cp.fmt, c.state, in.state_out, state_elems);
                }
                cur_state = in.state_out;
            } else {
                cur_state = c.state;
            }
            start = stop;
            cur_conv = c.conv;
        }
        if (start < rows) {
            const len = rows - start;
            var seg = in;
            seg.proj = in.proj + start * gdn.proj_width * 2;
            seg.conv = cur_conv;
            seg.state = cur_state;
            seg.state_out = in.state_out;
            seg.cuts = .{ .{}, .{} };
            const o_off = out + start * gdn.value_dim * 2;
            const x_off = xs + start * (gdn.value_dim / 32) * 4;
            if (len >= 64) try t.launch(stream, seg, len, o_off, x_off, qk) else try fused.launch(fallback, stream, seg, len, o_off, x_off);
        } else if (in.state_out != cur_state) {
            try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(in.state_out, cur_state, state_bytes, stream.handle), "cuMemcpyDtoDAsync");
        }
    }

    /// V13-F2 prompt-cached MXFP8 GDN dispatch: runs 128-row-aligned bulk segments directly via `launchMx8` into
    /// `(out_q, out_sf)` (zero BF16 `out_bf16` traffic!) and uses BF16 + one tiny `quantMx8At` call ONLY for unaligned
    /// tail tiles around non-128-aligned prompt-cache cuts. Handles both FP32 and compact FP16/BF16 cut states cleanly.
    pub fn launchCutsMx8(
        t: ThorGdn,
        fallback: cuda.Function,
        stream: cuda.Stream,
        in: fused.In,
        rows: usize,
        out_bf16: u64,
        xs: u64,
        conv_tmp: u64,
        out_q: u64,
        out_sf: u64,
        compact: ?CompactCut,
        quant_ctx: anytype,
        comptime quant_fn: fn (@TypeOf(quant_ctx), cuda.Stream, u64, usize, usize, usize, u64, u64) anyerror!void,
    ) !void {
        if (!t.supportsMx8() or t.persist == null) return error.MissingThorGdnMx8;
        const plan = try planMx8Segments(rows, in.cuts);
        const state_elems: usize = gdn.nv * gdn.dv * gdn.dk;
        const state_bytes: usize = state_elems * 4;
        const sf_row_stride: usize = gdn.value_dim / 32; // 128 bytes per row in 128x4 SfAtom tiles (aligned by 128 rows)
        var cur_state = in.state;
        var cur_conv = in.conv;

        for (plan.slice()) |op| {
            switch (op) {
                .conv_tmp => |row| {
                    try copyConvWindow(stream, in.proj, row, conv_tmp);
                },
                .dup_cut => |dc| {
                    const c = plan.active[dc.cut_idx];
                    const dup_next = dc.cut_idx + 1 < plan.nc and plan.active[dc.cut_idx + 1].row == c.row;
                    if (compact) |cp| {
                        try cp.rec.convertF32ToCompact(stream, cp.fmt, cur_state, c.state, state_elems);
                        if (c.row < rows and !dup_next) {
                            try cp.rec.convertCompactToF32(stream, cp.fmt, c.state, in.state_out, state_elems);
                            cur_state = in.state_out;
                        }
                    } else if (c.state != cur_state) {
                        try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(c.state, cur_state, state_bytes, stream.handle), "cuMemcpyDtoDAsync");
                    }
                    cur_conv = c.conv;
                },
                .mx8 => |seg_op| {
                    const len = seg_op.stop - seg_op.start;
                    const cut_opt: ?fused.Cut = if (seg_op.cut_idx) |ci| plan.active[ci] else null;
                    var seg = in;
                    seg.proj = in.proj + seg_op.start * gdn.proj_width * 2;
                    seg.conv = if (seg_op.use_conv_tmp) conv_tmp else cur_conv;
                    seg.state = cur_state;
                    seg.state_out = if (cut_opt != null and compact == null) cut_opt.?.state else in.state_out;
                    seg.cuts = .{ .{}, .{} };
                    try t.launchMx8(stream, seg, len, out_q + seg_op.start * gdn.value_dim, out_sf + seg_op.start * sf_row_stride);
                    if (cut_opt) |c| {
                        const ci = seg_op.cut_idx.?;
                        const dup_next = ci + 1 < plan.nc and plan.active[ci + 1].row == c.row;
                        if (compact) |cp| {
                            try cp.rec.convertF32ToCompact(stream, cp.fmt, in.state_out, c.state, state_elems);
                            if (c.row < rows and !dup_next) {
                                try cp.rec.convertCompactToF32(stream, cp.fmt, c.state, in.state_out, state_elems);
                            }
                            cur_state = in.state_out;
                        } else {
                            cur_state = c.state;
                        }
                        cur_conv = c.conv;
                    } else {
                        cur_state = in.state_out;
                    }
                },
                .bf16 => |seg_op| {
                    const len = seg_op.stop - seg_op.start;
                    const cut_opt: ?fused.Cut = if (seg_op.cut_idx) |ci| plan.active[ci] else null;
                    var seg = in;
                    seg.proj = in.proj + seg_op.start * gdn.proj_width * 2;
                    seg.conv = if (seg_op.use_conv_tmp) conv_tmp else cur_conv;
                    seg.state = cur_state;
                    seg.state_out = if (cut_opt != null and compact == null) cut_opt.?.state else in.state_out;
                    seg.cuts = .{ .{}, .{} };
                    const o_off = out_bf16 + seg_op.start * gdn.value_dim * 2;
                    const x_off = xs + seg_op.start * sf_row_stride * 4;
                    if (len >= 64) {
                        try t.launch(stream, seg, len, o_off, x_off, conv_tmp);
                    } else {
                        try fused.launch(fallback, stream, seg, len, o_off, x_off);
                    }
                    if (cut_opt) |c| {
                        const ci = seg_op.cut_idx.?;
                        const dup_next = ci + 1 < plan.nc and plan.active[ci + 1].row == c.row;
                        if (compact) |cp| {
                            try cp.rec.convertF32ToCompact(stream, cp.fmt, in.state_out, c.state, state_elems);
                            if (c.row < rows and !dup_next) {
                                try cp.rec.convertCompactToF32(stream, cp.fmt, c.state, in.state_out, state_elems);
                            }
                            cur_state = in.state_out;
                        } else {
                            cur_state = c.state;
                        }
                        cur_conv = c.conv;
                    } else {
                        cur_state = in.state_out;
                    }
                },
                .quant_mx8 => |qop| {
                    const len = qop.stop - qop.start;
                    try quant_fn(
                        quant_ctx,
                        stream,
                        out_bf16 + qop.start * gdn.value_dim * 2,
                        gdn.value_dim,
                        len,
                        gdn.value_dim,
                        out_q + qop.start * gdn.value_dim,
                        out_sf + qop.start * sf_row_stride,
                    );
                },
            }
        }
        if (in.state_out != cur_state) {
            try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(in.state_out, cur_state, state_bytes, stream.handle), "cuMemcpyDtoDAsync");
        }
    }
};

test "the pre-pass's q and k fit the scratch's fp32 q rows" {
    for ([_]usize{ 64, 7680, 16384 }) |rows| try std.testing.expect(qkBytes(rows) <= rows * gdn.nk * gdn.dk * 4);
}

test "TF_THOR_GDN: on by default, only 0 turns it off" {
    try std.testing.expect(wanted(null));
    try std.testing.expect(wanted("1"));
    try std.testing.expect(!wanted("0"));
}

test "V13-F2 persistent 16-CTA flags, symbols, SMEM/TMEM budgets, and MXFP8 layout" {
    try std.testing.expect(v13PersistWanted(null));
    try std.testing.expect(v13PersistWanted("1"));
    try std.testing.expect(!v13PersistWanted("0"));
    try std.testing.expect(!v13FastTWanted(null, null));
    try std.testing.expect(v13FastTWanted("1", null));
    try std.testing.expect(!v13FastTWanted("0", "1"));
    try std.testing.expect(v13FastTWanted(null, "1"));
    try std.testing.expect(!fastUWanted(null));
    try std.testing.expect(fastUWanted("1"));
    try std.testing.expect(!fastUWanted("0"));

    try std.testing.expectEqualStrings("tf_thor_gdn_v13_persist", persistSymbol(false, false, false));
    try std.testing.expectEqualStrings("tf_thor_gdn_v13_persist_fastu", persistSymbol(true, false, false));
    try std.testing.expectEqualStrings("tf_thor_gdn_v13_persist_fasttu", persistSymbol(false, true, false));
    try std.testing.expectEqualStrings("tf_thor_gdn_v13_persist_fasttu", persistSymbol(true, true, false));
    try std.testing.expectEqualStrings("tf_thor_gdn_v13_persist_mx8", persistSymbol(false, false, true));
    try std.testing.expectEqualStrings("tf_thor_gdn_v13_persist_mx8_fastu", persistSymbol(true, false, true));
    try std.testing.expectEqualStrings("tf_thor_gdn_v13_persist_mx8_fasttu", persistSymbol(true, true, true));

    // Unified V13-F2 promotion + FAST_TU=0 kill-switch -> v12_strip fallback:
    try std.testing.expectEqual(V13PersistPolicy{ .persist = true, .fast_t = true }, resolveV13PersistPolicy("1", null, null, null));
    try std.testing.expectEqual(V13PersistPolicy{ .persist = true, .fast_t = true }, resolveV13PersistPolicy(null, "1", null, null));
    try std.testing.expectEqual(V13PersistPolicy{ .persist = false, .fast_t = false }, resolveV13PersistPolicy("1", null, null, "0"));
    try std.testing.expectEqual(V13PersistPolicy{ .persist = false, .fast_t = false }, resolveV13PersistPolicy("1", "0", null, null));
    try std.testing.expectEqual(V13PersistPolicy{ .persist = true, .fast_t = false }, resolveV13PersistPolicy("1", null, "0", null));
    try std.testing.expectEqual(V13PersistPolicy{ .persist = true, .fast_t = false }, resolveV13PersistPolicy(null, null, null, null));
    try std.testing.expectEqual(V13PersistPolicy{ .persist = false, .fast_t = false }, resolveV13PersistPolicy("0", null, null, null));

    // Thor sm_110a resource budgets: exact 220 KiB SMEM (<= 227 KiB opt-in), 448 / 512 TMEM cols, 16 CTAs.
    try std.testing.expectEqual(@as(u32, 16), persist_grid_x);
    try std.testing.expectEqual(@as(u32, 384), persist_threads);
    try std.testing.expectEqual(@as(u32, 225280), persist_smem);
    try std.testing.expect(persist_smem <= 220 * 1024);
    try std.testing.expect(persist_smem + 1024 <= 227 * 1024);
    try std.testing.expectEqual(@as(u32, 448), persist_tmem_cols);
    try std.testing.expect(persist_tmem_cols <= 512);

    // MXFP8 32-elem layout parity with thor_lane.Mx8Layout.actOnly(rows, 4096):
    const l513 = mx8LayoutBytes(513);
    try std.testing.expectEqual(@as(usize, 513 * gdn.value_dim), l513.q_bytes);
    try std.testing.expectEqual(@as(usize, 640 * (gdn.value_dim / 32)), l513.sf_bytes);
    const l32k = mx8LayoutBytes(32768);
    try std.testing.expectEqual(@as(usize, 32768 * gdn.value_dim), l32k.q_bytes);
    try std.testing.expectEqual(@as(usize, 32768 * (gdn.value_dim / 32)), l32k.sf_bytes);
}

test "V15-P4 32-CTA 2-CTA/SM persistent GDN flags, symbols, and SMEM/TMEM budgets" {
    try std.testing.expect(!v15TwoCtaWanted(null, null));
    try std.testing.expect(v15TwoCtaWanted("1", null));
    try std.testing.expect(v15TwoCtaWanted(null, "1"));
    try std.testing.expect(!v15TwoCtaWanted("0", "1"));
    try std.testing.expectEqualStrings("tf_thor_gdn_v15_2cta", v15TwoCtaSymbol(false, false, false));
    try std.testing.expectEqualStrings("tf_thor_gdn_v15_2cta_fastu", v15TwoCtaSymbol(true, false, false));
    try std.testing.expectEqualStrings("tf_thor_gdn_v15_2cta_fasttu", v15TwoCtaSymbol(false, true, false));
    try std.testing.expectEqualStrings("tf_thor_gdn_v15_2cta_mx8", v15TwoCtaSymbol(false, false, true));
    try std.testing.expectEqualStrings("tf_thor_gdn_v15_2cta_mx8_fastu", v15TwoCtaSymbol(true, false, true));
    try std.testing.expectEqualStrings("tf_thor_gdn_v15_2cta_mx8_fasttu", v15TwoCtaSymbol(true, true, true));
    try std.testing.expectEqual(@as(u32, 32), v15_2cta_grid_x);
    try std.testing.expectEqual(@as(u32, 256), v15_2cta_threads);
    try std.testing.expectEqual(@as(u32, 108544), v15_2cta_smem);
    try std.testing.expect(2 * (v15_2cta_smem + 1024) <= 227 * 1024);
    try std.testing.expect(2 * v15_2cta_tmem_cols <= 512);
}

test "TF_THOR_GDN_STRIP flags, L2-hot footprint, and 4/2-CTA/SM occupancy limits" {
    try std.testing.expect(stripWanted(null));
    try std.testing.expect(stripWanted("1"));
    try std.testing.expect(!stripWanted("0"));
    try std.testing.expect(!sFp16Wanted(null));
    try std.testing.expect(sFp16Wanted("1"));
    try std.testing.expect(!sFp16Wanted("0"));
    try std.testing.expect(!tf32OneTermWanted(null));
    try std.testing.expect(tf32OneTermWanted("1"));
    try std.testing.expect(!tf32OneTermWanted("0"));
    try std.testing.expect(!pingpongWanted(null));
    try std.testing.expect(pingpongWanted("1"));
    try std.testing.expect(!pingpongWanted("0"));
    try std.testing.expectEqual(@as(usize, 5), stripChunks(null));
    try std.testing.expectEqual(@as(usize, 8), stripChunks("8"));
    try std.testing.expectEqual(@as(usize, 10), stripChunks("99"));
    try std.testing.expectEqual(@as(usize, 1), stripChunks("0"));
    try std.testing.expect(!skipXsWanted(null, null, null));
    try std.testing.expect(skipXsWanted("1", null, null));
    try std.testing.expect(!skipXsWanted("0", "1", "1"));
    try std.testing.expect(skipXsWanted(null, "1", null));
    try std.testing.expect(skipXsWanted(null, null, "1"));
    // Thor 228 KiB carveout (+1 KiB driver reserved/CTA):
    // Stage 1: 54.5 KiB -> 4 CTAs/SM = 80 CTAs/wave (0% tail at sc=5!); Stage 2: 112.125 KiB -> 2 CTAs/SM (1 wave!).
    try std.testing.expectEqual(@as(u32, 55808), strip_prep_smem);
    try std.testing.expect((strip_prep_smem + 1024) * 4 <= 228 * 1024);
    try std.testing.expectEqual(@as(u32, 114816), strip_scan_smem);
    try std.testing.expect((strip_scan_smem + 1024) * 2 <= 228 * 1024);
    // Serial single-buffer default at 5 chunks = 12.5 MiB << 32 MiB Thor L2; opt-in ping-pong = 25.0 MiB < 32 MiB.
    try std.testing.expect(stripScratchBytes(strip_default_chunks, false) < 13 * 1024 * 1024);
    try std.testing.expect(stripScratchBytes(strip_default_chunks, true) < 26 * 1024 * 1024);
}

test "V13-F2 launchCutsMx8 planMx8Segments covers 0/1/2 aligned and unaligned cuts cleanly" {
    const verifyPlan = struct {
        fn check(rows: usize, cuts: [2]fused.Cut) !struct { mx8_rows: usize, bf16_rows: usize, quant_calls: usize, conv_copies: usize, cut_hits: usize } {
            const p = try planMx8Segments(rows, cuts);
            var cursor: usize = 0;
            var mx8_rows: usize = 0;
            var bf16_rows: usize = 0;
            var quant_rows: usize = 0;
            var quant_calls: usize = 0;
            var conv_copies: usize = 0;
            var cut_hits: usize = 0;
            for (p.slice()) |op| {
                switch (op) {
                    .conv_tmp => |row| {
                        try std.testing.expect(row >= gdn.taps - 1 and row == cursor and (row & 127) == 0);
                        conv_copies += 1;
                    },
                    .mx8 => |m| {
                        try std.testing.expectEqual(cursor, m.start);
                        try std.testing.expect((m.start & 127) == 0);
                        try std.testing.expect(m.stop > m.start and m.stop - m.start >= 64);
                        try std.testing.expect((m.stop & 127) == 0 or m.stop == rows);
                        mx8_rows += m.stop - m.start;
                        cursor = m.stop;
                        if (m.cut_idx != null) cut_hits += 1;
                    },
                    .bf16 => |b| {
                        try std.testing.expectEqual(cursor, b.start);
                        try std.testing.expect(b.stop > b.start);
                        bf16_rows += b.stop - b.start;
                        cursor = b.stop;
                        if (b.cut_idx != null) cut_hits += 1;
                    },
                    .dup_cut => {
                        cut_hits += 1;
                    },
                    .quant_mx8 => |q| {
                        try std.testing.expect((q.start & 127) == 0);
                        try std.testing.expect(q.stop > q.start);
                        try std.testing.expect((q.stop & 127) == 0 or q.stop == rows);
                        quant_rows += q.stop - q.start;
                        quant_calls += 1;
                    },
                }
            }
            try std.testing.expectEqual(rows, cursor);
            try std.testing.expectEqual(rows, mx8_rows + bf16_rows);
            try std.testing.expectEqual(bf16_rows, quant_rows);
            return .{ .mx8_rows = mx8_rows, .bf16_rows = bf16_rows, .quant_calls = quant_calls, .conv_copies = conv_copies, .cut_hits = cut_hits };
        }
    }.check;

    // 1. No cuts (aligned 32768 and odd 32633): 100% direct launchMx8, 0 BF16, 0 quant, 0 conv copies.
    const r0 = try verifyPlan(32768, .{ .{}, .{} });
    try std.testing.expectEqual(@as(usize, 32768), r0.mx8_rows);
    try std.testing.expectEqual(@as(usize, 0), r0.bf16_rows);
    try std.testing.expectEqual(@as(usize, 0), r0.quant_calls);
    const r0_odd = try verifyPlan(32633, .{ .{}, .{} });
    try std.testing.expectEqual(@as(usize, 32633), r0_odd.mx8_rows);
    try std.testing.expectEqual(@as(usize, 0), r0_odd.bf16_rows);

    // 2. 1 aligned cut (8192 of 16384): 100% direct launchMx8, 0 BF16, 0 quant, 0 conv copies.
    const r1_aligned = try verifyPlan(16384, .{ .{ .row = 8192, .state = 0x1000, .conv = 0x2000 }, .{} });
    try std.testing.expectEqual(@as(usize, 16384), r1_aligned.mx8_rows);
    try std.testing.expectEqual(@as(usize, 0), r1_aligned.bf16_rows);
    try std.testing.expectEqual(@as(usize, 0), r1_aligned.quant_calls);
    try std.testing.expectEqual(@as(usize, 0), r1_aligned.conv_copies);
    try std.testing.expectEqual(@as(usize, 1), r1_aligned.cut_hits);

    // 3. 1 unaligned cut (32763 of 32768): 32640 rows direct launchMx8 (99.6%), 128 rows BF16 + 1 quantMx8At!
    const r1_unaligned = try verifyPlan(32768, .{ .{ .row = 32763, .state = 0x1000, .conv = 0x2000 }, .{} });
    try std.testing.expectEqual(@as(usize, 32640), r1_unaligned.mx8_rows);
    try std.testing.expectEqual(@as(usize, 128), r1_unaligned.bf16_rows);
    try std.testing.expectEqual(@as(usize, 1), r1_unaligned.quant_calls);
    try std.testing.expectEqual(@as(usize, 1), r1_unaligned.conv_copies);
    try std.testing.expectEqual(@as(usize, 1), r1_unaligned.cut_hits);

    // 4. 2 cuts (8192 and 16379 of 16384, passed unsorted): 16256 rows direct launchMx8 (99.2%), 128 rows BF16 + 1 quantMx8At!
    const r2 = try verifyPlan(16384, .{
        .{ .row = 16379, .state = 0x3000, .conv = 0x4000 },
        .{ .row = 8192, .state = 0x1000, .conv = 0x2000 },
    });
    try std.testing.expectEqual(@as(usize, 16256), r2.mx8_rows);
    try std.testing.expectEqual(@as(usize, 128), r2.bf16_rows);
    try std.testing.expectEqual(@as(usize, 1), r2.quant_calls);
    try std.testing.expectEqual(@as(usize, 1), r2.conv_copies);
    try std.testing.expectEqual(@as(usize, 2), r2.cut_hits);

    // 5. Early unaligned cut (100 of 16384): closes [0..128) in 1 quant call, then 16256 rows direct launchMx8!
    const r_early = try verifyPlan(16384, .{ .{ .row = 100, .state = 0x1000, .conv = 0x2000 }, .{} });
    try std.testing.expectEqual(@as(usize, 16256), r_early.mx8_rows);
    try std.testing.expectEqual(@as(usize, 128), r_early.bf16_rows);
    try std.testing.expectEqual(@as(usize, 1), r_early.quant_calls);
    try std.testing.expectEqual(@as(usize, 1), r_early.conv_copies);

    // 6. P0 regression (live v13.1.2 2-cut worst case): BOTH cuts fall mid-128-row tile -> 13 ops (must fit Mx8Plan.ops[16]!).
    const r_worst = try verifyPlan(768, .{
        .{ .row = 129, .state = 0x1000, .conv = 0x2000 },
        .{ .row = 385, .state = 0x3000, .conv = 0x4000 },
    });
    const p_worst = try planMx8Segments(768, .{
        .{ .row = 129, .state = 0x1000, .conv = 0x2000 },
        .{ .row = 385, .state = 0x3000, .conv = 0x4000 },
    });
    try std.testing.expectEqual(@as(usize, 13), p_worst.len);
    try std.testing.expectEqual(@as(usize, 512), r_worst.mx8_rows);
    try std.testing.expectEqual(@as(usize, 256), r_worst.bf16_rows);
    try std.testing.expectEqual(@as(usize, 2), r_worst.quant_calls);
    try std.testing.expectEqual(@as(usize, 4), r_worst.conv_copies);
    try std.testing.expectEqual(@as(usize, 2), r_worst.cut_hits);
}

test "V13-F4/F2 mock-driver launchCuts and launchCutsMx8 enforce FP16-S cut conversion ordering and zero OOB" {
    const Event = struct {
        kind: enum { launch, memcpy },
        fn_id: usize = 0,
        a0: u64 = 0,
        a1: u64 = 0,
        a5: u64 = 0,
        a6: u64 = 0,
        rows: i32 = 0,
        dst: u64 = 0,
        src: u64 = 0,
        bytes: usize = 0,
    };
    const Mock = struct {
        var log: [32]Event = undefined;
        var len: usize = 0;

        fn reset() void {
            len = 0;
        }
        fn readU64(p: ?*anyopaque) u64 {
            const ptr: *const u64 = @ptrCast(@alignCast(p.?));
            return ptr.*;
        }
        fn readI32(p: ?*anyopaque) i32 {
            const ptr: *const i32 = @ptrCast(@alignCast(p.?));
            return ptr.*;
        }
        fn launchKernel(
            f: cuda.abi.Function,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: cuda.abi.Stream,
            params: ?[*]?*anyopaque,
            _: ?[*]?*anyopaque,
        ) callconv(.c) cuda.abi.Result {
            const id: usize = @intFromPtr(f);
            const ps = params.?;
            var ev: Event = .{ .kind = .launch, .fn_id = id };
            if (id == 0xF216 or id == 0x16F2) {
                // convertF32ToCompact / convertCompactToF32: (src, dst, n_elems)
                ev.a0 = readU64(ps[0]);
                ev.a1 = readU64(ps[1]);
                ev.rows = readI32(ps[2]);
            } else {
                // persist / persist_mx8 / fn_gdn_fused: (proj, conv, cw, a_log, dt, state, state_out, rows, ...)
                ev.a0 = readU64(ps[0]);
                ev.a1 = readU64(ps[1]);
                ev.a5 = readU64(ps[5]);
                ev.a6 = readU64(ps[6]);
                ev.rows = readI32(ps[7]);
            }
            log[len] = ev;
            len += 1;
            return 0;
        }
        fn memcpyDtoDAsync(dst: cuda.abi.DevicePtr, src: cuda.abi.DevicePtr, bytes: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            log[len] = .{ .kind = .memcpy, .dst = dst, .src = src, .bytes = bytes };
            len += 1;
            return 0;
        }
    };

    var driver: cuda.Driver = undefined;
    driver.api.cuLaunchKernel = Mock.launchKernel;
    driver.api.cuMemcpyDtoDAsync_v2 = Mock.memcpyDtoDAsync;
    const stream: cuda.Stream = .{ .d = &driver, .handle = null };

    const fn_persist: cuda.Function = .{ .d = &driver, .handle = @ptrFromInt(0x1001) };
    const fn_persist_mx8: cuda.Function = .{ .d = &driver, .handle = @ptrFromInt(0x1002) };
    const fn_fallback: cuda.Function = .{ .d = &driver, .handle = @ptrFromInt(0x1003) };
    const fn_f32_to_f16: cuda.Function = .{ .d = &driver, .handle = @ptrFromInt(0xF216) };
    const fn_f16_to_f32: cuda.Function = .{ .d = &driver, .handle = @ptrFromInt(0x16F2) };

    var tg: ThorGdn = undefined;
    tg.cuts_on = true;
    tg.persist = fn_persist;
    tg.persist_mx8 = fn_persist_mx8;
    tg.strip_prep = null;
    tg.strip_scan = null;
    tg.strip_buf = null;
    tg.skip_xs = true;

    var rec: recover.RecoverSsm = undefined;
    rec.f32_to_f16 = fn_f32_to_f16;
    rec.f16_to_f32 = fn_f16_to_f32;
    const compact: CompactCut = .{ .rec = rec, .fmt = .f16 };

    const s_f32: u64 = 0xAA00_0000;
    const cut0_state: u64 = 0xBB00_0000;
    const cut0_conv: u64 = 0xBB10_0000;
    const cut1_state: u64 = 0xCC00_0000;
    const cut1_conv: u64 = 0xCC10_0000;
    const proj_ptr: u64 = 0x1000_0000;
    const conv_ptr: u64 = 0x2000_0000;
    const conv_tmp: u64 = 0x3000_0000;
    const out_bf16: u64 = 0x4000_0000;
    const out_q: u64 = 0x5000_0000;
    const out_sf: u64 = 0x6000_0000;

    const in2: fused.In = .{
        .proj = proj_ptr,
        .conv = conv_ptr,
        .cw = 0x11,
        .a_log = 0x22,
        .dt = 0x33,
        .state = s_f32,
        .state_out = s_f32,
        .norm = 0x44,
        .heads = .full,
        .cuts = .{
            .{ .row = 8192, .state = cut0_state, .conv = cut0_conv },
            .{ .row = 16379, .state = cut1_state, .conv = cut1_conv },
        },
    };

    // Case A: launchCuts with FP16 compact state and 2 cuts (8192 and 16379 of 16384).
    Mock.reset();
    try tg.launchCuts(fn_fallback, stream, in2, 16384, out_bf16, 0x7000, conv_tmp, compact);
    try std.testing.expectEqual(@as(usize, 7), Mock.len);
    // 1) persist [0..8192) into s_f32 -> 2) f32_to_f16(s_f32 -> cut0_state) -> 3) f16_to_f32(cut0_state -> s_f32)
    try std.testing.expectEqual(@as(usize, 0x1001), Mock.log[0].fn_id);
    try std.testing.expectEqual(s_f32, Mock.log[0].a5);
    try std.testing.expectEqual(s_f32, Mock.log[0].a6);
    try std.testing.expectEqual(@as(i32, 8192), Mock.log[0].rows);
    try std.testing.expectEqual(@as(usize, 0xF216), Mock.log[1].fn_id);
    try std.testing.expectEqual(s_f32, Mock.log[1].a0);
    try std.testing.expectEqual(cut0_state, Mock.log[1].a1);
    try std.testing.expectEqual(@as(usize, 0x16F2), Mock.log[2].fn_id);
    try std.testing.expectEqual(cut0_state, Mock.log[2].a0);
    try std.testing.expectEqual(s_f32, Mock.log[2].a1);
    // 4) persist [8192..16379) into s_f32 -> 5) f32_to_f16(s_f32 -> cut1_state) -> 6) f16_to_f32(cut1_state -> s_f32) -> 7) fallback [16379..16384)
    try std.testing.expectEqual(@as(usize, 0x1001), Mock.log[3].fn_id);
    try std.testing.expectEqual(s_f32, Mock.log[3].a6);
    try std.testing.expectEqual(@as(i32, 8187), Mock.log[3].rows);
    try std.testing.expectEqual(@as(usize, 0xF216), Mock.log[4].fn_id);
    try std.testing.expectEqual(cut1_state, Mock.log[4].a1);
    try std.testing.expectEqual(@as(usize, 0x16F2), Mock.log[5].fn_id);
    try std.testing.expectEqual(@as(usize, 0x1003), Mock.log[6].fn_id);
    try std.testing.expectEqual(@as(i32, 5), Mock.log[6].rows);
    for (Mock.log[0..Mock.len]) |ev| {
        try std.testing.expect(ev.kind != .memcpy); // ZERO 2 MiB memcpy into 1 MiB FP16 cut states!
        if (ev.fn_id == 0x1001 or ev.fn_id == 0x1003) {
            try std.testing.expect(ev.a5 != cut0_state and ev.a5 != cut1_state);
            try std.testing.expect(ev.a6 != cut0_state and ev.a6 != cut1_state);
        }
    }

    // Case B: launchCutsMx8 with FP16 compact state and 2 cuts (8192 and 16379 of 16384).
    const QuantRec = struct {
        calls: usize = 0,
        last_x: u64 = 0,
        last_m: usize = 0,
        last_q: u64 = 0,
        last_sf: u64 = 0,
        fn call(self: *@This(), _: cuda.Stream, x: u64, ldx: usize, m: usize, k: usize, oq: u64, osf: u64) !void {
            try std.testing.expectEqual(@as(usize, gdn.value_dim), ldx);
            try std.testing.expectEqual(@as(usize, gdn.value_dim), k);
            self.calls += 1;
            self.last_x = x;
            self.last_m = m;
            self.last_q = oq;
            self.last_sf = osf;
        }
    };
    var qrec: QuantRec = .{};
    Mock.reset();
    try tg.launchCutsMx8(fn_fallback, stream, in2, 16384, out_bf16, 0x7000, conv_tmp, out_q, out_sf, compact, &qrec, QuantRec.call);
    // Verify exact quant call: 1 call on [16256..16384) (128 rows)!
    try std.testing.expectEqual(@as(usize, 1), qrec.calls);
    try std.testing.expectEqual(@as(usize, 128), qrec.last_m);
    try std.testing.expectEqual(out_bf16 + 16256 * gdn.value_dim * 2, qrec.last_x);
    try std.testing.expectEqual(out_q + 16256 * gdn.value_dim, qrec.last_q);
    try std.testing.expectEqual(out_sf + 16256 * (gdn.value_dim / 32), qrec.last_sf);
    // Verify 3 conv_tmp copies (rows 16253, 16254, 16255) and ZERO FP32 writes to cut0_state/cut1_state!
    var mx8_calls: usize = 0;
    var conv_memcpys: usize = 0;
    var f32_to_f16_calls: usize = 0;
    for (Mock.log[0..Mock.len]) |ev| {
        if (ev.kind == .memcpy) {
            try std.testing.expectEqual(@as(usize, gdn.conv_dim * 2), ev.bytes);
            try std.testing.expect(ev.dst != cut0_state and ev.dst != cut1_state);
            conv_memcpys += 1;
        } else {
            if (ev.fn_id == 0x1002) mx8_calls += 1;
            if (ev.fn_id == 0xF216) f32_to_f16_calls += 1;
            if (ev.fn_id == 0x1001 or ev.fn_id == 0x1002 or ev.fn_id == 0x1003) {
                try std.testing.expect(ev.a5 != cut0_state and ev.a5 != cut1_state);
                try std.testing.expect(ev.a6 != cut0_state and ev.a6 != cut1_state);
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 2), mx8_calls); // [0..8192) and [8192..16256)
    try std.testing.expectEqual(@as(usize, 3), conv_memcpys); // 3 rows into conv_tmp for row 16256
    try std.testing.expectEqual(@as(usize, 2), f32_to_f16_calls); // cut0_state + cut1_state
}
