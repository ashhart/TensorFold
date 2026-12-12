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
const eps = @import("cuda_prompt_wt.zig").eps;

pub const env = "TF_THOR_GDN";
pub const cuts_env = "TF_THOR_GDN_CUTS";
pub const v13_env = "TF_THOR_V13";
pub const v13_persist_env = "TF_THOR_V13_F2_GDN";
pub const v13_fast_t_env = "TF_THOR_V13_GDN_FAST_T";
pub const v13_fast_tu_env = "TF_THOR_V13_GDN_FAST_TU";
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
        if (gdn.nv == 32 and v13_pol.persist) {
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

    /// True when the V13-F2 fused 32-elem MXFP8 output epilogue kernel is loaded (zero BF16 gout round-trip).
    pub fn supportsMx8(t: ThorGdn) bool {
        return t.persist_mx8 != null;
    }

    /// Single-launch V13-F2 persistent GDN emitting out_proj's MXFP8 activation (E4M3 + 128x4 swizzled UE8M0) directly.
    pub fn launchMx8(t: ThorGdn, stream: cuda.Stream, in: fused.In, rows: usize, out_q: u64, out_sf: u64) !void {
        const fm = t.persist_mx8 orelse return error.MissingThorGdnMx8;
        const r: c_int = @intCast(rows);
        var a: cuda.Args = .{};
        for ([_]u64{ in.proj, in.conv, in.cw, in.a_log, in.dt, in.state, in.state_out }) |v| a.add(v);
        a.add(r);
        a.add(in.norm);
        a.add(eps);
        a.add(out_q);
        a.add(out_sf);
        try cuda.launch.launch(fm, .{ .grid = .{ .x = persist_grid_x }, .block = .{ .x = persist_threads }, .shared = persist_smem }, stream, &a);
    }

    /// fn_gdn_fused's launch (cuda_gdn_fused.launch) on tcgen05: out and xs, the state from in.state to in.state_out;
    /// qk = qkBytes(rows) of device scratch for the legacy pre-pass (unused by V13-F2 persistent & v12 strip paths).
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
            try cuda.launch.launch(fp, .{ .grid = .{ .x = persist_grid_x }, .block = .{ .x = persist_threads }, .shared = persist_smem }, stream, &a);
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

    /// Run a lone prompt pass (with 0, 1, or 2 prompt-cache marks in `in.cuts`) by splitting at marks across tcgen05
    /// segments (>= 64 rows) and fn_gdn_fused tails (< 64 rows). Each mark's shifted conv window is already at `c.conv`.
    pub fn launchCuts(t: ThorGdn, fallback: cuda.Function, stream: cuda.Stream, in: fused.In, rows: usize, out: u64, xs: u64, qk: u64) !void {
        var active: [2]fused.Cut = undefined;
        var nc: usize = 0;
        for (in.cuts) |c| {
            if (c.row == 0) continue;
            if (!t.cuts_on or c.conv == 0 or c.state == 0 or c.row > rows) return fused.launch(fallback, stream, in, rows, out, xs);
            active[nc] = c;
            nc += 1;
        }
        if (nc == 0) {
            if (rows >= 64) return t.launch(stream, in, rows, out, xs, qk);
            return fused.launch(fallback, stream, in, rows, out, xs);
        }
        if (nc == 2 and active[1].row < active[0].row) std.mem.swap(fused.Cut, &active[0], &active[1]);
        const state_bytes: usize = gdn.nv * gdn.dv * gdn.dk * 4;
        var start: usize = 0;
        var cur_state = in.state;
        var cur_conv = in.conv;
        for (active[0..nc]) |c| {
            const stop: usize = c.row;
            if (stop == start) {
                if (c.state != cur_state) try stream.d.check(stream.d.api.cuMemcpyDtoDAsync_v2(c.state, cur_state, state_bytes, stream.handle), "cuMemcpyDtoDAsync");
                cur_conv = c.conv;
                continue;
            }
            const len = stop - start;
            var seg = in;
            seg.proj = in.proj + start * gdn.proj_width * 2;
            seg.conv = cur_conv;
            seg.state = cur_state;
            seg.state_out = c.state;
            seg.cuts = .{ .{}, .{} };
            const o_off = out + start * gdn.value_dim * 2;
            const x_off = xs + start * (gdn.value_dim / 32) * 4;
            if (len >= 64) try t.launch(stream, seg, len, o_off, x_off, qk) else try fused.launch(fallback, stream, seg, len, o_off, x_off);
            start = stop;
            cur_state = c.state;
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
