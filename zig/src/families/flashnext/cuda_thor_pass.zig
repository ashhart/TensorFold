//! AGX Thor (sm_110) prompt-pass dispatch helpers: keeps cuda_batch.zig concise while gating all Thor kernels on
//! compute capability 11.0, full head geometry, unpaged caches, standard 11 MoE slots, and TF_THOR_* kill switches.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const parts = @import("cuda_batch_state.zig");
const thor_hc = @import("cuda_thor_hc.zig");
const thor_scores = @import("cuda_thor_scores.zig");
const thor_select = @import("cuda_thor_select.zig");
const kv_nvfp4 = @import("cuda_kv_nvfp4.zig");
const Heads = @import("cuda_heads.zig").Heads;

const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;

fn isPrompt(pass: anytype) bool {
    const T = switch (@typeInfo(@TypeOf(pass))) {
        .pointer => |p| p.child,
        else => @TypeOf(pass),
    };
    return if (@hasField(T, "hooks")) pass.hooks.prompt else false;
}

/// Whether Thor's hyper-connection writebacks and/or readouts own this call (prompt passes only; decode/verify keeps C1 bits).
pub fn hcActive(pass: anytype, n: usize) bool {
    if (!isPrompt(pass) or !@hasField(@TypeOf(pass.k.*), "thor_hc")) return false;
    return pass.k.thor_hc != null and n >= thor_hc.min_rows and pass.s.slots == wt.slots;
}

/// Pending MoE output writeback via thor_hc when active; returns true if handled.
pub fn writebackMoe(pass: anytype, r0: usize, n: usize, h: u64, pss: u64, inj: u64, y: u64, wts: u64) !bool {
    const th = pass.k.thor_hc orelse return false;
    if (!isPrompt(pass) or n < thor_hc.min_rows or pass.s.slots != wt.slots) return false;
    const shared: u64 = if (pass.shared_direct) pass.s.shared_out + r0 * dims * 4 else 0;
    const y16 = pass.y16;
    pass.shared_direct = false;
    pass.y16 = false;
    try th.writebackMoe(pass.stream, h, pss, inj, y, wts, shared, n, y16);
    return true;
}

/// Post-GDN/attn slices writeback via thor_hc when active; returns true if handled.
pub fn writebackSlices(pass: anytype, stride: usize, n: usize, count: usize, zero: bool) !bool {
    const th = pass.k.thor_hc orelse return false;
    if (!isPrompt(pass) or n < thor_hc.min_rows or pass.s.slots != wt.slots) return false;
    const s = pass.s;
    try th.writebackSlices(pass.stream, s.h, s.pss, s.part, s.inj, stride, n, count, zero);
    return true;
}

/// Widen routed slots from bf16 to fp32 in place when another reader of `s.y` precedes thor_hc.writebackMoe.
pub fn settleY16(pass: anytype, r0: usize, n: usize) !void {
    if (!pass.y16) return;
    pass.y16 = false;
    const y = pass.s.y + r0 * pass.s.slots * dims * 4;
    if (pass.k.thor_hc) |th| return th.widenY16(pass.stream, y, n);
    if (dims == 2048) {
        const glue = pass.tri.own orelse return error.NativeGlueRequired;
        return glue.y16WidenD8(pass.stream, y, n, pass.s.slots);
    }
    return error.NativeGlueRequired;
}

/// Scatter shared_out into `s.y`'s last slot when another reader of `s.y` precedes thor_hc.writebackMoe.
pub fn settleShared(pass: anytype, r0: usize, n: usize) !void {
    if (!pass.shared_direct) return;
    pass.shared_direct = false;
    const glue = pass.tri.own orelse return error.NativeGlueRequired;
    try glue.sharedScatter(pass.stream, pass.s.shared_out + r0 * dims * 4, pass.s.y + r0 * pass.s.slots * dims * 4, n, dims, pass.s.slots);
}

/// L2-hot fused (writeback -> HC down -> HC upmix) strip height via TF_THOR_HC_WB_STRIP (0: off; e.g. 1280 = 20 MiB H).
pub fn wbStripRows() usize {
    const raw = std.c.getenv("TF_THOR_HC_WB_STRIP") orelse return 0;
    const v = std.fmt.parseInt(usize, std.mem.span(raw), 10) catch return 0;
    if (v == 0) return 0;
    return @max(@as(usize, 256), v & ~@as(usize, 127));
}

fn hcCanRun(pass: anytype, hc_w: wt.HcW, n: usize, keep: parts.HcKeep) ?struct { th: thor_hc.ThorHc, down: cuda.qmmf.Weight, up: cuda.qmmf.Weight } {
    const th = pass.k.thor_hc orelse return null;
    if (!isPrompt(pass)) return null;
    const down = hc_w.down.native orelse return null;
    const up = hc_w.up.native orelse return null;
    const down_ok = down.mode == .bf16 or (thor_hc.is_d8 and down.mode == .mxfp8 and down.scale == 1.0) or (thor_hc.is_d8 and down.mode == .rht4 and down.row_scales != 0 and th.tile_rht4 != null);
    const up_ok = up.mode == .bf16 or (thor_hc.is_d8 and up.mode == .mxfp8 and up.scale == 1.0) or (thor_hc.is_d8 and up.mode == .rht4 and up.row_scales != 0 and th.tile_rht4 != null);
    if (!down_ok or !up_ok) return null;
    if (!std.meta.eql(keep, parts.HcKeep{}) or pass.s.slots != wt.slots) return null;
    if (!thor_hc.ThorHc.takes(n, pass.s.cap * wide * 2)) return null;
    return .{ .th = th, .down = down, .up = up };
}

/// L2-hot stripped (wb_moe -> attn_hc.down -> attn_hc.upmix) keeping each H_strip (<=20 MiB) hot in Thor's 32 MiB L2.
pub fn wbAndReadoutMoe(pass: anytype, hc_w: wt.HcW, n: usize, keep: parts.HcKeep) !bool {
    if (pass.pending == null or pass.pending_f32) return false;
    const strip = wbStripRows();
    if (strip == 0 or n <= strip) return false;
    const ok = hcCanRun(pass, hc_w, n, keep) orelse return false;
    const s = pass.s;
    const pss_row_bytes: usize = @import("cuda_batch.zig").pss_n * 4;
    const y16 = pass.y16;
    const sh_direct = pass.shared_direct;
    pass.pending = null;
    pass.shared_direct = false;
    pass.y16 = false;
    var r0: usize = 0;
    while (r0 < n) {
        const m = @min(strip, n - r0);
        const h_s = s.h + r0 * wide * 2;
        const pss_s = s.pss + r0 * pss_row_bytes;
        const inj_s = s.inj + r0 * streams * 2;
        const y_s = s.y + r0 * s.slots * dims * 4;
        const wts_s = s.wts + r0 * s.slots * 4;
        const sh_s: u64 = if (sh_direct) s.shared_out + r0 * dims * 4 else 0;
        const inj_out = if (hc_w.has_inj == 1) inj_s else s.dummy;
        try ok.th.writebackMoe(pass.stream, h_s, pss_s, inj_s, y_s, wts_s, sh_s, m, y16);
        try ok.th.run(pass.stream, h_s, pss_s, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj_out, s.mixed + r0 * dims * 2, s.xsm + r0 * (dims / 32) * 4, m, s.hc_up);
        r0 += m;
    }
    return true;
}

/// L2-hot stripped (wb_slices -> mlp_hc.down -> mlp_hc.upmix) keeping each H_strip (<=20 MiB) hot in Thor's 32 MiB L2.
pub fn wbAndReadoutSlices(pass: anytype, hc_w: wt.HcW, stride: usize, n: usize, count: usize, zero: bool, keep: parts.HcKeep) !bool {
    const strip = wbStripRows();
    if (strip == 0 or n <= strip) return false;
    const ok = hcCanRun(pass, hc_w, n, keep) orelse return false;
    const s = pass.s;
    const pss_row_bytes: usize = @import("cuda_batch.zig").pss_n * 4;
    var r0: usize = 0;
    while (r0 < n) {
        const m = @min(strip, n - r0);
        const h_s = s.h + r0 * wide * 2;
        const pss_s = s.pss + r0 * pss_row_bytes;
        const inj_s = s.inj + r0 * streams * 2;
        const br_s = s.part + r0 * dims * 4;
        const inj_out = if (hc_w.has_inj == 1) inj_s else s.dummy;
        try ok.th.writebackSlices(pass.stream, h_s, pss_s, br_s, inj_s, stride, m, count, zero);
        try ok.th.run(pass.stream, h_s, pss_s, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj_out, s.mixed + r0 * dims * 2, s.xsm + r0 * (dims / 32) * 4, m, s.hc_up);
        r0 += m;
    }
    return true;
}

/// Prompt HC read-out via thor_hc when active; returns true if handled.
pub fn readoutHc(pass: anytype, hc_w: wt.HcW, r0: usize, n: usize, keep: parts.HcKeep) !bool {
    const ok = hcCanRun(pass, hc_w, n, keep) orelse return false;
    const s = pass.s;
    const h = s.h + r0 * wide * 2;
    const pss = s.pss + r0 * @import("cuda_batch.zig").pss_n * 4;
    const inj = if (hc_w.has_inj == 1) s.inj + r0 * streams * 2 else s.dummy;
    try ok.th.run(pass.stream, h, pss, hc_w.scale.ptr, ok.down, ok.up, hc_w.n_down, inj, s.mixed + r0 * dims * 2, s.xsm + r0 * (dims / 32) * 4, n, s.hc_up);
    return true;
}

/// Whether routed NVFP4 down projection writes V_Y16 bf16 slots directly for writeback (prompt passes only).
pub fn wantsY16(pass: anytype, world: usize, n: usize, pt: usize, l: cuda.experts.Layer) bool {
    if (!isPrompt(pass)) return false;
    const t = pass.k.thor orelse return false;
    const ok_wb = if (pass.k.thor_hc) |th| th.slots == .bf16 else (dims == 2048 and pass.k.thor_moe_slots == .bf16 and pass.tri.writebackOwned());
    return ok_wb and t.y16 != null and world == 1 and n >= thor_hc.min_rows and pass.s.slots == wt.slots and (pt >= 64 or (pt == 32 and t.b36_32 != null)) and cuda.thor_experts.Thor.takes(l, .down_f32);
}

/// Whether shared expert down skips scatter so writeback reads s.shared_out directly (prompt passes only).
pub fn wantsSharedDirect(pass: anytype, st: cuda.Stream, world: usize, n: usize) bool {
    if (!isPrompt(pass)) return false;
    const ok_lean = if (pass.k.thor_hc) |th| th.lean else (dims == 2048 and pass.k.thor_hc_lean and pass.tri.writebackOwned());
    return ok_lean and st.handle == pass.stream.handle and world == 1 and n >= thor_hc.min_rows and pass.s.slots == wt.slots;
}

/// Prompt/decode indexer block scores: tcgen05 for prompts, coalesced bit-exact warp-sum for NVFP4 decode; returns true if handled.
pub fn scores(pass: anytype, iq: u64, pooled: u64, pos: u64, sc: u64, nb: usize, m: usize, blocks: usize, n: usize, h: Heads, pg: anytype) !bool {
    if (pass.k.thor_scores) |ts| if (n >= thor_scores.min_rows and pg.pt == 0 and h.eql(.full)) {
        try ts.run(pass.stream, iq, pooled, pos, sc, nb, m, blocks);
        return true;
    };
    if (pass.seq.kv_nvfp4 and m <= 4 and h.eql(.full)) if (pass.k.kv_nvfp4) |kv4| {
        try kv4.qsaScoresDec(pass.stream, iq, pooled, pos, sc, nb, m, blocks, pg);
        return true;
    };
    return false;
}

/// QSA block selection: bit-exact thor radix select for prompts and long-context NVFP4 decode, else fn_qsa_select.
pub fn select(pass: anytype, a: *cuda.Args, n: usize, m: usize, blocks: usize) !void {
    if (pass.k.thor_select) |ts| if (n >= thor_select.min_rows or (pass.seq.kv_nvfp4 and blocks >= kv_nvfp4.decode_select_min_blocks)) {
        return ts.run(pass.stream, a, m, blocks);
    };
    try cuda.launch.launch(pass.k.select, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 1024 } }, pass.stream, a);
}

/// Split-KV attention chunks: native sm_110a NVFP4 when seq.kv_nvfp4 is active, else BF16 glue.
pub fn attnChunks(pass: anytype, q: u64, kc: u64, vc: u64, pos: u64, po: u64, pm: u64, pl: u64, ids: u64, nk: u64, sparse: u64, m: usize, h: Heads, chunks: usize, qsa: bool, pg: anytype) !void {
    if (pass.seq.kv_nvfp4) {
        return pass.k.kv_nvfp4.?.attnChunks(pass.stream, q, kc, vc, pos, po, pm, pl, ids, nk, sparse, m, h, chunks, qsa, pg);
    }
    return pass.tri.attnChunks(q, kc, vc, pos, po, pm, pl, ids, nk, sparse, m, h, chunks, qsa, pg);
}

/// Prompt fused attention dispatch: NVFP4 tcgen05/fused when seq.kv_nvfp4, else FA4/thor_attn/portable BF16.
pub fn attnFused(pass: anytype, ai: usize, q0: u64, kc: u64, vc: u64, p0: u64, o0: u64, g0: usize, gm: usize, h: Heads, pg: anytype) !void {
    const s = pass.s;
    if (pass.k.attn_prof) |pf| try pf.begin(pass.stream);
    var path: []const u8 = "fused";
    if (pass.seq.kv_nvfp4) {
        const keys = pass.pos0 + g0 + gm;
        if (pass.k.thor_attn != null and h.eql(.full) and try pass.k.thor_attn.?.runKv4(pass.stream, q0, kc, vc, p0, o0, s.qids, s.qnk, s.qspr, gm, h.kv, keys, pass.seq.cap, pg)) {
            path = "thor_kv4";
        } else {
            try pass.k.kv_nvfp4.?.attnFused(pass.stream, q0, kc, vc, p0, o0, s.qids, s.qnk, s.qspr, gm, h, pg);
            path = "kv4_fused";
        }
        if (pass.k.attn_prof) |pf| try pf.end(pass.stream, ai, pass.pos0 + g0, gm, path);
        return;
    }
    var fu_ok = false;
    if (pass.k.fa4_union) |*fu| {
        const keys = pass.pos0 + g0 + gm;
        const why: ?[]const u8 = if (pg.pt != 0) "paged cache" else if (!h.eql(.full)) "split heads" else fu.refusal(gm, keys, pass.seq.cap);
        if (why) |r| std.debug.print("FA4U-FALLBACK ai={d} pos={d} rows={d} keys={d} cap={d} reason={s}\n", .{ ai, pass.pos0 + g0, gm, keys, pass.seq.cap, r }) else fu_ok = true;
    }
    if (fu_ok) {
        try pass.k.fa4_union.?.run(pass.stream, q0, kc, vc, p0, o0, s.qids, s.qnk, s.qspr, gm, h.kv, pass.seq.cap);
        path = "fa4u";
    } else if (pass.k.thor_attn != null and pg.pt == 0 and h.eql(.full)) {
        try pass.k.thor_attn.?.run(pass.stream, q0, kc, vc, p0, o0, s.qids, s.qnk, s.qspr, gm, h.kv, pass.pos0 + g0 + gm, pass.seq.cap);
        path = "thor";
    } else try pass.tri.attnFused(q0, kc, vc, p0, o0, s.qids, s.qnk, s.qspr, gm, h, pg);
    if (pass.k.attn_prof) |pf| try pf.end(pass.stream, ai, pass.pos0 + g0, gm, path);
}
