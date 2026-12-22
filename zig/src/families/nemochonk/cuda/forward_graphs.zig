//! CUDA Graph capture and replay cache for NemoChonk decode, verify, and fused MTP steps.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const taps_mod = @import("taps.zig");
const State = @import("state.zig").State;
const Scratch = @import("round.zig").Scratch;
const fwd = @import("forward.zig");

const Stream = cuda.Stream;
const ForwardOpts = fwd.ForwardOpts;
const encodeTarget = fwd.encodeTarget;
const encodeMtpEx = fwd.encodeMtpEx;
const encodeFusedMtpVerifyEx = fwd.encodeFusedMtpVerifyEx;
const encodeMtpTop4 = fwd.encodeMtpTop4;

pub const GraphKey = struct {
    kind: enum(u8) { decode_r1, verify_single, draft_chain, fused_mtp, mtp_top4 },
    p1: u8 = 0,
    p2: u8 = 0,
    long_ctx: bool = false,
};

pub const GraphCache = struct {
    const max_entries = 64;
    enabled: bool = true,
    adaptive_topk: bool = false,
    keys: [max_entries]GraphKey = undefined,
    execs: [max_entries]cuda.graph.Exec = undefined,
    len: usize = 0,

    pub fn deinit(gc: *GraphCache) void {
        for (gc.execs[0..gc.len]) |*e| e.deinit();
        gc.len = 0;
    }

    pub fn find(gc: *const GraphCache, key: GraphKey) ?cuda.graph.Exec {
        for (gc.keys[0..gc.len], gc.execs[0..gc.len]) |k, e| {
            if (std.meta.eql(k, key)) return e;
        }
        return null;
    }

    pub fn insert(gc: *GraphCache, key: GraphKey, exec: cuda.graph.Exec) void {
        if (gc.len < max_entries) {
            gc.keys[gc.len] = key;
            gc.execs[gc.len] = exec;
            gc.len += 1;
        } else {
            var tmp = exec;
            tmp.deinit();
        }
    }

    fn finishCapture(gc: *GraphCache, s: Stream, key: GraphKey) !bool {
        var g = try cuda.graph.endCapture(s);
        defer g.deinit();
        var exec = g.instantiate() catch |err| switch (err) {
            error.GraphNotPermitted => {
                gc.enabled = false;
                return false;
            },
            else => return err,
        };
        try exec.upload(s);
        try exec.launchOn(s);
        gc.insert(key, exec);
        return true;
    }

    pub fn runTargetDecode1(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        argmax_only: bool,
        taps: ?taps_mod.TapCtx,
    ) !void {
        const long_ctx = (sc.max_pos + 1 > m.c.dsa_topk);
        if (!gc.enabled or long_ctx or sc.nseg != 1 or sc.rows != 1 or !sc.gdp_commit_nokept) {
            try encodeTarget(m, k, st, sc, s, .{ .logits_rows = 1, .argmax_only = argmax_only, .taps = taps, .adaptive_topk = gc.adaptive_topk });
            return;
        }
        const p2: u8 = @intCast(@as(u32, @intFromBool(argmax_only)) | (@as(u32, @intFromBool(taps != null)) << 1));
        const key = GraphKey{ .kind = .decode_r1, .p1 = 1, .p2 = p2, .long_ctx = false };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeTarget(m, k, st, sc, s, .{ .logits_rows = 1, .argmax_only = argmax_only, .taps = taps, .adaptive_topk = gc.adaptive_topk }) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeTarget(m, k, st, sc, s, .{ .logits_rows = 1, .argmax_only = argmax_only, .taps = taps, .adaptive_topk = gc.adaptive_topk });
        }
    }

    pub fn runVerifySingle(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        logits_rows: u32,
        argmax_only: bool,
        taps: ?taps_mod.TapCtx,
    ) !void {
        const long_ctx = (sc.max_pos + 1 > m.c.dsa_topk);
        if (!gc.enabled or long_ctx or sc.nseg != 1 or sc.rows > 16 or sc.gdp_commit_nokept) {
            try encodeTarget(m, k, st, sc, s, .{ .logits_rows = logits_rows, .argmax_only = argmax_only, .taps = taps, .adaptive_topk = gc.adaptive_topk });
            return;
        }
        const p2: u8 = @intCast((logits_rows & 0x1F) | (@as(u32, @intFromBool(argmax_only)) << 5) | (@as(u32, @intFromBool(taps != null)) << 6));
        const key = GraphKey{ .kind = .verify_single, .p1 = @intCast(sc.rows), .p2 = p2, .long_ctx = false };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeTarget(m, k, st, sc, s, .{ .logits_rows = logits_rows, .argmax_only = argmax_only, .taps = taps, .adaptive_topk = gc.adaptive_topk }) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeTarget(m, k, st, sc, s, .{ .logits_rows = logits_rows, .argmax_only = argmax_only, .taps = taps, .adaptive_topk = gc.adaptive_topk });
        }
    }

    pub fn runFusedMtpVerifyEx(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        sync_rows: u32,
        draft_depth: u32,
        mtp_pos: u32,
    ) !void {
        const long_ctx = (sc.max_pos + 1 > m.c.dsa_topk) or (mtp_pos + sync_rows + draft_depth > m.c.dsa_topk);
        if (!gc.enabled or long_ctx or sync_rows > 6 or draft_depth > 6) {
            try encodeFusedMtpVerifyEx(m, k, st, sc, s, sync_rows, draft_depth, mtp_pos);
            return;
        }
        const key = GraphKey{ .kind = .fused_mtp, .p1 = @intCast(sync_rows), .p2 = @intCast(draft_depth), .long_ctx = false };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeFusedMtpVerifyEx(m, k, st, sc, s, sync_rows, draft_depth, mtp_pos) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeFusedMtpVerifyEx(m, k, st, sc, s, sync_rows, draft_depth, mtp_pos);
        }
    }

    pub fn runDraftChain(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        sync_rows: u32,
        depth: u32,
        mtp_start: u32,
    ) !void {
        const row_sz = @sizeOf(kernels.DsaRow);
        const encodeBody = struct {
            fn go(
                mm: *const weights.Model,
                kk: *const kernels.Kernels,
                stt: *const State,
                scc: *const Scratch,
                ss: Stream,
                sr: u32,
                dep: u32,
                ms: u32,
            ) !void {
                try encodeMtpEx(
                    mm,
                    kk,
                    stt,
                    scc,
                    ss,
                    scc.ref("mtp_sync_ids"),
                    scc.ref("h_final"),
                    scc.ref("mtp_mrows"),
                    scc.ref("mtp_h_out"),
                    if (dep >= 1) scc.ref("ids").at(4) else null,
                    sr,
                    ms + sr - 1,
                );
                if (dep > 1) {
                    const hh: usize = mm.c.hidden;
                    var cur_h = scc.ref("mtp_h_out").at(@as(usize, sr - 1) * hh * 2);
                    var ping: bool = true;
                    for (1..dep) |step_i| {
                        const out_h = if (ping) scc.ref("mtp_h_b") else scc.ref("mtp_h_out");
                        ping = !ping;
                        const d_pos = ms + sr + @as(u32, @intCast(step_i - 1));
                        try encodeMtpEx(
                            mm,
                            kk,
                            stt,
                            scc,
                            ss,
                            scc.ref("ids").at(step_i * 4),
                            cur_h,
                            scc.ref("mtp_mrows").at((sr + step_i - 1) * row_sz),
                            out_h,
                            scc.ref("ids").at((step_i + 1) * 4),
                            1,
                            d_pos,
                        );
                        cur_h = out_h;
                    }
                }
            }
        }.go;

        const long_ctx = (mtp_start + sync_rows + depth > m.c.dsa_topk);
        if (!gc.enabled or long_ctx or sync_rows == 0 or sync_rows > 8 or depth > 8) {
            try encodeBody(m, k, st, sc, s, sync_rows, depth, mtp_start);
            return;
        }
        const key = GraphKey{ .kind = .draft_chain, .p1 = @intCast(sync_rows), .p2 = @intCast(depth), .long_ctx = false };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeBody(m, k, st, sc, s, sync_rows, depth, mtp_start) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeBody(m, k, st, sc, s, sync_rows, depth, mtp_start);
        }
    }

    pub fn runMtpTop4(
        gc: *GraphCache,
        m: *const weights.Model,
        k: *const kernels.Kernels,
        st: *const State,
        sc: *Scratch,
        s: Stream,
        rows: u32,
        max_pos: u32,
        absorb_h_final: bool,
    ) !void {
        const long_ctx = (max_pos + 1 > m.c.dsa_topk);
        const max_r: u32 = if (absorb_h_final) 8 else 4;
        if (!gc.enabled or long_ctx or rows == 0 or rows > max_r or m.head.draft_lm_head == null) {
            try encodeMtpTop4(m, k, st, sc, s, rows, max_pos, absorb_h_final);
            return;
        }
        const key = GraphKey{ .kind = .mtp_top4, .p1 = @intCast(rows), .p2 = @intFromBool(absorb_h_final), .long_ctx = false };
        if (gc.find(key)) |exec| {
            try exec.launchOn(s);
            return;
        }
        const prev_gm = sc.graph_mode;
        const prev_sl = sc.graph_sparse_len;
        sc.graph_mode = true;
        sc.graph_sparse_len = 0;
        defer {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
        }
        try cuda.graph.beginCapture(s, .thread_local);
        encodeMtpTop4(m, k, st, sc, s, rows, max_pos, absorb_h_final) catch |err| {
            var g = cuda.graph.endCapture(s) catch null;
            if (g) |*gr| gr.deinit();
            return err;
        };
        if (!try gc.finishCapture(s, key)) {
            sc.graph_mode = prev_gm;
            sc.graph_sparse_len = prev_sl;
            try encodeMtpTop4(m, k, st, sc, s, rows, max_pos, absorb_h_final);
        }
    }
};
