//! Qwen3.8 Flash Next (qwen4_exp) XPU Engine adapter for `native/xpu_lane.zig` and standalone `xpu-flashnext`.
const std = @import("std");
pub const ple = @import("xpu_ple.zig");
pub const ld = @import("xpu_load.zig");
pub const host_cache = @import("xpu_host_cache.zig");
pub const fwd = @import("xpu_forward.zig");
pub const mtp_weights = @import("mtp_weights.zig");
const df2_async = @import("xpu_df2_async.zig");
const ple_async = @import("xpu_ple_async.zig");

pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub fn nowSec() f64 {
    return @as(f64, @floatFromInt(nowNs())) * 1e-9;
}

fn median(v: []f64) f64 {
    std.mem.sort(f64, v, {}, std.sort.asc(f64));
    return v[v.len / 2];
}

pub const Options = struct {
    context: usize = 16384,
    tp: usize = 4,
    mtp: bool = true,
    busy_rows: u32 = ld.chunk_rows,
    solo_rows: u32 = ld.default_solo_rows,
    mtp_drafts: u32 = 6,
    mtp_conf: f64 = -0.4,
    host_cache: bool = false,
    /// --drafter / XPU_DRAFTER: a DFlash2 drafter folder; it drafts instead of the MTP head (TP 1, 2 or 4).
    drafter: ?[]const u8 = null,
    /// XPU_DFLASH2_TAP_MODE: true (mixed, default) taps the next layer's attention input; false (mean) the streams.
    dflash2_tap_mixed: bool = true,
    /// XPU_DF2_SHORTLIST=1: slices the DFlash2 LM head to Qwen4 shortlist ranges with automatic widening.
    df2_shortlist: bool = false,
    /// XPU_DF2_TP_TOPK=1: selects per-rank top-16 DFlash2 logits before merging on rank 0.
    df2_tp_topk: bool = false,
    /// XPU_DF2_ASYNC=1: pipelines multi-stream DFlash2 settle and propose behind one host sync.
    df2_async: bool = false,
    /// XPU_CTRL_FAST=1: radix QSA select and the fast router/MoE control kernels; off by default.
    ctrl_fast: bool = false,
    /// XPU_TP_SPIN=1: TP=2 decode and verify AllReduces on the event-free peer-store spin kernel; off by default.
    tp_spin: bool = false,
    /// XPU_TP_HC_FUSE=1: fuse TP=2 spin AllReduce with HC writeback and RMSNorm (needs XPU_TP_SPIN=1).
    tp_hc_fuse: bool = false,
    /// XPU_GDN_CHUNK=1: chunked-WY DPAS3 GDN prefill + 128-GRF fast front/norm for rows >= 64; off by default.
    gdn_chunk: bool = false,
    /// XPU_TP_SP_HC=1: TP=2 sequence-parallel HC sublayers with bit-exact FP32 ReduceScatter; default off.
    tp_sp_hc: bool = false,
    /// XPU_PLE_ASYNC=1: overlap host PLE staging with GPU execution via double-buffered slabs; off by default.
    ple_async: bool = false,
};

pub const Engine = struct {
    pub const Sequence = fwd.Seq;
    pub const Snapshot = fwd.Snap;

    gpa: std.mem.Allocator,
    r: *fwd.Runner,
    max_len: usize,
    busy_rows: u32,
    solo_rows: u32,
    mtp_drafts: u32,
    mtp_conf: f64,
    load_seconds: f64,
    head: ?u8 = null,
    own: fwd.Seq = undefined,
    seqs: [64]?*fwd.Seq = @splat(null),
    m: struct { pos: u32 = 0 } = .{},

    pub fn init(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, o: Options) !*Engine {
        const t0 = nowSec();
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        const cap_in = @max(@as(usize, o.busy_rows), @as(usize, o.solo_rows));
        const runner = try fwd.Runner.initTp(gpa, io, dir, o.context, o.tp, o.mtp and o.drafter == null, cap_in, o.host_cache, o.ctrl_fast, o.tp_sp_hc);
        if (o.drafter) |dd| runner.loadDrafter(dd, o.dflash2_tap_mixed, o.df2_shortlist, o.df2_tp_topk, o.df2_async) catch |err| {
            std.log.err("the DFlash2 drafter in {s} did not load: {s}", .{ dd, @errorName(err) });
            runner.deinit();
            return err;
        };
        if (o.tp_spin) runner.loadTpSpin() catch |err| {
            std.log.err("XPU_TP_SPIN failed to initialize: {s}", .{@errorName(err)});
            runner.deinit();
            return err;
        };
        if (o.tp_hc_fuse) runner.loadTpHcFuse();
        if (o.gdn_chunk) runner.loadGdnChunk() catch |err| {
            std.log.err("XPU_GDN_CHUNK failed to initialize: {s}", .{@errorName(err)});
            runner.deinit();
            return err;
        };
        if (o.tp_sp_hc) runner.loadTpSpHc() catch |err| {
            std.log.err("XPU_TP_SP_HC failed to initialize: {s}", .{@errorName(err)});
            runner.deinit();
            return err;
        };
        if (o.ple_async) ple_async.load(runner) catch |err| {
            runner.deinit();
            return err;
        };
        e.* = .{
            .gpa = gpa,
            .r = runner,
            .max_len = o.context,
            .busy_rows = @intCast(@min(@max(@as(usize, o.busy_rows), 1), runner.chunk_cap)),
            .solo_rows = @intCast(@min(@max(@as(usize, o.solo_rows), 1), runner.chunk_cap)),
            .mtp_drafts = @min(@max(o.mtp_drafts, 1), 15),
            .mtp_conf = o.mtp_conf,
            .load_seconds = nowSec() - t0,
            .head = if (runner.has_mtp or runner.df != null) 1 else null,
            .own = runner.own,
            .m = .{ .pos = 0 },
        };
        e.own.slot = 0;
        e.seqs[0] = &e.own;
        e.r.bind(&e.own);
        return e;
    }

    pub fn cacheName(e: *const Engine) []const u8 {
        return if (e.r.host_cache) "host" else "vram";
    }

    pub fn maxDrafts(e: *const Engine) u32 {
        if (e.r.df) |df| return @intCast(df.cfg.block - 1);
        return e.mtp_drafts;
    }

    /// A loaded DFlash2 drafter runs one fixed block pass per draft round; the MTP head chains steps.
    pub fn fixedDraftBlock(e: *const Engine) bool {
        return e.r.df != null;
    }

    /// --drafter: in-place passes until the next call belong to a prompt of `len` tokens; only its last window is kept.
    pub fn draftPromptLen(e: *Engine, len: usize) void {
        if (e.r.df) |df| df.skip_below = len -| df.cfg.window;
    }

    /// The drafter for the startup banner: "dflash2", "mtp" or "none".
    pub fn draftName(e: *const Engine) []const u8 {
        return if (e.r.df != null) "dflash2" else if (e.r.has_mtp) "mtp" else "none";
    }

    /// Up to `depth` DFlash2 drafts after `anchor`, the token at the bound stream's position.
    fn dflashDrafts(e: *Engine, anchor: u32, depth: u32, out: []u32, probs: []f64) !usize {
        const room = e.r.cur.cap -| (@as(usize, e.m.pos) + 1);
        return e.r.dflashPropose(anchor, e.m.pos, @min(@as(usize, depth), room), out, probs);
    }

    /// Reports whether pipelined async DFlash2 commit and propose is active.
    pub fn df2AsyncOn(e: *const Engine) bool {
        return if (e.r.df) |df| df.async_enabled else false;
    }

    /// Resets ping-pong DFlash2 events after an async submission failure.
    pub fn dflashResetAllEvents(e: *Engine) void {
        df2_async.resetAllEvents(e.r);
    }

    /// Non-blocking DFlash2 proposal submission after `first` into `slot` without host sync.
    pub fn draftSubmitFirst(e: *Engine, first: u32, depth: u32, slot: usize) !usize {
        if (e.r.df == null) return 0;
        const room = e.r.cur.cap -| (@as(usize, e.m.pos) + 1);
        return df2_async.proposeSubmit(e.r, first, e.m.pos, @min(@as(usize, depth), room), slot);
    }

    /// Non-blocking DFlash2 proposal submission after kept rows into `slot` without host sync.
    pub fn draftSubmitKept(e: *Engine, follow: []const u32, depth: u32, slot: usize) !usize {
        if (e.r.df == null or follow.len == 0) return 0;
        return e.draftSubmitFirst(follow[follow.len - 1], depth, slot);
    }

    /// Completes all queued async DFlash2 proposals behind one host synchronization.
    pub fn draftFinish(e: *Engine) !void {
        try df2_async.proposeSync(e.r);
    }

    /// Collects the finished async DFlash2 proposal from `slot`.
    pub fn draftCollect(e: *const Engine, slot: usize, nd: usize, out: []u32, probs: []f64) usize {
        return df2_async.proposeCollect(e.r, slot, nd, out, probs);
    }

    pub fn deinit(e: *Engine) void {
        const gpa = e.gpa;
        e.r.own = e.own;
        e.r.cur = &e.r.own;
        e.r.deinit();
        gpa.destroy(e);
    }

    pub fn vocab(_: *const Engine) usize {
        return ld.vocab;
    }

    pub fn isEos(e: *const Engine, token: u32) bool {
        return @as(i64, @intCast(token)) == e.r.eos;
    }

    pub fn allocatedBytesPerRank(e: *const Engine) usize {
        return e.r.devs[0].allocated;
    }

    pub fn newSeq(e: *Engine) !*Sequence {
        for (1..e.seqs.len) |idx| if (e.seqs[idx] == null) {
            const s = try e.r.newSeq();
            s.slot = @intCast(idx);
            e.seqs[idx] = s;
            return s;
        };
        return error.TooManyStreams;
    }

    pub fn freeSeq(e: *Engine, s: *Sequence) void {
        if (s == &e.own) return;
        if (e.r.ple_async) |pa| pa.discardPending();
        if (e.r.cur == s) e.bind(&e.own);
        if (s.slot < e.seqs.len and e.seqs[s.slot] == s) e.seqs[s.slot] = null;
        e.r.freeSeq(s);
    }

    pub fn slotOf(_: *const Engine, s: *const Sequence) u32 {
        return s.slot;
    }

    pub fn bind(e: *Engine, s: *Sequence) void {
        e.r.cur.pos = e.m.pos;
        e.r.bind(s);
        e.m.pos = s.pos;
    }

    pub fn reset(e: *Engine) !void {
        if (e.r.ple_async) |pa| pa.discardPending();
        try e.r.resetSeq(e.r.cur);
        e.m.pos = 0;
    }

    pub fn sync(e: *Engine) !void {
        try e.r.syncAll();
    }

    pub fn feed(e: *Engine, token: u32, logits: bool) !void {
        try e.r.forwardPass(&.{token}, true, if (logits) .last else .none, null);
        e.m.pos = e.r.cur.pos;
    }

    pub fn stepRow(e: *Engine, token: u32) !void {
        try e.r.forwardPass(&.{token}, true, .last, null);
        e.m.pos = e.r.cur.pos;
    }

    pub fn verifyRows(e: *Engine, ids: []const u32) !void {
        try e.r.forwardPass(ids, false, .all, null);
    }

    pub fn verifyMulti(e: *Engine, slots_in: []const u32, wins: []const []const u32) !void {
        var sqs: [8]*Sequence = undefined;
        if (slots_in.len > sqs.len) return error.WindowTooWide;
        for (slots_in, 0..) |sl, i| sqs[i] = e.seqs[sl] orelse return error.UnknownStream;
        try e.r.verifyMulti(sqs[0..slots_in.len], wins);
    }

    pub fn keepRows(e: *Engine, c: u32) !void {
        try e.r.keepRows(c);
        e.m.pos = e.r.cur.pos;
    }

    pub fn argmax(e: *Engine) !u32 {
        return @intCast(e.r.host_tok[0]);
    }

    pub fn rowTokens(e: *Engine, out: []i32) !void {
        @memcpy(out, e.r.host_tok[0..out.len]);
    }

    pub fn candidates(e: *Engine, k: usize, v_out: *[64]f32, id_out: *[64]u32) !void {
        try e.r.rowCandidates(0, k, v_out, id_out);
    }

    pub fn rowCandidates(e: *Engine, row: u32, k: usize, v_out: *[64]f32, id_out: *[64]u32) !void {
        try e.r.rowCandidates(row, k, v_out, id_out);
    }

    pub fn fetchLogits(e: *Engine, out: []f32) !void {
        try e.r.fetchRowLogits(out[0..ld.vocab]);
    }

    pub fn rowLogits(e: *Engine, out: []f32) !void {
        try e.r.fetchRowLogits(out);
    }

    pub fn prefillWindows(e: *Engine, head_ids: []const u32, rows: u32) !void {
        const step = @min(@as(usize, @max(rows, 1)), e.r.chunk_cap);
        var t: usize = 0;
        while (t < head_ids.len) {
            const n = @min(step, head_ids.len - t);
            const next_n = @min(step, head_ids.len - (t + n));
            e.r.ple_next_tokens = if (next_n > 16) head_ids[t + n .. t + n + next_n] else null;
            defer e.r.ple_next_tokens = null;
            try e.r.forwardPass(head_ids[t .. t + n], true, .none, null);
            e.m.pos = e.r.cur.pos;
            t += n;
        }
    }

    pub fn prefillSpan(e: *Engine, prompt: []const u32, from: usize, to: usize, rows: u32) !void {
        if (e.m.pos != from) return error.PositionMismatch;
        const step = @min(@as(usize, @max(rows, 1)), e.r.chunk_cap);
        var save_dsts: [ld.max_tp]*anyopaque = undefined;
        for (0..e.r.tp) |rk| save_dsts[rk] = e.r.acts[rk].prompt_streams;

        e.draftPromptLen(prompt.len);
        defer e.draftPromptLen(0);
        var t: usize = from;
        while (t < to) {
            const n = @min(step, to - t);
            const next_n = @min(step, prompt.len - (t + n));
            e.r.ple_next_tokens = if (next_n > 16) prompt[t + n .. t + n + next_n] else null;
            defer e.r.ple_next_tokens = null;
            const last = (t + n == prompt.len);
            try e.r.forwardPass(prompt[t .. t + n], true, if (last) .last else .none, if (e.r.has_mtp) save_dsts else null);
            e.m.pos = e.r.cur.pos;
            const absorb = if (last) n - 1 else n;
            if (absorb > 0 and e.r.has_mtp) {
                _ = try e.r.forwardMtp(prompt[t + 1 .. t + 1 + absorb], save_dsts, t, false, false);
            }
            t += n;
        }
    }

    pub fn draftFirstProbs(e: *Engine, first: u32, depth: u32, out: []u32, probs: []f64) !usize {
        if (e.r.df != null) return e.dflashDrafts(first, depth, out, probs);
        var st: [ld.max_tp]*anyopaque = undefined;
        for (0..e.r.tp) |rk| st[rk] = e.r.cur.ranks[rk].last_streams;
        const pk = try e.r.forwardMtp(&.{first}, st, e.m.pos - 1, depth > 0, depth > 0);
        return e.chainDraftsProbs(pk, depth, out, probs);
    }

    pub fn draftKeptProbs(e: *Engine, follow: []const u32, start: u32, depth: u32, out: []u32, probs: []f64) !usize {
        if (e.r.df != null) return if (follow.len == 0) 0 else e.dflashDrafts(follow[follow.len - 1], depth, out, probs);
        var st: [ld.max_tp]*anyopaque = undefined;
        for (0..e.r.tp) |rk| st[rk] = e.r.cur.ranks[rk].verify_streams;
        const pk = try e.r.forwardMtp(follow, st, start, depth > 0, depth > 0);
        return e.chainDraftsProbs(pk, depth, out, probs);
    }

    pub fn draftFirst(e: *Engine, first: u32, depth: u32, out: []u32) !usize {
        var probs: [16]f64 = undefined;
        return e.draftFirstProbs(first, depth, out, &probs);
    }

    pub fn draftKept(e: *Engine, follow: []const u32, start: u32, depth: u32, out: []u32) !usize {
        var probs: [16]f64 = undefined;
        return e.draftKeptProbs(follow, start, depth, out, &probs);
    }

    fn chainDraftsProbs(e: *Engine, first: ?fwd.Runner.MtpPick, depth: u32, out: []u32, probs: []f64) !usize {
        const room = e.r.cur.cap -| (e.m.pos + 1);
        const lim = @min(@min(@as(usize, depth), @as(usize, e.mtp_drafts)), @min(@min(out.len, probs.len), room));
        if (lim == 0 or first == null) return 0;
        const conf = e.mtp_conf;
        var prod: f64 = 1.0;
        var n: usize = 0;
        var cur = first.?;
        var mtp_st: [ld.max_tp]*anyopaque = undefined;
        for (0..e.r.tp) |rk| mtp_st[rk] = e.r.cur.ranks[rk].mtp_out;
        var j: usize = 0;
        while (j < lim) : (j += 1) {
            var propose = true;
            var more = true;
            if (conf > 0) {
                const low = cur.prob < conf;
                if (low and j > 0) {
                    propose = false;
                    more = false;
                } else {
                    more = !low;
                }
            } else if (conf < 0) {
                prod *= cur.prob;
                if (prod < -conf) {
                    propose = (j == 0);
                    more = false;
                }
            }
            if (!propose) break;
            out[n] = cur.token;
            probs[n] = cur.prob;
            n += 1;
            if (!more or j + 1 >= lim) break;
            cur = (try e.r.forwardMtp(out[n - 1 .. n], mtp_st, e.m.pos + (n - 1), true, true)).?;
        }
        return n;
    }

    pub fn snapBytes(e: *const Engine, at: u32) u64 {
        return e.r.snapBytes(at);
    }

    pub fn snapSave(e: *Engine, at: u32) !*Snapshot {
        e.r.cur.pos = e.m.pos;
        return e.r.snapSave(at);
    }

    pub fn snapRestore(e: *Engine, sn: *const Snapshot) !void {
        if (e.r.ple_async) |pa| pa.discardPending();
        try e.r.snapRestore(sn);
        e.m.pos = e.r.cur.pos;
    }

    pub fn snapDrop(e: *Engine, sn: *Snapshot) void {
        e.r.snapDrop(sn);
    }

    pub fn timeRounds(e: *Engine, ms: []f64) !f64 {
        e.r.ngram.waitWarm();
        var ids: [64]u32 = undefined;
        for (&ids, 0..) |*x, i| x.* = 1000 + @as(u32, @intCast(i)) * 37;
        try e.reset();
        try e.prefillSpan(&ids, 0, ids.len, 64);
        var g: [ld.max_verify_rows]i32 = undefined;
        var runs: [5]f64 = undefined;
        for (ms, 1..) |*out, width| {
            for (&runs) |*rv| {
                const base_pos = e.m.pos;
                const t0 = nowNs();
                try e.verifyRows(ids[0..width]);
                try e.rowTokens(g[0..width]);
                e.r.cur.history = e.r.cur.win_history;
                e.r.cur.win_open = false;
                e.r.cur.pos = base_pos;
                rv.* = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
            }
            out.* = median(&runs);
        }
        if (e.r.df) |df| {
            var dd: [16]u32 = undefined;
            var pp: [16]f64 = undefined;
            const want: u32 = @intCast(df.cfg.block - 1);
            for (&runs) |*rv| {
                const t0 = nowNs();
                _ = try e.draftFirstProbs(ids[0], want, &dd, &pp);
                rv.* = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
            }
            try e.reset();
            return median(&runs) / @as(f64, @floatFromInt(want));
        }
        var d: [1]u32 = undefined;
        _ = try e.draftFirst(ids[0], 1, &d);
        var mtp_st: [ld.max_tp]*anyopaque = undefined;
        for (0..e.r.tp) |rk| mtp_st[rk] = e.r.cur.ranks[rk].mtp_out;
        for (&runs) |*rv| {
            const t0 = nowNs();
            _ = try e.r.forwardMtp(&d, mtp_st, e.m.pos, true, true);
            rv.* = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
        }
        try e.reset();
        return median(&runs);
    }
};

test {
    _ = @import("xpu_qsa.zig");
}

test "flashnext xpu: TP={1,2,4} sharding geometry and invalid degree refusal" {
    try std.testing.expectError(error.InvalidTpDegree, ld.TpShape.forTp(0));
    try std.testing.expectError(error.InvalidTpDegree, ld.TpShape.forTp(3));
    const s1 = try ld.TpShape.forTp(1);
    const s2 = try ld.TpShape.forTp(2);
    const s4 = try ld.TpShape.forTp(4);
    try std.testing.expectEqual(@as(usize, 512), s1.local_e);
    try std.testing.expectEqual(@as(usize, 256), s2.local_e);
    try std.testing.expectEqual(@as(usize, 128), s4.local_e);
    try std.testing.expectEqual(@as(usize, 2), s1.nkv);
    try std.testing.expectEqual(@as(usize, 1), s2.nkv);
    try std.testing.expectEqual(@as(usize, 1), s4.nkv);
    try std.testing.expectEqual(ld.vocab, s4.vocab_per * 4);
}

test "flashnext xpu: token IDs at or past vocab are refused before upload" {
    try fwd.ops.checkIds(&.{ 0, 1, ld.vocab - 1 });
    try std.testing.expectError(error.InvalidTokenId, fwd.ops.checkIds(&.{ld.vocab}));
    try std.testing.expectError(error.InvalidTokenId, fwd.ops.checkIds(&.{ 42, ld.vocab + 7 }));
}

test "flashnext xpu: PLE n-gram hash resets across EOS boundary" {
    const h = try ple.Hash.init(.{
        .vocab = 248320,
        .ngram = 3,
        .per = 2,
        .base = 1009,
        .divisor = 2,
        .shards = 4,
        .seed = 9973,
        .eos = 248044,
        .ple_dim = 2560,
        .ple_index = 1,
    });
    var a: [4]i64 = undefined;
    var b: [4]i64 = undefined;
    try ple.lastIds(h, &.{ 111, 248044 }, 77, &a);
    try ple.lastIds(h, &.{ 248044, 248044 }, 77, &b);
    try std.testing.expectEqualSlices(i64, &b, &a);
}

test "flashnext xpu: PackJob packs 16-column coalesced DPAS tiles and zero-pads partial tail columns" {
    const n: usize = 19;
    const groups: usize = 2;
    const nb_total: usize = 2;
    var w_in: [n * groups * 4]u32 = undefined;
    var s_in: [n * groups]u16 = undefined;
    var b_in: [n * groups]u16 = undefined;
    for (0..n) |col| for (0..groups) |g| {
        s_in[col * groups + g] = @intCast(col * 10 + g + 1);
        b_in[col * groups + g] = @intCast(col * 20 + g + 3);
        for (0..4) |q| w_in[(col * groups + g) * 4 + q] = @intCast((col + 1) * 1000 + g * 100 + q);
    };
    var w_out: [nb_total * groups * 64]u32 = @splat(0xdeadbeef);
    var s_out: [nb_total * groups * 16]u16 = @splat(0xffff);
    var b_out: [nb_total * groups * 16]u16 = @splat(0xffff);
    const job: ld.PackJob = .{
        .w_in = std.mem.sliceAsBytes(&w_in),
        .s_in = std.mem.sliceAsBytes(&s_in),
        .b_in = std.mem.sliceAsBytes(&b_in),
        .w_out = &w_out,
        .s_out = &s_out,
        .b_out = &b_out,
        .n = n,
        .groups = groups,
        .nb_total = nb_total,
        .per = 1,
    };
    job.packRange(0, nb_total);
    for (0..nb_total) |nb| for (0..groups) |g| {
        const tg = nb * groups + g;
        for (0..16) |lane| {
            const col = nb * 16 + lane;
            if (col < n) {
                try std.testing.expectEqual(@as(u16, @intCast(col * 10 + g + 1)), s_out[tg * 16 + lane]);
                try std.testing.expectEqual(@as(u16, @intCast(col * 20 + g + 3)), b_out[tg * 16 + lane]);
                for (0..4) |q| try std.testing.expectEqual(@as(u32, @intCast((col + 1) * 1000 + g * 100 + q)), w_out[tg * 64 + q * 16 + lane]);
            } else {
                try std.testing.expectEqual(@as(u16, 0), s_out[tg * 16 + lane]);
                try std.testing.expectEqual(@as(u16, 0), b_out[tg * 16 + lane]);
                for (0..4) |q| try std.testing.expectEqual(@as(u32, 0), w_out[tg * 64 + q * 16 + lane]);
            }
        }
    };
}

test "Qwen4 FP8 rank geometry" {
    const model = ld.geometry.qwen4_fp8;
    try std.testing.expectError(error.Qwen4Fp8RequiresTp2Or4, ld.TpShape.forModel(model, 1));
    for ([_]usize{ 2, 4 }) |tp| {
        const shape = try ld.TpShape.forModel(model, tp);
        try std.testing.expectEqual(@as(usize, 32) / tp, shape.nv);
        try std.testing.expectEqual(@as(usize, 16) / tp, shape.nq);
        try std.testing.expectEqual(@as(usize, 1), shape.nkv);
        try std.testing.expectEqual(@as(usize, 256) / tp, shape.local_e);
        try std.testing.expectEqual(@as(usize, 512) / tp, shape.sh_w);
        const partitions: usize = if (shape.pairedPartials()) 2 else 1;
        try std.testing.expectEqual(@as(usize, 64), shape.local_e / partitions);
        try std.testing.expectEqual(@as(usize, 128), shape.sh_w / partitions);
        try std.testing.expectEqual(@as(usize, 1024), shape.gdn_vdim / partitions);
        try std.testing.expectEqual(@as(usize, 1024), shape.attn_odim / partitions);
    }
    try std.testing.expect(!(try ld.TpShape.forTp(2)).pairedPartials());
    _ = @import("xpu_weights.zig");
}

test {
    _ = @import("xpu_dflash2_config.zig");
    _ = @import("xpu_dflash2_test.zig");
    _ = @import("xpu_dflash2_mirror_test.zig");
    _ = @import("xpu_df2_shortlist_test.zig");
    _ = @import("xpu_df2_async.zig");
    _ = @import("xpu_shape_test.zig");
    _ = @import("xpu_checkpoint_test.zig");
    _ = @import("xpu_host_cache_test.zig");
    _ = @import("xpu_gdn_exact_test.zig");
    _ = @import("xpu_gdn_chunk_test.zig");
    _ = @import("xpu_ctrl_fast_test.zig");
    _ = @import("xpu_q4fast_test.zig");
    _ = @import("xpu_prefill_test.zig");
    _ = @import("xpu_arena.zig");
    _ = @import("xpu_ple.zig");
    _ = @import("xpu_ple_async_test.zig");
    _ = @import("xpu_tp_hc_fuse_test.zig");
    _ = @import("xpu_tp_sphc_test.zig");
}

test "Qwen4 Ultra partitions whole experts and vocabulary while preserving the dense reduction order" {
    var model = ld.geometry.qwen4_fp8;
    model.format = .tfq;
    for ([_]usize{ 1, 2, 4 }) |tp| {
        const shape = try ld.TpShape.forModel(model, tp);
        try std.testing.expectEqual(@as(usize, 256), shape.local_e * tp);
        try std.testing.expectEqual(ld.vocab, shape.vocab_per * tp);
        try std.testing.expectEqual(@as(usize, 16), shape.nq);
        try std.testing.expectEqual(@as(usize, 2), shape.nkv);
        try std.testing.expectEqual(@as(usize, 32), shape.nv);
        try std.testing.expect(!shape.reducesAttention());
        try std.testing.expect(!shape.pairedPartials());
    }
}
