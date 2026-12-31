//! Lossless long-context DSA pipelines: synchronized 80-part radix top-k and bit-exact SIMD scores.
const std = @import("std");
const mtl = @import("metal");
const abi = @import("kernels_abi.zig");

const Ref = abi.Ref;
const DsaArgs = abi.DsaArgs;
const DsaTopkPartArgs = abi.DsaTopkPartArgs;
const DsaTreeIxArgs = abi.DsaTreeIxArgs;

pub const ix_dim: u32 = 128;
pub const max_ix_heads: u32 = 8;
pub const max_topk_parts: u32 = 80;
pub const topk_state_words_per_row: usize = 10;
pub const parallel_topk_kv_min: u32 = 32768;
pub const exact_multi_kv_min: u32 = 32768;
pub const exact_m1_kv_min: u32 = 32768;

pub const TopkScratch = struct {
    hist: Ref,
    state: Ref,
    blk_cnt: Ref,
};

pub fn topkParts(active_len: u32) u32 {
    if (active_len <= parallel_topk_kv_min) return 1;
    return @min(max_topk_parts, @max(@as(u32, 32), (active_len + 1023) / 1024));
}

pub fn effectiveStride(a: DsaArgs) u32 {
    return if (a.scores_stride != 0) a.scores_stride else a.slot_keys;
}

fn checkedBytes(elems: u64, elem_size: u64) ?usize {
    const bytes = std.math.mul(u64, elems, elem_size) catch return null;
    if (bytes > std.math.maxInt(usize)) return null;
    return @intCast(bytes);
}

fn refHasBytes(r: anytype, need: usize) bool {
    const len: usize = r.buf.length();
    return r.off <= len and need <= len - r.off;
}

const ScoreBytes = struct {
    q_ix: usize,
    w_ix: usize,
    ix: usize,
    mrows: usize,
    scores: usize,
};

fn scoreBounds(active_len: u32, a: DsaArgs) ?ScoreBytes {
    if (a.rows == 0 or active_len == 0) return null;
    if (a.ix_heads == 0 or a.ix_heads > max_ix_heads) return null;
    const stride = effectiveStride(a);
    if (stride < active_len) return null;
    if (a.slot_keys != 0 and active_len > a.slot_keys) return null;
    const row_end: u64 = std.math.add(u32, a.row_base, a.rows) catch return null;
    const q_elems = std.math.mul(u64, row_end, @as(u64, a.ix_heads) * ix_dim) catch return null;
    const w_elems = std.math.mul(u64, row_end, a.ix_heads) catch return null;
    const score_elems = std.math.mul(u64, a.rows, stride) catch return null;
    return .{
        .q_ix = checkedBytes(q_elems, @sizeOf(u16)) orelse return null,
        .w_ix = checkedBytes(w_elems, @sizeOf(u16)) orelse return null,
        .ix = checkedBytes(@as(u64, active_len) * ix_dim, @sizeOf(u16)) orelse return null,
        .mrows = checkedBytes(row_end, @sizeOf(abi.DsaRow)) orelse return null,
        .scores = checkedBytes(score_elems, @sizeOf(f32)) orelse return null,
    };
}

const TopkBytes = struct {
    scores: usize,
    mrows: usize,
    topk_idx: usize,
    hist: usize = 0,
    state: usize = 0,
    blk_cnt: usize = 0,
};

fn topkSingleBounds(a: DsaArgs) ?TopkBytes {
    if (a.rows == 0 or a.topk == 0) return null;
    const stride = effectiveStride(a);
    if (stride == 0) return null;
    const row_end: u64 = std.math.add(u32, a.row_base, a.rows) catch return null;
    const score_elems = std.math.mul(u64, a.rows, stride) catch return null;
    const topk_elems = std.math.mul(u64, row_end, a.topk) catch return null;
    return .{
        .scores = checkedBytes(score_elems, @sizeOf(f32)) orelse return null,
        .mrows = checkedBytes(row_end, @sizeOf(abi.DsaRow)) orelse return null,
        .topk_idx = checkedBytes(topk_elems, @sizeOf(u32)) orelse return null,
    };
}

fn topkBounds(active_len: u32, a: DsaArgs) ?TopkBytes {
    if (active_len == 0 or effectiveStride(a) < active_len) return null;
    var b = topkSingleBounds(a) orelse return null;
    const parts = topkParts(active_len);
    if (parts > 1) {
        const hist_elems = std.math.mul(u64, a.rows, 256) catch return null;
        const state_elems = std.math.mul(u64, a.rows, topk_state_words_per_row) catch return null;
        const blk_elems = std.math.mul(u64, a.rows, parts) catch return null;
        b.hist = checkedBytes(hist_elems, @sizeOf(u32)) orelse return null;
        b.state = checkedBytes(state_elems, @sizeOf(u32)) orelse return null;
        b.blk_cnt = checkedBytes(blk_elems, 8) orelse return null;
    }
    return b;
}

pub fn validScoreArgs(active_len: u32, a: DsaArgs) bool {
    return scoreBounds(active_len, a) != null;
}

pub fn validTopkArgs(active_len: u32, a: DsaArgs) bool {
    return topkBounds(active_len, a) != null;
}

fn scoreRefsFit(q_ix: anytype, w_ix: anytype, ix: anytype, mrows: anytype, scores: anytype, b: ScoreBytes) bool {
    return refHasBytes(q_ix, b.q_ix) and refHasBytes(w_ix, b.w_ix) and refHasBytes(ix, b.ix) and
        refHasBytes(mrows, b.mrows) and refHasBytes(scores, b.scores);
}

fn topkSingleRefsFit(scores: anytype, mrows: anytype, topk_idx: anytype, b: TopkBytes) bool {
    return refHasBytes(scores, b.scores) and refHasBytes(mrows, b.mrows) and refHasBytes(topk_idx, b.topk_idx);
}

pub const Pipelines = struct {
    ix_scores_m1: mtl.Pipeline,
    ix_scores_m4: mtl.Pipeline,
    ix_scores_m8: mtl.Pipeline,
    topk_init: mtl.Pipeline,
    topk_hist: mtl.Pipeline,
    topk_pick: mtl.Pipeline,
    topk_count: mtl.Pipeline,
    topk_emit: mtl.Pipeline,
    tree_ix_scores: mtl.Pipeline,

    pub fn load(device: mtl.Device, lib: mtl.Library) !Pipelines {
        return .{
            .ix_scores_m1 = try mtl.Pipeline.init(device, lib, "nc_dsa_ix_scores_m1", false),
            .ix_scores_m4 = try mtl.Pipeline.init(device, lib, "nc_dsa_ix_scores_m4", false),
            .ix_scores_m8 = try mtl.Pipeline.init(device, lib, "nc_dsa_ix_scores_m8", false),
            .topk_init = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_init", false),
            .topk_hist = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_hist", false),
            .topk_pick = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_pick", false),
            .topk_count = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_count", false),
            .topk_emit = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_emit", false),
            .tree_ix_scores = try mtl.Pipeline.init(device, lib, "nc_dsa_tree_ix_scores", false),
        };
    }

    pub fn deinit(p: *Pipelines) void {
        inline for (@typeInfo(Pipelines).@"struct".field_names, @typeInfo(Pipelines).@"struct".field_types) |f, T| {
            if (T == mtl.Pipeline) @field(p, f).deinit();
        }
    }
};

fn bind(e: anytype, refs: anytype) void {
    inline for (refs, 0..) |r, idx| e.setBuffer(r.buf, r.off, idx);
}

pub fn ixScoresScalar(
    base_pipe: anytype,
    e: anytype,
    q_ix: anytype,
    w_ix: anytype,
    ix: anytype,
    mrows: anytype,
    scores: anytype,
    active_len: u32,
    a: DsaArgs,
) void {
    const b = scoreBounds(active_len, a) orelse return;
    if (!scoreRefsFit(q_ix, w_ix, ix, mrows, scores, b)) return;
    e.setPipeline(base_pipe);
    bind(e, .{ q_ix, w_ix, ix, mrows, scores });
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of((active_len + 31) / 32, a.rows, 1), mtl.Size.of(128, 1, 1));
}

/// Dispatch bit-exact multi-row SIMD indexer scores for non-NAX calls while keeping main's rows >= 16 NAX route.
pub fn ixScores(
    p: anytype,
    base_pipe: anytype,
    base_nax: anytype,
    e: anytype,
    q_ix: anytype,
    w_ix: anytype,
    ix: anytype,
    mrows: anytype,
    scores: anytype,
    active_len: u32,
    single_slot: bool,
    a: DsaArgs,
) void {
    const b = scoreBounds(active_len, a) orelse return;
    if (!scoreRefsFit(q_ix, w_ix, ix, mrows, scores, b)) return;
    if (single_slot and a.rows >= 16 and active_len > a.topk) if (base_nax) |pipe| {
        e.setPipeline(pipe);
        bind(e, .{ q_ix, w_ix, ix, mrows, scores });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of((active_len + 63) / 64, (a.rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
        return;
    };
    if (single_slot and a.rows >= 5 and active_len >= exact_multi_kv_min) {
        e.setPipeline(p.ix_scores_m8);
        bind(e, .{ q_ix, w_ix, ix, mrows, scores });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of((active_len + 255) / 256, (a.rows + 7) / 8, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    if (single_slot and a.rows >= 2 and active_len >= exact_multi_kv_min) {
        e.setPipeline(p.ix_scores_m4);
        bind(e, .{ q_ix, w_ix, ix, mrows, scores });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of((active_len + 255) / 256, (a.rows + 3) / 4, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    if (active_len >= exact_m1_kv_min) {
        e.setPipeline(p.ix_scores_m1);
        bind(e, .{ q_ix, w_ix, ix, mrows, scores });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of((active_len + 255) / 256, a.rows, 1), mtl.Size.of(256, 1, 1));
        return;
    }
    ixScoresScalar(base_pipe, e, q_ix, w_ix, ix, mrows, scores, active_len, a);
}

pub fn ixTopkSingle(base_pipe: anytype, e: anytype, scores: anytype, mrows: anytype, topk_idx: anytype, a: DsaArgs) void {
    const b = topkSingleBounds(a) orelse return;
    if (!topkSingleRefsFit(scores, mrows, topk_idx, b)) return;
    e.setPipeline(base_pipe);
    bind(e, .{ scores, mrows, topk_idx });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn ixTopk(
    p: anytype,
    base_pipe: anytype,
    e: anytype,
    scores: anytype,
    mrows: anytype,
    topk_idx: anytype,
    active_len: u32,
    ts: anytype,
    a: DsaArgs,
) void {
    const b = topkBounds(active_len, a) orelse return;
    if (!topkSingleRefsFit(scores, mrows, topk_idx, b)) return;
    const parts = topkParts(active_len);
    if (parts == 1) {
        ixTopkSingle(base_pipe, e, scores, mrows, topk_idx, a);
        return;
    }
    if (!refHasBytes(ts.hist, b.hist) or !refHasBytes(ts.state, b.state) or !refHasBytes(ts.blk_cnt, b.blk_cnt)) return;
    const sync_conc = (e.dispatchType() == .concurrent);
    var pa = DsaTopkPartArgs{
        .rows = a.rows,
        .slot_keys = a.slot_keys,
        .topk = a.topk,
        .row_base = a.row_base,
        .scores_stride = a.scores_stride,
        .parts = parts,
    };
    e.setPipeline(p.topk_init);
    bind(e, .{ ts.hist, ts.state });
    e.setValue(pa, 2);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    if (sync_conc) e.barrier();

    for (0..4) |pi| {
        pa.pass = @intCast(pi);
        e.setPipeline(p.topk_hist);
        bind(e, .{ scores, mrows, ts.state, ts.hist });
        e.setValue(pa, 4);
        e.dispatchGroups(mtl.Size.of(parts, a.rows, 1), mtl.Size.of(256, 1, 1));
        if (sync_conc) e.barrier();

        e.setPipeline(p.topk_pick);
        bind(e, .{ ts.hist, mrows, ts.state });
        e.setValue(pa, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
        if (sync_conc) e.barrier();
    }

    e.setPipeline(p.topk_count);
    bind(e, .{ scores, mrows, ts.state, ts.blk_cnt });
    e.setValue(pa, 4);
    e.dispatchGroups(mtl.Size.of(parts, a.rows, 1), mtl.Size.of(256, 1, 1));
    if (sync_conc) e.barrier();

    e.setPipeline(p.topk_emit);
    bind(e, .{ scores, mrows, ts.state, ts.blk_cnt, topk_idx });
    e.setValue(pa, 5);
    e.dispatchGroups(mtl.Size.of(parts, a.rows, 1), mtl.Size.of(256, 1, 1));
}

/// Score live tree ancestors into ix_scores[r, prefix_len..] and write per-row joint DsaRow bounds.
pub fn treeIxScores(
    p: anytype,
    e: anytype,
    q_ix: anytype,
    w_ix: anytype,
    qkv_all: anytype,
    ln_w: anytype,
    ln_b: anytype,
    anc_mask: anytype,
    scores: anytype,
    joint_mrows: anytype,
    a: DsaTreeIxArgs,
) void {
    if (a.rows == 0 or a.ix_heads == 0 or a.ix_heads > max_ix_heads or a.scores_stride == 0) return;
    const total_tree = std.math.add(u32, a.q_off, a.rows) catch return;
    if (a.prefix_len >= a.scores_stride) return;
    const q_need = checkedBytes(@as(u64, a.rows) * a.ix_heads * ix_dim, @sizeOf(u16)) orelse return;
    const w_need = checkedBytes(@as(u64, a.rows) * a.ix_heads, @sizeOf(u16)) orelse return;
    const qkv_need = checkedBytes(@as(u64, total_tree) * a.qkv_stride, @sizeOf(u16)) orelse return;
    const ln_need = checkedBytes(ix_dim, @sizeOf(u16)) orelse return;
    const anc_need = checkedBytes(a.rows, @sizeOf(u64)) orelse return;
    const sc_need = checkedBytes(@as(u64, a.rows) * a.scores_stride, @sizeOf(f32)) orelse return;
    const mr_need = checkedBytes(a.rows, @sizeOf(abi.DsaRow)) orelse return;
    if (!refHasBytes(q_ix, q_need) or !refHasBytes(w_ix, w_need) or !refHasBytes(qkv_all, qkv_need) or
        !refHasBytes(ln_w, ln_need) or !refHasBytes(ln_b, ln_need) or !refHasBytes(anc_mask, anc_need) or
        !refHasBytes(scores, sc_need) or !refHasBytes(joint_mrows, mr_need)) return;
    e.setPipeline(p.tree_ix_scores);
    bind(e, .{ q_ix, w_ix, qkv_all, ln_w, ln_b, anc_mask, scores, joint_mrows });
    e.setValue(a, 8);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(128, 1, 1));
}

test "nemochonk parallel DSA top-k partition schedule and ABI layout" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 32), @sizeOf(DsaTopkPartArgs));
    try t.expectEqual(@as(usize, 48), @sizeOf(DsaArgs));
    try t.expectEqual(@as(usize, 36), @sizeOf(DsaTreeIxArgs));
    try t.expectEqual(@as(u32, 1), topkParts(2049));
    try t.expectEqual(@as(u32, 1), topkParts(32768));
    try t.expectEqual(@as(u32, 33), topkParts(32769));
    try t.expectEqual(@as(u32, 64), topkParts(65536));
    try t.expectEqual(@as(u32, 80), topkParts(262144));
    try t.expectEqual(@as(u32, 80), topkParts(1048576));
}

test "nemochonk DSA dispatchers refuse malformed inputs with zero GPU dispatches and preserve routing" {
    const t = std.testing;
    const MockBuf = struct {
        len: usize,
        pub fn length(self: @This()) usize {
            return self.len;
        }
    };
    const MockRef = struct { buf: MockBuf, off: usize = 0 };
    const MockScratch = struct { hist: MockRef, state: MockRef, blk_cnt: MockRef };
    const MockPipe = enum { scalar, nax, m1, m4, m8, init, hist, pick, count, emit, tree_ix };
    const MockPipes = struct {
        ix_scores_m1: MockPipe = .m1,
        ix_scores_m4: MockPipe = .m4,
        ix_scores_m8: MockPipe = .m8,
        topk_init: MockPipe = .init,
        topk_hist: MockPipe = .hist,
        topk_pick: MockPipe = .pick,
        topk_count: MockPipe = .count,
        topk_emit: MockPipe = .emit,
        tree_ix_scores: MockPipe = .tree_ix,
    };
    const MockEnc = struct {
        dispatches: usize = 0,
        barriers: usize = 0,
        last_pipe: ?MockPipe = null,
        conc: bool = true,
        pub fn setPipeline(self: *@This(), p: MockPipe) void {
            self.last_pipe = p;
        }
        pub fn setBuffer(_: *@This(), _: MockBuf, _: usize, _: usize) void {}
        pub fn setValue(_: *@This(), _: anytype, _: usize) void {}
        pub fn dispatchGroups(self: *@This(), _: mtl.Size, _: mtl.Size) void {
            self.dispatches += 1;
        }
        pub fn dispatchType(self: *@This()) enum { serial, concurrent } {
            return if (self.conc) .concurrent else .serial;
        }
        pub fn barrier(self: *@This()) void {
            self.barriers += 1;
        }
    };
    const big = MockRef{ .buf = .{ .len = 64 * 1024 * 1024 } };
    const tiny = MockRef{ .buf = .{ .len = 16 } };
    const bad_off = MockRef{ .buf = .{ .len = 64 * 1024 * 1024 }, .off = 64 * 1024 * 1024 };
    const ts = MockScratch{ .hist = big, .state = big, .blk_cnt = big };
    const pipes = MockPipes{};
    const good = DsaArgs{ .rows = 8, .slot_keys = 65536, .topk = 2048, .use_sparse = 1, .splits = 1, .qkv_stride = 4736, .has_ix = 1, .ix_heads = 4 };

    // Malformed score arguments (including narrow scores_stride < active_len and overflow) issue zero dispatches.
    const bad_scores = [_]struct { alen: u32, a: DsaArgs }{
        .{ .alen = 16384, .a = blk: {
            var x = good;
            x.rows = 0;
            break :blk x;
        } },
        .{ .alen = 0, .a = good },
        .{ .alen = 16384, .a = blk: {
            var x = good;
            x.ix_heads = 0;
            break :blk x;
        } },
        .{ .alen = 16384, .a = blk: {
            var x = good;
            x.ix_heads = 9;
            break :blk x;
        } },
        .{ .alen = 16384, .a = blk: {
            var x = good;
            x.slot_keys = 0;
            x.scores_stride = 0;
            break :blk x;
        } },
        .{ .alen = 32769, .a = blk: {
            var x = good;
            x.rows = 2;
            x.scores_stride = 1;
            break :blk x;
        } },
        .{ .alen = 32769, .a = blk: {
            var x = good;
            x.rows = 2;
            x.scores_stride = 32768;
            break :blk x;
        } },
        .{ .alen = 32769, .a = blk: {
            var x = good;
            x.rows = 2;
            x.slot_keys = 16384;
            x.scores_stride = 0;
            break :blk x;
        } },
        .{ .alen = 32769, .a = blk: {
            var x = good;
            x.rows = 2;
            x.slot_keys = 16384;
            x.scores_stride = 32769;
            break :blk x;
        } },
        .{ .alen = 16384, .a = blk: {
            var x = good;
            x.row_base = std.math.maxInt(u32);
            break :blk x;
        } },
        .{ .alen = 1, .a = blk: {
            var x = good;
            x.rows = std.math.maxInt(u32);
            x.scores_stride = std.math.maxInt(u32);
            break :blk x;
        } },
    };
    for (bad_scores) |bc| {
        var enc = MockEnc{};
        ixScores(&pipes, MockPipe.scalar, @as(?MockPipe, .nax), &enc, big, big, big, big, big, bc.alen, true, bc.a);
        try t.expectEqual(@as(usize, 0), enc.dispatches);
    }

    // Undersized backing buffers or overflowing offsets refuse score dispatch with zero GPU dispatches.
    const bad_score_refs = [_][5]MockRef{
        .{ tiny, big, big, big, big },
        .{ big, tiny, big, big, big },
        .{ big, big, tiny, big, big },
        .{ big, big, big, tiny, big },
        .{ big, big, big, big, tiny },
        .{ big, big, big, big, bad_off },
    };
    for (bad_score_refs) |r| {
        var enc = MockEnc{};
        ixScores(&pipes, MockPipe.scalar, @as(?MockPipe, .nax), &enc, r[0], r[1], r[2], r[3], r[4], 32769, true, good);
        try t.expectEqual(@as(usize, 0), enc.dispatches);
    }

    // Malformed top-k arguments (including narrow stride and overflow) issue zero GPU dispatches.
    const bad_topk = [_]struct { alen: u32, a: DsaArgs }{
        .{ .alen = 16384, .a = blk: {
            var x = good;
            x.rows = 0;
            break :blk x;
        } },
        .{ .alen = 16384, .a = blk: {
            var x = good;
            x.topk = 0;
            break :blk x;
        } },
        .{ .alen = 0, .a = good },
        .{ .alen = 16384, .a = blk: {
            var x = good;
            x.slot_keys = 0;
            x.scores_stride = 0;
            break :blk x;
        } },
        .{ .alen = 32769, .a = blk: {
            var x = good;
            x.rows = 2;
            x.scores_stride = 1;
            break :blk x;
        } },
        .{ .alen = 32769, .a = blk: {
            var x = good;
            x.rows = 2;
            x.slot_keys = 16384;
            x.scores_stride = 0;
            break :blk x;
        } },
        .{ .alen = 32769, .a = blk: {
            var x = good;
            x.row_base = std.math.maxInt(u32);
            break :blk x;
        } },
        .{ .alen = 1, .a = blk: {
            var x = good;
            x.rows = std.math.maxInt(u32);
            x.scores_stride = std.math.maxInt(u32);
            break :blk x;
        } },
    };
    for (bad_topk) |bc| {
        var enc = MockEnc{};
        ixTopk(&pipes, MockPipe.scalar, &enc, big, big, big, bc.alen, ts, bc.a);
        try t.expectEqual(@as(usize, 0), enc.dispatches);
    }

    // Undersized top-k outputs or parallel scratch buffers refuse dispatch with zero GPU dispatches.
    const bad_topk_refs = [_]struct { sc: MockRef, mr: MockRef, tk: MockRef, s: MockScratch }{
        .{ .sc = tiny, .mr = big, .tk = big, .s = ts },
        .{ .sc = big, .mr = tiny, .tk = big, .s = ts },
        .{ .sc = big, .mr = big, .tk = tiny, .s = ts },
        .{ .sc = big, .mr = big, .tk = bad_off, .s = ts },
        .{ .sc = big, .mr = big, .tk = big, .s = .{ .hist = tiny, .state = big, .blk_cnt = big } },
        .{ .sc = big, .mr = big, .tk = big, .s = .{ .hist = big, .state = tiny, .blk_cnt = big } },
        .{ .sc = big, .mr = big, .tk = big, .s = .{ .hist = big, .state = big, .blk_cnt = tiny } },
    };
    for (bad_topk_refs) |c| {
        var enc = MockEnc{};
        ixTopk(&pipes, MockPipe.scalar, &enc, c.sc, c.mr, c.tk, 32769, c.s, good);
        try t.expectEqual(@as(usize, 0), enc.dispatches);
    }

    // Routing keeps main's single_slot rows >= 16 NAX path, multi-slot on m1/scalar, and <= 15 on m1/m4/m8.
    {
        var enc = MockEnc{};
        var a15 = good;
        a15.rows = 15;
        ixScores(&pipes, MockPipe.scalar, @as(?MockPipe, .nax), &enc, big, big, big, big, big, 32768, true, a15);
        try t.expectEqual(@as(usize, 1), enc.dispatches);
        try t.expectEqual(MockPipe.m8, enc.last_pipe.?);

        var a16 = good;
        a16.rows = 16;
        enc = .{};
        ixScores(&pipes, MockPipe.scalar, @as(?MockPipe, .nax), &enc, big, big, big, big, big, 65536, false, a16);
        try t.expectEqual(@as(usize, 1), enc.dispatches);
        try t.expectEqual(MockPipe.m1, enc.last_pipe.?);

        enc = .{};
        ixScores(&pipes, MockPipe.scalar, @as(?MockPipe, .nax), &enc, big, big, big, big, big, 65536, true, a16);
        try t.expectEqual(@as(usize, 1), enc.dispatches);
        try t.expectEqual(MockPipe.nax, enc.last_pipe.?);

        enc = .{};
        ixScores(&pipes, MockPipe.scalar, @as(?MockPipe, null), &enc, big, big, big, big, big, 65536, true, a16);
        try t.expectEqual(MockPipe.m8, enc.last_pipe.?);
        enc = .{};
        ixScores(&pipes, MockPipe.scalar, @as(?MockPipe, .nax), &enc, big, big, big, big, big, 2048, true, a16);
        try t.expectEqual(MockPipe.scalar, enc.last_pipe.?);
        enc = .{};
        ixScores(&pipes, MockPipe.scalar, @as(?MockPipe, .nax), &enc, big, big, big, big, big, 2049, true, a16);
        try t.expectEqual(MockPipe.nax, enc.last_pipe.?);
    }

    // Parallel top-k executes 11 synchronized dispatches with 10 barriers on concurrent encoders.
    {
        var enc = MockEnc{ .conc = true };
        ixTopk(&pipes, MockPipe.scalar, &enc, big, big, big, 32769, ts, good);
        try t.expectEqual(@as(usize, 11), enc.dispatches);
        try t.expectEqual(@as(usize, 10), enc.barriers);
        try t.expectEqual(MockPipe.emit, enc.last_pipe.?);
    }

    // Tree live-ancestor indexer refuses narrow stride / tiny buffers and dispatches valid pos >= 2048 trees.
    {
        const tgood = DsaTreeIxArgs{ .rows = 4, .slot = 0, .prefix_len = 2048, .qkv_stride = 4736, .scores_stride = 2064, .ix_heads = 4 };
        var enc = MockEnc{};
        var bad = tgood;
        bad.scores_stride = 2048; // too narrow for prefix_len=2048 + live ancestors
        treeIxScores(&pipes, &enc, big, big, big, big, big, big, big, big, bad);
        try t.expectEqual(@as(usize, 0), enc.dispatches);
        treeIxScores(&pipes, &enc, big, big, big, big, big, big, tiny, big, tgood);
        try t.expectEqual(@as(usize, 0), enc.dispatches);
        treeIxScores(&pipes, &enc, big, big, big, big, big, big, big, big, tgood);
        try t.expectEqual(@as(usize, 1), enc.dispatches);
        try t.expectEqual(MockPipe.tree_ix, enc.last_pipe.?);
    }
}
