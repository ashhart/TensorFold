//! Lossless long-context DSA pipelines: synchronized 80-part radix top-k and bit-exact SIMD scores.
const std = @import("std");
const mtl = @import("metal");
const abi = @import("kernels_abi.zig");

const Ref = abi.Ref;
const DsaArgs = abi.DsaArgs;
const DsaTopkPartArgs = abi.DsaTopkPartArgs;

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

pub fn validScoreArgs(active_len: u32, a: DsaArgs) bool {
    if (a.rows == 0 or active_len == 0) return false;
    if (a.ix_heads == 0 or a.ix_heads > max_ix_heads) return false;
    if (a.slot_keys == 0 and a.scores_stride == 0) return false;
    return true;
}

pub fn validTopkArgs(active_len: u32, a: DsaArgs) bool {
    if (a.rows == 0 or a.topk == 0 or active_len == 0) return false;
    if (a.slot_keys == 0 and a.scores_stride == 0) return false;
    return true;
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
    q_ix: Ref,
    w_ix: Ref,
    ix: Ref,
    mrows: Ref,
    scores: Ref,
    active_len: u32,
    a: DsaArgs,
) void {
    if (!validScoreArgs(active_len, a)) return;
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
    q_ix: Ref,
    w_ix: Ref,
    ix: Ref,
    mrows: Ref,
    scores: Ref,
    active_len: u32,
    single_slot: bool,
    a: DsaArgs,
) void {
    if (!validScoreArgs(active_len, a)) return;
    if (single_slot and a.rows >= 16) if (base_nax) |pipe| {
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

pub fn ixTopkSingle(base_pipe: anytype, e: anytype, scores: Ref, mrows: Ref, topk_idx: Ref, a: DsaArgs) void {
    if (a.rows == 0 or a.topk == 0) return;
    if (a.slot_keys == 0 and a.scores_stride == 0) return;
    e.setPipeline(base_pipe);
    bind(e, .{ scores, mrows, topk_idx });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn ixTopk(
    p: anytype,
    base_pipe: anytype,
    e: anytype,
    scores: Ref,
    mrows: Ref,
    topk_idx: Ref,
    active_len: u32,
    ts: TopkScratch,
    a: DsaArgs,
) void {
    if (!validTopkArgs(active_len, a)) return;
    const parts = topkParts(active_len);
    if (parts == 1) {
        ixTopkSingle(base_pipe, e, scores, mrows, topk_idx, a);
        return;
    }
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

test "nemochonk parallel DSA top-k partition schedule and ABI layout" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 32), @sizeOf(DsaTopkPartArgs));
    try t.expectEqual(@as(usize, 48), @sizeOf(DsaArgs));
    try t.expectEqual(@as(u32, 1), topkParts(2049));
    try t.expectEqual(@as(u32, 1), topkParts(32768));
    try t.expectEqual(@as(u32, 33), topkParts(32769));
    try t.expectEqual(@as(u32, 64), topkParts(65536));
    try t.expectEqual(@as(u32, 80), topkParts(262144));
    try t.expectEqual(@as(u32, 80), topkParts(1048576));
}

test "nemochonk DSA dispatchers refuse malformed inputs with zero GPU dispatches and preserve routing" {
    const t = std.testing;
    const MockPipe = enum { scalar, nax, m1, m4, m8, init, hist, pick, count, emit };
    const MockPipes = struct {
        ix_scores_m1: MockPipe = .m1,
        ix_scores_m4: MockPipe = .m4,
        ix_scores_m8: MockPipe = .m8,
        topk_init: MockPipe = .init,
        topk_hist: MockPipe = .hist,
        topk_pick: MockPipe = .pick,
        topk_count: MockPipe = .count,
        topk_emit: MockPipe = .emit,
    };
    const MockEnc = struct {
        dispatches: usize = 0,
        barriers: usize = 0,
        last_pipe: ?MockPipe = null,
        conc: bool = true,
        pub fn setPipeline(self: *@This(), p: MockPipe) void {
            self.last_pipe = p;
        }
        pub fn setBuffer(_: *@This(), _: mtl.Buffer, _: usize, _: usize) void {}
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
    const r0 = Ref{ .buf = undefined };
    const ts = TopkScratch{ .hist = r0, .state = r0, .blk_cnt = r0 };
    const pipes = MockPipes{};
    const good = DsaArgs{ .rows = 8, .slot_keys = 16384, .topk = 2048, .use_sparse = 1, .splits = 1, .qkv_stride = 4736, .has_ix = 1, .ix_heads = 4 };

    // Malformed score arguments must issue zero GPU dispatches.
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
    };
    for (bad_scores) |bc| {
        var enc = MockEnc{};
        ixScores(&pipes, MockPipe.scalar, @as(?MockPipe, .nax), &enc, r0, r0, r0, r0, r0, bc.alen, true, bc.a);
        try t.expectEqual(@as(usize, 0), enc.dispatches);
    }

    // Malformed top-k arguments must issue zero GPU dispatches.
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
    };
    for (bad_topk) |bc| {
        var enc = MockEnc{};
        ixTopk(&pipes, MockPipe.scalar, &enc, r0, r0, r0, bc.alen, ts, bc.a);
        try t.expectEqual(@as(usize, 0), enc.dispatches);
    }

    // Routing preserves main's single_slot rows >= 16 NAX path, multi-slot stays on m1/scalar, and <= 15 uses m1/m4/m8.
    {
        var enc = MockEnc{};
        var a15 = good;
        a15.rows = 15;
        ixScores(&pipes, MockPipe.scalar, @as(?MockPipe, .nax), &enc, r0, r0, r0, r0, r0, 32768, true, a15);
        try t.expectEqual(@as(usize, 1), enc.dispatches);
        try t.expectEqual(MockPipe.m8, enc.last_pipe.?);

        var a16 = good;
        a16.rows = 16;
        enc = .{};
        ixScores(&pipes, MockPipe.scalar, @as(?MockPipe, .nax), &enc, r0, r0, r0, r0, r0, 65536, false, a16);
        try t.expectEqual(@as(usize, 1), enc.dispatches);
        try t.expectEqual(MockPipe.m1, enc.last_pipe.?);

        enc = .{};
        ixScores(&pipes, MockPipe.scalar, @as(?MockPipe, .nax), &enc, r0, r0, r0, r0, r0, 65536, true, a16);
        try t.expectEqual(@as(usize, 1), enc.dispatches);
        try t.expectEqual(MockPipe.nax, enc.last_pipe.?);

        enc = .{};
        ixScores(&pipes, MockPipe.scalar, @as(?MockPipe, null), &enc, r0, r0, r0, r0, r0, 65536, true, a16);
        try t.expectEqual(@as(usize, 1), enc.dispatches);
        try t.expectEqual(MockPipe.m8, enc.last_pipe.?);
    }

    // Parallel top-k executes 11 synchronized dispatches with 10 barriers on concurrent encoders.
    {
        var enc = MockEnc{ .conc = true };
        ixTopk(&pipes, MockPipe.scalar, &enc, r0, r0, r0, 32769, ts, good);
        try t.expectEqual(@as(usize, 11), enc.dispatches);
        try t.expectEqual(@as(usize, 10), enc.barriers);
        try t.expectEqual(MockPipe.emit, enc.last_pipe.?);
    }
}
