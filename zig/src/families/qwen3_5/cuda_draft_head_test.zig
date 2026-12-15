//! Exact-only unit tests for DFlash2 bounded-tree head pruning.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const dr = lanes.drafter;
const draft = @import("cuda_draft.zig");
const frame = @import("cuda_draft_frame.zig");
const layers = @import("cuda_layers.zig");

const lp_words = 43;
const words_at = frame.words_at;
const stagedLen = frame.stagedLen;
const selectionRows = frame.selectionRows;
const selectionRowsFor = frame.selectionRowsFor;
const headSupportsPruning = frame.headSupportsPruning;
const mixedHeadRows = frame.mixedHeadRows;
const kernels = frame.kernels;

test "DFlash head pruning: truncated candidates produce the identical bounded tree" {
    const t = std.testing;
    const walker = lanes.draft_tree;
    var words: [15 * lp_words * 4]u8 align(4) = @splat(0);
    const w = std.mem.bytesAsSlice(u32, &words);
    for (0..15) |r| for (0..4) |j| {
        w[r * lp_words + 2 + j] = @intCast(r * 4 + j);
        const score: f32 = @as(f32, @floatFromInt((r * 7 + j * 3) % 11)) - 5;
        w[r * lp_words + 22 + j] = @bitCast(score);
    };
    const rank = 2;
    var projected: [15 * rank]u16 = undefined;
    for (&projected, 0..) |*h, i| h.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(i % 7)) * 0.25 - 0.75)) >> 16);
    var predecessor: [64 * rank]u16 = undefined;
    var successor: [64 * rank]u16 = undefined;
    for (&predecessor, &successor, 0..) |*pr, *su, i| {
        pr.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt((i * 3) % 9)) * 0.25 - 1.0)) >> 16);
        su.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt((i * 5 + 1) % 9)) * 0.25 - 1.0)) >> 16);
    }
    const zeros: [64 * rank]u16 = @splat(0);
    const samplings = [_]?lanes.Sampling{ null, .{ .seed = 0x51a7c0de, .temperature = 0.85 } };
    for ([_]bool{ false, true }) |with_selector| for (samplings) |sampling| {
        const hp = if (with_selector) projected[0..] else zeros[0 .. 15 * rank];
        var c: walker.Candidates = .{
            .words = &words,
            .projected = std.mem.sliceAsBytes(hp),
            .topk = 4,
            .rank = rank,
            .predecessor = if (with_selector) &predecessor else &zeros,
            .successor = if (with_selector) &successor else &zeros,
            .sampling = sampling,
            .position = 137,
        };
        for (1..16) |budget| {
            var all_ids: [15]u32 = undefined;
            var all_parents: [15]i32 = undefined;
            var all_chances: [15]f64 = undefined;
            var cut_ids: [15]u32 = undefined;
            var cut_parents: [15]i32 = undefined;
            var cut_chances: [15]f64 = undefined;
            c.words = &words;
            c.projected = std.mem.sliceAsBytes(hp);
            const a = try walker.grow(64, c, 0, 15, budget, &all_ids, &all_parents, &all_chances);
            c.words = words[0 .. budget * lp_words * 4];
            c.projected = std.mem.sliceAsBytes(hp[0 .. budget * rank]);
            const b = try walker.grow(64, c, 0, budget, budget, &cut_ids, &cut_parents, &cut_chances);
            try t.expectEqual(a, b);
            try t.expectEqualSlices(u32, all_ids[0..a], cut_ids[0..b]);
            try t.expectEqualSlices(i32, all_parents[0..a], cut_parents[0..b]);
            for (all_chances[0..a], cut_chances[0..b]) |ca, cb| {
                try t.expectEqual(@as(u64, @bitCast(ca)), @as(u64, @bitCast(cb)));
            }
        }
    };
}

test "DFlash head pruning: selectionRows boundaries and exact-only guards" {
    const t = std.testing;
    const shape: lanes.shape.Shape = .{
        .parents = @constCast(&[_]i32{ -1, 0 }),
        .depths = @constCast(&[_]u8{ 0, 1 }),
        .ranks = @constCast(&[_]u8{ 0, 0 }),
        .expected = 0,
    };
    const plain = [_]dr.Hold{
        .{ .stream = @ptrFromInt(0x1000), .pending = 1, .position = 10, .depth = 7 },
        .{ .stream = @ptrFromInt(0x2000), .pending = 2, .position = 11, .depth = 7 },
    };
    const with_lanes = [_]dr.Hold{
        plain[0],
        .{ .stream = @ptrFromInt(0x2000), .pending = 2, .position = 11, .depth = 7, .lanes = &shape },
    };

    try t.expectEqual(@as(usize, 7), selectionRows(8, 4, &plain));
    try t.expectEqual(@as(usize, 15), selectionRows(16, 0, &plain));
    for (1..15) |nodes| try t.expectEqual(nodes, selectionRows(16, nodes, &plain));
    try t.expectEqual(@as(usize, 15), selectionRows(16, 15, &plain));
    try t.expectEqual(@as(usize, 15), selectionRows(16, 24, &plain));
    try t.expectEqual(@as(usize, 15), selectionRows(16, 7, &with_lanes));

    // Proposal projections never cross dflash_projection_prompt_cutoff at any pruned or unpruned row count.
    for (1..129) |rows| {
        try t.expect(!draft.precision.prompt(.proposal, rows, draft.precision.dflash_projection_prompt_cutoff));
    }

    // Exact-only guards on selectionRowsFor: projection_role, trace, and head format dispatch.
    const MockEngine = struct { head: layers.Proj };
    const MockDraft = struct {
        c: struct { block: usize },
        tree_nodes: usize,
        projection_role: draft.precision.Role,
        trace: ?*draft.trace.Trace,
        e: *MockEngine,
    };
    const a4_head: layers.Proj = .{ .a4 = .{ .w = 0, .s = 0, .b = 0, .n = 248320, .k = 5120, .npad = 248320 } };
    const an_head: layers.Proj = .{ .an = .{ .w = 0, .s = 0, .b = 0, .n = 248320, .k = 5120, .npad = 248320, .bits = 8 } };
    const ql_head: layers.Proj = .{ .ql = .{ .nvfp4 = cuda.nvfp4.weight(0, 0, 1.0, 248320, 5120) } };
    const x3_head: layers.Proj = .{ .x3 = .{ .trellis = 0, .suh = 0, .svh = 0, .k = 5120, .n = 248320, .halves = 12, .codebook = .mul1, .stride_k = 0, .stride_nb = 0 } };
    const bf_head: layers.Proj = .{ .bf = .{ .w = 0, .n = 248320, .k = 5120 } };
    const tfq3_head: layers.Proj = .{ .tfq3 = .{ .words = 0, .scales = 0, .tables = 0, .n = 248320, .k = 5120, .bits = 4, .sr_split = 0, .row_off = 0 } };
    const tfq5_head: layers.Proj = .{ .tfq5 = .{ .words = 0, .scales = 0, .lut_fp16 = 0, .lut_e4m3 = 0, .su = 0, .sv = 0, .n = 248320, .k = 5120, .rate_x2 = 8 } };

    for ([_]layers.Proj{ a4_head, an_head, ql_head, x3_head, bf_head, tfq3_head }) |h| {
        try t.expect(headSupportsPruning(h));
        var eng = MockEngine{ .head = h };
        const d = MockDraft{ .c = .{ .block = 16 }, .tree_nodes = 7, .projection_role = .proposal, .trace = null, .e = &eng };
        try t.expectEqual(@as(usize, 7), selectionRowsFor(&d, &plain));
    }
    try t.expect(!headSupportsPruning(tfq5_head));
    var tfq5_eng = MockEngine{ .head = tfq5_head };
    const tfq5_d = MockDraft{ .c = .{ .block = 16 }, .tree_nodes = 7, .projection_role = .proposal, .trace = null, .e = &tfq5_eng };
    try t.expectEqual(@as(usize, 15), selectionRowsFor(&tfq5_d, &plain));

    var a4_eng = MockEngine{ .head = a4_head };
    const prompt_d = MockDraft{ .c = .{ .block = 16 }, .tree_nodes = 7, .projection_role = .prompt, .trace = null, .e = &a4_eng };
    try t.expectEqual(@as(usize, 15), selectionRowsFor(&prompt_d, &plain));
    const live_d = MockDraft{ .c = .{ .block = 16 }, .tree_nodes = 7, .projection_role = .live, .trace = null, .e = &a4_eng };
    try t.expectEqual(@as(usize, 15), selectionRowsFor(&live_d, &plain));
    var dummy_trace: draft.trace.Trace = undefined;
    const traced_d = MockDraft{ .c = .{ .block = 16 }, .tree_nodes = 7, .projection_role = .proposal, .trace = &dummy_trace, .e = &a4_eng };
    try t.expectEqual(@as(usize, 15), selectionRowsFor(&traced_d, &plain));
}

test "DFlash head pruning: mixedHeadRows compacts pruned per-stream rows in stream order" {
    const t = std.testing;
    const Trace = struct {
        const Copy = struct { dst: u64, src: u64, bytes: usize };
        var device: [2]Copy = undefined;
        var device_n: usize = 0;
        var host: [2]Copy = undefined;
        var host_n: usize = 0;
        var proj_rows: [3]usize = undefined;
        var proj_n: usize = 0;
        var topk_rows: [2]usize = undefined;
        var topk_n: usize = 0;

        fn copyDevice(dst: u64, src: u64, bytes: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            device[device_n] = .{ .dst = dst, .src = src, .bytes = bytes };
            device_n += 1;
            return cuda.abi.success;
        }
        fn copyHost(dst: ?*anyopaque, src: u64, bytes: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            host[host_n] = .{ .dst = @intFromPtr(dst.?), .src = src, .bytes = bytes };
            host_n += 1;
            return cuda.abi.success;
        }
        fn copy2d(_: *const cuda.abi.Memcpy2D, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return cuda.abi.success;
        }
    };
    const Draws = struct {
        pub fn topkRows(_: *@This(), _: cuda.Stream, _: u64, _: usize, _: u8, _: u64, _: u64, rows: usize) !void {
            Trace.topk_rows[Trace.topk_n] = rows;
            Trace.topk_n += 1;
        }
    };
    const E = struct {
        d: *cuda.Driver,
        stream: cuda.Stream,
        head: layers.Proj,
        affine: struct { pdl: bool },
        fns: struct { sums: cuda.Function },
        draws: Draws,
        pub fn run(_: *@This(), _: cuda.Function, _: [3]usize, _: [3]usize, _: anytype) !void {}
        pub fn projSums(_: *@This(), _: layers.Proj, _: u64, _: u64, _: u64, rows: usize, _: bool, _: u64) !void {
            Trace.proj_rows[Trace.proj_n] = rows;
            Trace.proj_n += 1;
        }
        pub fn projManySums(_: *@This(), _: []const layers.Proj, _: u64, _: u64, _: []const u64, _: usize, _: bool, _: u64) !void {}
    };
    const D = struct {
        e: *E,
        c: struct { block: usize, hidden: usize, vocab: usize, topk: usize },
        x: u64,
        h2: u64,
        logits: u64,
        xs: u64,
        parts: u64,
        words: u64,
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuMemcpyDtoDAsync_v2 = Trace.copyDevice;
    driver.api.cuMemcpyDtoHAsync_v2 = Trace.copyHost;
    driver.api.cuMemcpy2DAsync_v2 = Trace.copy2d;
    const q = cuda.exl3;
    const st = q.strides(5120, 248320, 12, false);
    const weight: q.Weight = .{ .trellis = 0x8000, .suh = 0x9000, .svh = 0xa000, .k = 5120, .n = 248320, .halves = 12, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb };
    var e = E{ .d = &driver, .stream = .{ .d = &driver, .handle = null }, .head = .{ .x3 = weight }, .affine = .{ .pdl = false }, .fns = .{ .sums = .{ .d = &driver, .handle = null } }, .draws = .{} };
    const d = D{ .e = &e, .c = .{ .block = 16, .hidden = 64, .vocab = 248320, .topk = 2 }, .x = 0x100000, .h2 = 0x200000, .logits = 0x300000, .xs = 0x400000, .parts = 0x500000, .words = 0x600000 };
    var contexts: [2]draft.Ctx = .{ .{ .ring = undefined, .wide = true }, .{ .ring = undefined } };
    const refs = [_]*draft.Ctx{ &contexts[0], &contexts[1] };
    var storage: [stagedLen(2)]u8 align(8) = undefined;
    Trace.device_n = 0;
    Trace.host_n = 0;
    Trace.proj_n = 0;
    Trace.topk_n = 0;

    const per: usize = 7;
    try mixedHeadRows(&d, &refs, &storage, per);
    const input_bytes = per * d.c.hidden * 2;
    const word_bytes = per * lp_words * 4;
    try t.expectEqual(@as(usize, 2), Trace.device_n);
    try t.expectEqual(@as(usize, 2), Trace.host_n);
    try t.expectEqual(@as(usize, 3), Trace.proj_n);
    try t.expectEqual(@as(usize, 2), Trace.topk_n);
    for (Trace.proj_rows) |rows| try t.expectEqual(per, rows);
    for (Trace.topk_rows) |rows| try t.expectEqual(per, rows);
    try t.expectEqual(d.x + input_bytes, Trace.device[0].src);
    try t.expectEqual(input_bytes, Trace.device[0].bytes);
    try t.expectEqual(d.x, Trace.device[1].src);
    try t.expectEqual(input_bytes, Trace.device[1].bytes);
    try t.expectEqual(@intFromPtr(&storage) + words_at + word_bytes, Trace.host[0].dst);
    try t.expectEqual(word_bytes, Trace.host[0].bytes);
    try t.expectEqual(@intFromPtr(&storage) + words_at, Trace.host[1].dst);
    try t.expectEqual(word_bytes, Trace.host[1].bytes);
}

test "DFlash head pruning: kernels skip single-stream 2D copy and pack pruned multi-stream rows" {
    const t = std.testing;
    const Trace = struct {
        var copy2d_count: usize = 0;
        var last_copy: cuda.abi.Memcpy2D = undefined;
        var mask_rows_calls: usize = 0;
        var final_norm_x: u64 = 0;
        var final_norm_rows: usize = 0;
        var head_rows: usize = 0;
        var topk_rows: usize = 0;
        var selector_rows: usize = 0;

        fn copy2d(m: *const cuda.abi.Memcpy2D, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            copy2d_count += 1;
            last_copy = m.*;
            return cuda.abi.success;
        }
        fn reset() void {
            copy2d_count = 0;
            mask_rows_calls = 0;
            final_norm_x = 0;
            final_norm_rows = 0;
            head_rows = 0;
            topk_rows = 0;
            selector_rows = 0;
        }
    };
    const Draws = struct {
        pub fn topkRows(_: *@This(), _: cuda.Stream, _: u64, _: usize, _: u8, _: u64, _: u64, rows: usize) !void {
            Trace.topk_rows = rows;
        }
    };
    const E = struct {
        d: *cuda.Driver,
        stream: cuda.Stream,
        head: layers.Proj,
        affine: struct { pdl: bool },
        fns: struct { mlp_act: cuda.Function, sums: cuda.Function },
        draws: Draws,
        pub fn embed(_: *@This(), _: u64, _: u64, _: usize, _: u64) !void {}
        pub fn run(_: *@This(), f: cuda.Function, _: [3]usize, _: [3]usize, _: anytype) !void {
            if (@intFromPtr(f.handle) == 4) Trace.mask_rows_calls += 1;
        }
        pub fn projSums(_: *@This(), _: layers.Proj, _: u64, _: u64, _: u64, rows: usize, _: bool, _: u64) !void {
            Trace.head_rows = rows;
        }
        pub fn projManySums(_: *@This(), _: []const layers.Proj, _: u64, _: u64, _: []const u64, _: usize, _: bool, _: u64) !void {}
    };
    const Layer = struct {
        input_norm: u64 = 0,
        attn_conv: u64 = 0,
        attn_base: u64 = 0,
        q: u64 = 0,
        k: u64 = 0,
        v: u64 = 0,
        q_norm: u64 = 0,
        k_norm: u64 = 0,
        o: u64 = 0,
        post_norm: u64 = 0,
        mlp_conv: u64 = 0,
        mlp_base: u64 = 0,
        gate: u64 = 0,
        up: u64 = 0,
        down: u64 = 0,
    };
    const Config = struct {
        block: usize,
        hidden: usize,
        vocab: usize,
        topk: usize,
        intermediate: usize,
        heads: usize,
        kv_heads: usize,
        window: usize,
        eps: f32,
        theta: f32,
        group: usize,
        kind: draft.Config.Kind = .dflash2,
        pub fn ringRows(_: @This()) usize {
            return 32;
        }
        pub fn chunks(_: @This()) usize {
            return 1;
        }
    };
    const D = struct {
        e: *E,
        c: Config,
        w: struct { layers: []const Layer, final_norm: u64, selector: u64 },
        fns: struct {
            mask_rows: cuda.Function,
            dyn_conv_batch: cuda.Function,
            norm_rope_batch: cuda.Function,
            attn_partial: cuda.Function,
            attn_merge: cuda.Function,
        },
        full_head: bool,
        ids: u64,
        segments: u64 = 0,
        h: u64,
        h2: u64,
        x: u64,
        xin: u64 = 0,
        dyn: u64 = 0,
        qraw: u64 = 0,
        q: u64 = 0,
        kraw: u64 = 0,
        kb: u64 = 0,
        vb: u64 = 0,
        att: u64 = 0,
        o: u64 = 0,
        gate: u64 = 0,
        up: u64 = 0,
        act: u64 = 0,
        pm: u64 = 0,
        pl: u64 = 0,
        po: u64 = 0,
        xs: u64,
        logits: u64,
        parts: u64,
        words: u64,
        hp: u64,
        staged: struct { bytes: []u8 },
        pub fn norm(_: *@This(), src: u64, _: u64, _: u64, rows: usize) !void {
            Trace.final_norm_x = src;
            Trace.final_norm_rows = rows;
        }
        pub fn proj(_: *@This(), _: u64, _: u64, _: u64, rows: usize) !void {
            Trace.selector_rows = rows;
        }
        pub fn projAgain(_: *@This(), _: u64, _: u64, _: u64, _: usize) !void {}
        pub fn projMany(_: *@This(), _: []const u64, _: u64, _: []const u64, _: usize) !void {}
        pub fn projManySums(_: *@This(), _: []const u64, _: u64, _: []const u64, _: usize, _: bool) !void {}
    };
    var driver: cuda.Driver = undefined;
    driver.api.cuMemcpy2DAsync_v2 = Trace.copy2d;
    const noop_fn: cuda.Function = .{ .d = &driver, .handle = null };
    var e = E{
        .d = &driver,
        .stream = .{ .d = &driver, .handle = null },
        .head = .{ .bf = .{ .w = 0, .n = 256, .k = 128 } },
        .affine = .{ .pdl = false },
        .fns = .{ .mlp_act = noop_fn, .sums = noop_fn },
        .draws = .{},
    };
    var staging: [stagedLen(2)]u8 align(8) = undefined;
    var d = D{
        .e = &e,
        .c = .{ .block = 16, .hidden = 128, .vocab = 256, .topk = 4, .intermediate = 256, .heads = 2, .kv_heads = 1, .window = 32, .eps = 1e-6, .theta = 1e7, .group = 16 },
        .w = .{ .layers = &.{}, .final_norm = 0x10, .selector = 0x20 },
        .fns = .{
            .mask_rows = .{ .d = &driver, .handle = @ptrFromInt(4) },
            .dyn_conv_batch = noop_fn,
            .norm_rope_batch = noop_fn,
            .attn_partial = noop_fn,
            .attn_merge = noop_fn,
        },
        .full_head = true,
        .ids = 0x1000,
        .h = 0x10000,
        .h2 = 0x20000,
        .x = 0x30000,
        .xs = 0x40000,
        .logits = 0x50000,
        .parts = 0x60000,
        .words = 0x70000,
        .hp = 0x80000,
        .staged = .{ .bytes = &staging },
    };
    var contexts: [4]draft.Ctx = @splat(.{ .ring = undefined });
    const refs = [_]*draft.Ctx{ &contexts[0], &contexts[1], &contexts[2], &contexts[3] };

    // Single stream, pruned to 7 rows: reads contiguous rows after pending without 2D copy.
    Trace.reset();
    _ = try kernels(&d, 1, refs[0..1], 7);
    try t.expectEqual(@as(usize, 0), Trace.copy2d_count);
    try t.expectEqual(@as(usize, 0), Trace.mask_rows_calls);
    try t.expectEqual(d.h + d.c.hidden * 2, Trace.final_norm_x);
    try t.expectEqual(@as(usize, 7), Trace.final_norm_rows);
    try t.expectEqual(@as(usize, 7), Trace.head_rows);
    try t.expectEqual(@as(usize, 7), Trace.topk_rows);
    try t.expectEqual(@as(usize, 7), Trace.selector_rows);

    // Four streams, pruned to 7 rows: packs 4 x 7 rows via cuMemcpy2DAsync_v2 into d.h2.
    Trace.reset();
    _ = try kernels(&d, 4, &refs, 7);
    try t.expectEqual(@as(usize, 1), Trace.copy2d_count);
    try t.expectEqual(@as(usize, 0), Trace.mask_rows_calls);
    try t.expectEqual(d.h + d.c.hidden * 2, Trace.last_copy.src);
    try t.expectEqual(@as(usize, 16 * 128 * 2), Trace.last_copy.src_pitch);
    try t.expectEqual(d.h2, Trace.last_copy.dst);
    try t.expectEqual(@as(usize, 7 * 128 * 2), Trace.last_copy.dst_pitch);
    try t.expectEqual(@as(usize, 7 * 128 * 2), Trace.last_copy.width);
    try t.expectEqual(@as(usize, 4), Trace.last_copy.height);
    try t.expectEqual(d.h2, Trace.final_norm_x);
    try t.expectEqual(@as(usize, 28), Trace.final_norm_rows);
    try t.expectEqual(@as(usize, 28), Trace.head_rows);
    try t.expectEqual(@as(usize, 28), Trace.topk_rows);
    try t.expectEqual(@as(usize, 28), Trace.selector_rows);

    // Four streams, full 15 rows: keeps original mask_rows kernel path.
    Trace.reset();
    _ = try kernels(&d, 4, &refs, 15);
    try t.expectEqual(@as(usize, 0), Trace.copy2d_count);
    try t.expectEqual(@as(usize, 1), Trace.mask_rows_calls);
    try t.expectEqual(d.h2, Trace.final_norm_x);
    try t.expectEqual(@as(usize, 60), Trace.final_norm_rows);
    try t.expectEqual(@as(usize, 60), Trace.head_rows);
    try t.expectEqual(@as(usize, 60), Trace.topk_rows);
    try t.expectEqual(@as(usize, 60), Trace.selector_rows);
}

test "DFlash checkedColumnId: valid spans keep token ids and sentinels are refused" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 0), try frame.checkedColumnId(0));
    try t.expectEqual(@as(u32, 98303), try frame.checkedColumnId(98303));
    try t.expectEqual(@as(u32, 248032), try frame.checkedColumnId(98304));
    try t.expectEqual(@as(u32, 248319), try frame.checkedColumnId(98591));
    try t.expectError(error.ProposalNonfinite, frame.checkedColumnId(98592));
    try t.expectError(error.ProposalNonfinite, frame.checkedColumnId(0xFFFF_FFFF));
}

test "DFlash head pruning: frame staging bounds a tree's depth by the drafter's node budget, not the environment" {
    const t = std.testing;
    const c: draft.Config = .{ .hidden = 64, .intermediate = 64, .layers = 1, .vocab = 1000, .heads = 1, .kv_heads = 1, .head_dim = 64, .block = 16, .mask = 999, .window = 16, .group = 64, .rank = 4, .topk = 4, .eps = 1e-6, .theta = 1e4, .taps = @splat(0), .n_taps = 0 };
    const st = try t.allocator.alignedAlloc(u8, .@"8", stagedLen(c.rank));
    defer t.allocator.free(st);
    var ctx: draft.Ctx = .{ .ring = .{ .d = undefined, .ptr = 0x1000, .len = 64 }, .begin = 0, .end = 9 };
    const contexts = [_]*draft.Ctx{&ctx};
    for ([_]struct { nodes: usize, depth: u32, ok: bool }{
        .{ .nodes = 40, .depth = 40, .ok = true }, .{ .nodes = 40, .depth = 41, .ok = false },
        .{ .nodes = 0, .depth = 15, .ok = true },  .{ .nodes = 0, .depth = 16, .ok = false },
    }) |case| {
        const items = [_]dr.Hold{.{ .stream = undefined, .pending = 7, .position = 10, .depth = case.depth }};
        if (case.ok) {
            try frame.stage(c, case.nodes, &items, &contexts, st);
            const ids = std.mem.bytesAsSlice(u32, st[0 .. c.block * 4]);
            try t.expectEqual(@as(u32, 7), ids[0]);
            for (ids[1..]) |id| try t.expectEqual(c.mask, id);
            try t.expectEqual(@as(u64, 0x1000), frame.segments(st)[0].ring);
        } else try t.expectError(error.BadDraftFrame, frame.stage(c, case.nodes, &items, &contexts, st));
    }
}
