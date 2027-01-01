//! Only Ops.draft can supply a proposal. A target, prefill or grouped pass always selects fresh.
const std = @import("std");
const cuda = @import("cuda");
const geom = @import("cuda_shape.zig");

pub const Settings = struct { measure_overlap: bool = false };

pub const Call = struct {
    anchor: u64,
    allow: bool,
    measure_overlap: bool = false,
    step: usize = 0,
};
pub const Functions = struct {
    guard: cuda.Function,
    scores: cuda.Function,
    select: cuda.Function,
    measure_overlap: bool,

    fn lookup(module: cuda.Module, measure_overlap: bool) !Functions {
        const f: Functions = .{
            .guard = try module.function("fn_qsa_reuse_guard"),
            .scores = try module.function("fn_qsa_scores_reuse"),
            .select = try module.function("fn_qsa_select_reuse"),
            .measure_overlap = measure_overlap,
        };
        if (try f.guard.attribute(.max_threads_per_block) < 256 or
            try f.scores.attribute(.max_threads_per_block) < 256 or
            try f.select.attribute(.max_threads_per_block) < 1024) return error.QsaReuseThreads;
        return f;
    }
};

pub fn NS(comptime S: geom.Shape) type {
    return struct {
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const selection_policy = @import("cuda_qsa_select_policy.zig");
        const words = S.index_heads * S.index_dim;
        const query_bytes = words * 2;
        const anchor_bytes = query_bytes + S.index_top * S.index_ratio * 4;
        pub const supported = std.meta.eql(S, geom.qwen4_moe) and S.nv == 32 and
            S.index_heads == 4 and S.index_dim == 128 and S.index_top == 512 and S.index_ratio == 4;

        fn enabled() bool {
            if (comptime !supported) return false;
            return @import("sys").environment.read(bool, "TF_QWEN4_MTP_QSA_REUSE", false) catch false;
        }

        fn overlapMeasurementEnabled() bool {
            return enabled() and @import("sys").environment.read(bool, "TF_QWEN4_MTP_QSA_REUSE_OVERLAP", false) catch false;
        }

        pub fn load(module: cuda.Module) ?Functions {
            if (!enabled()) return null;
            return Functions.lookup(module, overlapMeasurementEnabled()) catch null;
        }

        // The output row occupies the first wide*2 bytes. The remainder is private draft scratch.
        pub fn outputBytes() usize {
            return S.wide * 2 + if (enabled()) @as(usize, anchor_bytes) else 0;
        }

        /// Proposal state is draft-local; a newly completed pooled block forces fresh selection.
        pub const Proposal = struct {
            previous: ?usize = null,
            step: usize = 0,

            pub fn plan(
                self: *Proposal,
                d: anytype,
                k: anytype,
                rows: usize,
                graph_uses_standard_selector: bool,
            ) ?Call {
                const prev = self.previous;
                self.previous = null;
                if (!supported or rows != 1 or d.media != null or d.out.len < S.wide * 2 + anchor_bytes or k.reuse == null) return null;
                const end = d.len + 1;
                // Eager selection switches to the cluster kernel at long contexts, whose tie order differs.
                // A captured MTP piece uses the ordinary selector, so exact reuse remains valid there.
                const cluster_selector = k.select_cl != null and selection_policy.clustered(1, end, S.index_ratio);
                if (end <= S.dense_keys or (cluster_selector and !graph_uses_standard_selector)) return null;
                const allow = prev != null and prev.? == d.len and d.len / S.index_ratio == end / S.index_ratio;
                self.previous = end;
                const proposal_step = self.step;
                self.step += 1;
                return .{
                    .anchor = d.out.ptr + S.wide * 2,
                    .allow = allow,
                    .measure_overlap = k.reuse.?.measure_overlap,
                    .step = proposal_step,
                };
            }
        };

        /// A single sparse row. qspr is dead until selection, so it holds the stream-local guard result.
        pub fn run(p: anytype, call: Call, iq: u64, pooled: u64, pos: u64, nb: usize, end: usize, fresh_select: anytype) !void {
            const f = p.k.reuse.?;
            const s = p.s;
            const hit = s.qspr;
            const allow: c_int = @intFromBool(call.allow);
            const diag_bytes = S.index_idw * @sizeOf(i32) + 3 * @sizeOf(i32);
            var diag: ?cuda.DeviceBuffer = if (call.measure_overlap) try cuda.DeviceBuffer.alloc(p.stream.d, diag_bytes) else null;
            defer if (diag) |*buffer| buffer.free();
            defer {
                if (diag != null) p.stream.synchronize() catch {};
            }
            const diag_hit = if (diag) |buffer| buffer.ptr else 0;
            var cfg: cuda.launch.Config = .{ .pdl = p.k.pdl, .grid = .{ .x = 1 }, .block = .{ .x = 256 } };
            if (call.allow) {
                var guard: cuda.Args = .{};
                for ([_]u64{ iq, call.anchor, hit }) |ptr| guard.add(ptr);
                guard.add(wt.cint(words));
                guard.add(allow);
                try cuda.launch.launch(f.guard, cfg, p.stream, &guard);
            }
            if (end / S.index_ratio <= S.index_top) {
                try p.tri.qsaScores(iq, pooled, pos, p.seq.scores, nb, 1, @min(nb, (end + S.index_ratio - 1) / S.index_ratio), p.seq.pg);
            }

            var scores: cuda.Args = .{};
            for ([_]u64{ iq, pooled, pos, p.seq.scores, hit }) |ptr| scores.add(ptr);
            scores.add(wt.cint(nb));
            scores.add(allow);
            scores.add(p.seq.pg);
            cfg.grid.y = @intCast((@min(nb, (end + S.index_ratio - 1) / S.index_ratio) + 255) / 256);
            try cuda.launch.launch(f.scores, cfg, p.stream, &scores);

            var select: cuda.Args = .{};
            for ([_]u64{ p.seq.scores, iq, pos, s.qids, s.qnk, s.qspr, call.anchor + query_bytes, call.anchor, hit }) |ptr| select.add(ptr);
            for ([_]usize{ nb, S.index_idw, S.index_top, S.index_ratio, words }) |v| select.add(wt.cint(v));
            select.add(allow);
            select.add(diag_hit);
            cfg.grid.y = 1;
            cfg.block.x = 1024;
            try cuda.launch.launch(f.select, cfg, p.stream, &select);

            if (diag) |buffer| {
                const fresh_ids = buffer.ptr + @sizeOf(i32);
                const fresh_nkr = fresh_ids + S.index_idw * @sizeOf(i32);
                const fresh_spr = fresh_nkr + @sizeOf(i32);
                try p.tri.qsaScores(iq, pooled, pos, p.seq.scores, nb, 1, @min(nb, (end + S.index_ratio - 1) / S.index_ratio), p.seq.pg);
                try fresh_select(p, 1, end, pos, fresh_ids, fresh_nkr, fresh_spr, nb);
                try p.stream.synchronize();

                var reused: [S.index_top * S.index_ratio]i32 = undefined;
                var fresh: [S.index_top * S.index_ratio]i32 = undefined;
                var hit_value: i32 = 0;
                try cuda.memory.download(p.stream.d, buffer.ptr, std.mem.asBytes(&hit_value));
                try cuda.memory.download(p.stream.d, s.qids, std.mem.sliceAsBytes(&reused));
                try cuda.memory.download(p.stream.d, fresh_ids, std.mem.sliceAsBytes(&fresh));
                var overlap_blocks: usize = 0;
                const ratio: i32 = @intCast(S.index_ratio);
                for (0..S.index_top) |i| {
                    const id = @divTrunc(reused[i * S.index_ratio], ratio);
                    for (0..S.index_top) |j| {
                        const other = @divTrunc(fresh[j * S.index_ratio], ratio);
                        if (id == other) {
                            overlap_blocks += 1;
                            break;
                        }
                    }
                }
                const ordered_equal = std.mem.eql(i32, &reused, &fresh);
                std.debug.print("QSA_MTP_SELECTED_OVERLAP mode=exact hit={d} step={d} position={d} blocks={d}/{d} ordered_equal={s}\n", .{
                    hit_value, call.step, end, overlap_blocks, S.index_top, if (ordered_equal) "yes" else "no",
                });
            }
        }
    };
}

test "Qwen4 MTP QSA anchors are proposal local and invalidate on pool growth or a gap" {
    const t = std.testing;
    const q = NS(geom.qwen4_moe);
    const flash = NS(geom.flashnext);
    try t.expect(!flash.supported and q.supported);
    try t.expectEqual(geom.flashnext.wide * 2, flash.outputBytes());
    var a: q.Proposal = .{};
    var b: q.Proposal = .{};
    const Drafter = struct { len: usize, media: ?u8, out: struct { ptr: u64, len: usize } };
    var d: Drafter = .{ .len = 2050, .media = null, .out = .{ .ptr = 1, .len = 65536 } };
    const k = .{ .reuse = @as(?Settings, .{}), .select_cl = @as(?u8, 1) };
    try t.expect(a.plan(d, k, 1, false) == null);
    d.len += 1;
    try t.expect(!a.plan(d, k, 1, false).?.allow);
    d.len += 1;
    try t.expect(a.plan(d, k, 1, false).?.allow);
    try t.expect(!b.plan(d, k, 1, false).?.allow);
    d.len += 2;
    try t.expect(!a.plan(d, k, 1, false).?.allow);
    d.len += 1;
    try t.expect(!a.plan(d, k, 1, false).?.allow);
    d.len -= 2;
    try t.expect(!a.plan(d, k, 1, false).?.allow);
    try t.expect(a.plan(d, k, 2, false) == null);
    d.len += 1;
    try t.expect(!a.plan(d, k, 1, false).?.allow);
    d.len = 131070;
    try t.expect(a.plan(d, k, 1, false) != null);
    d.len = 131071;
    try t.expect(a.plan(d, k, 1, false) == null);
    const captured_long = a.plan(d, k, 1, true) orelse return error.TestUnexpectedResult;
    try t.expect(!captured_long.allow);
    d.len = 131072;
    const captured_long_hit = a.plan(d, k, 1, true) orelse return error.TestUnexpectedResult;
    try t.expect(captured_long_hit.allow);
    var near_capacity: q.Proposal = .{};
    d.len = 262000;
    try t.expect(near_capacity.plan(d, k, 1, false) == null);
    const captured_near_capacity = near_capacity.plan(d, k, 1, true) orelse return error.TestUnexpectedResult;
    try t.expect(!captured_near_capacity.allow);
    d.len = 262001;
    const captured_near_capacity_hit = near_capacity.plan(d, k, 1, true) orelse return error.TestUnexpectedResult;
    try t.expect(captured_near_capacity_hit.allow);
    d.len = 16384;
    d.out.len = geom.qwen4_moe.wide * 2;
    try t.expect(a.plan(d, k, 1, false) == null);
}

test "Qwen4 MTP QSA mapped draft reserves and exposes its anchor before the next piece" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const t = std.testing;
    const env = @import("sys").env;
    const name = "TF_QWEN4_MTP_QSA_REUSE";
    const before = if (std.c.getenv(name)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (before) |v| {
            _ = env.setenv(name, v, 1);
            t.allocator.free(v);
        } else _ = env.unsetenv(name);
    }
    const shape = geom.qwen4_moe;
    const Draft = @import("cuda_mtp_draft.zig").NS(shape).Draft;
    const Paged = @import("cuda_pages.zig").NS(shape).Paged;
    var driver = cuda.paging_test_device.Device.driver();
    var ids: [16]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(ids.len - 1 - i);
    const pages: Paged = .{
        .base = 0x100000,
        .table = .{ .d = &driver, .ptr = 0x2000, .len = @sizeOf(@TypeOf(ids)), .borrowed = true },
        .ids = &ids,
        .tokens = 256,
        .own_ids = false,
    };
    for ([_][:0]const u8{ "0", "1" }) |flag| {
        try t.expectEqual(@as(c_int, 0), env.setenv(name, flag, 1));
        var pieces: std.ArrayList(u64) = .empty;
        defer pieces.deinit(t.allocator);
        try Draft.pieceSizes(t.allocator, &pieces, 128, 48);
        // Place the pieces end to end so alignment padding cannot hide an undersized reservation.
        var ptr: u64 = 0x10000000;
        for (pieces.items) |*size| {
            const bytes = size.*;
            size.* = ptr;
            ptr += bytes;
        }
        var draft = try Draft.initPieces(t.allocator, &driver, 4096, 128, 48, &pages, pieces.items);
        defer draft.deinit();
        const expected: usize = shape.wide * 2 + if (flag[0] == '1') @as(usize, 9_216) else 0;
        try t.expectEqual(expected, draft.out.len);
        try t.expectEqual(draft.out.ptr + expected, draft.dlogits.ptr);
        draft.len = 2051;
        var proposal: NS(shape).Proposal = .{};
        const kernels = .{ .reuse = @as(?Settings, .{}), .select_cl = @as(?u8, null) };
        const call = proposal.plan(&draft, kernels, 1, false);
        try t.expectEqual(flag[0] == '1', call != null);
        if (call) |prime| {
            try t.expect(!prime.allow);
            try t.expectEqual(draft.out.ptr + shape.wide * 2, prime.anchor);
            draft.len += 1;
            try t.expect(proposal.plan(&draft, kernels, 1, false).?.allow);
        }
    }
}
