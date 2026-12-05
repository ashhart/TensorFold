//! Kolibri 1.1's selection on Metal (sparse_rows.metal): scores, top-k, lists and masks, rule core/index_rows.zig.
const std = @import("std");
const mtl = @import("metal");
const ks = @import("kernel_sources");

pub const Ref = @import("block_rows.zig").Ref;
pub const dim = 128;
/// Query heads a score reads at most (a threadgroup's staged copy).
pub const max_heads = 16;

pub const ScoresArgs = extern struct { ld: u32, heads: u32, qs: u32, ks: u32, sink: u32, local: u32, round_q: u32, scale: f32 };
pub const TopkArgs = extern struct { ld: u32, k: u32 };
pub const ListArgs = extern struct { k: u32, sink: u32, local: u32, cap: u32, keys: u32 };

/// The library's text: the NVFP4 round's functions, then the selection's kernels; `ctl` plants a control (0: none).
pub fn source(a: std.mem.Allocator, ctl: u8) ![]u8 {
    return std.fmt.allocPrint(a, "#define TF_CTL 0\n{s}\n#undef TF_CTL\n#define TF_CTL {d}\n{s}", .{ ks.core_nvfp4_round, ctl, ks.core_sparse_rows });
}

/// Refuses what the score kernel cannot take: 1..16 heads of 128 inside a query row, a key row of at least one head.
pub fn checkScores(a: ScoresArgs) !void {
    if (a.heads == 0 or a.heads > max_heads or a.qs < a.heads * dim or a.ks < dim or a.ld == 0) return error.IndexHeads;
}

/// Refuses lists too short for their picks, sinks and local keys, or no picks.
pub fn checkLists(a: ListArgs) !void {
    if (a.k == 0 or a.cap < a.sink + a.k + a.local) return error.IndexList;
}

pub const Pipes = struct {
    scores_pipe: mtl.Pipeline,
    topk_pipe: mtl.Pipeline,
    lists_pipe: mtl.Pipeline,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, ctl: u8) !Pipes {
        const text = try source(a, ctl);
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        defer lib.deinit();
        var out: Pipes = undefined;
        var made: usize = 0;
        const names = [_][:0]const u8{ "tf_index_scores_rows", "tf_topk_rows", "tf_index_lists" };
        const slots = [_]*mtl.Pipeline{ &out.scores_pipe, &out.topk_pipe, &out.lists_pipe };
        errdefer for (slots[0..made]) |s| s.deinit();
        for (names, slots) |n, s| {
            s.* = try mtl.Pipeline.init(device, lib, n, false);
            made += 1;
        }
        if (out.topk_pipe.simdWidth() != 32) return error.UnsupportedTopkPipeline; // its scan's 8 simdgroups of 32
        return out;
    }

    pub fn deinit(p: Pipes) void {
        for ([_]mtl.Pipeline{ p.scores_pipe, p.topk_pipe, p.lists_pipe }) |q| q.deinit();
    }

    /// rows of q (bf16) at pos (u32) over key rows k (bf16): f32 scores [rows, ld], counts i32 [rows].
    pub fn scores(p: Pipes, e: mtl.ComputeEncoder, q: Ref, k: Ref, pos: Ref, out: Ref, counts: Ref, rows: usize, a: ScoresArgs) !void {
        try checkScores(a);
        e.setPipeline(p.scores_pipe);
        for ([_]Ref{ q, k, pos }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setValue(a, 3);
        e.setBuffer(out.buf, out.off, 4);
        e.setBuffer(counts.buf, counts.off, 5);
        e.dispatchGroups(mtl.Size.of(@intCast((a.ld + 63) / 64), @intCast(rows), 1), mtl.Size.of(64, 1, 1));
    }

    /// Each row's k best of its first counts[r] scores: out i32 [rows, k] ascending, -1 after; picked i32 [rows].
    pub fn topk(p: Pipes, e: mtl.ComputeEncoder, scores_: Ref, counts: Ref, out: Ref, picked: Ref, rows: usize, a: TopkArgs) !void {
        if (a.k == 0 or a.ld == 0) return error.TopkShape;
        e.setPipeline(p.topk_pipe);
        e.setBuffer(scores_.buf, scores_.off, 0);
        e.setBuffer(counts.buf, counts.off, 1);
        e.setValue(a, 2);
        e.setBuffer(out.buf, out.off, 3);
        e.setBuffer(picked.buf, picked.off, 4);
        e.dispatchGroups(mtl.Size.of(@intCast(rows), 1, 1), mtl.Size.of(256, 1, 1));
    }

    /// Rows' lists i32 [rows, cap] (positions) and counts i32 [rows]; mask u8 [rows, keys] when keys > 0.
    pub fn lists(p: Pipes, e: mtl.ComputeEncoder, pos: Ref, top: Ref, picked: Ref, list: Ref, counts: Ref, mask: Ref, rows: usize, a: ListArgs) !void {
        try checkLists(a);
        e.setPipeline(p.lists_pipe);
        for ([_]Ref{ pos, top, picked }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setValue(a, 3);
        for ([_]Ref{ list, counts, mask }, 4..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.dispatchGroups(mtl.Size.of(@intCast(rows), 1, 1), mtl.Size.of(256, 1, 1));
    }
};

test "selection on Metal: Kolibri 1.1's twelve heads of 48 and its 2,184-key lists pass, odd shapes are refused" {
    const ok: ScoresArgs = .{ .ld = 16384, .heads = 12, .qs = 48 * dim, .ks = 4 * dim, .sink = 8, .local = 128, .round_q = 1, .scale = 1.0 / 12.0 };
    try checkScores(ok);
    var bad = ok;
    bad.heads = 17;
    try std.testing.expectError(error.IndexHeads, checkScores(bad));
    bad = ok;
    bad.qs = 11 * dim;
    try std.testing.expectError(error.IndexHeads, checkScores(bad));
    try checkLists(.{ .k = 2048, .sink = 8, .local = 128, .cap = 2184, .keys = 0 });
    try std.testing.expectError(error.IndexList, checkLists(.{ .k = 2048, .sink = 8, .local = 128, .cap = 2183, .keys = 0 }));
}
