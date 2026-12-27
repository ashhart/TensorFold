//! Sparse attention of a window in three steps (ling/csa_window.metal), with the bits of `mlaSparseAttend`.
const std = @import("std");
const mtl = @import("metal");
const types = @import("native_kernels_types.zig");

const Ref = types.Ref;
const bind = @import("native_kernels.zig").bind;

pub const Pipes = struct {
    scores: mtl.Pipeline,
    weights: mtl.Pipeline,
    sums: mtl.Pipeline,

    pub fn deinit(p: *Pipes) void {
        inline for (.{ "scores", "weights", "sums" }) |f| @field(p, f).deinit();
    }

    /// Keys between two heads' scores: `ling_csa_room` in the kernels.
    fn room(a: types.CsaArgs) usize {
        return std.mem.alignForward(usize, @as(usize, a.budget) * 4 + 4, 256);
    }

    /// Longer rounds keep more cores busy, and their scores would not fit.
    pub fn takes(p: *const Pipes, a: types.CsaArgs, floats: usize) bool {
        _ = p;
        return a.rows <= 16 and a.ratio == 4 and 2 * @as(usize, a.rows) * a.heads * room(a) <= floats;
    }

    /// The attention over each row's picked keys. A window takes three steps, which reuse the block scores' buffer.
    pub fn attend(p: *const Pipes, k: anytype, e: mtl.ComputeEncoder, work: Ref, floats: usize, q: Ref, qlat: Ref, mrows: Ref, top_blocks: Ref, top_counts: Ref, olat: Ref, a: types.CsaArgs) void {
        if (p.takes(a, floats)) return p.encode(e, q, qlat, mrows, top_blocks, top_counts, work, olat, a);
        k.mlaSparseAttend(e, q, qlat, mrows, top_blocks, top_counts, olat, a);
    }

    /// `work`: the scores and then the weights, FP32, a value a key and head each.
    pub fn encode(p: *const Pipes, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, mrows: Ref, top_blocks: Ref, top_counts: Ref, work: Ref, olat: Ref, a: types.CsaArgs) void {
        if (a.rows == 0 or a.heads == 0) return;
        const weights = work.at(@as(usize, a.rows) * a.heads * room(a) * 4);
        e.setPipeline(p.scores);
        bind(e, .{ q, qlat, mrows, top_blocks, top_counts, work });
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of((a.heads + 15) / 16, room(a) / 32, a.rows), mtl.Size.of(256, 1, 1));
        e.barrier();
        e.setPipeline(p.weights);
        bind(e, .{ work, mrows, top_blocks, top_counts, weights });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(32, 1, 1));
        e.barrier();
        e.setPipeline(p.sums);
        bind(e, .{ weights, mrows, top_blocks, top_counts, olat });
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(16, (a.heads + 31) / 32, a.rows), mtl.Size.of(256, 1, 1));
    }
};
