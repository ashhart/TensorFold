const flashnext_geom = @import("cuda_shape.zig");
pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const dims = wt.dims;
        const vocab = wt.vocab;
        const proposal = @import("core").proposal_vocab;
        const Role = @typeInfo(@typeInfo(@TypeOf(@import("cuda_mtp_load.zig").NS(S).mode)).@"fn".return_type.?).error_union.payload;
        pub fn artifact(gpa: std.mem.Allocator, store: *wt.Store, ids: []const u32, role: Role) !proposal.Artifact {
            if (store.full_pack) {
                // an EXL3 pack has no dense lm_head tensor: its draft rows follow the requested head role
                const bf16 = if (store.tensor("language_model.lm_head.weight")) |tensor| tensor.dtype == .bf16 else |err| switch (err) {
                    error.MissingTensor => role == .bf16,
                    else => return err,
                };
                return proposal.legacy.artifact(gpa, ids, .{ .vocab = vocab, .hidden = dims, .format = if (bf16) "bf16" else "affine4", .group = if (bf16) 0 else 32, .scale_recipe = if (bf16) @tagName(role) else "stored affine4 group32" });
            } else {
                const head_t = try store.tensor("language_model.lm_head.weight");
                const dense_head = head_t.dtype == .bf16 or (head_t.dtype == .u32 and head_t.rank == 2 and head_t.dim(1) == dims / 4);
                return proposal.legacy.artifact(gpa, ids, .{ .vocab = vocab, .hidden = dims, .format = if (dense_head) "bf16" else "affine4", .group = if (dense_head) 0 else 32, .scale_recipe = if (dense_head) @tagName(role) else "stored affine4 group32" });
            }
        }
    };
}
