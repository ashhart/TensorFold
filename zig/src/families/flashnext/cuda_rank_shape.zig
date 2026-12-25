//! Rank frame shape validation, split out of the engine for the 600-line source cap.
const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const prompt = @import("cuda_prompt.zig").NS(S);
        const wire = @import("cuda_rank_wire.zig");
        const mtp = @import("cuda_mtp.zig").NS(S);
        const verify_rows = @import("cuda_rank_verify.zig").NS(S);

        /// Forward frame bit in `flags` selecting `cuda_logprobs.PromptRows` (prompt rows on ranks).
        pub const prompt_rows_flag: u32 = 4;

        /// Refuse malformed operations before looking up an owner or touching the GPU.
        pub fn shape(h: wire.Header) !void {
            switch (h.kind) {
                .create => if (h.object == 0 or h.arg == 0 or h.arg > prompt.max_tokens or h.bytes != 0 or h.flags != 0) return error.BadRankFrame,
                .media => if (h.object == 0 or h.arg == 0 or h.arg > prompt.max_tokens or h.flags != 0 or h.bytes == 0 or h.bytes % 12 != 0 or h.bytes / 12 > 64) return error.BadRankFrame,
                .forward => {
                    const base_f = h.flags & ~prompt_rows_flag;
                    const has_pr = (h.flags & prompt_rows_flag) != 0;
                    const ok_l = base_f == @backingInt(prompt.batch.Logits.last) or base_f == @backingInt(prompt.batch.Logits.none);
                    if (h.object == 0 or h.bytes == 0 or h.bytes % 4 != 0 or !ok_l or (!has_pr and h.arg != 0) or (has_pr and (h.arg == 0 or h.arg > h.bytes / 4))) return error.BadRankFrame;
                },
                .verify => if (h.object == 0 or h.arg != 0 or h.flags != 0 or h.bytes == 0 or h.bytes % 4 != 0 or h.bytes / 4 > mtp.max_rows) return error.BadRankFrame,
                .keep => if (h.object == 0 or h.arg == 0 or h.arg > mtp.max_rows or h.bytes != 0 or h.flags != 0) return error.BadRankFrame,
                .verify_many => if (h.object != 0 or h.flags != 0 or h.arg == 0 or h.arg > verify_rows.max_windows or h.bytes < 16 * h.arg or h.bytes > verify_rows.max_bytes) return error.BadRankFrame,
                .round => if (h.object != 0 or h.arg != 0 or h.flags != 0 or h.bytes == 0 or h.bytes % 12 != 0 or h.bytes / 12 > 32) return error.BadRankFrame,
                .save, .restore => if (h.object == 0 or h.arg == 0 or h.bytes != 0 or h.flags != 0) return error.BadRankFrame,
                .drop_seq, .drop_snap => if (h.object == 0 or h.arg != 0 or h.bytes != 0 or h.flags != 0) return error.BadRankFrame,
                .stop => if (h.object != 0 or h.arg != 0 or h.bytes != 0 or h.flags != 0) return error.BadRankFrame,
                else => return error.BadRankFrame,
            }
        }
    };
}
