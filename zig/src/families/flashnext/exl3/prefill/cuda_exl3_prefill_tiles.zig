const flashnext_geom = @import("../../cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        // Dense prompt tiles retain the decode projection's bytes.

        const std = @import("std");
        const cuda = @import("cuda");
        const wt = @import("../../cuda_prompt_wt.zig").NS(S);
        const prompt = @import("../../cuda_prompt.zig").NS(S);

        /// During a tiled deep prefill, route dense prompt rows to Dense.prompt.
        pub var tiles_on: bool = false;
        /// Rows below which a projection keeps the reference kernels (tiles lose at a few rows).
        const tiles_min_rows: usize = 64;

        /// The hook in cuda_exl3_pass.part: true when it ran the part on the tiles (bf16 or fp32 out).
        pub fn tilesPart(de: *cuda.exl3.Dense, s: cuda.Stream, w: cuda.exl3.Weight, x: u64, m: usize, y: u64, f32_out: bool) !bool {
            if (!tiles_on or m < tiles_min_rows) return false;
            _ = cuda.exl3.Dense.candidateWeight(w) catch return false;
            if (de.candidate_k == null or de.candidate_k.?.k_max < w.k) return false;
            de.promptExact(s, w, x, m, y, if (f32_out) .f32 else .bf16) catch |err| return if (unserved(err)) false else err;
            return true;
        }

        /// Decode handles weights whose exact prompt plan is unsupported.
        fn unserved(err: anyerror) bool {
            return err == error.Exl3Shape or err == error.UnsupportedExl3Width;
        }

        test "exl3: a weight the prompt tiles refuse before launching falls back to decode, any other error aborts" {
            try std.testing.expect(unserved(error.Exl3Shape));
            try std.testing.expect(unserved(error.UnsupportedExl3Width));
            try std.testing.expect(!unserved(error.OutOfMemory));
            try std.testing.expect(!unserved(error.CandidateFormat));
            try std.testing.expect(!unserved(error.Exl3InputsOverScratch));
        }

        /// Loads the tiles once with the widest input any EXL3 projection has (no allocation inside a pass).
        pub fn warmTiles(e: *prompt.Engine) !void {
            const x = e.layers[0].exl3 orelse return;
            const de = try x.ops.linear();
            const k_max = @max(x.ops.max_k, wt.dims * 3);
            if (de.candidate_k != null and de.candidate_k.?.k_max >= k_max) return;
            if (!cuda.kernels.available) return error.BuiltWithoutKernels;
            var mod = try cuda.Module.load(de.d, cuda.kernels.exl3_candidate);
            errdefer mod.unload();
            const k = try cuda.exl3_candidate.Kernels.resolve(de.d, mod, k_max);
            if (de.candidate_k) |*old| old.deinit();
            if (de.candidate_mod) |*old| old.unload();
            de.candidate_mod = mod;
            de.candidate_k = k;
        }
    };
}
