const flashnext_geom = @import("cuda_shape.zig");
pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        /// Bind full-pack selection without changing the default identity frame or program hash.
        pub fn fullPackProgram(program: [32]u8) [32]u8 {
            var hash = std.crypto.hash.sha2.Sha256.init(.{});
            hash.update("TensorFold Flash Next EXL3 full-pack");
            hash.update(&program);
            return hash.finalResult();
        }

        pub fn tokenIds(ids: []const u32) !void {
            for (ids) |id| if (id >= wt.vocab) return error.InvalidToken;
        }

        pub fn roundPayload(payload: []const u8) !void {
            if (payload.len == 0 or payload.len % 12 != 0 or payload.len / 12 > 32) return error.BadRankFrame;
            var seen: [32]u64 = undefined;
            for (0..payload.len / 12) |i| {
                const id = std.mem.readInt(u64, payload[i * 12 ..][0..8], .little);
                const token = std.mem.readInt(u32, payload[i * 12 + 8 ..][0..4], .little);
                if (id == 0) return error.BadRankFrame;
                for (seen[0..i]) |prior| if (prior == id) return error.DuplicateRankSequence;
                try tokenIds(&.{token});
                seen[i] = id;
            }
        }
    };
}
