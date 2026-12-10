const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Page-table forwarding through the actual host launch wrappers, including one-buffer and fused attention.
        const std = @import("std");
        const cuda = @import("cuda");
        const glue = @import("cuda_glue.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const Heads = @import("cuda_heads.zig").NS(S).Heads;

        const Capture = struct {
            var count: usize = 0;
            var symbols: [6]usize = @splat(0);
            var pages: [6]glue.Pg = @splat(.{});
            var arguments_ok: [6]bool = @splat(false);

            fn arg(comptime T: type, args: ?[*]?*anyopaque, index: usize) T {
                return @as(*const T, @ptrCast(@alignCast(args.?[index].?))).*;
            }

            fn pointers(args: ?[*]?*anyopaque, expected: []const u64) bool {
                for (expected, 0..) |value, index| if (arg(u64, args, index) != value) return false;
                return true;
            }

            fn launch(f: cuda.abi.Function, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
                const id = @intFromPtr(f);
                symbols[count] = id;
                if (id % 2 == 0) {
                    const at: usize = switch (id) {
                        2 => 18,
                        4 => 10,
                        6 => 8,
                        8, 10 => 18,
                        12 => 15,
                        22 => 18,
                        24 => 10,
                        26 => 8,
                        else => unreachable,
                    };
                    pages[count] = @as(*const glue.Pg, @ptrCast(@alignCast(args.?[at].?))).*;
                }
                arguments_ok[count] = switch (id) {
                    22 => pointers(args, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 }) and
                        arg(f32, args, 11) == 1e-6 and arg(c_int, args, 12) == @as(c_int, @intCast(Heads.full.projN())) and
                        arg(c_int, args, 13) == @as(c_int, @intCast(Heads.full.q)) and arg(c_int, args, 14) == @as(c_int, @intCast(Heads.full.kv)) and
                        arg(c_int, args, 15) == @as(c_int, @intCast(wt.index_heads)) and arg(c_int, args, 16) == @as(c_int, @intCast(wt.index_dim)) and
                        arg(c_int, args, 17) == @as(c_int, @intCast(wt.half)),
                    24 => pointers(args, &.{ 1, 2, 3, 4, 5 }) and
                        arg(f32, args, 5) == 1e-6 and arg(c_int, args, 6) == 1 and
                        arg(c_int, args, 7) == @as(c_int, @intCast(wt.index_dim)) and arg(c_int, args, 8) == @as(c_int, @intCast(wt.half)) and
                        arg(c_int, args, 9) == @as(c_int, @intCast(wt.index_ratio)),
                    26 => pointers(args, &.{ 1, 2, 3, 4 }) and
                        arg(c_int, args, 4) == 1024 and arg(c_int, args, 5) == @as(c_int, @intCast(wt.index_ratio)) and
                        arg(c_int, args, 6) == @as(c_int, @intCast(wt.index_top)) and arg(c_int, args, 7) == 1,
                    else => false,
                };
                count += 1;
                return cuda.abi.success;
            }
        };

        fn fun(d: *const cuda.Driver, n: usize) cuda.Function {
            return .{ .d = d, .handle = @ptrFromInt(n) };
        }

        test "paged launches: prep, pool, tiled QSA, ahead, one-buffer and fused select their real paged symbols" {
            var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
            d.api.cuLaunchKernel = Capture.launch;
            var g: glue.Glue = undefined;
            g.pdl = false;
            g.qsa_is_fp8 = false;
            g.qsa_fp8 = null;
            g.f.prep = fun(&d, 1);
            g.f.prep_paged = fun(&d, 2);
            g.f.pool = fun(&d, 3);
            g.f.pool_paged = fun(&d, 4);
            g.f.scores_tile = fun(&d, 5);
            g.f.scores_paged = fun(&d, 6);
            g.f.chunks_ahead = fun(&d, 7);
            g.f.chunks_ahead_paged = fun(&d, 8);
            g.f.chunks_one = fun(&d, 9);
            g.f.chunks_one_paged = fun(&d, 10);
            g.f.fused = fun(&d, 11);
            g.f.fused_paged = fun(&d, 12);
            const stream: cuda.Stream = .{ .d = &d, .handle = null };
            for ([_]glue.Pg{ .{}, .{ .pt = 0x3000, .ps = 12 * 48 * 1184, .ptok = 48 } }) |pg| {
                Capture.count = 0;
                Capture.symbols = @splat(0);
                Capture.pages = @splat(.{});
                try g.attnPrep(stream, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1e-6, 1, .full, pg);
                try g.qsaPool(stream, 1, 2, 3, 4, 5, 1e-6, 1, pg);
                try g.qsaScores(stream, 1, 2, 3, 4, 1024, 1, 600, pg);
                try g.attnChunks(stream, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16, .full, 5, true, pg);
                try g.attnChunks(stream, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, .full, 5, true, pg);
                try g.attnFused(stream, 1, 2, 3, 4, 5, 6, 7, 8, 300, .full, pg);
                try std.testing.expectEqual(@as(usize, 6), Capture.count);
                for (Capture.symbols, Capture.pages, 0..) |id, actual, i| {
                    try std.testing.expectEqual(2 * i + 1 + @intFromBool(pg.pt != 0), id);
                    try std.testing.expectEqual(pg, actual);
                }
            }
        }

        test "FP8 QSA paged launches preserve the FP8 ABI and forward page tables" {
            if (!wt.qsa_fp8) return error.SkipZigTest;
            var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
            d.api.cuLaunchKernel = Capture.launch;
            var g: glue.Glue = undefined;
            g.pdl = false;
            g.qsa_is_fp8 = true;
            g.qsa_fp8 = .{
                .prep = fun(&d, 21),
                .prep_paged = fun(&d, 22),
                .pool = fun(&d, 23),
                .pool_paged = fun(&d, 24),
                .scores = fun(&d, 25),
                .scores_paged = fun(&d, 26),
                .prep_lanes = fun(&d, 27),
                .pool_lanes = fun(&d, 28),
                .scores_lanes = fun(&d, 29),
            };
            const stream: cuda.Stream = .{ .d = &d, .handle = null };
            const pg: glue.Pg = .{ .pt = 0x3000, .ps = 12 * 48 * 1184, .ptok = 48 };
            Capture.count = 0;
            Capture.symbols = @splat(0);
            Capture.pages = @splat(.{});
            Capture.arguments_ok = @splat(false);
            try g.attnPrep(stream, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1e-6, 1, .full, pg);
            try g.qsaPool(stream, 1, 2, 3, 4, 5, 1e-6, 1, pg);
            try g.qsaScores(stream, 1, 2, 3, 4, 1024, 1, 600, pg);
            try std.testing.expectEqual(@as(usize, 3), Capture.count);
            try std.testing.expectEqual(@as(usize, 22), Capture.symbols[0]);
            try std.testing.expectEqual(@as(usize, 24), Capture.symbols[1]);
            try std.testing.expectEqual(@as(usize, 26), Capture.symbols[2]);
            for (Capture.pages[0..3]) |actual| try std.testing.expectEqual(pg, actual);
            for (Capture.arguments_ok[0..3]) |ok| try std.testing.expect(ok);
            try std.testing.expectEqual(@as(usize, 8), @sizeOf(u64));
            try std.testing.expectEqual(@as(usize, 4), @sizeOf(c_int));
            try std.testing.expectEqual(@as(usize, 4), @sizeOf(f32));
            try std.testing.expectEqual(@as(usize, 24), @sizeOf(glue.Pg));
            try std.testing.expectEqual(@as(usize, 1), wt.qsa_query_bytes);
            try std.testing.expectEqual(@as(usize, 1), wt.qsa_pooled_bytes);
        }
    };
}
