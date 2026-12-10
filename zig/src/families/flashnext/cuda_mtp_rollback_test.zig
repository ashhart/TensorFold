const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        const cuda = @import("cuda");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const gdn = @import("cuda_gdn.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const Draft = mtp.Draft;
        const Head = mtp.Head;
        const Ops = mtp.Ops;
        const layers_n = S.layers;
        const linear_n = S.linear_n;
        const wide = S.wide;

        test "host rollback bookkeeping and launch geometry (fake driver; not CUDA lifecycle evidence)" {
            const Fake = struct {
                var launches: usize = 0;
                var grid_x: u32 = 0;
                var grid_y: u32 = 0;
                fn launch(_: cuda.abi.Function, gx: u32, gy: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
                    launches += 1;
                    grid_x = gx;
                    grid_y = gy;
                    return 0;
                }
                fn driver() cuda.Driver {
                    launches = 0;
                    var d: cuda.Driver = undefined;
                    d.api.cuLaunchKernel = launch;
                    return d;
                }
            };
            const a = std.testing.allocator;
            var driver = Fake.driver();
            var stream: cuda.Stream = .{ .d = &driver, .handle = null };
            var engine: prompt.Engine = undefined;
            engine.gpa = a;
            engine.stream = &stream;
            engine.round_graph = .{};
            engine.loop = null;
            engine.n_layers = layers_n;
            engine.batch_s = .{ .cap = 1 };
            engine.batch_k.pdl = false;
            engine.batch_k.gdn = undefined;
            engine.batch_k.gdn_h8 = undefined;
            engine.batch_k.late_roll = .{ .d = &driver, .handle = @ptrFromInt(1) };
            for (&engine.layers, 0..) |*layer, i| {
                layer.linear = i % 4 != 3;
                layer.heads = .full;
            }

            const conv = try a.alloc(cuda.DeviceBuffer, linear_n);
            defer a.free(conv);
            for (conv, 0..) |*b, i| b.* = .{ .d = &driver, .ptr = 0x1000 + i * 0x1000, .len = 256 };
            var seq: prompt.Seq = .{
                .heads = .full,
                .conv = conv,
                .state = &.{},
                .kc = &.{},
                .vc = &.{},
                .ikc = &.{},
                .pooled = &.{},
                .tail = .{ .d = &driver, .ptr = 0x800000, .len = 256 },
                .history = .{ 31, 32 },
                .fed = 2056,
                .logits = &.{},
                .cap = 4096,
            };

            var draft: Draft = undefined;
            draft.gpa = a;
            draft.loop = null;
            draft.cap = 4096;
            draft.layout = .of(.full);
            draft.saved = .{ .d = &driver, .ptr = 0x900000, .len = draft.layout.saved };
            draft.saved_tail = draft.saved.ptr + draft.layout.tail_at;
            draft.saved_nrow = draft.saved.ptr + draft.layout.nrow_at;
            draft.log = .{ .d = &driver, .ptr = 0xa00000, .len = 4096 };
            draft.keep = .{};
            for (&draft.keep.layers, 0..) |*layer, i| if (i % 4 != 3) {
                layer.hist = 0xb00000 + i * 0x1000;
                layer.proj = 0xc00000 + i * 0x10000;
            };
            draft.open = true;
            draft.rows = 7;
            draft.fed0 = 2049;
            draft.history = .{ 30, 31 };
            draft.ids[0..7].* = .{ 41, 42, 43, 44, 45, 46, 47 };
            draft.pending = 0;
            draft.log_first = 0;

            var head: Head = undefined;
            const O = Ops(struct {});
            const ops: O = .{ .e = &engine, .tri = .{}, .h = &head };
            try ops.rollback(&seq, &draft, 2);

            try std.testing.expectEqual(@as(usize, 2051), seq.fed);
            try std.testing.expectEqual([2]i64{ 41, 42 }, seq.history);
            try std.testing.expectEqual(@as(usize, 2), draft.rows);
            try std.testing.expect(!draft.open);
            try std.testing.expectEqual(@as(u32, 2), draft.pending);
            try std.testing.expectEqual(@as(usize, 1), Fake.launches);
            const widest = @max(gdn.conv_dim, wide);
            try std.testing.expectEqual(@as(u32, @intCast((widest + 255) / 256)), Fake.grid_x);
            try std.testing.expectEqual(@as(u32, linear_n + 1), Fake.grid_y);

            // The next prompt token may replace position 2051; a zero-row rollback is rejected unchanged.
            try std.testing.expectError(error.CannotRewind, ops.rollback(&seq, &draft, 0));
            try std.testing.expectEqual(@as(usize, 2051), seq.fed);
            try std.testing.expectEqual(@as(usize, 2), draft.rows);
        }
    };
}
