const flashnext_geom = @import("../../cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        // Constructor rollback (cuda_exl3_load.zig, cuda_exl3_tp.zig) when the store's Ops or a later allocation fails.

        const std = @import("std");
        const cuda = @import("cuda");
        const load = @import("cuda_exl3_load.zig").NS(S);
        const tp = @import("../tp/cuda_exl3_tp.zig").NS(S);
        const Store = @import("../../cuda_prompt_wt.zig").NS(S).Store;

        /// A store over `map`: its own allocations (the Ops among them) go through `fa`.
        fn storeOf(a: std.mem.Allocator, fa: *std.testing.FailingAllocator, dir: []const u8, map: []const u8) !Store {
            const parsed = try std.json.parseFromSlice(std.json.Value, a, map, .{});
            return .{ .gpa = fa.allocator(), .io = std.testing.io, .dir = dir, .parsed = parsed };
        }

        /// Every allocation the outer allocator made was freed.
        fn balanced(outer: *const std.testing.FailingAllocator) !void {
            try std.testing.expectEqual(outer.allocations, outer.deallocations);
            try std.testing.expectEqual(outer.allocated_bytes, outer.freed_bytes);
        }

        test "exl3: a Proj whose store Ops cannot be made frees its shell and leaves the store without Ops" {
            const a = std.testing.allocator;
            var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
            var store = try storeOf(a, &fa, "", "{\"weight_map\":{}}");
            defer store.deinit();
            var outer = std.testing.FailingAllocator.init(a, .{});
            var d: cuda.Driver = undefined;
            try std.testing.expectError(error.OutOfMemory, load.load(outer.allocator(), &d, &store, "x", 128, 128));
            try std.testing.expect(fa.has_induced_failure);
            try std.testing.expect(store.exl3_ops == null);
            try std.testing.expectEqual(@as(usize, 1), outer.allocations);
            try balanced(&outer);
        }

        test "exl3: Experts whose store Ops cannot be made free their shell, at one rank and at both TP ranks" {
            const a = std.testing.allocator;
            var d: cuda.Driver = undefined;
            for ([_][2]usize{ .{ 1, 0 }, .{ 2, 0 }, .{ 2, 1 } }) |wr| {
                var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
                var store = try storeOf(a, &fa, "", "{\"weight_map\":{}}");
                defer store.deinit();
                var outer = std.testing.FailingAllocator.init(a, .{});
                try std.testing.expectError(error.OutOfMemory, load.experts(outer.allocator(), &d, &store, "m.mlp", wr[0], wr[1]));
                try std.testing.expect(fa.has_induced_failure);
                try std.testing.expect(store.exl3_ops == null);
                try std.testing.expectEqual(@as(usize, 1), outer.allocations);
                try balanced(&outer);
            }
        }

        test "exl3: a TP head shard whose store Ops cannot be made frees its shell and its trellis copy" {
            const a = std.testing.allocator;
            const io = std.testing.io;
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
            defer a.free(dir);
            // a 128 x 256 mul1 matrix at 2 halves: trellis [8, 16, 16] i16, marker, suh [128] and svh [256] f16
            const header = "{\"h.trellis\":{\"dtype\":\"I16\",\"shape\":[8,16,16],\"data_offsets\":[0,4096]},\"h.mul1\":{\"dtype\":\"I32\",\"shape\":[1],\"data_offsets\":[4096,4100]},\"h.suh\":{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[4100,4356]},\"h.svh\":{\"dtype\":\"F16\",\"shape\":[256],\"data_offsets\":[4356,4868]}}";
            var file: [8 + header.len + 4868]u8 = @splat(0);
            std.mem.writeInt(u64, file[0..8], header.len, .little);
            @memcpy(file[8..][0..header.len], header);
            std.mem.writeInt(u32, file[8 + header.len + 4096 ..][0..4], 0x83DCD12D, .little);
            try tmp.dir.writeFile(io, .{ .sub_path = "a", .data = &file });
            var fa = std.testing.FailingAllocator.init(a, .{});
            var store = try storeOf(a, &fa, dir, "{\"weight_map\":{\"h.trellis\":\"a\",\"h.mul1\":\"a\",\"h.suh\":\"a\",\"h.svh\":\"a\"}}");
            defer store.deinit();
            // the shard is held first, so the store's next allocation is the Ops
            _ = try load.mat(&store, "h");
            fa.fail_index = fa.alloc_index;
            var outer = std.testing.FailingAllocator.init(a, .{});
            var d: cuda.Driver = undefined;
            try std.testing.expectError(error.OutOfMemory, tp.headProjection(outer.allocator(), &d, &store, "h", 2, 0));
            try std.testing.expect(fa.has_induced_failure);
            try std.testing.expect(store.exl3_ops == null);
            try std.testing.expectEqual(@as(usize, 2), outer.allocations);
            try balanced(&outer);
        }

        test "exl3: with the store's Ops cached, a failed shell or a later failure leaves its references unchanged" {
            const a = std.testing.allocator;
            var fa = std.testing.FailingAllocator.init(a, .{});
            var store = try storeOf(a, &fa, "", "{\"weight_map\":{}}");
            defer store.deinit();
            var d: cuda.Driver = undefined;
            store.exl3_ops = try load.Ops.create(store.gpa, &d);
            const ops = store.exl3_ops.?;
            // the shell itself fails: no reference is taken
            for ([_][2]usize{ .{ 1, 0 }, .{ 2, 0 }, .{ 2, 1 } }) |wr| {
                var outer = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
                try std.testing.expectError(error.OutOfMemory, load.experts(outer.allocator(), &d, &store, "m.mlp", wr[0], wr[1]));
                try std.testing.expectEqual(@as(usize, 1), ops.refs);
                try balanced(&outer);
            }
            // the first table after the shell fails: the shell's reference is released with it
            for ([_][2]usize{ .{ 1, 0 }, .{ 2, 0 }, .{ 2, 1 } }) |wr| {
                var outer = std.testing.FailingAllocator.init(a, .{ .fail_index = 1 });
                try std.testing.expectError(error.OutOfMemory, load.experts(outer.allocator(), &d, &store, "m.mlp", wr[0], wr[1]));
                try std.testing.expect(outer.has_induced_failure);
                try std.testing.expectEqual(@as(usize, 1), ops.refs);
                try balanced(&outer);
            }
            // a Proj whose first part is missing: the shell and its reference go
            var outer = std.testing.FailingAllocator.init(a, .{});
            try std.testing.expectError(error.MissingTensor, load.load(outer.allocator(), &d, &store, "x", 128, 128));
            try std.testing.expectEqual(@as(usize, 1), ops.refs);
            try std.testing.expect(store.exl3_ops == ops);
            try balanced(&outer);
        }

        test "exl3: a later failure after the store's Ops were made leaves the store their only holder" {
            const a = std.testing.allocator;
            var fa = std.testing.FailingAllocator.init(a, .{});
            var store = try storeOf(a, &fa, "", "{\"weight_map\":{}}");
            defer store.deinit();
            var d: cuda.Driver = undefined;
            var outer = std.testing.FailingAllocator.init(a, .{ .fail_index = 1 });
            try std.testing.expectError(error.OutOfMemory, load.experts(outer.allocator(), &d, &store, "m.mlp", 1, 0));
            try std.testing.expectEqual(@as(usize, 1), store.exl3_ops.?.refs);
            try balanced(&outer);
        }
    };
}
