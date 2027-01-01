const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! The diagnostic page owners and their admission charge, through real constructors and a fake driver.
        const std = @import("std");
        const cuda = @import("cuda");
        const pages = @import("cuda_pages.zig").NS(S);
        const prompt = @import("cuda_prompt.zig").NS(S);
        const wt = @import("cuda_prompt_wt.zig").NS(S);

        const Fake = struct {
            var pinned: [4096]u8 align(16) = undefined;
            var host_allocs: usize = 0;
            var host_frees: usize = 0;
            var htod_src: usize = 0;
            var allocs: usize = 0;
            var fail_alloc: usize = 0;
            var fills: usize = 0;
            var pending = false;
            var early_free = false;
            var fail_copy = false;
            var fail_wait = false;
            var contexts: usize = 0;
            var wrong_stream = false;
            const handle: cuda.abi.Stream = @ptrFromInt(5);

            fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) cuda.abi.Result {
                if (len > pinned.len) return cuda.abi.error_not_ready;
                host_allocs += 1;
                out.* = &pinned[0];
                return cuda.abi.success;
            }
            fn hostFree(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
                host_frees += 1;
                return cuda.abi.success;
            }
            fn evCreate(out: *cuda.abi.Event, _: c_uint) callconv(.c) cuda.abi.Result {
                out.* = @ptrFromInt(0x77);
                return cuda.abi.success;
            }
            fn evRecord(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                return cuda.abi.success;
            }
            fn evDone(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
                return cuda.abi.success;
            }
            fn alloc(out: *u64, _: usize) callconv(.c) cuda.abi.Result {
                allocs += 1;
                if (allocs == fail_alloc) return cuda.abi.error_not_ready;
                out.* = 0x10000 * allocs;
                return cuda.abi.success;
            }
            fn free(_: u64) callconv(.c) cuda.abi.Result {
                early_free = early_free or pending;
                return cuda.abi.success;
            }
            fn fill(_: u64, _: u8, _: usize, s: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                fills += 1;
                pending = true;
                wrong_stream = wrong_stream or s != handle;
                return cuda.abi.success;
            }
            fn upload(_: u64, src: ?*const anyopaque, _: usize, s: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                htod_src = @intFromPtr(src.?);
                pending = true;
                wrong_stream = wrong_stream or s != handle;
                return if (fail_copy) cuda.abi.error_not_ready else cuda.abi.success;
            }
            fn wait(s: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                wrong_stream = wrong_stream or s != handle;
                if (fail_wait) return cuda.abi.error_not_ready;
                pending = false;
                return cuda.abi.success;
            }
            fn context() callconv(.c) cuda.abi.Result {
                contexts += 1;
                pending = false;
                return cuda.abi.success;
            }
            fn driver() cuda.Driver {
                host_allocs = 0;
                host_frees = 0;
                htod_src = 0;
                allocs = 0;
                fail_alloc = 0;
                fills = 0;
                pending = false;
                early_free = false;
                fail_copy = false;
                fail_wait = false;
                contexts = 0;
                wrong_stream = false;
                var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
                d.api.cuMemHostAlloc = hostAlloc;
                d.api.cuMemFreeHost = hostFree;
                d.api.cuEventCreate = evCreate;
                d.api.cuEventRecord = evRecord;
                d.api.cuEventQuery = evDone;
                d.api.cuEventSynchronize = evDone;
                d.api.cuEventDestroy_v2 = evDone;
                d.api.cuMemAlloc_v2 = alloc;
                d.api.cuMemFree_v2 = free;
                d.api.cuMemsetD8Async = fill;
                d.api.cuMemcpyHtoDAsync_v2 = upload;
                d.api.cuStreamSynchronize = wait;
                d.api.cuCtxSynchronize = context;
                return d;
            }
        };

        test "diagnostic pages: rejected host IDs or device table allocation queues no fill" {
            var d = Fake.driver();
            const stream: cuda.Stream = .{ .d = &d, .handle = Fake.handle };
            var fail = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
            try std.testing.expectError(error.OutOfMemory, pages.testPages(fail.allocator(), &d, stream, 17, 16));
            try std.testing.expect(Fake.fills == 0 and !Fake.pending and !Fake.early_free);
            d = Fake.driver();
            Fake.fail_alloc = 2;
            try std.testing.expectError(error.NotReady, pages.testPages(std.testing.allocator, &d, stream, 17, 16));
            try std.testing.expect(Fake.fills == 0 and !Fake.pending and !Fake.early_free);
        }

        test "diagnostic pages: upload and final wait errors prove completion before freeing any owner" {
            for ([_]bool{ false, true }) |failed_wait| {
                var d = Fake.driver();
                defer cuda.copy_source.dropSpares(&d, cuda.copy_source.current());
                const stream: cuda.Stream = .{ .d = &d, .handle = Fake.handle };
                Fake.fail_copy = !failed_wait;
                Fake.fail_wait = failed_wait;
                try std.testing.expectError(error.NotReady, pages.testPages(std.testing.allocator, &d, stream, 17, 16));
                try std.testing.expect(!Fake.pending and !Fake.early_free and !Fake.wrong_stream);
                try std.testing.expectEqual(@as(usize, @intFromBool(failed_wait)), Fake.contexts);
                try std.testing.expectEqual(Fake.host_allocs, Fake.host_frees);
            }
        }

        test "diagnostic pages: initialization and deinit complete on the owning stream before returning or freeing" {
            var d = Fake.driver();
            defer cuda.copy_source.dropSpares(&d, cuda.copy_source.current());
            const stream: cuda.Stream = .{ .d = &d, .handle = Fake.handle };
            var p = try pages.testPages(std.testing.allocator, &d, stream, 49, 48);
            try std.testing.expect(!Fake.pending and !Fake.wrong_stream);
            try std.testing.expectEqual(@intFromPtr(&Fake.pinned[0]), Fake.htod_src);
            try std.testing.expectEqual(Fake.host_allocs, Fake.host_frees);
            try std.testing.expectEqualSlices(u32, &.{ 1, 0 }, p.ids);
            Fake.pending = true;
            Fake.fail_wait = true;
            p.deinit(std.testing.allocator);
            try std.testing.expect(!Fake.pending and !Fake.early_free);
            try std.testing.expectEqual(@as(usize, 1), Fake.contexts);
        }

        test "diagnostic pages: malformed or oversized sizes and capacities refuse before allocation" {
            for ([_]usize{ 0, 6, wt.window + 4, std.math.maxInt(usize) }) |tokens| {
                try std.testing.expect(!pages.valid(tokens));
                try std.testing.expectError(error.BadFlashNextPageTest, pages.checkedLayout(17, tokens));
            }
            for ([_]usize{ 0, wt.window + 1, std.math.maxInt(usize) }) |cap| {
                try std.testing.expectError(error.BadFlashNextPageTest, pages.checkedLayout(cap, 16));
            }
            for ([_]usize{ 4, 8, 16, 48, wt.window }) |tokens| {
                const l = try pages.checkedLayout(wt.window, tokens);
                try std.testing.expect(l.pages > 0 and l.arena / 2 <= std.math.maxInt(i64));
                try std.testing.expectEqual(l.arena + l.table, l.total);
            }
        }

        test "diagnostic pages: admission includes full final pages and the device table" {
            const cap = 49;
            const l = try pages.checkedLayout(cap, 48);
            try std.testing.expectEqual(@as(usize, 2), l.pages);
            try std.testing.expectEqual(2 * pages.pageBytes(48), l.arena);
            try std.testing.expectEqual(@as(usize, 8), l.table);
            const contiguous = wt.attn_n * (cap * (2 * wt.kv_heads * wt.head_dim * 2 + wt.index_dim * 2) + prompt.pooledBytes(cap));
            try std.testing.expectEqual(prompt.seqBytes(cap, .full) - contiguous + l.total, try prompt.seqBytesPaged(cap, 48, .full));
            try std.testing.expect(try prompt.seqBytesPaged(cap, 48, .full) > prompt.seqBytes(cap, .full));
            try std.testing.expectEqual(prompt.seqBytes(cap, .full), try prompt.seqBytesPaged(cap, 0, .full));
        }
    };
}
