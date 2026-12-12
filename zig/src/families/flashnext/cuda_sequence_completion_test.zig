const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Real sequence construction/rollback and release under queued destination writes, using only driver fakes.
        const std = @import("std");
        const cuda = @import("cuda");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const t = std.testing;
        const Fake = struct {
            const Fill = struct { ptr: u64, len: usize, value: u8 };
            var allocations: usize = 0;
            var frees: usize = 0;
            var early: usize = 0;
            var syncs: usize = 0;
            var fills: usize = 0;
            var recorded: [256]Fill = undefined;
            var canaries: [256]u8 = @splat(0xa5);
            var deny_after: usize = 0;
            var fill_failure: usize = 0;
            var pending: [256]bool = @splat(false);
            var pin: ?[]align(16) u8 = null;
            fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) cuda.abi.Result {
                pin = t.allocator.alignedAlloc(u8, .@"16", len) catch return cuda.abi.error_not_ready;
                out.* = pin.?.ptr;
                return 0;
            }
            fn hostFree(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
                t.allocator.free(pin.?);
                pin = null;
                return 0;
            }
            fn event(out: *cuda.abi.Event, _: c_uint) callconv(.c) cuda.abi.Result {
                out.* = @ptrFromInt(1);
                return 0;
            }
            fn record(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                return 0;
            }
            fn query(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
                return cuda.abi.error_not_ready;
            }
            fn destroy(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
                return 0;
            }
            fn copyAndRefuseNext(ptr: u64, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                pending[ptr / 256] = true;
                const u = cuda.usage(false);
                _ = cuda.memory.setAllocationLimit(u.device + u.host) catch unreachable;
                return 0;
            }
            fn alloc(out: *u64, len: usize) callconv(.c) cuda.abi.Result {
                allocations += 1;
                out.* = allocations * 256;
                if (allocations == deny_after) {
                    const u = cuda.usage(false);
                    _ = cuda.memory.setAllocationLimit(u.device + u.host + len) catch unreachable;
                }
                canaries[allocations] = 0xa5;
                return 0;
            }
            fn fill(ptr: u64, value: u8, len: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                pending[ptr / 256] = true;
                recorded[fills] = .{ .ptr = ptr, .len = len, .value = value };
                fills += 1;
                canaries[ptr / 256] = value;
                return if (fills == fill_failure) cuda.abi.error_not_ready else 0;
            }
            fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                syncs += 1;
                @memset(&pending, false);
                return 0;
            }
            fn free(ptr: u64) callconv(.c) cuda.abi.Result {
                if (pending[ptr / 256]) early += 1;
                frees += 1;
                return 0;
            }
            fn init(deny: usize, fail_fill: usize) cuda.Driver {
                allocations = 0;
                frees = 0;
                early = 0;
                syncs = 0;
                fills = 0;
                deny_after = deny;
                fill_failure = fail_fill;
                @memset(&pending, false);
                var d: cuda.Driver = undefined;
                d.api.cuMemAlloc_v2 = alloc;
                d.api.cuMemFree_v2 = free;
                d.api.cuMemsetD8Async = fill;
                d.api.cuStreamSynchronize = sync;
                return d;
            }
        };

        test "Flash Next completion: allocation refusals drain fills before every constructor-prefix release" {
            const old_limit = try cuda.memory.setAllocationLimit(null);
            defer _ = cuda.memory.setAllocationLimit(old_limit) catch unreachable;
            const before = cuda.usage(false);
            // Cover failures inside each fixed-state array and between arrays, including after the final tail fill.
            const l = S.linear_n;
            const a = S.attn_n;
            const ends = [_]usize{ l, 2 * l, 2 * l + a, 2 * l + 2 * a, 2 * l + 3 * a, 2 * l + 4 * a };
            for ([_]usize{ 1, 2, ends[0] - 1, ends[0], ends[0] + 1, ends[1] - 1, ends[1], ends[1] + 1, ends[2] - 1, ends[2], ends[2] + 1, ends[3] - 1, ends[3], ends[3] + 1, ends[4] - 1, ends[4], ends[4] + 1, ends[5] - 1, ends[5] }) |deny| {
                var d = Fake.init(deny, 0);
                var stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(325) };
                var e: prompt.Engine = undefined;
                e.gpa = t.allocator;
                e.driver = &d;
                e.stream = &stream;
                e.eos = 1;
                e.round_graph = .{};
                e.heads = .full;
                e.loop = null;
                e.carve = null;
                try t.expectError(error.OutOfDeviceMemory, e.newSeq(4));
                _ = try cuda.memory.setAllocationLimit(null);
                try t.expectEqual(deny, Fake.allocations);
                try t.expectEqual(Fake.allocations, Fake.frees);
                if (Fake.early != 0) std.log.warn("completion control: allocs={d}, fills={d}, frees={d}, syncs={d}", .{ Fake.allocations, Fake.fills, Fake.frees, Fake.syncs });
                try t.expectEqual(@as(usize, 0), Fake.early);
                try t.expect(Fake.syncs > 0);
                try t.expectEqual(before.device, cuda.usage(false).device);
            }
        }

        test "Flash Next completion: failed asynchronous fill and an interrupted prefill both drain before release" {
            const l = S.linear_n;
            for ([_]usize{ 1, l, l + 1, 2 * l, 2 * l + 1 }) |fail_fill| {
                var d = Fake.init(0, fail_fill);
                var stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(326) };
                var e: prompt.Engine = undefined;
                e.gpa = t.allocator;
                e.driver = &d;
                e.stream = &stream;
                e.eos = 1;
                e.round_graph = .{};
                e.heads = .full;
                e.loop = null;
                e.carve = null;
                try t.expectError(error.NotReady, e.newSeq(4));
                try t.expectEqual(Fake.allocations, Fake.frees);
                if (Fake.early != 0) std.log.warn("completion control: allocs={d}, fills={d}, frees={d}, syncs={d}", .{ Fake.allocations, Fake.fills, Fake.frees, Fake.syncs });
                try t.expectEqual(@as(usize, 0), Fake.early);
            }
            var d = Fake.init(0, 0);
            var stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(327) };
            var e: prompt.Engine = undefined;
            e.gpa = t.allocator;
            e.driver = &d;
            e.stream = &stream;
            e.eos = 1;
            e.round_graph = .{};
            e.heads = .full;
            e.loop = null;
            e.carve = null;
            var seq = try e.newSeq(4);
            // Model a queued prefill kernel writing every owned sequence buffer before request refusal.
            for (Fake.pending[1 .. Fake.allocations + 1]) |*pending| pending.* = true;
            seq.deinit(t.allocator);
            try t.expectEqual(Fake.allocations, Fake.frees);
            try t.expectEqual(@as(usize, 0), Fake.early);
        }

        test "Flash Next completion: fixed draft-block fill failures and queued window writes drain before release" {
            const Draft = @import("cuda_mtp_draft.zig").NS(S).Draft;
            var d = Fake.init(0, 1);
            const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(328) };
            {
                var block = try cuda.DeviceBuffer.alloc(&d, Draft.partsBytes(8, 1, .full));
                defer block.free();
                try t.expectError(error.NotReady, Draft.initParts(t.allocator, &d, stream, 4, 8, 1, .full, block));
                try t.expectEqual(Fake.allocations, Fake.frees + 1); // the caller still owns the fixed block
                try t.expectEqual(@as(usize, 0), Fake.early);
            }
            d = Fake.init(0, 0);
            var draft = try Draft.init(t.allocator, &d, stream, 4, 8, 1, .full);
            @memset(Fake.pending[1 .. Fake.allocations + 1], true);
            draft.deinit();
            try t.expectEqual(Fake.allocations, Fake.frees);
            try t.expectEqual(@as(usize, 0), Fake.early);
        }

        fn expectCacheCanaries(bs: []const cuda.DeviceBuffer) !void {
            for (bs) |b| {
                try t.expectEqual(@as(u8, 0xa5), Fake.canaries[b.ptr / 256]);
                for (Fake.recorded[0..Fake.fills]) |f| {
                    if (f.ptr == b.ptr) return error.UnexpectedCacheClear;
                }
            }
        }

        fn expectCleared(bs: []const cuda.DeviceBuffer) !void {
            for (bs) |b| try t.expectEqual(@as(u8, 0), Fake.canaries[b.ptr / 256]);
        }

        test "Flash Next completion: cache construction preserves poison capacity and snapshots use only live rows" {
            const wt = @import("cuda_prompt_wt.zig").NS(S);
            const Draft = @import("cuda_mtp_draft.zig").NS(S).Draft;
            const snap = @import("cuda_snap.zig").NS(S);
            var d = Fake.init(0, 0);
            var stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(329) };
            var e: prompt.Engine = undefined;
            e.gpa = t.allocator;
            e.driver = &d;
            e.stream = &stream;
            e.eos = 1;
            e.round_graph = .{};
            e.heads = .full;
            e.loop = null;
            e.carve = null;
            {
                var seq = try e.newSeq(8);
                defer seq.deinit(t.allocator);
                try expectCleared(seq.conv);
                try expectCleared(seq.state);
                try expectCleared((&seq.tail)[0..1]);
                try expectCacheCanaries(seq.kc);
                try expectCacheCanaries(seq.vc);
                try expectCacheCanaries(seq.ikc);
                try expectCacheCanaries(seq.pooled);
                try t.expectEqual(@as(usize, 2 * wt.linear_n + 1), Fake.fills);
            }

            d = Fake.init(0, 0);
            var draft = try Draft.init(t.allocator, &d, stream, 8, 8, 1, .full);
            try t.expectEqual(@as(usize, 0), Fake.fills);
            try expectCacheCanaries((&draft.kc)[0..1]);
            try expectCacheCanaries((&draft.vc)[0..1]);
            try expectCacheCanaries((&draft.ikc)[0..1]);
            try expectCacheCanaries((&draft.pooled)[0..1]);
            draft.deinit();

            d = Fake.init(0, 0);
            var block = try cuda.DeviceBuffer.alloc(&d, Draft.partsBytes(8, 1, .full));
            var parts = try Draft.initParts(t.allocator, &d, stream, 8, 8, 1, .full, block);
            try t.expectEqual(@as(usize, 1), Fake.fills);
            try t.expectEqual(Fake.Fill{ .ptr = block.ptr, .len = block.len, .value = 0 }, Fake.recorded[0]);
            try t.expectEqual(@as(u8, 0), Fake.canaries[block.ptr / 256]);
            try expectCacheCanaries((&parts.kc)[0..1]);
            try expectCacheCanaries((&parts.vc)[0..1]);
            try expectCacheCanaries((&parts.ikc)[0..1]);
            try expectCacheCanaries((&parts.pooled)[0..1]);
            parts.deinit();
            block.free();

            // The snapshot's used-state copy spans exclude every unread tail row, whatever canary it holds.
            const used = 4;
            const order = snap.order(used, true, .full);
            for (order.p[2..6], order.p[7..11]) |own, head| {
                try t.expectEqual(own.n, used / own.per * own.row);
                try t.expectEqual(head.n, used / head.per * head.row);
            }
        }

        test "Flash Next completion: scratch growth refusal after queued inverse-frequency upload drains before rollback" {
            const before = cuda.usage(false);
            const old_limit = try cuda.memory.setAllocationLimit(null);
            defer _ = cuda.memory.setAllocationLimit(old_limit) catch unreachable;
            var d = Fake.init(0, 0);
            d.api.cuMemHostAlloc = Fake.hostAlloc;
            d.api.cuMemFreeHost = Fake.hostFree;
            d.api.cuEventCreate = Fake.event;
            d.api.cuEventRecord = Fake.record;
            d.api.cuEventQuery = Fake.query;
            d.api.cuEventDestroy_v2 = Fake.destroy;
            d.api.cuMemcpyHtoDAsync_v2 = Fake.copyAndRefuseNext;
            const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(330) };
            try t.expectError(error.OutOfDeviceMemory, prompt.batch.Scratch.alloc(t.allocator, &d, stream, 1, .{}));
            const cleanup_syncs = Fake.syncs;
            _ = try cuda.memory.setAllocationLimit(null);
            try stream.synchronize(); // also clean the old-main control's deliberately unfinished copy source
            try t.expectEqual(@as(usize, 0), Fake.early);
            try t.expect(cleanup_syncs > 0);
            try t.expectEqual(Fake.allocations, Fake.frees);
            try t.expect(Fake.pin == null);
            try t.expectEqual(before.device, cuda.usage(false).device);
            try t.expectEqual(before.host, cuda.usage(false).host);
        }
    };
}
