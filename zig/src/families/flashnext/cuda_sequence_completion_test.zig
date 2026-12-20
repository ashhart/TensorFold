const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Real sequence construction/rollback and release under queued destination writes, using only driver fakes.
        const std = @import("std");
        const cuda = @import("cuda");
        const prompt = @import("cuda_prompt.zig").NS(S);
        const Heads = @import("cuda_heads.zig").NS(S).Heads;
        const t = std.testing;

        const Fake = struct {
            const Fill = struct { ptr: u64, len: usize, value: u8 };
            var allocations: usize = 0;
            var frees: usize = 0;
            var early: usize = 0;
            var syncs: usize = 0;
            var fills: usize = 0;
            var recorded: [2048]Fill = undefined;
            var canaries: [2048]u8 = @splat(0xa5);
            var freed: [2048]bool = @splat(false);
            var deny_after: usize = 0;
            var fill_failure: usize = 0;
            var pending: [2048]bool = @splat(false);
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
            fn eventSync(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
                @memset(&pending, false);
                return 0;
            }
            fn destroy(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
                return 0;
            }
            fn createStream(out: *cuda.abi.Stream, _: c_uint) callconv(.c) cuda.abi.Result {
                out.* = @ptrFromInt(331);
                return 0;
            }
            fn destroyStream(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                return 0;
            }
            fn copy(ptr: u64, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                pending[ptr / 256] = true;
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
                freed[ptr / 256] = true;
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
                @memset(&freed, false);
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
            for ([_]usize{ 1, 2, 35, 36, 37, 71, 72, 73, 83, 84, 85, 95, 96, 97, 107, 108, 109, 119, 120 }) |deny| {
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
            for ([_]usize{ 1, 36, 37, 72, 73 }) |fail_fill| {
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

        test "actual resident and borrowed fixed-state buffers match the helper without double counting" {
            const sizing = @import("cuda_seq_bytes.zig").NS(S);
            const seq_parts = @import("cuda_seq_parts.zig").NS(S);
            const checks = @import("cuda_seq_sizing_test_helpers.zig");
            for ([_]Heads{ .full, .half }) |heads| {
                var d = Fake.init(0, 0);
                var stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(334) };
                var e: prompt.Engine = undefined;
                e.gpa = t.allocator;
                e.driver = &d;
                e.stream = &stream;
                e.eos = 1;
                e.round_graph = .{};
                e.graphs = .{};
                e.heads = heads;
                e.loop = null;
                e.carve = null;
                {
                    const contexts = [_]usize{ 512, 8192, @import("cuda_prompt_wt.zig").NS(S).window };
                    var prior_attention: usize = 0;
                    var prior_fixed: ?usize = null;
                    for (contexts) |context| {
                        var resident = try e.newSeqOn(context, null);
                        defer resident.deinit(t.allocator);
                        try checks.expectFixedLengths(S, &resident, heads);
                        for (resident.conv) |b| try t.expect(!b.borrowed);
                        for (resident.state) |b| try t.expect(!b.borrowed);
                        try t.expect(!resident.tail.borrowed);
                        const fixed = checks.fixedBytes(&resident);
                        const attention = checks.attentionBytes(&resident);
                        try t.expectEqual(sizing.seqBytes(context, heads), fixed + attention);
                        if (prior_fixed) |previous| try t.expectEqual(previous, fixed) else prior_fixed = fixed;
                        try t.expect(attention > prior_attention);
                        prior_attention = attention;
                    }

                    const block_len = seq_parts.seqPartsBytes(heads);
                    try t.expectEqual(sizing.fixedTargetStatePageRunBytes(heads), block_len);
                    var block = try cuda.DeviceBuffer.alloc(&d, block_len);
                    var block_live = true;
                    defer if (block_live) block.free();
                    const block_slot = block.ptr / 256;
                    var borrowed = try seq_parts.newSeqIn(&e, 64, block);
                    var borrowed_live = true;
                    defer if (borrowed_live) borrowed.deinit(t.allocator);
                    try checks.expectFixedLengths(S, &borrowed, heads);
                    try checks.expectBorrowedFixedViews(&borrowed, block);
                    try t.expectEqual(block.len, seq_parts.seqPartsBytes(heads));
                    try t.expectEqual(sizing.fixedTargetStateBytes(heads, 0), checks.fixedBytes(&borrowed));
                    try t.expect(block.len >= checks.fixedBytes(&borrowed));
                    borrowed.deinit(t.allocator);
                    borrowed_live = false;
                    try t.expect(!Fake.freed[block_slot]);
                    {
                        var kv_block = try cuda.DeviceBuffer.alloc(&d, seq_parts.kvPartsBytes(64, heads));
                        defer kv_block.free();
                        const kv_slot = kv_block.ptr / 256;
                        {
                            var cached = try seq_parts.newSeqInWithKv(&e, 64, block, kv_block);
                            defer cached.deinit(t.allocator);
                            try checks.expectFixedLengths(S, &cached, heads);
                            try checks.expectBorrowedFixedViews(&cached, block);
                            try t.expectEqual(sizing.fixedTargetStateBytes(heads, 0), checks.fixedBytes(&cached));
                            try t.expectEqual(sizing.seqBytes(64, heads), checks.fixedBytes(&cached) + checks.attentionBytes(&cached));
                        }
                        try t.expect(!Fake.freed[kv_slot]);
                        try t.expect(!Fake.freed[block_slot]);
                    }
                    block.free();
                    block_live = false;
                    try t.expect(Fake.freed[block_slot]);

                    var short_block = try cuda.DeviceBuffer.alloc(&d, block_len - 1);
                    defer short_block.free();
                    const short_slot = short_block.ptr / 256;
                    const allocations_before = Fake.allocations;
                    const fills_before = Fake.fills;
                    try t.expectError(error.UnexpectedTensor, seq_parts.newSeqIn(&e, 64, short_block));
                    try t.expectEqual(allocations_before, Fake.allocations);
                    try t.expectEqual(fills_before, Fake.fills);
                    try t.expect(!Fake.freed[short_slot]);
                }
                try t.expectEqual(Fake.allocations, Fake.frees);
                try t.expectEqual(@as(usize, 0), Fake.early);
            }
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

        fn scratchDriver() cuda.Driver {
            var d = Fake.init(0, 0);
            d.api.cuMemHostAlloc = Fake.hostAlloc;
            d.api.cuMemFreeHost = Fake.hostFree;
            d.api.cuEventCreate = Fake.event;
            d.api.cuEventRecord = Fake.record;
            d.api.cuEventQuery = Fake.query;
            d.api.cuEventDestroy_v2 = Fake.destroy;
            d.api.cuEventSynchronize = Fake.eventSync;
            d.api.cuMemcpyHtoDAsync_v2 = Fake.copy;
            d.api.cuStreamCreate = Fake.createStream;
            d.api.cuStreamDestroy_v2 = Fake.destroyStream;
            return d;
        }

        test "pass memory accounting follows real scratch allocation and failed replacement" {
            const sizing = @import("cuda_prefill_sizing.zig");
            const profile = @import("cuda_prefill_profile.zig");
            const before = cuda.usage(false);
            const old_limit = try cuda.memory.setAllocationLimit(null);
            defer _ = cuda.memory.setAllocationLimit(old_limit) catch unreachable;
            var d = scratchDriver();
            var stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(330) };
            var e: prompt.Engine = undefined;
            e.gpa = t.allocator;
            e.driver = &d;
            e.stream = &stream;
            e.n_layers = 0;
            e.collective = null;
            e.batch_s = null;
            e.prefill_memory = .{ .enabled = true };
            e.round_graph = .{};
            e.graphs = .{};
            e.batch_k.native_lane.clusters = false;
            e.batch_k.exl3 = null;
            e.keep_rows = 0;
            e.widths = @import("cuda_widths.zig").NS(S).default;
            _ = try cuda.memory.setAllocationLimit(before.device + before.host);
            try t.expectError(error.OutOfDeviceMemory, e.reserve(1));
            _ = try cuda.memory.setAllocationLimit(null);
            const failed_initial = e.prefill_memory.snapshot();
            try t.expectEqual(@as(u64, 1), failed_initial.scratch_allocation_attempts);
            try t.expectEqual(@as(u64, 0), failed_initial.scratch_allocation_successes);
            try t.expectEqual(@as(u64, 1), failed_initial.scratch_allocation_failures);
            const first = try e.reserve(1);
            defer if (e.batch_s) |*s| s.free(t.allocator);
            try t.expectEqual(@as(usize, 256), first.bufs.items[0].len);
            const live = cuda.usage(false);
            const measured = try sizing.Scratch.measure(&e);
            try t.expectEqual(live.device - before.device, measured.device);
            try t.expectEqual(live.host - before.host, measured.pinned);
            try t.expect(measured.pinned > 0);
            _ = try cuda.memory.setAllocationLimit(live.device + live.host);
            try t.expectError(error.OutOfDeviceMemory, e.reserve(512));
            try t.expectEqual(sizing.Scratch{}, try sizing.Scratch.measure(&e));
            try t.expectEqual(@as(usize, 0), e.admittedRows());
            const counters = e.prefill_memory.snapshot();
            try t.expectEqual(@as(u64, 3), counters.scratch_allocation_attempts);
            try t.expectEqual(@as(u64, 1), counters.scratch_allocation_successes);
            try t.expectEqual(@as(u64, 2), counters.scratch_allocation_failures);
            try t.expectEqual(@as(u64, 1), counters.scratch_replacement_attempts);
            try t.expectEqual(@as(u64, 0), counters.scratch_replacement_successes);
            try t.expectEqual(@as(u64, 1), counters.scratch_replacement_failures);
            try t.expectEqual(@as(u64, 1), counters.scratch_replacement_attempts_by_origin[@backingInt(@import("cuda_prefill_telemetry.zig").Origin.unknown)]);
            const enabled: profile.Profile = .{ .enabled = true };
            enabled.report(e.admittedRows());
            try t.expectEqual(before.device, cuda.usage(false).device);
            try t.expectEqual(before.host, cuda.usage(false).host);
            try t.expectEqual(Fake.allocations, Fake.frees);
            try t.expectEqual(@as(usize, 0), Fake.early);
        }

        test "successful scratch growth records widths, reduction modes and EXL3 allocation sizes" {
            const sizing = @import("cuda_prefill_sizing.zig");
            const profile = @import("cuda_prefill_telemetry.zig");
            const scratch_sizes = @import("cuda_scratch_sizes.zig").NS(S);
            const before = cuda.usage(false);
            for ([_]bool{ false, true }) |clusters| {
                var d = scratchDriver();
                var stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(335) };
                var e: prompt.Engine = undefined;
                e.gpa = t.allocator;
                e.driver = &d;
                e.stream = &stream;
                e.n_layers = 0;
                e.collective = null;
                e.batch_s = null;
                e.scores = null;
                e.round_graph = .{};
                e.graphs = .{};
                e.batch_k.native_lane.clusters = clusters;
                e.batch_k.exl3 = null;
                e.keep_rows = 0;
                e.widths = @import("cuda_widths.zig").NS(S).default;
                e.prefill_memory = .{ .enabled = true };
                errdefer if (e.batch_s) |*scratch| scratch.free(t.allocator);
                errdefer if (e.scores) |*scores| scores.free();
                const widths = [_]usize{ 512, 4096, 16384 };
                const origins = [_]profile.Origin{ .startup, .mtp_prefill, .dflash2_target };
                var previous_device: usize = 0;
                var previous_pinned: usize = 0;
                for (widths, origins) |rows, origin| {
                    const scratch = try e.reserveFor(rows, origin);
                    const measured = try sizing.Scratch.measure(&e);
                    try t.expectEqual(rows, e.admittedRows());
                    try t.expect(measured.device > previous_device);
                    try t.expect(measured.pinned > previous_pinned);
                    try t.expectEqual(!clusters, scratch.native_part != 0);
                    var activation_bytes: ?usize = null;
                    for (scratch.bufs.items) |buffer| if (buffer.ptr == scratch.act) {
                        activation_bytes = buffer.len;
                    };
                    try t.expectEqual(rows * @import("cuda_prompt_wt.zig").NS(S).low * 2, activation_bytes.?);
                    try t.expectEqual(measured.device, e.prefill_memory.snapshot().max_pass_scratch_device_bytes);
                    try t.expectEqual(measured.pinned, e.prefill_memory.snapshot().max_pinned_staging_bytes);
                    previous_device = measured.device;
                    previous_pinned = measured.pinned;
                }
                const c = e.prefill_memory.snapshot();
                try t.expectEqual(@as(u64, 16384), c.max_pass_scratch_rows);
                try t.expectEqual(@as(u64, 3), c.scratch_allocation_attempts);
                try t.expectEqual(@as(u64, 3), c.scratch_allocation_successes);
                try t.expectEqual(@as(u64, 0), c.scratch_allocation_failures);
                try t.expectEqual(@as(u64, 2), c.scratch_replacement_attempts);
                try t.expectEqual(@as(u64, 2), c.scratch_replacement_successes);
                try t.expectEqual(@as(u64, 0), c.scratch_replacement_failures);
                try t.expectEqual(@as(u64, 1), c.scratch_replacement_successes_by_origin[@backingInt(profile.Origin.mtp_prefill)]);
                try t.expectEqual(@as(u64, 1), c.scratch_replacement_successes_by_origin[@backingInt(profile.Origin.dflash2_target)]);
                try t.expectEqual(@as(u64, 1), c.scratch_replacement_attempts_by_origin[@backingInt(profile.Origin.mtp_prefill)]);
                try t.expectEqual(@as(u64, 1), c.scratch_replacement_attempts_by_origin[@backingInt(profile.Origin.dflash2_target)]);
                try t.expectEqual(@as(u64, 16384), c.max_pass_scratch_rows);
                _ = try e.reserveScoresFor(1024, 512, .target_prompt);
                const small_scores = e.scores.?.len;
                _ = try e.reserveScoresFor(8192, 512, .mtp_prefill);
                const large_scores = e.scores.?.len;
                try t.expect(large_scores > small_scores);
                const after_scores = e.prefill_memory.snapshot();
                try t.expectEqual(@as(u64, @intCast(large_scores)), after_scores.max_qsa_score_device_bytes);
                try t.expectEqual(@as(u64, 2), after_scores.score_allocation_attempts);
                try t.expectEqual(@as(u64, 2), after_scores.score_allocation_successes);
                try t.expectEqual(@as(u64, 0), after_scores.score_allocation_failures);
                try t.expectEqual(@as(u64, 1), after_scores.score_replacement_attempts);
                try t.expectEqual(@as(u64, 1), after_scores.score_replacement_successes);
                try t.expectEqual(@as(u64, 1), after_scores.score_replacement_attempts_by_origin[@backingInt(profile.Origin.mtp_prefill)]);
                if (e.scores) |*scores| {
                    scores.free();
                    e.scores = null;
                }
                if (e.batch_s) |*scratch| {
                    scratch.free(t.allocator);
                    e.batch_s = null;
                }
                try t.expectEqual(Fake.allocations, Fake.frees);
                try t.expectEqual(@as(usize, 0), Fake.early);
                try t.expect(Fake.pin == null);

                // EXL3 is enabled across Engine.reserveFor growth, so replacements must preserve its scratch.
                const dummy_function: cuda.Function = .{ .d = &d, .handle = null };
                const dummy_exl3: @TypeOf(e.batch_k.exl3.?) = .{
                    .mod = .{ .d = &d, .handle = null },
                    .group = dummy_function,
                    .rot_in = dummy_function,
                    .grouped = @splat(dummy_function),
                    .gateup = dummy_function,
                    .down_combine = dummy_function,
                };
                e.batch_k.exl3 = dummy_exl3;
                for ([_]usize{ 512, 4096, 16384 }) |rows| {
                    const exl3_scratch = try e.reserveFor(rows, .dflash2_verify);
                    const expected_exl3 = scratch_sizes.exl3Bytes(rows, exl3_scratch.slots, false);
                    var actual_exl3: ?usize = null;
                    var actual_native_part: ?usize = null;
                    for (exl3_scratch.bufs.items) |buffer| if (buffer.ptr == exl3_scratch.exl3_scratch) {
                        actual_exl3 = buffer.len;
                    } else if (buffer.ptr == exl3_scratch.native_part) {
                        actual_native_part = buffer.len;
                    };
                    try t.expectEqual(expected_exl3, actual_exl3.?);
                    try t.expectEqual(!clusters, exl3_scratch.native_part != 0);
                    if (!clusters) try t.expectEqual(@as(usize, 8 * rows * @import("cuda_prompt_wt.zig").NS(S).dims * 4), actual_native_part.?);
                }
                const exl3_counters = e.prefill_memory.snapshot();
                try t.expectEqual(@as(u64, 6), exl3_counters.scratch_allocation_attempts);
                try t.expectEqual(@as(u64, 6), exl3_counters.scratch_allocation_successes);
                try t.expectEqual(@as(u64, 4), exl3_counters.scratch_replacement_successes);
                try t.expectEqual(@as(u64, 2), exl3_counters.scratch_replacement_successes_by_origin[@backingInt(profile.Origin.dflash2_verify)]);
                if (e.batch_s) |*scratch| {
                    scratch.free(t.allocator);
                    e.batch_s = null;
                }
                try t.expectEqual(Fake.allocations, Fake.frees);
                try t.expectEqual(@as(usize, 0), Fake.early);
                try t.expect(Fake.pin == null);
            }
            try t.expectEqual(before.device, cuda.usage(false).device);
            try t.expectEqual(before.host, cuda.usage(false).host);
        }

        test "Flash Next completion: scratch growth refusal after queued inverse-frequency upload drains before rollback" {
            const before = cuda.usage(false);
            const old_limit = try cuda.memory.setAllocationLimit(null);
            defer _ = cuda.memory.setAllocationLimit(old_limit) catch unreachable;
            var d = scratchDriver();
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
