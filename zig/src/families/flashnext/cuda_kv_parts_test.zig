//! Idle contiguous KV blocks across a growing conversation: retention, peak and out-of-memory recovery (#8984).
const std = @import("std");
const cuda = @import("cuda");
const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const t = std.testing;
        const prompt = @import("cuda_prompt.zig").NS(S);
        const seq_parts = @import("cuda_seq_parts.zig").NS(S);
        const Parts = @import("cuda_lane_parts.zig").Parts;

        /// The issue's four turns: prompt tokens, each with the server's default 4096-token reply room.
        const turns = [_]usize{ 9_500, 9_900, 38_529, 42_000 };
        const reply = 4096;

        // Virtual device addresses: the callbacks never open CUDA; the bytes are DeviceBuffer's own counts.
        var next: u64 = 0x10_0000_0000;
        fn alloc(out: *u64, n: usize) callconv(.c) c_int {
            out.* = next;
            next += std.mem.alignForward(usize, n, 256) + 256;
            return 0;
        }
        fn free(_: u64) callconv(.c) c_int {
            return 0;
        }
        fn fill(_: u64, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
            return 0;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) c_int {
            return 0;
        }

        const Rig = struct {
            d: cuda.Driver,
            stream: cuda.Stream,
            engine: prompt.Engine,
            parts: Parts = .{ .on = true },
            start: u64,

            fn init(r: *Rig) void {
                r.d = undefined;
                r.d.api.cuMemAlloc_v2 = alloc;
                r.d.api.cuMemFree_v2 = free;
                r.d.api.cuMemsetD8Async = fill;
                r.d.api.cuStreamSynchronize = sync;
                r.stream = .{ .d = &r.d, .handle = null };
                r.engine = undefined;
                r.engine.gpa = t.allocator;
                r.engine.driver = &r.d;
                r.engine.stream = &r.stream;
                r.engine.eos = 7;
                r.engine.chunk = 16;
                r.engine.round_graph = .{};
                r.engine.graphs = .{};
                r.engine.heads = .full;
                r.engine.carve = null;
                r.engine.batch_k.qsa_int8 = null;
                r.parts = .{ .on = true };
                r.start = cuda.usage(false).device;
            }

            fn deinit(r: *Rig) void {
                r.parts.deinit(t.allocator);
            }

            /// Device bytes held now beyond the rig's start: open lanes' blocks and the idle ones.
            fn held(r: *const Rig) u64 {
                return cuda.usage(false).device - r.start;
            }

            fn idleKv(r: *const Rig) usize {
                var n: usize = 0;
                for (r.parts.kvs.list.items) |b| n += b.len;
                std.debug.assert(n == r.parts.kvs.bytes);
                return n;
            }

            /// One stream as the lane host runs it: open from the parts, one more allocation, close as dropLane.
            fn turn(r: *Rig, cap: usize, during: usize) !void {
                var ps: ?cuda.DeviceBuffer = null;
                var pk: ?cuda.DeviceBuffer = null;
                var seq = try seq_parts.openPooled(&r.engine, t.allocator, &r.parts, cap, &ps, &pk);
                defer {
                    seq.deinit(t.allocator);
                    Parts.giveOpt(&r.parts.kvs, t.allocator, &pk);
                    Parts.giveOpt(&r.parts.seqs, t.allocator, &ps);
                }
                try t.expect(ps != null and pk != null);
                if (during == 0) return;
                var scratch = try cuda.DeviceBuffer.alloc(&r.d, during);
                scratch.free();
            }
        };

        fn capOf(tokens: usize) usize {
            return @min(tokens + reply, prompt.max_tokens);
        }

        fn kvOf(tokens: usize) usize {
            return seq_parts.kvPartsBytes(capOf(tokens), .full);
        }

        test "Flash Next KV parts: a growing conversation (9.5K, 9.9K, 38.5K, 42K) keeps one idle KV block when uncapped" {
            var r: Rig = undefined;
            r.init();
            defer r.deinit();
            r.parts.kvs.max_bytes = std.math.maxInt(usize);
            const fixed = seq_parts.seqPartsBytes(.full);
            for (turns) |tokens| {
                _ = cuda.usage(true);
                try r.turn(capOf(tokens), 0);
                // the open's peak: the fixed block and this turn's KV block, as when each stream allocated its own
                try t.expectEqual(@as(u64, fixed + kvOf(tokens)), cuda.usage(false).peak - r.start);
                try t.expectEqual(@as(usize, 1), r.parts.kvs.list.items.len);
                try t.expectEqual(kvOf(tokens), r.idleKv());
                try t.expectEqual(@as(u64, fixed + kvOf(tokens)), r.held());
            }
        }

        test "Flash Next KV parts: a budget the largest turn fits also fits each turn's other allocations" {
            var r: Rig = undefined;
            r.init();
            defer r.deinit();
            const last = kvOf(turns[turns.len - 1]);
            // the resume's other device allocation, as large as the longest turn's KV block
            const during = last;
            const u = cuda.usage(false);
            const room = seq_parts.seqPartsBytes(.full) + last + during;
            const before = try cuda.setAllocationLimit(u.device + u.host + room);
            defer _ = cuda.setAllocationLimit(before) catch unreachable;
            for (turns) |tokens| try r.turn(capOf(tokens), during);
            try t.expectEqual(@as(usize, 0), r.parts.kvs.list.items.len);
            try t.expectEqual(@as(usize, 0), r.idleKv());
        }

        test "Flash Next KV parts: default cap bounds idle KV bytes across random stream lengths" {
            var r: Rig = undefined;
            r.init();
            defer r.deinit();
            var prng = std.Random.DefaultPrng.init(8984);
            const random = prng.random();
            for (0..300) |_| {
                const tokens = random.intRangeAtMost(usize, 1024, 65536);
                const b = try Parts.takeKv(&r.parts.kvs, &r.d, kvOf(tokens));
                Parts.give(&r.parts.kvs, t.allocator, b);
                try t.expect(r.idleKv() <= Parts.default_max_kv_bytes);
                try t.expectEqual(@as(u64, r.idleKv()), r.held());
            }
        }

        test "Flash Next KV parts: uncapped short miss keeps a longer idle block for the next long stream" {
            var r: Rig = undefined;
            r.init();
            defer r.deinit();
            r.parts.kvs.max_bytes = std.math.maxInt(usize);
            const fixed = seq_parts.seqPartsBytes(.full);
            const long = kvOf(turns[3]);
            const short = kvOf(turns[0]);
            try r.turn(capOf(turns[3]), 0);
            const long_ptr = r.parts.kvs.list.items[0].ptr;
            try r.turn(capOf(turns[0]), 0);
            try t.expectEqual(@as(usize, 2), r.parts.kvs.list.items.len);
            try t.expectEqual(@as(u64, fixed + long + short), r.held());
            _ = cuda.usage(true);
            // the long stream again: its block comes back from the idle ones, with no allocation at all
            try r.turn(capOf(turns[3]), 0);
            try t.expectEqual(@as(u64, fixed + long + short), cuda.usage(false).peak - r.start);
            try t.expectEqual(@as(u64, fixed + long + short), r.held());
            var found = false;
            for (r.parts.kvs.list.items) |b| found = found or b.ptr == long_ptr;
            try t.expect(found);
        }

        test "Flash Next KV parts: a miss short of device memory frees the longer idle blocks once and retries" {
            var r: Rig = undefined;
            r.init();
            defer r.deinit();
            r.parts.kvs.max_bytes = std.math.maxInt(usize);
            // a long stream's block sits idle, more than twice the short stream's: the short one misses it
            try r.turn(capOf(turns[3]), 0);
            const fixed = seq_parts.seqPartsBytes(.full);
            const short = kvOf(turns[0]);
            const u = cuda.usage(false);
            // one byte short of the short stream's block beside the idle long one
            const before = try cuda.setAllocationLimit(u.device + u.host + short - 1);
            defer _ = cuda.setAllocationLimit(before) catch unreachable;
            try r.turn(capOf(turns[0]), 0);
            try t.expectEqual(@as(usize, 1), r.parts.kvs.list.items.len);
            try t.expectEqual(short, r.idleKv());
            try t.expectEqual(@as(u64, fixed + short), r.held());
        }

        test "Flash Next KV parts: mixed 31K prompt and GSM8K workload releases long KV blocks (#10311)" {
            var r: Rig = undefined;
            r.init();
            defer r.deinit();
            const fixed = seq_parts.seqPartsBytes(.full);
            const short_cap: usize = 41 + 512 + 32;
            const long_cap: usize = 31_705 + 512 + 32;
            const edit_cap: usize = 2_306 + 512 + 32;
            const gsm_cap: usize = 4_200;
            const big_gsm_cap: usize = 65_700;
            const long_kv = seq_parts.kvPartsBytes(long_cap, .full);
            const short_kv = seq_parts.kvPartsBytes(short_cap, .full);
            const edit_kv = seq_parts.kvPartsBytes(edit_cap, .full);
            try t.expect(long_kv > Parts.default_max_kv_bytes);
            try t.expect(short_kv + edit_kv <= Parts.default_max_kv_bytes);

            // Three passes of short + 31.7K cold prompt + 2.3K code edit.
            for (0..3) |_| {
                try r.turn(short_cap, 0);
                try t.expect(r.idleKv() <= Parts.default_max_kv_bytes);
                _ = cuda.usage(true);
                try r.turn(long_cap, 0);
                // Peak during the 31.7K turn holds zero idle KV blocks beside the long allocation.
                try t.expectEqual(@as(u64, fixed + long_kv), cuda.usage(false).peak - r.start);
                // Long KV block is released immediately on close instead of retained permanently.
                try t.expectEqual(@as(usize, 0), r.idleKv());
                try t.expectEqual(@as(u64, fixed), r.held());
                try r.turn(edit_cap, 0);
                try t.expectEqual(edit_kv, r.idleKv());
            }

            // Consecutive short + code-edit turns stay warm in Parts.kvs with zero new allocations.
            try r.turn(short_cap, 0);
            try t.expectEqual(@as(usize, 2), r.parts.kvs.list.items.len);
            try t.expectEqual(short_kv + edit_kv, r.idleKv());
            const warm_start = cuda.usage(false).device;
            try r.turn(edit_cap, 0);
            try r.turn(short_cap, 0);
            try t.expectEqual(warm_start, cuda.usage(false).device);
            try t.expectEqual(short_kv + edit_kv, r.idleKv());

            // GSM8K turns (medium and 65K default max-tokens) keep post-workload idle KV <= 128 MiB.
            for ([_]usize{ gsm_cap, big_gsm_cap, short_cap, gsm_cap }) |cap| {
                try r.turn(cap, 0);
                try t.expect(r.idleKv() <= Parts.default_max_kv_bytes);
            }
            try t.expect(r.held() <= fixed + Parts.default_max_kv_bytes);
        }

        test "Flash Next KV parts: descending 262K ladder never accumulates multi-GiB idle KV blocks" {
            var r: Rig = undefined;
            r.init();
            defer r.deinit();
            const fixed = seq_parts.seqPartsBytes(.full);
            const ladder = [_]usize{ 262_144, 120_000, 55_000, 25_000, 11_000, 4_000, 2_000, 585 };
            for (ladder) |cap| {
                try r.turn(cap, 0);
                try t.expect(r.idleKv() <= Parts.default_max_kv_bytes);
                try t.expect(r.held() <= fixed + Parts.default_max_kv_bytes);
            }
        }

        test "Flash Next KV parts: LRU byte-cap eviction keeps newest blocks and tracks exact bytes" {
            var r: Rig = undefined;
            r.init();
            defer r.deinit();
            r.parts.kvs.max_bytes = 1000;
            const b1 = try cuda.DeviceBuffer.alloc(&r.d, 400);
            const b2 = try cuda.DeviceBuffer.alloc(&r.d, 400);
            const b3 = try cuda.DeviceBuffer.alloc(&r.d, 400);
            const b_over = try cuda.DeviceBuffer.alloc(&r.d, 1001);
            Parts.give(&r.parts.kvs, t.allocator, b1);
            Parts.give(&r.parts.kvs, t.allocator, b2);
            try t.expectEqual(@as(usize, 800), r.idleKv());
            // Adding b3 evicts oldest block b1 so total stays <= 1000.
            Parts.give(&r.parts.kvs, t.allocator, b3);
            try t.expectEqual(@as(usize, 2), r.parts.kvs.list.items.len);
            try t.expectEqual(b2.ptr, r.parts.kvs.list.items[0].ptr);
            try t.expectEqual(b3.ptr, r.parts.kvs.list.items[1].ptr);
            try t.expectEqual(@as(usize, 800), r.idleKv());
            // Block larger than max_bytes is freed immediately without evicting cached small blocks.
            Parts.give(&r.parts.kvs, t.allocator, b_over);
            try t.expectEqual(@as(usize, 2), r.parts.kvs.list.items.len);
            try t.expectEqual(@as(usize, 800), r.idleKv());
            try t.expectEqual(@as(u64, 800), r.held());
        }

        test "Flash Next KV parts: opening a 340k stream drains before clearing held window graphs (#8067)" {
            const Ev = enum { sync, ctx_sync, destroy };
            const wg = @import("cuda_window_graph.zig").NS(S);
            const Hook = struct {
                var sync_fails = false;
                var events: [16]Ev = undefined;
                var len: usize = 0;
                fn push(ev: Ev) void {
                    if (len < events.len) {
                        events[len] = ev;
                        len += 1;
                    }
                }
                fn streamSync(_: cuda.abi.Stream) callconv(.c) c_int {
                    push(.sync);
                    return if (sync_fails) cuda.abi.error_not_ready else 0;
                }
                fn ctxSync() callconv(.c) c_int {
                    push(.ctx_sync);
                    return if (sync_fails) cuda.abi.error_not_ready else 0;
                }
                fn execDestroy(_: cuda.abi.GraphExec) callconv(.c) c_int {
                    push(.destroy);
                    return 0;
                }
            };
            var r: Rig = undefined;
            r.init();
            defer r.deinit();
            r.d.api.cuStreamSynchronize = Hook.streamSync;
            r.d.api.cuCtxSynchronize = Hook.ctxSync;
            r.d.api.cuGraphExecDestroy = Hook.execDestroy;
            r.stream = .{ .d = &r.d, .handle = @ptrFromInt(0x8067) };
            const cap: usize = @min(340_032, prompt.max_tokens);
            const block: cuda.DeviceBuffer = .{ .d = &r.d, .ptr = 0x1000_0000, .len = seq_parts.seqPartsBytes(.full), .borrowed = true };
            const kv_block: cuda.DeviceBuffer = .{ .d = &r.d, .ptr = 0x2000_0000, .len = seq_parts.kvPartsBytes(cap, .full), .borrowed = true };
            const sk: wg.SharedKey = .{ .lanes = 7, .rows = 21, .attn = false, .shape = 1, .moving = 1 };
            const hk: wg.HeadManyKey = .{ .lanes = 7, .rows = 7, .scores = true, .shape = 2, .moving = 2 };
            const rk: wg.RollbackKey = .{ .keep = 2, .shape = 3, .moving = 3 };
            try r.engine.graphs.shared.map.put(t.allocator, wg.slotOf(sk), .{ .key = sk, .exec = .{ .d = &r.d, .handle = @ptrFromInt(0x11) } });
            try r.engine.graphs.head_many.map.put(t.allocator, wg.slotOf(hk), .{ .key = hk, .exec = .{ .d = &r.d, .handle = @ptrFromInt(0x12) } });
            try r.engine.graphs.rollback.map.put(t.allocator, wg.slotOf(rk), .{ .key = rk, .exec = .{ .d = &r.d, .handle = @ptrFromInt(0x13) } });
            defer r.engine.graphs.clear(t.allocator);

            // Failed drain keeps held executables intact and refuses the 340k sequence open.
            Hook.sync_fails = true;
            Hook.len = 0;
            try t.expectError(error.NotReady, seq_parts.newSeqInWithKv(&r.engine, cap, block, kv_block));
            try t.expectEqualSlices(Ev, &.{ .sync, .ctx_sync }, Hook.events[0..Hook.len]);
            try t.expect(r.engine.graphs.hasHeld());

            // Successful drain synchronizes once before destroying all held graph executables.
            Hook.sync_fails = false;
            Hook.len = 0;
            var seq = try seq_parts.newSeqInWithKv(&r.engine, cap, block, kv_block);
            defer seq.deinit(t.allocator);
            try t.expectEqualSlices(Ev, &.{ .sync, .destroy, .destroy, .destroy }, Hook.events[0..Hook.len]);
            try t.expect(!r.engine.graphs.hasHeld());
        }
    };
}
