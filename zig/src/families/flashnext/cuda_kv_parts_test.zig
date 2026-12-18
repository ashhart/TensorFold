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
                r.engine.heads = .full;
                r.engine.carve = null;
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
                for (r.parts.kvs.items) |b| n += b.len;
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

        test "Flash Next KV parts: a growing conversation (9.5K, 9.9K, 38.5K, 42K) keeps one idle KV block" {
            var r: Rig = undefined;
            r.init();
            defer r.deinit();
            const fixed = seq_parts.seqPartsBytes(.full);
            for (turns) |tokens| {
                _ = cuda.usage(true);
                try r.turn(capOf(tokens), 0);
                // the open's peak: the fixed block and this turn's KV block, as when each stream allocated its own
                try t.expectEqual(@as(u64, fixed + kvOf(tokens)), cuda.usage(false).peak - r.start);
                try t.expectEqual(@as(usize, 1), r.parts.kvs.items.len);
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
            try t.expectEqual(@as(usize, 1), r.parts.kvs.items.len);
        }

        test "Flash Next KV parts: idle KV bytes stay under twice the longest idle block at any stream lengths" {
            var r: Rig = undefined;
            r.init();
            defer r.deinit();
            var prng = std.Random.DefaultPrng.init(8984);
            const random = prng.random();
            var longest: usize = 0;
            for (0..300) |_| {
                const tokens = random.intRangeAtMost(usize, 1024, 65536);
                const b = try Parts.takeKv(&r.parts.kvs, &r.d, kvOf(tokens));
                Parts.give(&r.parts.kvs, t.allocator, b);
                longest = 0;
                for (r.parts.kvs.items) |x| longest = @max(longest, x.len);
                try t.expect(r.idleKv() < 2 * longest);
                // each kept block is more than twice the next shorter one: at most log2(64) + 1 of them
                try t.expect(r.parts.kvs.items.len <= 7);
                try t.expectEqual(@as(u64, r.idleKv()), r.held());
            }
        }

        test "Flash Next KV parts: a short stream's miss keeps the longer idle block for the next long stream" {
            var r: Rig = undefined;
            r.init();
            defer r.deinit();
            const fixed = seq_parts.seqPartsBytes(.full);
            const long = kvOf(turns[3]);
            const short = kvOf(turns[0]);
            try r.turn(capOf(turns[3]), 0);
            const long_ptr = r.parts.kvs.items[0].ptr;
            try r.turn(capOf(turns[0]), 0);
            try t.expectEqual(@as(usize, 2), r.parts.kvs.items.len);
            try t.expectEqual(@as(u64, fixed + long + short), r.held());
            _ = cuda.usage(true);
            // the long stream again: its block comes back from the idle ones, with no allocation at all
            try r.turn(capOf(turns[3]), 0);
            try t.expectEqual(@as(u64, fixed + long + short), cuda.usage(false).peak - r.start);
            try t.expectEqual(@as(u64, fixed + long + short), r.held());
            var found = false;
            for (r.parts.kvs.items) |b| found = found or b.ptr == long_ptr;
            try t.expect(found);
        }

        test "Flash Next KV parts: a miss short of device memory frees the longer idle blocks once and retries" {
            var r: Rig = undefined;
            r.init();
            defer r.deinit();
            // a long stream's block sits idle, more than twice the short stream's: the short one misses it
            try r.turn(capOf(turns[3]), 0);
            const fixed = seq_parts.seqPartsBytes(.full);
            const short = kvOf(turns[0]);
            const u = cuda.usage(false);
            // one byte short of the short stream's block beside the idle long one
            const before = try cuda.setAllocationLimit(u.device + u.host + short - 1);
            defer _ = cuda.setAllocationLimit(before) catch unreachable;
            try r.turn(capOf(turns[0]), 0);
            try t.expectEqual(@as(usize, 1), r.parts.kvs.items.len);
            try t.expectEqual(short, r.idleKv());
            try t.expectEqual(@as(u64, fixed + short), r.held());
        }
    };
}
