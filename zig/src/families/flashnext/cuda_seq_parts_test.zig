//! A lane stream's cache claims the carveout's planes, as newSeqOn does: the plan counts them into the room.
const std = @import("std");
const cuda = @import("cuda");
const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const prompt = @import("cuda_prompt.zig").NS(S);
        const carve_mod = @import("cuda_carve.zig").NS(S);
        const seq_parts = @import("cuda_seq_parts.zig").NS(S);

        const Budget = struct {
            left: usize,
            carve: *cuda.Carveout,
            owned: u64 = 0,
            allocations: usize = 0,
            failures: usize = 0,
            live_at_failure: usize = 0,
            free_at_failure: usize = 0,
            owned_frees: usize = 0,
            borrowed_frees: usize = 0,
        };
        // Virtual device addresses; the callbacks never open CUDA or touch device memory (restore_test's Device).
        var next: u64 = 0x100000;
        var fills: usize = 0;
        var budget: ?Budget = null;
        fn alloc(out: *u64, n: usize) callconv(.c) c_int {
            if (budget) |*b| {
                if (b.left == 0) {
                    b.failures += 1;
                    b.live_at_failure = b.carve.spans.n;
                    b.free_at_failure = b.carve.freeBytes();
                    return cuda.abi.error_not_ready;
                }
                b.left -= 1;
                b.allocations += 1;
            }
            out.* = next;
            next += n + 256;
            if (budget) |*b| b.owned = out.*;
            return 0;
        }
        fn freePtr(ptr: u64) callconv(.c) c_int {
            if (budget) |*b| {
                if (ptr == b.owned) b.owned_frees += 1;
                if (ptr >= b.carve.dev and ptr - b.carve.dev < b.carve.bytes()) b.borrowed_frees += 1;
            }
            return 0;
        }
        fn fillAsync(_: u64, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
            fills += 1;
            return 0;
        }
        fn fillSync(_: u64, _: u8, _: usize) callconv(.c) c_int {
            fills += 1;
            return 0;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) c_int {
            return 0;
        }

        fn driver() cuda.Driver {
            var d: cuda.Driver = undefined;
            d.api.cuMemAlloc_v2 = alloc;
            d.api.cuMemFree_v2 = freePtr;
            d.api.cuMemsetD8Async = fillAsync;
            d.api.cuMemsetD8_v2 = fillSync;
            d.api.cuStreamSynchronize = sync;
            return d;
        }

        test "a lane stream's cache from a reused parts block takes the carveout's first planes" {
            const a = std.testing.allocator;
            var d = driver();
            var stream: cuda.Stream = .{ .d = &d, .handle = null };
            var engine: prompt.Engine = undefined;
            @import("cuda_engine_test_defaults.zig").NS(S).classic(&engine);
            engine.gpa = a;
            engine.driver = &d;
            engine.stream = &stream;
            engine.eos = 7;
            engine.chunk = 16;
            engine.round_graph = .{};
            engine.heads = .full;
            engine.carve = null;

            // A whole free carveout of 256 MiB, the load plan fitted to this engine's window (cuda_lanes_load's shape).
            const host_buf = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 256 << 20);
            defer a.free(host_buf);
            var carve: cuda.Carveout = .{
                .d = &d,
                .fd = -1,
                .handle = 0,
                .host = host_buf,
                .dev = 0x7000000000,
                .flags = 0,
                .spans = .{ .size = 256 << 20 },
            };
            const window = 2048;
            const plan = carve_mod.Plan.of(&carve, window, engine.heads);
            try std.testing.expect(plan.n[0] > 0); // the plan has planes to hand out
            engine.carve = plan;

            // The lane opener's path: one reused parts block, then newSeqIn (cuda_lanes.zig open()'s branch).
            var block = try cuda.DeviceBuffer.alloc(&d, seq_parts.seqPartsBytes(engine.heads));
            defer block.free();
            var seq = try seq_parts.newSeqIn(&engine, 512, block);
            defer seq.deinit(a);

            try std.testing.expect(seq.carved.carve != null); // the cache holds carveout planes
            try std.testing.expect(seq.carved.of(.key).len == plan.n[0]);
            try std.testing.expect(seq.carved.of(.value).len == plan.n[1]);
            try std.testing.expect(seq.carved.of(.index).len == plan.n[2]);
            try std.testing.expect(seq.carved.of(.pooled).len == plan.n[3]);
            // the first of kc is the carveout's first key plane, borrowed (not a fresh allocation)
            try std.testing.expect(seq.kc[0].borrowed and seq.kc[0].ptr == carve.dev);
            try std.testing.expect(carve.freeBytes() < carve.bytes()); // the planes are out of the carveout

            // The second lane stream finds the carveout held: it takes nothing, its planes are its own.
            var seq2 = try seq_parts.newSeqIn(&engine, 512, block);
            defer seq2.deinit(a);
            try std.testing.expect(seq2.carved.carve == null);
            try std.testing.expect(!seq2.kc[0].borrowed);
        }

        test "newSeqIn with no carve plan: no carved planes, every buffer its own" {
            const a = std.testing.allocator;
            var d = driver();
            var stream: cuda.Stream = .{ .d = &d, .handle = null };
            var engine: prompt.Engine = undefined;
            @import("cuda_engine_test_defaults.zig").NS(S).classic(&engine);
            engine.gpa = a;
            engine.driver = &d;
            engine.stream = &stream;
            engine.eos = 7;
            engine.chunk = 16;
            engine.round_graph = .{};
            engine.heads = .full;
            engine.carve = null;

            var block = try cuda.DeviceBuffer.alloc(&d, seq_parts.seqPartsBytes(engine.heads));
            defer block.free();
            var seq = try seq_parts.newSeqIn(&engine, 512, block);
            defer seq.deinit(a);
            try std.testing.expect(seq.carved.carve == null);
            try std.testing.expect(!seq.kc[0].borrowed);
        }

        test "carveout.open refuses tp 2 before it touches the context" {
            // A context pointer neither path dereferences: off returns first, and on checks tp before the context.
            var ctx: cuda.Context = undefined;
            const a = std.testing.allocator;
            try std.testing.expectError(error.FlashNextCarveoutUnsupported, carve_mod.openWith(.{ .on = "1", .mib = "64" }, a, &ctx, 2));
            try std.testing.expectEqual(@as(?*cuda.Carveout, null), try carve_mod.openWith(.{ .on = "0", .mib = "64" }, a, &ctx, 2));
            try std.testing.expectError(error.InvalidEnvironment, carve_mod.openWith(.{ .on = "yes" }, a, &ctx, 1));
        }

        test "the open path opens the carveout before the glue, the engine or any weight loads" {
            const source = @embedFile("cuda_lanes_load.zig");
            const entry = std.mem.indexOf(u8, source, "pub fn open(") orelse return error.TestUnexpectedResult;
            const opened = std.mem.indexOfPos(u8, source, entry, "carve.open(gpa, ctx, o.tp)") orelse return error.TestUnexpectedResult;
            const later = [_][]const u8{ "Glue.load(", "F.comparison(", "ranks.Session.init(", "Engine.initRank(", "dropPageCache(", "load_cache.finish" };
            for (later) |call| {
                const at = std.mem.indexOfPos(u8, source, entry, call) orelse return error.TestUnexpectedResult;
                try std.testing.expect(opened < at);
            }
            try std.testing.expectEqual(@as(?usize, null), std.mem.indexOfPos(u8, source, opened + 1, "carve.open("));
        }

        /// A whole free carveout of `size` bytes over `host` on the mock driver.
        fn carveout(d: *const cuda.Driver, host: []align(std.heap.page_size_min) u8, size: usize) cuda.Carveout {
            return .{ .d = d, .fd = -1, .handle = 0, .host = host, .dev = 0x7000000000, .flags = 0, .spans = .{ .size = size } };
        }

        test "carved planes: a failed buffer after take returns the planes and frees the owned buffer once" {
            const a = std.testing.allocator;
            var d = driver();
            var stream: cuda.Stream = .{ .d = &d, .handle = null };
            var engine: prompt.Engine = undefined;
            @import("cuda_engine_test_defaults.zig").NS(S).classic(&engine);
            engine.gpa = a;
            engine.driver = &d;
            engine.stream = &stream;
            engine.eos = 7;
            engine.chunk = 16;
            engine.round_graph = .{};
            engine.heads = .full;
            const room = carve_mod.planeBytes(.key, 2048, .full) + carve_mod.planeBytes(.value, 2048, .full);
            const host = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), room);
            defer a.free(host);
            var carve = carveout(&d, host, room);
            const plan = carve_mod.Plan.of(&carve, 2048, engine.heads);
            try std.testing.expectEqual(carve_mod.Counts{ 1, 1, 0, 0 }, plan.n);
            engine.carve = plan;
            var block = try cuda.DeviceBuffer.alloc(&d, seq_parts.seqPartsBytes(engine.heads));
            defer block.free();

            budget = .{ .left = 1, .carve = &carve };
            defer budget = null;
            try std.testing.expectError(error.NotReady, seq_parts.newSeqIn(&engine, 512, block));
            const observed = budget.?;
            try std.testing.expectEqual(@as(usize, 1), observed.allocations);
            try std.testing.expectEqual(@as(usize, 1), observed.failures);
            try std.testing.expectEqual(@as(usize, 2), observed.live_at_failure);
            try std.testing.expect(observed.free_at_failure < carve.bytes());
            try std.testing.expectEqual(@as(usize, 1), observed.owned_frees);
            try std.testing.expectEqual(@as(usize, 0), observed.borrowed_frees);
            try std.testing.expectEqual(@as(usize, 0), carve.spans.n);
            try std.testing.expectEqual(carve.bytes(), carve.freeBytes());
            var owner: carve_mod.Carved = .{};
            errdefer owner.give();
            try plan.take(&owner, 512);
            try std.testing.expectEqual(@as(usize, 2), carve.spans.n);
            owner.give();
            try std.testing.expectEqual(carve.bytes(), carve.freeBytes());
        }

        test "carved planes: the last fallible load precedes transfer to the engine's sole closer" {
            const load = @embedFile("cuda_lanes_load.zig");
            const start = std.mem.indexOf(u8, load, "pub fn open(") orelse return error.TestUnexpectedResult;
            const end = std.mem.indexOfPos(u8, load, start, "\n        }\n") orelse return error.TestUnexpectedResult; // open's NS-local close, not the file's
            const body = load[start..end];
            const opened = std.mem.indexOf(u8, body, "carve.open(gpa, ctx, o.tp)") orelse return error.TestUnexpectedResult;
            const guard = "errdefer if (carveout) |c| carve.close(gpa, c);";
            const guarded = std.mem.indexOf(u8, body, guard) orelse return error.TestUnexpectedResult;
            const transfer = "own.engine.carve = plan;";
            const assigned = std.mem.indexOf(u8, body, transfer) orelse return error.TestUnexpectedResult;
            const last_try = std.mem.lastIndexOf(u8, body, "try ") orelse return error.TestUnexpectedResult;
            try std.testing.expect(opened < guarded and guarded < assigned and last_try < assigned);
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, body, guard));
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, body, transfer));
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, body, "carve.close("));
            const engine = @embedFile("cuda_prompt.zig");
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, engine, "carveout.close(e.gpa, p.carve)"));
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, engine, "s.carved.give();"));
            const lanes = @embedFile("cuda_lanes.zig");
            const release = std.mem.indexOf(u8, lanes, "pub fn release(p: *anyopaque)") orelse return error.TestUnexpectedResult;
            const released = std.mem.indexOfPos(u8, lanes, release, "\n        }") orelse return error.TestUnexpectedResult;
            const cleanup = lanes[release..released];
            try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, cleanup, "own.engine.deinit();"));
            try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, cleanup, "carve.close("));
            try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, cleanup, "carveout.close("));
        }

        test "carved planes: a carveout another cache holds hands out none" {
            const a = std.testing.allocator;
            var d = driver();
            const host = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 64 << 20);
            defer a.free(host);
            var carve = carveout(&d, host, 64 << 20);
            const plan = carve_mod.Plan.of(&carve, 2048, .full);
            var first: carve_mod.Carved = .{};
            try plan.take(&first, 512);
            try std.testing.expect(first.carve != null and first.of(.key).len > 0);
            const held = carve.freeBytes();
            var second: carve_mod.Carved = .{};
            try plan.take(&second, 512);
            try std.testing.expect(second.carve == null and second.of(.key).len == 0);
            try std.testing.expectEqual(held, carve.freeBytes());
            first.give();
            try std.testing.expectEqual(carve.bytes(), carve.freeBytes());
        }

        test "carved planes: a value plane that does not fit gives its key back; the planes taken free the whole carveout" {
            const a = std.testing.allocator;
            var d = driver();
            const key = std.mem.alignForward(usize, carve_mod.planeBytes(.key, 512, .full), cuda.carveout.alignment);
            const value = std.mem.alignForward(usize, carve_mod.planeBytes(.value, 512, .full), cuda.carveout.alignment);
            const room = 2 * key + value; // one layer's pair, then a second key with no room for its value
            const host = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), room);
            defer a.free(host);
            var carve = carveout(&d, host, room);
            const plan: carve_mod.Plan = .{ .carve = &carve, .n = .{ 2, 2, 0, 0 }, .heads = .full };
            var into: carve_mod.Carved = .{};
            try plan.take(&into, 512);
            try std.testing.expect(into.of(.key).len == 1 and into.of(.value).len == 1);
            try std.testing.expectEqual(room - key - value, carve.freeBytes()); // the second key went back
            into.give();
            try std.testing.expectEqual(carve.bytes(), carve.freeBytes());
        }

        test "carved planes: the owner gives them back once; a second give changes nothing" {
            const a = std.testing.allocator;
            var d = driver();
            const host = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 64 << 20);
            defer a.free(host);
            var carve = carveout(&d, host, 64 << 20);
            const plan = carve_mod.Plan.of(&carve, 2048, .full);
            var owner: carve_mod.Carved = .{};
            try plan.take(&owner, 512);
            owner.give();
            try std.testing.expect(owner.carve == null and owner.of(.key).len == 0);
            // another cache takes the freed carveout; the old owner's second give must not release its planes
            var next_owner: carve_mod.Carved = .{};
            try plan.take(&next_owner, 512);
            const held = carve.freeBytes();
            try std.testing.expect(held < carve.bytes());
            owner.give();
            try std.testing.expectEqual(held, carve.freeBytes());
            next_owner.give();
            try std.testing.expectEqual(carve.bytes(), carve.freeBytes());
        }
    };
}
