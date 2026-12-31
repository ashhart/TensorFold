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
            engine.gpa = a;
            engine.driver = &d;
            engine.stream = &stream;
            engine.eos = 7;
            engine.chunk = 16;
            engine.round_graph = .{};
            engine.graphs = .{};
            engine.heads = .full;
            engine.carve = null;
            engine.batch_k.qsa_int8 = null;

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
            engine.gpa = a;
            engine.driver = &d;
            engine.stream = &stream;
            engine.eos = 7;
            engine.chunk = 16;
            engine.round_graph = .{};
            engine.graphs = .{};
            engine.heads = .full;
            engine.carve = null;
            engine.batch_k.qsa_int8 = null;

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
            const later = [_][]const u8{ "Glue.load(", "F.comparison(", "ranks.Session.initWorld(", "Engine.initRank(", "dropPageCache(", "load_cache.finish" };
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
            engine.gpa = a;
            engine.driver = &d;
            engine.stream = &stream;
            engine.eos = 7;
            engine.chunk = 16;
            engine.round_graph = .{};
            engine.graphs = .{};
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

        const PoolMock = struct {
            var next_ptr: u64 = 0x400000;
            var allocs: usize = 0;
            var frees: usize = 0;
            var memsets: usize = 0;
            var fail_next: bool = false;
            var fail_memset: bool = false;
            fn reset() void {
                next_ptr = 0x400000;
                allocs = 0;
                frees = 0;
                memsets = 0;
                fail_next = false;
                fail_memset = false;
            }
            fn cuAlloc(out: *u64, n: usize) callconv(.c) c_int {
                if (fail_next) {
                    fail_next = false;
                    return cuda.abi.error_not_ready;
                }
                allocs += 1;
                out.* = next_ptr;
                next_ptr += std.mem.alignForward(usize, n, 256) + 256;
                return 0;
            }
            fn cuFree(_: u64) callconv(.c) c_int {
                frees += 1;
                return 0;
            }
            fn cuMemsetAsync(_: u64, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
                if (fail_memset) {
                    fail_memset = false;
                    return cuda.abi.error_not_ready;
                }
                memsets += 1;
                return 0;
            }
            fn makeDriver() cuda.Driver {
                var d = driver();
                d.api.cuMemAlloc_v2 = cuAlloc;
                d.api.cuMemFree_v2 = cuFree;
                d.api.cuMemsetD8Async = cuMemsetAsync;
                return d;
            }
        };

        test "Parts.takeKv picks smallest block in [len, 2*len] and evicts idle blocks on alloc failure" {
            const Parts = @import("cuda_lane_parts.zig").Parts;
            const a = std.testing.allocator;
            PoolMock.reset();
            var d = PoolMock.makeDriver();
            var parts: Parts = .{ .on = true };
            defer parts.deinit(a);

            const b_small = try cuda.DeviceBuffer.alloc(&d, 512);
            const b_big = try cuda.DeviceBuffer.alloc(&d, 2500);
            const b_mid = try cuda.DeviceBuffer.alloc(&d, 1600);
            const b_best = try cuda.DeviceBuffer.alloc(&d, 1200);
            Parts.give(&parts.kvs, a, b_small);
            Parts.give(&parts.kvs, a, b_big);
            Parts.give(&parts.kvs, a, b_mid);
            Parts.give(&parts.kvs, a, b_best);
            PoolMock.allocs = 0;

            // Best fit for 1000 is 1200 (within [1000, 2000]), not 512 (<1000), 1600 (larger), or 2500 (>2000).
            const hit = try Parts.takeKv(&parts.kvs, &d, 1000);
            try std.testing.expectEqual(b_best.ptr, hit.ptr);
            try std.testing.expectEqual(@as(usize, 0), PoolMock.allocs);
            Parts.give(&parts.kvs, a, hit);

            // Miss (>2x larger and too small): alloc fails once, evicts all idle blocks, then retry succeeds.
            PoolMock.fail_next = true;
            var fresh = try Parts.takeKv(&parts.kvs, &d, 4096);
            try std.testing.expectEqual(@as(usize, 1), PoolMock.allocs);
            try std.testing.expectEqual(@as(usize, 4), PoolMock.frees);
            try std.testing.expectEqual(@as(usize, 0), parts.kvs.list.items.len);
            try std.testing.expectEqual(@as(usize, 0), parts.kvs.bytes);
            fresh.free();
            try std.testing.expectEqual(@as(usize, 5), PoolMock.frees);
        }

        test "openPooled packs KV into one reused block, preserves carveout, and leaks zero allocations" {
            const Parts = @import("cuda_lane_parts.zig").Parts;
            const a = std.testing.allocator;
            PoolMock.reset();
            var d = PoolMock.makeDriver();
            var stream: cuda.Stream = .{ .d = &d, .handle = null };
            var engine: prompt.Engine = undefined;
            engine.gpa = a;
            engine.driver = &d;
            engine.stream = &stream;
            engine.eos = 7;
            engine.chunk = 16;
            engine.round_graph = .{};
            engine.graphs = .{};
            engine.heads = .full;
            engine.carve = null;
            engine.batch_k.qsa_int8 = null;

            var parts: Parts = .{ .on = true };
            var ps1: ?cuda.DeviceBuffer = null;
            var pk1: ?cuda.DeviceBuffer = null;
            var seq1 = try seq_parts.openPooled(&engine, a, &parts, 512, &ps1, &pk1);
            try std.testing.expect(ps1 != null and pk1 != null);
            try std.testing.expectEqual(@as(usize, 2), PoolMock.allocs);
            try std.testing.expectEqual(@as(usize, 1), PoolMock.memsets);
            for (seq1.kc) |b| try std.testing.expect(b.borrowed and b.ptr >= pk1.?.ptr and b.ptr % 256 == 0);
            for (seq1.vc) |b| try std.testing.expect(b.borrowed and b.ptr >= pk1.?.ptr and b.ptr % 256 == 0);
            for (seq1.ikc) |b| try std.testing.expect(b.borrowed and b.ptr >= pk1.?.ptr and b.ptr % 256 == 0);
            for (seq1.pooled) |b| try std.testing.expect(b.borrowed and b.ptr >= pk1.?.ptr and b.ptr % 256 == 0);
            const kv_ptr = pk1.?.ptr;
            seq1.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), PoolMock.frees);
            Parts.giveOpt(&parts.kvs, a, &pk1);
            Parts.giveOpt(&parts.seqs, a, &ps1);

            // Second open reuses both blocks with 0 device allocations and 1 memset (fixed block only).
            var ps2: ?cuda.DeviceBuffer = null;
            var pk2: ?cuda.DeviceBuffer = null;
            var seq2 = try seq_parts.openPooled(&engine, a, &parts, 512, &ps2, &pk2);
            try std.testing.expectEqual(@as(usize, 2), PoolMock.allocs);
            try std.testing.expectEqual(@as(usize, 2), PoolMock.memsets);
            try std.testing.expectEqual(kv_ptr, pk2.?.ptr);
            seq2.deinit(a);
            Parts.giveOpt(&parts.kvs, a, &pk2);
            Parts.giveOpt(&parts.seqs, a, &ps2);

            // Error rollback returns both blocks to Parts if newSeqInWithKv fails after taking them.
            var ps_err: ?cuda.DeviceBuffer = null;
            var pk_err: ?cuda.DeviceBuffer = null;
            PoolMock.fail_memset = true;
            try std.testing.expectError(error.NotReady, seq_parts.openPooled(&engine, a, &parts, 512, &ps_err, &pk_err));
            try std.testing.expect(ps_err == null and pk_err == null);
            try std.testing.expectEqual(@as(usize, 1), parts.seqs.items.len);
            try std.testing.expectEqual(@as(usize, 1), parts.kvs.list.items.len);
            try std.testing.expectError(error.UnexpectedTensor, seq_parts.openPooled(&engine, a, &parts, 0, &ps_err, &pk_err));

            // Carveout active: skips part_kv so newSeqIn claims carveout planes.
            const host = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 64 << 20);
            defer a.free(host);
            var carve = carveout(&d, host, 64 << 20);
            engine.carve = carve_mod.Plan.of(&carve, 2048, engine.heads);
            var ps_c: ?cuda.DeviceBuffer = null;
            var pk_c: ?cuda.DeviceBuffer = null;
            var seq_c = try seq_parts.openPooled(&engine, a, &parts, 512, &ps_c, &pk_c);
            try std.testing.expect(ps_c != null and pk_c == null and seq_c.carved.carve != null);
            seq_c.deinit(a);
            Parts.giveOpt(&parts.seqs, a, &ps_c);

            // Cleanup frees every device allocation ever made.
            parts.deinit(a);
            try std.testing.expectEqual(PoolMock.allocs, PoolMock.frees);
        }

        test "Parts.kept caps idle KV pool at 64 and reuses long-to-short blocks within 2x" {
            const Parts = @import("cuda_lane_parts.zig").Parts;
            const a = std.testing.allocator;
            PoolMock.reset();
            var d = PoolMock.makeDriver();
            var stream: cuda.Stream = .{ .d = &d, .handle = null };
            var engine: prompt.Engine = undefined;
            engine.gpa = a;
            engine.driver = &d;
            engine.stream = &stream;
            engine.eos = 7;
            engine.chunk = 16;
            engine.round_graph = .{};
            engine.graphs = .{};
            engine.heads = .full;
            engine.carve = null;
            engine.batch_k.qsa_int8 = null;

            var parts: Parts = .{ .on = true };
            // Long-to-short within 2x (1024 -> 600) reuses the same KV block; >2x (1024 -> 256) allocates fresh.
            var ps_long: ?cuda.DeviceBuffer = null;
            var pk_long: ?cuda.DeviceBuffer = null;
            var seq_long = try seq_parts.openPooled(&engine, a, &parts, 1024, &ps_long, &pk_long);
            const long_kv_ptr = pk_long.?.ptr;
            seq_long.deinit(a);
            Parts.giveOpt(&parts.kvs, a, &pk_long);
            Parts.giveOpt(&parts.seqs, a, &ps_long);

            var ps_mid: ?cuda.DeviceBuffer = null;
            var pk_mid: ?cuda.DeviceBuffer = null;
            var seq_mid = try seq_parts.openPooled(&engine, a, &parts, 600, &ps_mid, &pk_mid);
            try std.testing.expectEqual(long_kv_ptr, pk_mid.?.ptr);
            try std.testing.expectEqual(@as(usize, 2), PoolMock.allocs);
            seq_mid.deinit(a);
            Parts.giveOpt(&parts.kvs, a, &pk_mid);
            Parts.giveOpt(&parts.seqs, a, &ps_mid);

            var ps_short: ?cuda.DeviceBuffer = null;
            var pk_short: ?cuda.DeviceBuffer = null;
            var seq_short = try seq_parts.openPooled(&engine, a, &parts, 256, &ps_short, &pk_short);
            try std.testing.expect(pk_short.?.ptr != long_kv_ptr);
            try std.testing.expectEqual(@as(usize, 3), PoolMock.allocs);
            seq_short.deinit(a);
            Parts.giveOpt(&parts.kvs, a, &pk_short);
            Parts.giveOpt(&parts.seqs, a, &ps_short);

            // Giving 70 KV blocks retains at most 64 and immediately frees the excess.
            for (0..68) |_| {
                const b = try cuda.DeviceBuffer.alloc(&d, 512);
                Parts.give(&parts.kvs, a, b);
            }
            try std.testing.expectEqual(@as(usize, 64), parts.kvs.list.items.len);
            try std.testing.expectEqual(@as(usize, 6), PoolMock.frees);
            // Fixed-size seqs pool caps idle blocks at 4.
            for (0..6) |_| {
                const sb = try cuda.DeviceBuffer.alloc(&d, 256);
                Parts.give(&parts.seqs, a, sb);
            }
            try std.testing.expectEqual(@as(usize, 4), parts.seqs.items.len);

            parts.deinit(a);
            try std.testing.expectEqual(PoolMock.allocs, PoolMock.frees);
        }

        test "carved planes: newSeqInWithKv drains before destroying a held round graph and skips drain when none is held" {
            const Ev = enum { sync, ctx_sync, destroy };
            const Hook = struct {
                var sync_fails = false;
                var events: [8]Ev = undefined;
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
            const prev = cuda.copy_source.current();
            cuda.copy_source.setCurrent(@ptrFromInt(0x7333));
            defer cuda.copy_source.setCurrent(prev);
            const a = std.testing.allocator;
            var d = driver();
            d.api.cuStreamSynchronize = Hook.streamSync;
            d.api.cuCtxSynchronize = Hook.ctxSync;
            d.api.cuGraphExecDestroy = Hook.execDestroy;
            var stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x33) };
            var engine: prompt.Engine = undefined;
            engine.gpa = a;
            engine.driver = &d;
            engine.stream = &stream;
            engine.eos = 7;
            engine.chunk = 16;
            engine.round_graph = .{};
            engine.graphs = .{};
            engine.heads = .full;
            engine.carve = null;
            engine.batch_k.qsa_int8 = null;

            const block: cuda.DeviceBuffer = .{ .d = &d, .ptr = 0x1000_0000, .len = seq_parts.seqPartsBytes(.full), .borrowed = true };
            const kv_block: cuda.DeviceBuffer = .{ .d = &d, .ptr = 0x2000_0000, .len = seq_parts.kvPartsBytes(256, .full), .borrowed = true };

            // Without a held round graph, opening skips stream sync completely.
            Hook.len = 0;
            var seq0 = try seq_parts.newSeqInWithKv(&engine, 256, block, kv_block);
            try std.testing.expectEqual(@as(usize, 0), Hook.len);
            seq0.deinit(a);

            // Failed drain leaves the held round graph intact and refuses the open.
            engine.round_graph.exec = .{ .d = &d, .handle = @ptrFromInt(0x9) };
            Hook.sync_fails = true;
            Hook.len = 0;
            try std.testing.expectError(error.NotReady, seq_parts.newSeqInWithKv(&engine, 256, block, kv_block));
            try std.testing.expectEqualSlices(Ev, &.{ .sync, .ctx_sync }, Hook.events[0..Hook.len]);
            try std.testing.expect(engine.round_graph.exec != null);

            // Successful drain destroys the held round graph strictly after synchronization.
            Hook.sync_fails = false;
            Hook.len = 0;
            var seq1 = try seq_parts.newSeqInWithKv(&engine, 256, block, kv_block);
            try std.testing.expectEqualSlices(Ev, &.{ .sync, .destroy }, Hook.events[0..Hook.len]);
            try std.testing.expect(engine.round_graph.exec == null);
            seq1.deinit(a);
        }

        test {
            _ = @import("cuda_kv_parts_test.zig").NS(S);
        }
    };
}
