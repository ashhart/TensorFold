const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! Host invariants for Flash Next's external DFlash2 drafter: buffers, bounds, state sync, and CLI gates.
        const std = @import("std");
        const cuda = @import("cuda");
        const mtp = @import("cuda_mtp.zig").NS(S);
        const state_mod = @import("cuda_dflash2_state.zig").NS(S);
        const dflash2 = @import("cuda_dflash2.zig").NS(S);
        const cfg = @import("cuda_dflash2_config.zig");
        const fixtures = @import("cuda_lanes_restore_test.zig").NS(S);

        test "lane prices: Flash Next DFlash2 drafts shared rounds only after warming the target" {
            var head: dflash2.Drafter = undefined;
            head.chunk_cap = 16;
            head.step_ms = 0;
            head.timed_windows = 0;
            const lanes = @import("lanes");
            var cold = try lanes.Config.init(std.testing.allocator, head.facts(8, 16, 4), 8, 7);
            defer cold.deinit(std.testing.allocator);
            try std.testing.expect(!cold.shared_heads and cold.shared_costs.empty());
            try cold.checkSharedPrices();
            head.window_costs[0] = .{ .width = 1, .ms = 1 };
            head.timed_windows = 1;
            var warm = try lanes.Config.init(std.testing.allocator, head.facts(8, 16, 4), 8, 7);
            defer warm.deinit(std.testing.allocator);
            try std.testing.expect(warm.shared_heads and !warm.shared_costs.empty());
            try warm.checkSharedPrices();
        }

        test "Flash Next DFlash2 stream, scratch, and non-cluster qmmf reduction accounting" {
            try std.testing.expectEqual(@as(usize, 2176), cfg.ring_size);
            try std.testing.expectEqual(@as(usize, 17), state_mod.max_chunks);
            try std.testing.expectEqual(@as(usize, 11_141_120), dflash2.ringBytes());
            try std.testing.expectEqual(@as(usize, 11_141_120 + 512 * 20_480), dflash2.laneBytes(512));
            // Small TF_FLASHNEXT_CHUNK values still allocate enough tap rows for verify/copy windows.
            for ([_]usize{ 1, 4, 8, 15, 16 }) |chunk| {
                try std.testing.expect(dflash2.tapRows(chunk) >= mtp.window());
                try std.testing.expect(dflash2.tapRows(chunk) >= mtp.bufferRows());
                try std.testing.expect(dflash2.tapRows(chunk) >= cfg.block_size);
            }
            var expected_scratch: u64 = 0;
            for (state_mod.scratchSizes()) |size| expected_scratch += size;
            try std.testing.expectEqual(expected_scratch, dflash2.scratchBytes());
            try std.testing.expect(dflash2.fixedBytes() > dflash2.weights.Weights.deviceBytes() + expected_scratch);
            // Non-cluster SMs (sm_80/86/89): qmmPartBytes covers every DFlash2 linear shape at its max non-fused m.
            var lane_no_cluster: cuda.qmmf.Lane = undefined;
            lane_no_cluster.clusters = false;
            const shapes = [_]struct { n: u32, k: u32, m: usize }{
                .{ .n = cfg.hidden, .k = cfg.taps_n * cfg.hidden, .m = state_mod.absorb_rows - 1 },
                .{ .n = cfg.query_width, .k = cfg.hidden, .m = cfg.block_size },
                .{ .n = cfg.kv_width, .k = cfg.hidden, .m = state_mod.absorb_rows - 1 },
                .{ .n = cfg.hidden, .k = cfg.query_width, .m = cfg.block_size },
                .{ .n = cfg.intermediate, .k = cfg.hidden, .m = cfg.block_size },
                .{ .n = cfg.hidden, .k = cfg.intermediate, .m = cfg.block_size },
                .{ .n = cfg.dyn_width, .k = cfg.hidden, .m = cfg.block_size },
                .{ .n = cfg.vocab, .k = cfg.hidden, .m = cfg.draft_rows },
                .{ .n = cfg.rank, .k = cfg.hidden, .m = cfg.draft_rows },
            };
            for (shapes) |sh| {
                const w: cuda.qmmf.Weight = .{ .mode = .bf16, .codes = 0, .scales = 0, .n = sh.n, .k = sh.k, .npad = sh.n };
                try std.testing.expect(lane_no_cluster.partBytes(sh.m, w) <= dflash2.qmmPartBytes());
            }
        }

        test "Flash Next DFlash2 Lane.init sizes taps_cap for small chunks and ring snapshot copies all 10 rings" {
            var driver = fixtures.fakeDriver();
            const stream: cuda.Stream = .{ .d = &driver, .handle = null };
            var lane = try dflash2.Lane.init(&driver, 4);
            defer lane.deinit();
            try std.testing.expect(lane.taps_cap >= mtp.bufferRows());
            try std.testing.expectEqual(lane.taps_cap * state_mod.tap_row_bytes, lane.taps.len);
            try lane.saveRings(stream, 0x9000_0000);
            try lane.restoreRings(stream, 0x9000_0000, 12, 48);
            try std.testing.expectEqual(@as(u64, 12), lane.from);
            try std.testing.expectEqual(@as(u64, 48), lane.end);
        }

        test "Flash Next DFlash2 absorbKept is idempotent and guards against gaps" {
            var df: dflash2.Drafter = undefined;
            var e: @import("cuda_prompt.zig").NS(S).Engine = undefined;
            var driver = fixtures.fakeDriver();
            const stream: cuda.Stream = .{ .d = &driver, .handle = null };
            var d: mtp.Draft = undefined;
            d.fed0 = 32;
            d.rows = 8;
            var dl: dflash2.Lane = undefined;
            dl.from = 0;
            dl.end = 36;
            // Already absorbed to 32 + 4 = 36: idempotent no-op without touching GPU kernels.
            try df.absorbKept(&e, stream, &d, &dl, 4);
            try std.testing.expectEqual(@as(u64, 36), dl.end);
            // Requesting fewer than already absorbed reports DraftContextGap.
            try std.testing.expectError(error.DraftContextGap, df.absorbKept(&e, stream, &d, &dl, 2));
            // Out-of-bounds keep count reports CannotRewind.
            try std.testing.expectError(error.CannotRewind, df.absorbKept(&e, stream, &d, &dl, 0));
            try std.testing.expectError(error.CannotRewind, df.absorbKept(&e, stream, &d, &dl, 9));
        }

        test "Flash Next DFlash2 takes_drafter matches shape and refuses slide/bad drafter_bits before driver access" {
            const Tri = @import("cuda_launch.zig").Tri;
            const F = @import("cuda_lanes.zig").Namespace(S, Tri);
            try std.testing.expectEqual(flashnext_geom.isQwen4Moe(S), F.takes_drafter);
            var driver: cuda.Driver = undefined;
            const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
            if (flashnext_geom.isQwen4Moe(S)) {
                try std.testing.expectError(error.FlashNextDrafterSlideUnsupported, F.open(std.testing.allocator, std.testing.io, &ctx, "missing", null, .{ .context = 4096, .drafts = true, .drafter = "df2", .slide = true }));
                try std.testing.expectError(error.FlashNextDrafterBitsUnsupported, F.open(std.testing.allocator, std.testing.io, &ctx, "missing", null, .{ .context = 4096, .drafts = true, .drafter = "df2", .drafter_bits = 8 }));
            } else {
                try std.testing.expectError(error.UnsupportedDFlash2Target, F.open(std.testing.allocator, std.testing.io, &ctx, "missing", null, .{ .context = 4096, .drafts = true, .drafter = "df2" }));
            }
        }

        test "Flash Next DFlash2 drainWarmCleanup requires stream or context completion before freeing" {
            const Fake = struct {
                const Ev = enum { sync, ctx_sync, graphs, round, lane, draft, seq };
                var sync_fails = false;
                var ctx_fails = false;
                var events: [12]Ev = undefined;
                var len: usize = 0;
                fn push(ev: Ev) void {
                    if (len < events.len) {
                        events[len] = ev;
                        len += 1;
                    }
                }
                fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                    push(.sync);
                    return if (sync_fails) cuda.abi.error_not_ready else 0;
                }
                fn ctxSync() callconv(.c) cuda.abi.Result {
                    push(.ctx_sync);
                    return if (ctx_fails) cuda.abi.error_not_ready else 0;
                }
                const Graphs = struct {
                    pub fn clear(_: *@This(), _: std.mem.Allocator) void {
                        push(.graphs);
                    }
                };
                const Round = struct {
                    pub fn clear(_: *@This()) void {
                        push(.round);
                    }
                };
                const LaneStub = struct {
                    pub fn deinit(_: *@This()) void {
                        push(.lane);
                    }
                };
                const DraftStub = struct {
                    pub fn deinit(_: *@This()) void {
                        push(.draft);
                    }
                };
                const SeqStub = struct {
                    pub fn deinit(_: *@This(), _: std.mem.Allocator) void {
                        push(.seq);
                    }
                };
            };
            const prev = cuda.copy_source.current();
            cuda.copy_source.setCurrent(@ptrFromInt(0x5111));
            defer cuda.copy_source.setCurrent(prev);
            var d: cuda.Driver = undefined;
            d.api.cuStreamSynchronize = Fake.streamSync;
            d.api.cuCtxSynchronize = Fake.ctxSync;
            const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x12) };
            var graphs: Fake.Graphs = .{};
            var round: Fake.Round = .{};
            var lane: Fake.LaneStub = .{};
            var draft: Fake.DraftStub = .{};
            var seq: Fake.SeqStub = .{};

            // Both syncs fail: neither graphs nor pending warm-up buffers are freed.
            Fake.sync_fails = true;
            Fake.ctx_fails = true;
            Fake.len = 0;
            const both = dflash2.Drafter.drainWarmCleanup(stream, &graphs, &round, std.testing.allocator, std.testing.allocator, &lane, &draft, &seq);
            try std.testing.expect(!both.drained);
            try std.testing.expectEqual(@as(?anyerror, error.NotReady), both.err);
            try std.testing.expectEqualSlices(Fake.Ev, &.{ .sync, .ctx_sync }, Fake.events[0..Fake.len]);

            // Context fallback succeeds: graphs clear before buffer teardown and stream error surfaces.
            Fake.ctx_fails = false;
            Fake.len = 0;
            const fallback = dflash2.Drafter.drainWarmCleanup(stream, &graphs, &round, std.testing.allocator, std.testing.allocator, &lane, &draft, &seq);
            try std.testing.expect(fallback.drained);
            try std.testing.expectEqual(@as(?anyerror, error.NotReady), fallback.err);
            try std.testing.expectEqualSlices(Fake.Ev, &.{ .sync, .ctx_sync, .graphs, .round, .lane, .draft, .seq }, Fake.events[0..Fake.len]);

            // Stream sync succeeds: cleans up directly without context sync and returns no error.
            Fake.sync_fails = false;
            Fake.len = 0;
            const ok = dflash2.Drafter.drainWarmCleanup(stream, &graphs, &round, std.testing.allocator, std.testing.allocator, &lane, &draft, &seq);
            try std.testing.expect(ok.drained and ok.err == null);
            try std.testing.expectEqualSlices(Fake.Ev, &.{ .sync, .graphs, .round, .lane, .draft, .seq }, Fake.events[0..Fake.len]);
        }

        test "Flash Next DFlash2 drainClearGraph drains before destroying a held block graph" {
            const Fake = struct {
                const Ev = enum { sync, ctx_sync, clear };
                var sync_fails = false;
                var ctx_fails = false;
                var events: [8]Ev = undefined;
                var len: usize = 0;
                fn push(ev: Ev) void {
                    if (len < events.len) {
                        events[len] = ev;
                        len += 1;
                    }
                }
                fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                    push(.sync);
                    return if (sync_fails) cuda.abi.error_not_ready else 0;
                }
                fn ctxSync() callconv(.c) cuda.abi.Result {
                    push(.ctx_sync);
                    return if (ctx_fails) cuda.abi.error_not_ready else 0;
                }
                const LaneStub = struct {
                    graph_exec: ?u64 = null,
                    pub fn clearGraph(l: *@This()) void {
                        push(.clear);
                        l.graph_exec = null;
                    }
                };
            };
            const prev = cuda.copy_source.current();
            cuda.copy_source.setCurrent(@ptrFromInt(0x5222));
            defer cuda.copy_source.setCurrent(prev);
            var d: cuda.Driver = undefined;
            d.api.cuStreamSynchronize = Fake.streamSync;
            d.api.cuCtxSynchronize = Fake.ctxSync;
            const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x13) };

            // Empty lane skips drain completely.
            var empty: Fake.LaneStub = .{};
            Fake.len = 0;
            try dflash2.Drafter.drainClearGraph(stream, &empty);
            try std.testing.expectEqual(@as(usize, 0), Fake.len);

            // Failed drain keeps the held graph intact.
            var held: Fake.LaneStub = .{ .graph_exec = 1 };
            Fake.sync_fails = true;
            Fake.ctx_fails = true;
            Fake.len = 0;
            try std.testing.expectError(error.NotReady, dflash2.Drafter.drainClearGraph(stream, &held));
            try std.testing.expectEqualSlices(Fake.Ev, &.{ .sync, .ctx_sync }, Fake.events[0..Fake.len]);
            try std.testing.expect(held.graph_exec != null);

            // Stream sync succeeds: drain runs before clearGraph.
            Fake.sync_fails = false;
            Fake.len = 0;
            try dflash2.Drafter.drainClearGraph(stream, &held);
            try std.testing.expectEqualSlices(Fake.Ev, &.{ .sync, .clear }, Fake.events[0..Fake.len]);
            try std.testing.expect(held.graph_exec == null);
        }

        test "Flash Next DFlash2 failed block uploads remain lane owned until drain succeeds" {
            const Fake = struct {
                const Ev = enum { upload, sync, ctx_sync, destroy };
                var mode: usize = 0;
                var events: [12]Ev = undefined;
                var len: usize = 0;
                var destroyed = false;
                fn log(ev: Ev) void {
                    events[len] = ev;
                    len += 1;
                }
                fn instantiate(out: *cuda.abi.GraphExec, _: cuda.abi.Graph, _: u64) callconv(.c) cuda.abi.Result {
                    out.* = @ptrFromInt(9);
                    return 0;
                }
                fn upload(_: cuda.abi.GraphExec, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                    log(.upload);
                    return cuda.abi.error_not_ready;
                }
                fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
                    log(.sync);
                    return if (mode == 0) 0 else cuda.abi.error_not_ready;
                }
                fn ctxSync() callconv(.c) cuda.abi.Result {
                    log(.ctx_sync);
                    return if (mode == 2) cuda.abi.error_not_ready else 0;
                }
                fn destroy(_: cuda.abi.GraphExec) callconv(.c) cuda.abi.Result {
                    std.debug.assert(!destroyed);
                    destroyed = true;
                    log(.destroy);
                    return 0;
                }
            };
            const prev = cuda.copy_source.current();
            cuda.copy_source.setCurrent(@ptrFromInt(0x5333));
            defer cuda.copy_source.setCurrent(prev);
            var driver: cuda.Driver = undefined;
            driver.api.cuGraphInstantiateWithFlags = Fake.instantiate;
            driver.api.cuGraphUpload = Fake.upload;
            driver.api.cuGraphExecDestroy = Fake.destroy;
            driver.api.cuStreamSynchronize = Fake.sync;
            driver.api.cuCtxSynchronize = Fake.ctxSync;
            const stream: cuda.Stream = .{ .d = &driver, .handle = @ptrFromInt(1) };
            const graph: cuda.graph.Graph = .{ .d = &driver, .handle = @ptrFromInt(2) };
            for (0..3) |mode| {
                Fake.mode = mode;
                Fake.len = 0;
                Fake.destroyed = false;
                var lane: dflash2.Lane = undefined;
                lane.graph_exec = null;
                lane.graph_chunks = 4;
                try std.testing.expectError(error.NotReady, dflash2.Drafter.uploadGraph(stream, &lane, graph, 5));
                try std.testing.expectEqual(@as(u32, 0), lane.graph_chunks);
                try std.testing.expectEqual(mode == 2, lane.graph_exec != null);
                const want: []const Fake.Ev = switch (mode) {
                    0 => &.{ .upload, .sync, .destroy },
                    1 => &.{ .upload, .sync, .ctx_sync, .destroy },
                    else => &.{ .upload, .sync, .ctx_sync },
                };
                try std.testing.expectEqualSlices(Fake.Ev, want, Fake.events[0..Fake.len]);
                if (mode == 2) {
                    try std.testing.expectError(error.NotReady, dflash2.Drafter.drainClearGraph(stream, &lane));
                    try std.testing.expect(lane.graph_exec != null and !Fake.destroyed);
                }
                Fake.mode = 0;
                try dflash2.Drafter.drainClearGraph(stream, &lane);
                try std.testing.expect(lane.graph_exec == null and Fake.destroyed);
            }
        }
    };
}
