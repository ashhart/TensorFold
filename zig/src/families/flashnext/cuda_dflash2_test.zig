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
                const Ev = enum { sync, ctx_sync, absorb, graphs, round, lane, draft, seq };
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
                const Absorb = struct {
                    pub fn clear(_: *@This(), _: std.mem.Allocator) void {
                        push(.absorb);
                    }
                };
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
            var absorb: Fake.Absorb = .{};
            var graphs: Fake.Graphs = .{};
            var round: Fake.Round = .{};
            var lane: Fake.LaneStub = .{};
            var draft: Fake.DraftStub = .{};
            var seq: Fake.SeqStub = .{};

            // Both syncs fail: neither graphs nor pending warm-up buffers are freed.
            Fake.sync_fails = true;
            Fake.ctx_fails = true;
            Fake.len = 0;
            const both = dflash2.Drafter.drainWarmCleanup(stream, &absorb, &graphs, &round, std.testing.allocator, std.testing.allocator, &lane, &draft, &seq);
            try std.testing.expect(!both.drained);
            try std.testing.expectEqual(@as(?anyerror, error.NotReady), both.err);
            try std.testing.expectEqualSlices(Fake.Ev, &.{ .sync, .ctx_sync }, Fake.events[0..Fake.len]);

            // Context fallback succeeds: graphs clear before buffer teardown and stream error surfaces.
            Fake.ctx_fails = false;
            Fake.len = 0;
            const fallback = dflash2.Drafter.drainWarmCleanup(stream, &absorb, &graphs, &round, std.testing.allocator, std.testing.allocator, &lane, &draft, &seq);
            try std.testing.expect(fallback.drained);
            try std.testing.expectEqual(@as(?anyerror, error.NotReady), fallback.err);
            try std.testing.expectEqualSlices(Fake.Ev, &.{ .sync, .ctx_sync, .absorb, .graphs, .round, .lane, .draft, .seq }, Fake.events[0..Fake.len]);

            // Stream sync succeeds: cleans up directly without context sync and returns no error.
            Fake.sync_fails = false;
            Fake.len = 0;
            const ok = dflash2.Drafter.drainWarmCleanup(stream, &absorb, &graphs, &round, std.testing.allocator, std.testing.allocator, &lane, &draft, &seq);
            try std.testing.expect(ok.drained and ok.err == null);
            try std.testing.expectEqualSlices(Fake.Ev, &.{ .sync, .absorb, .graphs, .round, .lane, .draft, .seq }, Fake.events[0..Fake.len]);
        }

        test "Flash Next DFlash2 GPU SampleParam, AbsorbRow/AbsorbKey ABI, and negative controls" {
            const ops = @import("cuda_dflash2_ops.zig");
            const lanes = @import("lanes");
            try std.testing.expectEqual(@as(usize, 24), @sizeOf(ops.SampleParam));
            try std.testing.expectEqual(@as(usize, 16), @sizeOf(ops.AbsorbRow));
            try std.testing.expectEqual(@as(usize, 80), @sizeOf(ops.AbsorbRings));

            // Greedy and temperature<=0 disable GPU Gumbel sampling (active == 0)
            const g0 = ops.sampleParam(null, 42);
            try std.testing.expectEqual(@as(u32, 0), g0.active);
            const g1 = ops.sampleParam(.{ .temperature = 0, .seed = 99 }, 42);
            try std.testing.expectEqual(@as(u32, 0), g1.active);

            // Sampled requests populate seed, position, and floored inv_temp matching draft_tree.drawn
            const s1 = ops.sampleParam(.{ .temperature = 0.8, .seed = 12345 }, 100);
            try std.testing.expectEqual(@as(u32, 1), s1.active);
            try std.testing.expectEqual(@as(u64, 12345), s1.seed);
            try std.testing.expectEqual(@as(u64, 100), s1.position);
            try std.testing.expectEqual(@as(f32, @floatCast(1.0 / 0.8)), s1.inv_temp);
            const s_tiny = ops.sampleParam(.{ .temperature = 1e-9, .seed = 7 }, 5);
            try std.testing.expectEqual(@as(u32, 1), s_tiny.active);
            try std.testing.expectEqual(@as(f32, @floatCast(1.0 / 1e-6)), s_tiny.inv_temp);

            // SplitMix64 uniform24 parity between flashnext_dflash2.cu formula and core/lanes/gpu_rule.uniform24
            const sm64 = struct {
                fn mix(x0: u64) u64 {
                    var x = x0;
                    x ^= x >> 30;
                    x *%= 0xBF58476D1CE4E5B9;
                    x ^= x >> 27;
                    x *%= 0x94D049BB133111EB;
                    return x ^ (x >> 31);
                }
                fn uniform24(seed: u64, pos: u32, id: u32) f32 {
                    const base = mix(mix(seed +% 0x9E3779B97F4A7C15) ^ (@as(u64, pos) *% 0xD1B54A32D192ED03));
                    const bits = mix(base ^ @as(u64, id));
                    const top: u32 = @intCast(bits >> 40);
                    return @min((@as(f32, @floatFromInt(top)) + 0.5) * (1.0 / 16777216.0), @as(f32, @bitCast(@as(u32, 0x3F7FFFFF))));
                }
            };
            for ([_]u64{ 0, 1, 0xDEADBEEF_CAFEBABE }) |seed| {
                for ([_]u32{ 0, 17, 4096 }) |pos| {
                    for ([_]u32{ 0, 42, 248319 }) |tok| {
                        const ref = @min(lanes.gpu_rule.uniform24(seed, pos, tok), @as(f32, @bitCast(@as(u32, 0x3F7FFFFF))));
                        try std.testing.expectEqual(ref, sm64.uniform24(seed, pos, tok));
                    }
                }
            }

            // AbsorbKey separates single-stream vs batched graphs and keeps moving=0 for batched
            const k_single: dflash2.AbsorbKey = .{ .rows = 8, .batch = false, .moving = 123 };
            const k_batch: dflash2.AbsorbKey = .{ .rows = 8, .batch = true };
            try std.testing.expect(!std.meta.eql(k_single, k_batch));
            try std.testing.expectEqual(@as(u64, 0), k_batch.moving);

            // Negative controls on absorbBatch / gatherTaps / ctxKvBatch bounds
            var df: dflash2.Drafter = undefined;
            var e: @import("cuda_prompt.zig").NS(S).Engine = undefined;
            var driver = fixtures.fakeDriver();
            const stream: cuda.Stream = .{ .d = &driver, .handle = null };
            const one_row = [_]ops.AbsorbRow{.{}};
            try std.testing.expectError(error.DFlash2Shape, df.absorbBatch(&e, stream, &one_row, &.{}));
            var too_many_rings: [ops.max_absorb_lanes + 1]ops.AbsorbRings = @splat(.{});
            try std.testing.expectError(error.DFlash2Shape, df.absorbBatch(&e, stream, &one_row, &too_many_rings));
            var fake_k: ops.Kernels = undefined;
            try std.testing.expectError(error.DFlash2Shape, ops.gatherTaps(&fake_k, stream, 0, 0, 0));
            try std.testing.expectError(error.DFlash2Shape, ops.gatherTaps(&fake_k, stream, 0, 257, 0));
            const c: cfg.Config = .{};
            try std.testing.expectError(error.DFlash2Shape, ops.ctxKvBatch(&fake_k, stream, 0, 0, 0, 0, 0, 0, 0, &c));
            try std.testing.expectError(error.DFlash2Shape, ops.ctxKvBatch(&fake_k, stream, 0, 0, 0, 0, 0, 4, cfg.layers_n, &c));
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

        test "Flash Next DFlash2 FP32 sampled walk matches lanes.draft_tree FP64 proposal reference near ties" {
            const ops = @import("cuda_dflash2_ops.zig");
            const lanes = @import("lanes");
            const dt = lanes.draft_tree;
            const topk = cfg.top_k;
            const slots = cfg.draft_rows;
            const cap_u: f32 = @bitCast(@as(u32, 0x3F7FFFFF));

            const fp32Chain = struct {
                fn run(ids_in: []const u32, logits_in: []const f32, sp: ops.SampleParam, out: []u32) void {
                    for (0..out.len) |r| {
                        var best: f32 = -std.math.inf(f32);
                        var pick: u32 = 0xffffffff;
                        for (0..topk) |j| {
                            const id = ids_in[r * topk + j];
                            var s = logits_in[r * topk + j];
                            if (sp.active != 0) {
                                const u = @min(lanes.gpu_rule.uniform24(sp.seed, @intCast(sp.position + r), id), cap_u);
                                const gumbel: f32 = 0.7 * (-@log(-@log(u)));
                                s = s * sp.inv_temp + gumbel;
                            }
                            if (std.math.isFinite(s) and s > best) {
                                best = s;
                                pick = id;
                            }
                        }
                        out[r] = pick;
                    }
                }
            }.run;

            var ids_buf: [slots * topk]u32 = undefined;
            var logits_buf: [slots * topk]f32 = undefined;
            var ref_chain: [slots]u32 = undefined;
            var gpu_chain: [slots]u32 = undefined;
            const empty_books = [_]u16{};

            // 1. Exact equal-score ties: both FP32 walk and FP64 draft_tree break ties to the earlier candidate index.
            {
                for (0..slots) |r| {
                    for (0..topk) |j| {
                        ids_buf[r * topk + j] = @intCast(100 + r * 20 + j);
                        logits_buf[r * topk + j] = -12.0;
                    }
                    // Same token id at j=0 and j=1 with equal logit gives identical uniform24 and identical score.
                    ids_buf[r * topk + 1] = ids_buf[r * topk + 0];
                    logits_buf[r * topk + 0] = 3.5;
                    logits_buf[r * topk + 1] = 3.5;
                }
                const sm: lanes.sampling.Sampling = .{ .temperature = 0.7, .seed = 77 };
                const cand: dt.Candidates = .{ .topk = topk, .rank = 0, .predecessor = &empty_books, .successor = &empty_books, .sampling = sm, .position = 41, .apart = .{ .ids = &ids_buf, .logits = &logits_buf, .projected = &.{} } };
                try dt.chain(cand, 2, &ref_chain);
                fp32Chain(&ids_buf, &logits_buf, ops.sampleParam(sm, 41), &gpu_chain);
                try std.testing.expectEqualSlices(u32, &ref_chain, &gpu_chain);
            }

            // 2. Margins >= 1e-5 match draft_tree.chain 100%; sub-ULP 1e-6 flips stay inside the FP32 band.
            var sub_ulp_flips: usize = 0;
            for ([_]f64{ 0.05, 0.7, 1.0, 2.0, 1e-6 }) |temp| {
                const eff_t = @max(temp, 1e-6);
                const deltas = if (temp == 1e-6) [_]f64{ 1e-3, 1e-4, 1e-5, 1e-6 } else [_]f64{ 1e-3, 1e-4, 1e-5, 1e-6 };
                for (deltas) |delta| {
                    for (0..24) |trial| {
                        const seed: u64 = 0xCAFE + trial * 31;
                        const pos: u64 = 17 + trial * 7;
                        for (0..slots) |r| {
                            for (0..topk) |j| {
                                ids_buf[r * topk + j] = @intCast(10 + r * 32 + j);
                                logits_buf[r * topk + j] = -15.0;
                            }
                            const id_a = ids_buf[r * topk + 0];
                            const id_b = ids_buf[r * topk + 1];
                            const u_a = @min(lanes.gpu_rule.uniform24(seed, @intCast(pos + r), id_a), cap_u);
                            const u_b = @min(lanes.gpu_rule.uniform24(seed, @intCast(pos + r), id_b), cap_u);
                            const g_a = dt.noise_weight * (-@log(-@log(@as(f64, u_a))));
                            const g_b = dt.noise_weight * (-@log(-@log(@as(f64, u_b))));
                            const logit_a: f32 = 2.5;
                            const logit_b: f32 = @floatCast(@as(f64, logit_a) + eff_t * (g_a - g_b - delta));
                            logits_buf[r * topk + 0] = logit_a;
                            logits_buf[r * topk + 1] = logit_b;
                        }
                        const sm: lanes.sampling.Sampling = .{ .temperature = temp, .seed = seed };
                        const cand: dt.Candidates = .{ .topk = topk, .rank = 0, .predecessor = &empty_books, .successor = &empty_books, .sampling = sm, .position = pos, .apart = .{ .ids = &ids_buf, .logits = &logits_buf, .projected = &.{} } };
                        try dt.chain(cand, 2, &ref_chain);
                        fp32Chain(&ids_buf, &logits_buf, ops.sampleParam(sm, pos), &gpu_chain);
                        if (delta >= 1e-5 and temp >= 0.05) {
                            try std.testing.expectEqualSlices(u32, &ref_chain, &gpu_chain);
                        } else {
                            for (0..slots) |r| {
                                if (gpu_chain[r] == ref_chain[r]) continue;
                                sub_ulp_flips += 1;
                                const id_a = ids_buf[r * topk + 0];
                                const id_b = ids_buf[r * topk + 1];
                                const u_a = @min(lanes.gpu_rule.uniform24(seed, @intCast(pos + r), id_a), cap_u);
                                const u_b = @min(lanes.gpu_rule.uniform24(seed, @intCast(pos + r), id_b), cap_u);
                                const sa = @as(f64, logits_buf[r * topk + 0]) / eff_t + dt.noise_weight * (-@log(-@log(@as(f64, u_a))));
                                const sb = @as(f64, logits_buf[r * topk + 1]) / eff_t + dt.noise_weight * (-@log(-@log(@as(f64, u_b))));
                                try std.testing.expect(@abs(sa - sb) / @max(@abs(sa), 1.0) <= 5e-7 or @abs(sa - sb) <= 5e-6);
                            }
                        }
                    }
                }
            }
            // Confirm sub-ULP regime was non-vacuously exercised at low temperature.
            try std.testing.expect(sub_ulp_flips > 0);
        }

        comptime {
            _ = @import("cuda_dflash2_absorb_graph_test.zig").NS(S);
        }
    };
}
