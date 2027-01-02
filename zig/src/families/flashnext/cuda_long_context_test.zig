//! Long windows with MTP drafts (#8067's 300k-340k geometry): graph keys, draft rooms and the load's reservations.
const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const std = @import("std");
        test {
            _ = @import("cuda_draft_entry_test.zig").NS(S);
        }
        const t = std.testing;
        const wg = @import("cuda_window_graph.zig").NS(S);
        const select = @import("cuda_qsa_select.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const sizes = @import("cuda_scratch_sizes.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const plan = @import("cuda_mtp_plan.zig");
        const draft = @import("cuda_lanes_draft.zig").NS(S);
        const mtp_ops = @import("cuda_mtp_ops.zig").NS(S);
        const snap = @import("cuda_snap.zig").NS(S);
        const Heads = @import("cuda_heads.zig").NS(S).Heads;
        const walk = @import("core").state_walk;

        /// The issue's server: a 340,000-token context (the shape's window at most), eight streams, every one drafting.
        const context: usize = @min(340_000, S.window - mtp.max_rows);
        const streams: usize = 8;
        /// Positions where a block of at most three rows takes the cluster select.
        const boundary: usize = select.cluster_blocks * S.index_ratio;

        /// The served window at the widest drafted buffer: the load's reservation and every stream's largest cap.
        fn window() usize {
            return @min(context + mtp.max_rows, S.window);
        }

        /// The key the select's form was missing from: chunks and score grid alone (the planted fault).
        fn legacy(g: wg.Geometry) [2]u32 {
            return .{ g.chunks, g.score_grid };
        }

        const Buf = struct { ptr: u64 };
        const Pg = @import("cuda_glue.zig").NS(S).Pg;

        /// The fields HeadKey and HeadManyKey read from a draft: its number, length, cap, caches and pages.
        const Draft = struct {
            gen: u64 = 7,
            len: usize = 0,
            cap: usize = 0,
            kc: Buf = .{ .ptr = 0x1000_0000 },
            vc: Buf = .{ .ptr = 0x1100_0000 },
            ikc: Buf = .{ .ptr = 0x1200_0000 },
            pooled: Buf = .{ .ptr = 0x1300_0000 },
            pg: Pg = .{},
            out: Buf = .{ .ptr = 0x2000_0000 },
            dlogits: Buf = .{ .ptr = 0x2100_0000 },
        };

        fn scratch() parts.Scratch {
            var s: parts.Scratch = undefined;
            s.h = 0x5000_0000;
            s.cap = parts.default_chunk;
            return s;
        }

        fn headKey(len: usize, rows: usize) wg.HeadKey {
            const d: Draft = .{ .len = len, .cap = window() };
            const s = scratch();
            return .init(&d, rows, true, true, 0x3000_0000, &s, 0x6000_0000);
        }

        test "Flash Next long context: a graph key never holds both select kernels at the cluster boundary" {
            try t.expectEqual(@as(usize, 131072), boundary);
            // every length around the boundary and across the issue's 300k-340k prompts, each drafted window's rows
            var ends: usize = boundary - 64;
            while (ends < window()) : (ends += if (ends < boundary + 64) 1 else 4093) {
                for (1..select.cluster_rows + 2) |m| {
                    const a = wg.Geometry.at(ends, window());
                    const b = wg.Geometry.at(ends + 1, window());
                    if (std.meta.eql(a, b)) try t.expectEqual(select.clustered(m, ends), select.clustered(m, ends + 1));
                }
            }
            // planted fault: without the form, 131,071 and 131,072 share a key yet launch different kernels
            const before = wg.Geometry.at(boundary - 1, window());
            const at = wg.Geometry.at(boundary, window());
            try t.expectEqual(legacy(before), legacy(at));
            try t.expect(select.clustered(1, boundary) and !select.clustered(1, boundary - 1));
            try t.expect(!std.meta.eql(before, at));
            try t.expectEqual(@as(u32, 0), before.long);
            try t.expectEqual(@as(u32, 1), at.long);
        }

        test "Flash Next long context: a drafted head row past 131,072 positions takes its own graph slot" {
            // one drafted row a step, as draftMany's chain runs it, on each side of the boundary and deep in the window
            const below = headKey(boundary - 2, 1);
            const above = headKey(boundary - 1, 1);
            try t.expect(!std.meta.eql(wg.slotOf(below), wg.slotOf(above)));
            // a key moves in place only where the kernels stay the same
            try t.expectEqual(wg.slotOf(above), wg.slotOf(headKey(context - 40_000, 1)));
            try t.expect(!std.meta.eql(above, headKey(context - 40_000, 1)));
            try t.expectEqual(wg.slotOf(headKey(context - 1_000, 3)), wg.slotOf(headKey(context - 40_000, 3)));
        }

        test "Flash Next long context: a drafting stream's room is exact below its cap and never wraps at it" {
            const cap = window();
            for ([_]usize{ 0, 1, 133_999, context - 40_001, context - 40_000, context - 1, cap - 2 }) |fed| {
                try t.expectEqual(cap - fed - 1, draft.roomAfter(cap, fed));
            }
            for ([_]usize{ cap - 1, cap, cap + 1, std.math.maxInt(usize) }) |fed| try t.expectEqual(@as(usize, 0), draft.roomAfter(cap, fed));
            // planted fault: the unchecked `cap - fed - 1` of a full cache wraps to a depth past any cache
            const wrapped = @subWithOverflow(cap - cap, @as(usize, 1));
            try t.expectEqual(@as(u1, 1), wrapped[1]);
            try t.expect(wrapped[0] > cap);
        }

        test "Flash Next long context: eight drafting streams batch their heads; past the lanes each drafts alone" {
            try t.expect(draft.batchable(streams));
            try t.expect(draft.batchable(mtp_ops.max_lanes));
            try t.expect(!draft.batchable(0) and !draft.batchable(1));
            try t.expect(!draft.batchable(mtp_ops.max_lanes + 1));
            // planted fault: a seventeenth eligible stream would index past the 16 lane slots
            var batched_lanes: usize = 0;
            for (0..mtp_ops.max_lanes + 1) |_| batched_lanes += 1;
            try t.expect(batched_lanes > mtp_ops.max_lanes and !draft.batchable(batched_lanes));
        }

        test "Flash Next long context: every pass of eight 300k-340k drafting streams fits the load's block scores" {
            const chunk = parts.default_chunk;
            const reserved = sizes.scoreBytes(window(), @min(context, chunk));
            const pl = plan.plan(chunk, streams * mtp.max_rows);
            for ([_]usize{ 134_000, context - 89_000, context - 40_000, context - 1 }) |prompt| for ([_]usize{ 1, 64, context - prompt }) |reply| {
                // a stream's cap as the lanes open it (prompt and reply within the context) and one drafted window
                if (prompt + reply > context) continue;
                const cap = @min(prompt + reply + mtp.max_rows, S.window);
                try t.expect(cap <= window());
                for ([_]usize{ chunk, parts.att_rows, plan.piece_rows, pl.score_rows, streams * mtp.max_rows, 1 }) |rows| {
                    try t.expect(sizes.scoreBytes(cap, rows) <= reserved);
                }
                // the kernels' 32-bit arguments: the stride, positions and a block's last score element
                const nb = sizes.scoreStride(cap);
                try t.expect(nb <= std.math.maxInt(c_int) and cap <= std.math.maxInt(c_int));
                try t.expect((parts.att_rows - 1) * nb + (cap + S.index_ratio - 1) / S.index_ratio - 1 < reserved / 4);
            };
            // planted fault: scores reserved for a shorter window than served fall short of its longest cap
            const short = sizes.scoreBytes(window() - 4096, chunk);
            try t.expect(sizes.scoreBytes(window(), parts.att_rows) > short);
        }

        test "Flash Next long context: a 300k prompt's kept state with the head walks past 4 GiB on 64-bit offsets" {
            const at: usize = context - 40_000;
            const total = snap.bytes(at, true, .full);
            try t.expect(total > std.math.maxInt(u32));
            // the attention caches' pieces at 300k rows as the walk lays them out, back to back
            const per = [_]usize{ at * Heads.full.kvRow(), at * Heads.full.kvRow(), at * S.index_dim * 2 };
            var ps: [(S.attn_n + 1) * per.len]walk.Device.Part = undefined;
            for (&ps, 0..) |*p, i| p.* = .{ .live = 0x7000_0000_0000 + i * (1 << 30), .len = per[i % per.len] };
            const Last = struct {
                end: *u64,
                fn run(l: @This(), _: u64, kept: u64, n: usize) anyerror!void {
                    l.end.* = kept + n;
                }
            };
            var end: u64 = 0;
            const base: u64 = 0x10_0000_0000;
            try walk.Device.each(&ps, &.{}, .{ .base = base }, Last{ .end = &end }, Last.run);
            try t.expectEqual(base + walk.Device.total(&ps), end);
            // planted fault: the same sum in 32 bits lands gigabytes short, inside another buffer
            const wrapped: u32 = @truncate(walk.Device.total(&ps));
            try t.expect(@as(u64, wrapped) != walk.Device.total(&ps));
        }

        test "Flash Next long context: paged and contiguous drafts never share a head graph slot or replay stale buffers" {
            const s = scratch();
            const len = context - 40_000;
            const cap = window();
            var own: Draft = .{ .gen = 11, .len = len, .cap = cap };
            var paged = own;
            paged.pg = .{ .pt = 0x7000_0000, .ps = 4096, .ptok = 256 };
            const own_k = wg.HeadKey.init(&own, 3, true, true, 0x3000_0000, &s, 0x6000_0000);
            const paged_k = wg.HeadKey.init(&paged, 3, true, true, 0x3000_0000, &s, 0x6000_0000);
            try t.expect(!std.meta.eql(wg.slotOf(own_k), wg.slotOf(paged_k)));
            var moved = own;
            moved.vc.ptr += 0x100;
            const moved_vc = wg.HeadKey.init(&moved, 3, true, true, 0x3000_0000, &s, 0x6000_0000);
            try t.expect(!std.meta.eql(own_k, moved_vc));
            try t.expectEqual(wg.slotOf(own_k), wg.slotOf(moved_vc));
            moved = own;
            moved.ikc.ptr += 0x100;
            try t.expect(!std.meta.eql(own_k, wg.HeadKey.init(&moved, 3, true, true, 0x3000_0000, &s, 0x6000_0000)));
            moved = own;
            moved.pooled.ptr += 0x100;
            try t.expect(!std.meta.eql(own_k, wg.HeadKey.init(&moved, 3, true, true, 0x3000_0000, &s, 0x6000_0000)));
            var moved_pg = paged;
            moved_pg.pg.pt += 0x100;
            const pg_k2 = wg.HeadKey.init(&moved_pg, 3, true, true, 0x3000_0000, &s, 0x6000_0000);
            try t.expect(!std.meta.eql(paged_k, pg_k2));
            try t.expectEqual(wg.slotOf(paged_k), wg.slotOf(pg_k2));

            inline for (.{ "ps", "ptok" }) |field| {
                moved_pg = paged;
                @field(moved_pg.pg, field) += 1;
                const changed = wg.HeadKey.init(&moved_pg, 3, true, true, 0x3000_0000, &s, 0x6000_0000);
                try t.expect(!std.meta.eql(paged_k, changed));
                try t.expectEqual(wg.slotOf(paged_k), wg.slotOf(changed));
            }

            // eight-stream mixed batch: contiguous vs paged lanes and attn-lanes toggle take distinct slots
            var pool_ds: [streams]Draft = undefined;
            var ptrs_all: [streams]*const Draft = undefined;
            var ptrs_mix: [streams]*const Draft = undefined;
            var nexts: [streams][]const u32 = undefined;
            var inputs: [streams]u64 = undefined;
            const one = [_]u32{42};
            for (0..streams) |i| {
                pool_ds[i] = .{
                    .gen = 20 + i,
                    .len = len + i * 17,
                    .cap = cap,
                    .kc = .{ .ptr = 0x1000_0000 + i * 0x1000 },
                    .vc = .{ .ptr = 0x1100_0000 + i * 0x1000 },
                    .ikc = .{ .ptr = 0x1200_0000 + i * 0x1000 },
                    .pooled = .{ .ptr = 0x1300_0000 + i * 0x1000 },
                    .pg = .{ .pt = 0x7000_0000 + i * 0x1000, .ps = 4096, .ptok = 256 },
                };
                ptrs_all[i] = &pool_ds[i];
                ptrs_mix[i] = if (i == 0) &own else &pool_ds[i];
                nexts[i] = &one;
                inputs[i] = 0x3000_0000 + i * 0x1000;
            }
            const all_k = wg.HeadManyKey.initWithAttn(&ptrs_all, &nexts, &inputs, streams, true, &s, 0x6000_0000, false);
            const mix_k = wg.HeadManyKey.initWithAttn(&ptrs_mix, &nexts, &inputs, streams, true, &s, 0x6000_0000, false);
            const lanes_k = wg.HeadManyKey.initWithAttn(&ptrs_all, &nexts, &inputs, streams, true, &s, 0x6000_0000, true);
            try t.expect(!std.meta.eql(wg.slotOf(all_k), wg.slotOf(mix_k)));
            try t.expect(!std.meta.eql(wg.slotOf(all_k), wg.slotOf(lanes_k)));
            for (0..streams) |lane| {
                const original = pool_ds[lane];
                inline for (.{ "kc", "vc", "ikc", "pooled" }) |field| {
                    @field(pool_ds[lane], field).ptr += 0x100;
                    const changed = wg.HeadManyKey.initWithAttn(&ptrs_all, &nexts, &inputs, streams, true, &s, 0x6000_0000, false);
                    try t.expect(!std.meta.eql(all_k, changed));
                    try t.expectEqual(wg.slotOf(all_k), wg.slotOf(changed));
                    pool_ds[lane] = original;
                }
                inline for (.{ "pt", "ps", "ptok" }) |field| {
                    @field(pool_ds[lane].pg, field) += 1;
                    const changed = wg.HeadManyKey.initWithAttn(&ptrs_all, &nexts, &inputs, streams, true, &s, 0x6000_0000, false);
                    try t.expect(!std.meta.eql(all_k, changed));
                    try t.expectEqual(wg.slotOf(all_k), wg.slotOf(changed));
                    pool_ds[lane] = original;
                }
            }
        }

        test "Flash Next long context: captured graphs skip 8-CTA cluster select at 300k-340k while eager keeps it" {
            const cuda = @import("cuda");
            const abi = cuda.abi;
            const Params = ?[*]?*anyopaque;
            const Hook = struct {
                var capturing: bool = false;
                var status_calls: usize = 0;
                var plain_launches: usize = 0;
                var cluster_launches: usize = 0;
                fn status(_: abi.Stream, out: *abi.CaptureStatus) callconv(.c) abi.Result {
                    status_calls += 1;
                    out.* = if (capturing) .active else .none;
                    return 0;
                }
                fn launchPlain(_: abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: abi.Stream, _: Params, _: Params) callconv(.c) abi.Result {
                    plain_launches += 1;
                    return 0;
                }
                fn launchEx(cfg: *const abi.LaunchConfig, _: abi.Function, _: Params, _: Params) callconv(.c) abi.Result {
                    std.debug.assert(cfg.num_attrs > 0);
                    cluster_launches += 1;
                    return 0;
                }
            };
            var d: cuda.Driver = undefined;
            d.func_name = null;
            d.api.cuStreamIsCapturing = Hook.status;
            d.api.cuLaunchKernel = Hook.launchPlain;
            d.api.cuLaunchKernelEx = Hook.launchEx;
            const st: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x101) };
            const Self = struct {
                stream: cuda.Stream,
                seq: struct { scores: u64 = 0x1000 } = .{},
                k: struct {
                    pdl: bool = false,
                    select: cuda.Function,
                    select_cl: ?cuda.Function,
                },
            };
            const self: Self = .{
                .stream = st,
                .k = .{
                    .select = .{ .d = &d, .handle = @ptrFromInt(0x201) },
                    .select_cl = .{ .d = &d, .handle = @ptrFromInt(0x202) },
                },
            };
            const nb = parts.scoreStride(window());
            Hook.status_calls = 0;
            Hook.plain_launches = 0;
            Hook.cluster_launches = 0;

            // Ineligible calls (select_cl == null, short context, or >3 rows) never query cuStreamIsCapturing.
            var min_d: cuda.Driver = undefined;
            min_d.func_name = null;
            min_d.api.cuLaunchKernel = Hook.launchPlain;
            const no_cluster: Self = .{
                .stream = .{ .d = &min_d, .handle = null },
                .k = .{ .select = .{ .d = &min_d, .handle = @ptrFromInt(0x203) }, .select_cl = null },
            };
            try select.run(&no_cluster, 1, context, 0x2000, 0x3000, 0x4000, 0x5000, nb);
            try select.run(&self, 1, 4096, 0x2000, 0x3000, 0x4000, 0x5000, nb);
            try select.run(&self, 4, 300_000, 0x2000, 0x3000, 0x4000, 0x5000, nb);
            try t.expectEqual([3]usize{ 0, 3, 0 }, [3]usize{ Hook.status_calls, Hook.plain_launches, Hook.cluster_launches });

            // Eager calls past 131,072 (including 300k and 340k) keep the bit-exact 8-CTA cluster select.
            Hook.capturing = false;
            try t.expect(select.useCluster(3, 300_000, false));
            try t.expect(select.useCluster(1, context, false));
            try select.run(&self, 3, 300_000, 0x2000, 0x3000, 0x4000, 0x5000, nb);
            try select.run(&self, 1, context, 0x2000, 0x3000, 0x4000, 0x5000, nb);
            try t.expectEqual([3]usize{ 2, 3, 2 }, [3]usize{ Hook.status_calls, Hook.plain_launches, Hook.cluster_launches });

            // Inside graph capture, 300k/340k fall back to the bit-exact 1-CTA select with zero cluster nodes.
            Hook.capturing = true;
            try t.expect(!select.useCluster(3, 300_000, true));
            try t.expect(!select.useCluster(1, context, true));
            try select.run(&self, 3, 300_000, 0x2000, 0x3000, 0x4000, 0x5000, nb);
            try select.run(&self, 1, context, 0x2000, 0x3000, 0x4000, 0x5000, nb);
            try t.expectEqual([3]usize{ 4, 5, 2 }, [3]usize{ Hook.status_calls, Hook.plain_launches, Hook.cluster_launches });
        }

        test "Flash Next long context: shared side-stream fork stays off during graph capture" {
            const cuda = @import("cuda");
            const abi = cuda.abi;
            const side_mod = @import("cuda_batch_side.zig").NS(S);
            const Hook = struct {
                var capturing: bool = false;
                var status_calls: usize = 0;
                var event_records: usize = 0;
                var stream_waits: usize = 0;
                fn status(_: abi.Stream, out: *abi.CaptureStatus) callconv(.c) abi.Result {
                    status_calls += 1;
                    out.* = if (capturing) .active else .none;
                    return 0;
                }
                fn record(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
                    event_records += 1;
                    return 0;
                }
                fn waitEv(_: abi.Stream, _: abi.Event, _: c_uint) callconv(.c) abi.Result {
                    stream_waits += 1;
                    return 0;
                }
            };
            var d: cuda.Driver = undefined;
            d.api.cuStreamIsCapturing = Hook.status;
            d.api.cuEventRecord = Hook.record;
            d.api.cuStreamWaitEvent = Hook.waitEv;
            const st: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x101) };
            const x: side_mod.Side = .{
                .stream = .{ .d = &d, .handle = @ptrFromInt(0x102) },
                .fork = .{ .d = &d, .handle = @ptrFromInt(0x103) },
                .join = .{ .d = &d, .handle = @ptrFromInt(0x104) },
            };
            const FakeGlue = struct {
                pub fn sharedSwiGLU(_: @This(), _: cuda.Stream, _: u64, _: u64, _: u64, _: usize, _: usize) !void {}
                pub fn sharedScatter(_: @This(), _: cuda.Stream, _: u64, _: u64, _: usize, _: usize, _: usize) !void {}
            };
            const FakeK = struct {
                native_lane: cuda.qmmf.Lane = undefined,
                pub fn nativeMatmul(_: @This(), _: cuda.Stream, _: u64, _: usize, _: usize, _: cuda.qmmf.Weight, _: u64, _: u64, _: anytype) !void {}
                pub fn projectionMatmul(_: @This(), _: cuda.Stream, _: u64, _: usize, _: usize, _: anytype, _: u64, _: u64, _: anytype) !void {}
            };
            const FakeProj = struct { native: ?cuda.qmmf.Weight = null, affine8: ?struct { n: usize } = null };
            const Pass = struct {
                stream: cuda.Stream,
                tri: struct { own: ?FakeGlue = .{} } = .{},
                k: FakeK = .{},
                s: struct {
                    side: ?side_mod.Side,
                    mixed: u64 = 0,
                    shared_gate: u64 = 0,
                    shared_up: u64 = 0,
                    native_part: u64 = 0,
                    shared_act: u64 = 0,
                    shared_out: u64 = 0,
                    y: u64 = 0,
                    slots: usize = 1,
                },
            };
            const Native = struct {
                rank: usize = 0,
                world: usize = 1,
                shared_width: usize = 640,
                shared: [3]FakeProj = .{ .{}, .{}, .{} },
            };
            try t.expect(side_mod.canFork(true, 0, 1, false));
            try t.expect(!side_mod.canFork(true, 0, 1, true));
            try t.expect(!side_mod.canFork(false, 0, 1, false));
            try t.expect(!side_mod.canFork(true, 0, 2, false));
            Hook.capturing = true;
            Hook.status_calls = 0;
            Hook.event_records = 0;
            Hook.stream_waits = 0;
            try t.expectEqual(@as(?side_mod.Side, null), try side_mod.fork(Pass{ .stream = st, .s = .{ .side = x } }, Native{ .world = 2 }, 8));
            try t.expectEqual(@as(usize, 0), Hook.status_calls);
            const got = try side_mod.fork(Pass{ .stream = st, .s = .{ .side = x } }, Native{}, 8);
            try t.expectEqual(@as(?side_mod.Side, null), got);
            try t.expectEqual([3]usize{ 1, 0, 0 }, [3]usize{ Hook.status_calls, Hook.event_records, Hook.stream_waits });
            Hook.capturing = false;
            const eager = try side_mod.fork(Pass{ .stream = st, .s = .{ .side = x } }, Native{}, 8);
            try t.expect(eager != null);
            try t.expectEqual([3]usize{ 2, 2, 1 }, [3]usize{ Hook.status_calls, Hook.event_records, Hook.stream_waits });
        }

        test "Flash Next long context: 300k prompt-only MTP prefill pieces stay eager without head graph churn" {
            const pieces = @import("cuda_mtp_pieces.zig").NS(S);
            try t.expect(!pieces.graphedPiece(false, false, false, true, false));
            try t.expect(!pieces.graphedPiece(true, false, false, true, false));
            try t.expect(pieces.graphedPiece(false, true, false, true, false));
            try t.expect(!pieces.graphedPiece(false, true, true, true, false));
            try t.expect(!pieces.graphedPiece(false, true, false, false, false));
            try t.expect(!pieces.graphedPiece(false, true, false, true, true));

            const cuda = @import("cuda");
            const Engine = struct { gpa: std.mem.Allocator, stream: *const cuda.Stream, graphs: wg.Graphs = .{} };
            const ScratchWrap = struct { s: *const parts.Scratch, reuse: ?@import("cuda_qsa_reuse.zig").Call = null };
            const PrefillDraft = struct {
                gen: u64 = 7,
                len: usize = 0,
                cap: usize = 0,
                media: ?*const anyopaque = null,
                kc: Buf = .{ .ptr = 0x1000_0000 },
                vc: Buf = .{ .ptr = 0x1100_0000 },
                ikc: Buf = .{ .ptr = 0x1200_0000 },
                pooled: Buf = .{ .ptr = 0x1300_0000 },
                pg: Pg = .{},
                out: Buf = .{ .ptr = 0x2000_0000 },
                dlogits: Buf = .{ .ptr = 0x2100_0000 },
            };
            const Piece = struct {
                o: struct { e: *Engine },
                p: *const ScratchWrap,
                d: *const PrefillDraft,
                m: usize = 256,
                last: bool = false,
                score: bool = false,
                kv_only: bool = false,
                input: u64 = 0x3000_0000,
                runs: *usize,
                pub fn run(r: @This()) !void {
                    r.runs.* += 1;
                }
            };
            var dr: cuda.Driver = undefined;
            const st: cuda.Stream = .{ .d = &dr, .handle = @ptrFromInt(0x1) };
            var eng: Engine = .{ .gpa = t.allocator, .stream = &st };
            defer eng.graphs.clear(t.allocator);
            const s = scratch();
            const pw: ScratchWrap = .{ .s = &s };
            var mtp_d: PrefillDraft = .{ .len = 300_000, .cap = window() };
            var runs: usize = 0;
            // Twelve 256-row prefill pieces (3,072-token chunk at 300k) run eagerly with zero graph captures.
            for (0..12) |i| {
                const one: Piece = .{
                    .o = .{ .e = &eng },
                    .p = &pw,
                    .d = &mtp_d,
                    .last = i == 11,
                    .score = false,
                    .kv_only = false,
                    .input = 0x3000_0000 + i * 256 * S.wide * 2,
                    .runs = &runs,
                };
                try pieces.runPiece(one, 0x6000_0000);
                mtp_d.len += 256;
            }
            try t.expectEqual(@as(usize, 12), runs);
            try t.expect(!eng.graphs.head.hasHeld());
            try t.expectEqual(@as(u64, 0), eng.graphs.head.calls);
        }
    };
}
