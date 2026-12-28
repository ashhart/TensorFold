//! The shared lane core schedules native forwards; this adapter owns only stable stream slots and draw handles.
const std = @import("std");
const cfg = @import("config.zig");
const coupled = @import("metal_coupled_verify.zig");
pub fn Adapter(comptime E: type, comptime D: type, comptime L: type) type {
    const be = L.backend;
    const B = E.Storage;
    return struct {
        const Self = @This();
        pub const Stream = L.Stream;
        pub const Features = be.Features;
        pub const Snap = @import("snapshot.zig").Snapshot(B);
        pub const VisionHook = struct {
            ctx: *anyopaque,
            encode: *const fn (ctx: *anyopaque, s: *L.Stream, slot_idx: usize, from: usize) anyerror!E.State.Vision,
            release: *const fn (ctx: *anyopaque, slot_idx: usize) void,
        };
        /// The MTP head's rows in prompt states: a bound at `at`, a keep beside a saved state, a restore at acquire.
        pub const MtpHooks = struct {
            ptr: *anyopaque,
            bytes: *const fn (ptr: *anyopaque, at: u32) u64,
            capture: *const fn (ptr: *anyopaque, s: *L.Stream, slot: *E.Slot, snap: *Snap) anyerror!void,
            acquired: *const fn (ptr: *anyopaque, s: *L.Stream, slot: *E.Slot, snap: ?*Snap) void,
        };
        pub const Joint = struct {
            ptr: *anyopaque,
            info: L.readout.Info,
            /// A full-record producer may lend its final hidden rows until close.
            lends_rows: bool = false,
            open: *const fn (*anyopaque, *const L.readout.Spec, []const u32, ?E.State.Vision, *?*const E.Tensor) anyerror!*anyopaque,
            consume: *const fn (*anyopaque, *anyopaque, E.Tensor, usize, usize) anyerror!void,
            finish: *const fn (*anyopaque, *anyopaque, []u16) anyerror!void,
            close: *const fn (*anyopaque, *anyopaque) void,
            deinit: *const fn (*anyopaque) void,
        };
        pub const Lane = struct { decision: ?*anyopaque = null, borrowed_rows: ?*const E.Tensor = null, stream: ?*L.Stream = null, slot: ?*E.Slot = null, filled: usize = 0, handle: u64 = 0, value: ?u32 = null };
        joint: ?Joint = null,
        a: std.mem.Allocator,
        e: *E,
        d: *D,
        lanes: []Lane,
        next_handle: u64 = 1,
        key: [32]u8,
        aggregate_prefill: bool = false,
        aggregate_table: be.Backend.VTable = undefined,
        mtp: ?MtpHooks = null,
        tap_reach: usize = 0,
        tap_readout: bool = false,
        vision: ?VisionHook = null,
        pens: L.penalty_rows.Entries = .{},
        coupled_pens: coupled.StagedPenalties = .{},
        pub fn init(a: std.mem.Allocator, e: *E, d: *D) !Self {
            const aggregate = if (E.Gpu.kind == .cuda) try @import("sys").environment.read(bool, "TF_QWEN4_AGG_PREFILL", false) else false;
            const lanes = try a.alloc(Lane, e.o.streams);
            @memset(lanes, .{});
            const identity = if (@hasField(E, "expert_identity")) e.expert_identity else null;
            var h = modelKeyHash(e.config_text, identity);
            if (@hasDecl(E, "loopModeKey")) e.loopModeKey(&h);
            if (@hasField(E, "hc_cascade")) if (e.hc_cascade) |*rt| @import("hc_cascade_forward.zig").modeKey(rt, &h);
            return .{ .a = a, .e = e, .d = d, .lanes = lanes, .key = h.finalResult(), .aggregate_prefill = aggregate };
        }
        pub fn deinitDrained(l: *Self) void {
            l.coupled_pens.deinit(l.a);
            if (l.joint) |j| {
                for (l.lanes) |lane| if (lane.decision) |st| j.close(j.ptr, st);
                j.deinit(j.ptr);
            }
            l.pens.deinit(l.a);
            l.a.free(l.lanes);
            l.* = undefined;
        }
        fn coupledActive(l: *const Self) bool {
            return (comptime @hasField(D, "coupled_verify")) and l.d.coupled_verify;
        }
        pub fn facts(l: *const Self) L.Model {
            const shared = if (E.Gpu.kind == .cuda) @import("native_admission.zig").verifyRows(l.e.o) catch unreachable else l.e.plan.rows;
            return .{ .exact_width = @intCast(l.e.o.window), .hidden_rows = true, .batch_rows = @intCast(shared), .max_streams = @intCast(l.lanes.len), .streams_exact = l.lanes.len > 1, .copy_drafts = true };
        }
        pub fn backend(l: *Self) be.Backend {
            const plain: *const be.Backend.VTable = &.{ .prefill = prefill, .readout_finish = finishReadout, .prefill_step = step, .cancel_prefill = cancelPrefill, .first = first, .first_masked = firstMasked, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .release = release, .reports_fill = true, .prepare_features = prepareFeatures, .features = features };
            const agg = @import("aggregate_prefill.zig");
            if (!agg.enabled(l)) return .{ .ptr = l, .penalties = @hasDecl(D, "penalize"), .vtable = plain };
            l.aggregate_table = plain.*;
            l.aggregate_table.prefill_many = prefillMany;
            l.aggregate_table.prefill_many_features = prefillManyFeatures;
            l.aggregate_table.many_rows = agg.manyRows(l);
            l.aggregate_table.many_streams = agg.manyStreams(l);
            return .{ .ptr = l, .penalties = @hasDecl(D, "penalize"), .vtable = &l.aggregate_table };
        }
        /// The one tap a drafter may read: the final hyper-connection streams, past the last layer.
        pub fn finalTap(l: *const Self) u32 {
            return @intCast(l.e.c.layers);
        }
        /// The final tap, or a drafter's layers (each one's output, the mix entering the next); one set per engine.
        fn prepareFeatures(p: *anyopaque, taps: []const u32) !void {
            const l = self(p);
            if (@hasDecl(E, "keepFeatureSet") and l.tap_readout) return l.e.keepFeatureSet(taps, true);
            try l.e.keepFeatures(if (taps.len == 1 and taps[0] == l.finalTap()) &.{} else taps);
            if (l.aggregate_prefill) _ = l.backend();
        }
        pub fn kept(l: *const Self, taps: []const u32) bool {
            if (l.e.tap_count == 0) return taps.len == 1 and taps[0] == l.finalTap();
            return std.mem.eql(u32, taps, l.e.tapLayers());
        }
        /// Rows [start, start + count) must still be in the slot's ring; Qwen4's drafter reads them from the slot.
        fn features(p: *anyopaque, s: *L.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
            const l = self(p);
            if (!l.kept(taps)) return error.Qwen4FeatureTaps;
            if (count == 0) return error.Qwen4FeatureRows;
            const slot = (try l.find(s)).slot.?;
            _ = try l.e.featureRow(slot, @intCast(start));
            _ = try l.e.featureRow(slot, @intCast(start + count - 1));
            return .{ .buffer = 0, .rows = count, .row_bytes = @intCast(l.e.featureRowBytes()), .space = .device, .dtype = .bf16 };
        }
        fn self(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }
        pub fn find(l: *Self, s: *L.Stream) !*Lane {
            for (l.lanes) |*lane| if (lane.stream == s) return lane;
            return error.Qwen4ForeignStream;
        }
        pub fn last(l: *Self, lane: *Lane) E.Tensor {
            return .{ .buffer = lane.slot.?.last, .offset = 0, .rows = 1, .width = l.e.c.vocab, .kind = .bf16 };
        }
        pub fn acquire(l: *Self, s: *L.Stream) !*Lane {
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            if (s.prompt_len == 0 or s.prompt_len > l.e.o.capacity or s.max_new > l.e.o.capacity - s.prompt_len) return error.Qwen4Context;
            if ((s.images.len > 0 and l.vision == null) or s.embedding != null) return error.Qwen4TextOnly;
            if (s.logprobs != null or s.prompt_logprobs != null) return error.Qwen4LogprobsUnsupported;
            for (s.prompt()) |token| if (token >= l.e.c.vocab) return error.TokenOutOfRange;
            for (l.lanes) |*lane| if (lane.stream == null) {
                // A decision on lent rows runs no forward pass on its slot, so the lease need not zero its state.
                const lent = s.readout != null and l.joint != null and l.joint.?.lends_rows;
                if (comptime @hasField(B, "skip_zero")) l.e.backend.skip_zero = lent;
                const leased = l.e.lease();
                if (comptime @hasField(B, "skip_zero")) l.e.backend.skip_zero = false;
                const slot = try leased;
                const slot_idx = (@intFromPtr(slot) - @intFromPtr(l.e.slots.ptr)) / @sizeOf(E.Slot);
                lane.* = .{ .stream = s, .slot = slot };
                var restored: ?*Snap = null;
                if (s.readout == null) if (s.reuse.saved) |ptr| {
                    const snap: *Snap = @ptrCast(@alignCast(ptr));
                    restored = snap;
                    l.restore(lane, snap) catch |err| {
                        if (!l.e.healthy()) return err;
                        restored = null;
                        s.reuse_failed = true;
                        s.reuse_error = err;
                        try slot.state.reset();
                        slot.has_logits = false;
                    };
                };
                lane.filled = slot.state.pos;
                if (s.images.len > 0) {
                    const vh = l.vision.?;
                    slot.state.setVision(vh.encode(vh.ctx, s, slot_idx, lane.filled) catch |err| {
                        vh.release(vh.ctx, slot_idx);
                        lane.* = .{};
                        l.e.release(slot) catch {};
                        return err;
                    });
                }
                if (l.mtp) |m| m.acquired(m.ptr, s, slot, restored);
                if (@hasField(E, "hc_cascade")) if (l.e.hc_cascade) |*rt| {
                    slot.phase.initFromPrefix(s.prompt()[0..lane.filled], rt.think, l.e.c.eos[0..l.e.c.eos_count]);
                };
                s.cached = @intCast(lane.filled);
                s.fill_at.store(@intCast(lane.filled), .release);
                return lane;
            };
            return error.Qwen4NoStreamSlot;
        }
        pub fn restore(l: *Self, lane: *Lane, snap: *Snap) !void {
            const slot = lane.slot.?;
            const s = lane.stream.?;
            try snap.admitRestore(&slot.state, l.key);
            if ((snap.at == s.prompt_len and !snap.last_valid) or snap.at != s.reuse.at or snap.at > s.prompt_len or !std.mem.eql(u32, snap.tokens, s.prompt()[0..snap.at])) return error.Qwen4SnapshotPrefix;
            try l.e.gpu.begin();
            errdefer {
                l.e.fail();
                slot.state.poison();
                l.e.gpu.discard();
            }
            if (snap.last_valid) try snap.restoreWithLogits(&slot.state, l.key, l.last(lane)) else try snap.restore(&slot.state, l.key);
            try l.e.gpu.submit();
            slot.has_logits = snap.last_valid;
        }
        fn prefillMany(p: *anyopaque, streams: []const *L.Stream) !bool {
            return @import("aggregate_prefill.zig").run(self(p), streams);
        }
        fn prefillManyFeatures(p: *anyopaque, streams: []const *L.Stream, taps: []const u32, sink: be.FeatureSink) !bool {
            return @import("aggregate_prefill.zig").runFeatures(self(p), streams, taps, sink);
        }
        fn prefill(p: *anyopaque, s: *L.Stream) !void {
            while (!try step(p, s, 0)) {}
        }
        /// One prompt-pass chunk of the engine's own window. `_: u32` keeps that window's grid.
        fn step(p: *anyopaque, s: *L.Stream, _: u32) !bool {
            const l = self(p);
            const lane = if (l.find(s)) |existing| blk: {
                if (s.isCancelled()) {
                    if (s.readout == null) s.keepInterruptedPrefill(@intCast(existing.filled));
                    return error.Cancelled;
                }
                if (s.yields()) {
                    if (s.readout == null) s.keepInterruptedPrefill(@intCast(existing.filled));
                    return error.Yielded;
                }
                break :blk existing;
            } else |_| blk: {
                if (s.isCancelled()) return error.Cancelled;
                if (s.yields()) return error.Yielded;
                break :blk try l.acquire(s);
            };
            if (lane.filled == s.prompt_len) return true;
            const step_win = if (s.images.len > 0) @min(@as(usize, 256), @import("prompt_rows.zig").rows(l.e)) else @import("prompt_rows.zig").rows(l.e);
            var end = @min(s.prompt_len, lane.filled + step_win);
            for (s.chunks) |cut| if (cut > lane.filled) {
                end = @min(end, cut);
                break;
            };
            if (s.readout == null) for (s.reuse.marks) |cut| if (cut > lane.filled) {
                end = @min(end, cut);
                break;
            };
            if (s.readout) |spec| {
                const j = l.joint orelse return error.ReadoutsUnsupported;
                if (lane.decision == null) lane.decision = try j.open(j.ptr, spec, s.prompt(), lane.slot.?.state.visionValue(), &lane.borrowed_rows);
                // The complete record drives its own recurrence tiles independently of prefix-cache cuts.
                const clef = @import("metal_clef.zig");
                if (comptime clef.tiled and @hasDecl(E.Gpu, "has_clef") and E.Gpu.has_clef) {
                    if (l.e.o.prefill_window == clef.tile_rows and lane.borrowed_rows == null) {
                        try @import("metal_clef_record.zig").forward(l.e, &lane.slot.?.state, s, j, lane.decision.?);
                        lane.filled = s.prompt_len;
                        s.fill_at.store(@intCast(lane.filled), .release);
                        return true;
                    }
                }
            }
            const count = end - lane.filled;
            var decision_rows: ?E.Tensor = null;
            if (lane.borrowed_rows) |rows| {
                if (rows.rows != s.prompt_len) return error.InvalidDecisionRows;
                decision_rows = try rows.subRows(lane.filled, count);
            } else {
                var problem: cfg.Problem = .{};
                // Warm passes save target state and logits, but never draft from the hidden rows.
                const warm_mtp = l.mtp != null and s.max_new == 0;
                const skip_taps = warm_mtp or (l.e.features and l.e.tap_count > 0 and l.tap_reach > 0 and s.images.len == 0 and end <= (s.prompt_len - 1) -| l.tap_reach);
                const head_rows: @import("arena.zig").HeadRows = if (s.readout != null) .none else if ((E.Gpu.kind == .cuda or E.Gpu.kind == .metal) and l.e.trace == null) (if (end < s.prompt_len) .none else .last) else .all;
                const apply_bridges = if (@hasDecl(E, "loopPromptSplit")) !l.e.loopPromptSplit() else true;
                const capture = E.NoDraw{ .decision_rows = if (lane.decision != null) &decision_rows else null };
                if (@hasDecl(E, "forwardRowsPrefill")) {
                    try l.e.forwardRowsPrefill(&.{.{ .state = &lane.slot.?.state, .tokens = s.prompt()[lane.filled..end], .commit_mode = .full_or_zero }}, head_rows, apply_bridges, skip_taps, capture, &problem);
                } else try l.e.forwardRowsMode(&.{.{ .state = &lane.slot.?.state, .tokens = s.prompt()[lane.filled..end], .commit_mode = .full_or_zero }}, head_rows, apply_bridges, capture, &problem);
            }
            if (lane.decision) |st| {
                const j = l.joint.?;
                try j.consume(j.ptr, st, decision_rows orelse return error.MissingReadout, lane.filled, count);
            }
            if (lane.borrowed_rows == null) try l.e.keep(lane.slot.?, count);
            l.e.backend.drain() catch |err| {
                l.e.fail();
                return err;
            };
            if (comptime E.Gpu.kind == .metal) L.prefill_widths.completed(l.a, s, count);
            lane.filled = end;
            s.fill_at.store(@intCast(end), .release);
            if (s.readout == null) for (s.reuse.marks) |cut| if (cut == end) {
                if (s.reuse.hook) |hook| hook.at(hook.ptr, s, @intCast(end));
                break;
            };
            return end == s.prompt_len;
        }
        fn finishReadout(p: *anyopaque, s: *L.Stream, logits: []u16) !void {
            const l = self(p);
            const j = l.joint orelse return error.ReadoutsUnsupported;
            const lane = try l.find(s);
            if (lane.filled != s.prompt_len) return error.IncompleteReadout;
            try j.finish(j.ptr, lane.decision orelse return error.NotAReadout, logits);
        }
        fn cancelPrefill(p: *anyopaque, s: *L.Stream) !void {
            const l = self(p);
            const lane = try l.find(s);
            if (s.readout == null) s.keepInterruptedPrefill(@intCast(lane.filled));
        }
        fn allocateHandle(l: *Self, lane: *Lane) !u64 {
            if (l.next_handle == std.math.maxInt(u64)) return error.Qwen4DrawHandleExhausted;
            lane.handle = l.next_handle;
            l.next_handle += 1;
            lane.value = null;
            return lane.handle;
        }
        fn outputOffset(l: *Self, lane: *Lane) usize {
            return (l.d.rows + (@intFromPtr(lane) - @intFromPtr(l.lanes.ptr)) / @sizeOf(Lane)) * 4;
        }
        fn first(p: *anyopaque, s: *L.Stream, pos: u64) !u64 {
            return firstMasked(p, s, pos, &.{});
        }
        fn firstMasked(p: *anyopaque, s: *L.Stream, pos: u64, bits: []const u32) !u64 {
            const l = self(p);
            const lane = try l.find(s);
            const slot = lane.slot.?;
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            if (!slot.has_logits or slot.state.pos != s.prompt_len or pos != s.prompt_len) return error.Qwen4FirstPosition;
            try @import("draw_inputs.zig").check(l.e.c.vocab, &.{pos}, s.sampling, bits);
            const handle = try l.allocateHandle(lane);
            try l.e.gpu.begin();
            errdefer {
                l.e.fail();
                l.e.gpu.discard();
            }
            try l.e.scratch.rewind(0);
            const x = try l.e.scratch.take(1, l.e.c.vocab, .bf16);
            try l.e.backend.copy(x.buffer, x.offset, slot.last, 0, try x.bytes());
            try l.d.draw(x, l.outputOffset(lane), &.{pos}, s.sampling, bits);
            try l.e.gpu.submit();
            return handle;
        }
        fn isGreedy(sampling: ?L.Sampling) bool {
            return if (sampling) |s| s.temperature == 0 else true;
        }
        fn queue(p: *anyopaque, s: *L.Stream, feed: be.Feed, pos: u64) !u64 {
            const l = self(p);
            const lane = try l.find(s);
            const value = switch (feed) {
                .value => |v| v,
                .handle => |h| try read(p, h),
            };
            const tokens = [_]u32{value};
            var problem: cfg.Problem = .{};
            if (pos != lane.slot.?.state.pos + 1) return error.Qwen4DrawPosition;
            const handle = try l.allocateHandle(lane);
            const use_coupled = l.coupledActive();
            if (use_coupled) {
                l.coupled_pens.clear();
                try l.coupled_pens.stageOne(l.a, s, lane.slot.?.state.pos, value, 0);
            } else if (comptime @hasDecl(D, "penalize")) {
                l.pens.clear();
                try l.pens.stageOne(l.a, s, lane.slot.?.state.pos, value, 0);
            }
            const utq_scoped = E.Gpu.kind == .cuda and @hasDecl(E.Gpu, "setUtqVerify");
            if (utq_scoped) l.e.gpu.setUtqVerify(true);
            defer if (utq_scoped) l.e.gpu.setUtqVerify(false);
            if (comptime @hasField(D, "output")) {
                if (comptime E.Gpu.kind == .cuda and @hasDecl(E.Gpu, "has_decode_graph") and E.Gpu.has_decode_graph) {
                    if (!use_coupled and isGreedy(lane.stream.?.sampling) and l.pens.len() == 0) {
                        if (try @import("cuda_decode_graph.zig").runDecodeM1(l.e, lane.slot.?, value, @as(?B.Buffer, l.d.output), l.outputOffset(lane), E.NoDraw{}, &problem)) {
                            try l.e.keep(lane.slot.?, 1);
                            return handle;
                        }
                    }
                }
                const segs = [_]E.Segment{.{ .state = &lane.slot.?.state, .tokens = &tokens, .commit_mode = .full_or_zero }};
                if (!use_coupled and isGreedy(lane.stream.?.sampling) and l.pens.len() == 0 and @import("hc_cascade_forward.zig").allowFusedArgmax(l.e, &segs)) {
                    try @import("draw_inputs.zig").check(l.e.c.vocab, &.{pos}, lane.stream.?.sampling, &.{});
                    try l.e.forwardGreedy(&segs, l.d.output, l.outputOffset(lane), &problem);
                    try l.e.keep(lane.slot.?, 1);
                    return handle;
                }
            }
            const Draw = struct {
                l: *Self,
                lane: *Lane,
                position: u64,
                pub fn encode(c: @This(), _: *E.Gpu, x: E.Tensor, _: []const E.Segment) !void {
                    if (c.l.coupledActive()) {
                        if (comptime @hasDecl(D, "applyCoupledPenalties")) if (c.l.coupled_pens.len() > 0) try c.l.d.applyCoupledPenalties(x, c.l.coupled_pens.slice());
                    } else if (comptime @hasDecl(D, "penalize")) if (c.l.pens.len() > 0) try c.l.d.penalize(x, &c.l.pens);
                    try c.l.d.draw(x, c.l.outputOffset(c.lane), &.{c.position}, c.lane.stream.?.sampling, &.{});
                }
            };
            try l.e.forwardMode(&.{.{ .state = &lane.slot.?.state, .tokens = &tokens, .commit_mode = .full_or_zero }}, true, Draw{ .l = l, .lane = lane, .position = pos }, &problem);
            try l.e.keep(lane.slot.?, 1);
            return handle;
        }
        fn read(p: *anyopaque, h: u64) !u32 {
            const l = self(p);
            if (!l.e.healthy()) return error.Qwen4EngineFailed;
            for (l.lanes) |*lane| if (lane.stream != null and lane.handle == h and h != 0) {
                if (lane.value) |v| return v;
                var out: [1]u32 = undefined;
                l.d.read(l.outputOffset(lane), &out) catch |err| {
                    l.e.fail();
                    return err;
                };
                lane.value = out[0];
                return out[0];
            };
            return error.Qwen4StaleDrawHandle;
        }
        fn verify(p: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
            const l = self(p);
            if (windows.len == 0 or windows.len != out.len or windows.len > l.lanes.len) return error.Qwen4VerifyShape;
            var segments: [128]E.Segment = undefined;
            var tokens: [128]u32 = undefined;
            var count: usize = 0;
            for (windows, out, 0..) |w, result, i| {
                const lane = try l.find(w.stream);
                const n = w.rows();
                for (windows[0..i]) |prior| if (prior.stream == w.stream) return error.Qwen4DuplicateStream;
                const state = &lane.slot.?.state;
                if (state.phase != .ready and !state.isVerified()) return error.Qwen4StatePhase;
                if (n > state.layout.capacity - state.pos) return error.Qwen4StateCapacity;
                if (w.pending >= l.e.c.vocab) return error.TokenOutOfRange;
                for (w.tokens) |token| if (token >= l.e.c.vocab) return error.TokenOutOfRange;
                if (w.held != 0 or w.early) return error.Qwen4NoDraftHead;
                if (n > l.e.o.window or n > tokens.len - count or w.positions.len != n or result.sampled.len != n or result.drafts.len != w.tokens.len or result.rows.len != 0) return error.Qwen4VerifyShape;
                if (w.parents) |parents| {
                    if (parents.len != n) return error.Qwen4VerifyShape;
                    for (parents, 0..) |parent, r| if (parent != @as(i32, @intCast(r)) - 1) return error.Qwen4TreeUnsupported;
                }
                for (w.positions, 0..) |pos, r| if (pos != lane.slot.?.state.pos + r + 1) return error.Qwen4DrawPosition;
                try @import("draw_inputs.zig").check(l.e.c.vocab, w.positions, w.stream.sampling, w.masks);
                tokens[count] = w.pending;
                @memcpy(tokens[count + 1 ..][0..w.tokens.len], w.tokens);
                segments[i] = .{ .state = &lane.slot.?.state, .tokens = tokens[count..][0..n], .commit_mode = .arbitrary_prefix };
                count += n;
            }
            const utq_scoped = E.Gpu.kind == .cuda and @hasDecl(E.Gpu, "setUtqVerify");
            if (utq_scoped) l.e.gpu.setUtqVerify(true);
            defer if (utq_scoped) l.e.gpu.setUtqVerify(false);
            if (comptime @hasDecl(D, "drawCoupledVerify") and @hasDecl(D, "readVerifyResults") and @hasField(D, "coupled_verify")) {
                if (l.d.coupled_verify) {
                    l.coupled_pens.clear();
                    var row_params: [128]coupled.RowParams = undefined;
                    var win_desc: [128]coupled.VerifyWindow = undefined;
                    var all_drafts: [128]u32 = undefined;
                    var mask_slices: [128]D.MaskSlice = undefined;
                    var row_off: usize = 0;
                    var draft_off: usize = 0;
                    var mask_count: usize = 0;
                    for (windows, 0..) |w, wi| {
                        try l.coupled_pens.stageWindow(l.a, w, w.tokens, row_off);
                        for (w.positions, 0..) |pos, r| {
                            row_params[row_off + r] = coupled.RowParams.fromSampling(w.stream.sampling, 0, @intCast(pos));
                        }
                        if (w.tokens.len > 0) @memcpy(all_drafts[draft_off..][0..w.tokens.len], w.tokens);
                        win_desc[wi] = .{ .row_offset = @intCast(row_off), .draft_offset = @intCast(draft_off), .draft_count = @intCast(w.tokens.len) };
                        if (w.masks.len > 0) {
                            mask_slices[mask_count] = .{ .row_offset = row_off, .rows = w.rows(), .bits = w.masks };
                            mask_count += 1;
                        }
                        row_off += w.rows();
                        draft_off += w.tokens.len;
                    }
                    const CoupledDraw = struct {
                        l: *Self,
                        rows: []const coupled.RowParams,
                        wins: []const coupled.VerifyWindow,
                        drafts: []const u32,
                        masks: []const D.MaskSlice,
                        pub fn encode(c: @This(), _: *E.Gpu, x: E.Tensor, _: []const E.Segment) !void {
                            try c.l.d.drawCoupledVerify(x, c.rows, c.wins, c.drafts, c.l.coupled_pens.slice(), c.masks);
                        }
                    };
                    for (segments[0..windows.len]) |seg| if (seg.state.isVerified()) try l.e.keep((try l.e.slotOf(seg.state)), seg.state.rows);
                    var problem: cfg.Problem = .{};
                    try l.e.forwardMode(segments[0..windows.len], true, CoupledDraw{
                        .l = l,
                        .rows = row_params[0..row_off],
                        .wins = win_desc[0..windows.len],
                        .drafts = all_drafts[0..draft_off],
                        .masks = mask_slices[0..mask_count],
                    }, &problem);
                    var results: [128]coupled.VerifyResult = undefined;
                    l.d.readVerifyResults(results[0..windows.len]) catch |err| {
                        l.e.fail();
                        return err;
                    };
                    for (windows, out, results[0..windows.len]) |w, result, res| {
                        const commit = @min(@as(usize, res.committed_count), result.sampled.len);
                        @memcpy(result.sampled[0..commit], res.committed_tokens[0..commit]);
                        if (commit < result.sampled.len) @memset(result.sampled[commit..], 0);
                        @memcpy(result.drafts, w.tokens);
                    }
                    return;
                }
            }
            if (comptime @hasDecl(D, "penalize")) {
                l.pens.clear();
                var pen_off: usize = 0;
                for (windows) |w| {
                    try l.pens.stageWindow(l.a, w, w.tokens, pen_off);
                    pen_off += w.rows();
                }
            }
            const Draw = struct {
                l: *Self,
                windows: []const be.Window,
                pub fn encode(c: @This(), _: *E.Gpu, x: E.Tensor, _: []const E.Segment) !void {
                    if (comptime @hasDecl(D, "penalize")) if (c.l.pens.len() > 0) try c.l.d.penalize(x, &c.l.pens);
                    var off: usize = 0;
                    for (c.windows) |w| {
                        try c.l.d.draw(try x.subRows(off, w.rows()), off * 4, w.positions, w.stream.sampling, w.masks);
                        off += w.rows();
                    }
                }
            };
            // A lone fully accepted window needs no keep callback; settle it before reusing its saved row frames.
            for (segments[0..windows.len]) |seg| if (seg.state.isVerified()) try l.e.keep((try l.e.slotOf(seg.state)), seg.state.rows);
            var problem: cfg.Problem = .{};
            // Target verify only (fused greedy too); prefill or drafter passes can share these shapes.
            const scoped = E.Gpu.kind == .cuda and @hasDecl(E.Gpu, "setVerifyProjection");
            if (scoped) l.e.gpu.setVerifyProjection(count >= 2 and count <= 16);
            defer if (scoped) l.e.gpu.setVerifyProjection(false);
            var used_fused = false;
            if (comptime @hasField(D, "output")) {
                var all_greedy = @import("hc_cascade_forward.zig").allowFusedArgmax(l.e, segments[0..windows.len]) and l.pens.len() == 0;
                if (all_greedy) {
                    for (windows) |w| {
                        if (!isGreedy(w.stream.sampling) or w.masks.len != 0) {
                            all_greedy = false;
                            break;
                        }
                    }
                }
                if (all_greedy) {
                    try l.e.forwardGreedy(segments[0..windows.len], l.d.output, 0, &problem);
                    used_fused = true;
                }
            }
            if (!used_fused) try l.e.forwardMode(segments[0..windows.len], true, Draw{ .l = l, .windows = windows }, &problem);
            var sampled: [128]u32 = undefined;
            l.d.read(0, sampled[0..count]) catch |err| {
                l.e.fail();
                return err;
            };
            var off: usize = 0;
            for (windows, out) |w, result| {
                @memcpy(result.sampled, sampled[off..][0..w.rows()]);
                @memcpy(result.drafts, w.tokens);
                off += w.rows();
            }
        }
        fn keep(p: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
            const l = self(p);
            if (windows.len != paths.len) return error.Qwen4VerifyShape;
            for (windows, paths) |w, path| {
                if (path.len > w.rows()) return error.Qwen4KeepPath;
                for (path, 0..) |row, i| if (row != i) return error.Qwen4KeepPath;
                _ = try l.find(w.stream);
            }
            if (windows.len > 1) {
                try l.e.gpu.begin();
                errdefer l.e.gpu.discard();
                for (windows, paths) |w, path| try l.e.keep((try l.find(w.stream)).slot.?, path.len);
                try l.e.gpu.submit();
            } else {
                for (windows, paths) |w, path| try l.e.keep((try l.find(w.stream)).slot.?, path.len);
            }
        }
        fn draft(_: *anyopaque, requests: []const be.DraftRequest) !void {
            for (requests) |r| if (r.depth != 0 or r.lanes != null or r.early) return error.Qwen4NoDraftHead;
        }
        fn release(p: *anyopaque, s: *L.Stream) void {
            const l = self(p);
            const lane = l.find(s) catch return;
            const slot = lane.slot.?;
            const slot_idx = (@intFromPtr(slot) - @intFromPtr(l.e.slots.ptr)) / @sizeOf(E.Slot);
            if (lane.decision) |st| {
                const j = l.joint.?;
                j.close(j.ptr, st);
            }
            l.e.release(slot) catch {
                l.e.fail();
            };
            if (l.vision) |vh| vh.release(vh.ctx, slot_idx);
            lane.* = .{};
        }
    };
}

/// Legacy engines retain their previous key bytes; EXLR8 keys also bind the resolved selected units and indices.
pub fn modelKey(config: []const u8, units: ?[32]u8) [32]u8 {
    var h = modelKeyHash(config, units);
    return h.finalResult();
}
fn modelKeyHash(config: []const u8, units: ?[32]u8) std.crypto.hash.sha2.Sha256 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("qwen4-bf16-hf-v1\x00");
    h.update(config);
    if (units) |digest| {
        h.update("qwen4-exlr8\x00");
        h.update(&digest);
    }
    return h;
}
