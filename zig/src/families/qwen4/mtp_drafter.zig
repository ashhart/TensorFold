//! Qwen4's MTP head as a lane-core Drafter. It only proposes: the target verifies every draft at full precision.
const std = @import("std");
const cfg = @import("config.zig");
const graph = @import("graph.zig");
const hybrid = @import("hybrid_graph");
const host = @import("mtp_host.zig");
const mtp_hyb = @import("mtp_hybrid.zig");
pub fn Drafter(comptime E: type, comptime A: type, comptime L: type) type {
    const dr = L.drafter;
    const G = E.Gpu;
    const B = E.Storage;
    const Model = @import("model.zig").Model(B);
    const Placed = @import("device_weights.zig").Placed(B);
    const State = @import("state.zig").State(B);
    const Ops = @import("gpu_ops.zig").Ops(G);
    const Scratch = @import("arena.zig").Arena(B);
    const admission = @import("native_admission.zig");
    const GpuMoe = mtp_hyb.GpuMoe(G);
    const T = Ops.Tensor;
    return struct {
        const Self = @This();
        /// The head's cache of one indexed layer, its last row's output (the next draft's input), rows it skipped.
        const Lane = struct { state: State, last: B.Buffer, absorbed: bool = false, held: [max_depth]u32 = undefined, count: u32 = 0, shift: u64 = 0, pend: Pending = .{} };
        /// Prompt rows from `at` not yet passed through the head, with the tokens that follow them.
        const Pending = struct { at: u64 = 0, rows: usize = 0, follow: []u32 = &.{} };
        pub const max_depth = 15;
        /// The default's prompt pass: rows of the target's ring a head pass reads at once (the attention calls' limit).
        pub const prompt_rows = 128;
        pub const HeadTopkEncode = *const fn (ctx: *anyopaque, mixed: T, kk: u32) anyerror!void;
        pub const HeadTopkRead = *const fn (ctx: *anyopaque, n_rows: usize, kk: u32, ids: []u32, vals: []f32) anyerror!void;
        a: std.mem.Allocator,
        e: *E,
        adapter: *A,
        c: cfg.Config, // the target's geometry as a one-layer indexed graph
        weights: Placed,
        head: Model.Mtp,
        view: Model,
        layers: [1]Model.Layer,
        lanes: []Lane,
        depth: u32,
        /// --mtp-drafts not given: drafts only in rounds of one live stream, and no pass over rows no draft follows.
        lone_only: bool = false,
        /// The longest head pass over prompt rows (a window: one per prompt step), with its own scratch past a window.
        absorb_rows: usize,
        scratch: ?Scratch = null,
        gpu_moe: ?GpuMoe = null,
        in_frame: mtp_hyb.InFrame(B, E.Slot, Lane) = .{},
        prompt_passes: u64 = 0, // head passes over prompt rows
        prompt_skips: u64 = 0, // of those, passes no draft reads the last row of: no routed MLP, no host read
        /// Tests only: every pass finishes its last row and copies ring rows one at a time, as #6409 did.
        prompt_readout: bool = false,
        tap: [1]u32,
        problem: cfg.Problem = .{},
        /// Loads the head beside an opened engine; `why` names the reason a checkpoint cannot draft.
        pub fn load(a: std.mem.Allocator, e: *E, adapter: *A, depth: u32, absorb_rows: usize, budget: u64, why: *cfg.Problem) !*Self {
            if (@import("mtp_config.zig").refusal(&e.c)) |reason| return why.reject(reason);
            if (depth == 0 or depth > max_depth) return why.reject("MTP draft depth");
            try @import("weights.zig").admitMtp(a, &e.c, e.reader.header, why);
            const d = try a.create(Self);
            errdefer a.destroy(d);
            const rows = @max(e.o.window, @min(absorb_rows, prompt_rows, e.o.capacity));
            if (rows > e.o.window and e.features) return error.Qwen4FeatureRows; // the ring is sized before it is kept
            d.* = .{ .a = a, .e = e, .adapter = adapter, .c = e.c, .weights = undefined, .head = undefined, .view = undefined, .layers = undefined, .lanes = &.{}, .depth = depth, .absorb_rows = rows, .tap = .{adapter.finalTap()} };
            d.c.layers = 1;
            d.c.kinds[0] = .indexed_attention;
            d.c.ple[0] = false;
            d.c.ple_count = 0;
            const weight_bytes = try Placed.measurePart(a, &e.reader, &e.c, .mtp, why);
            if (weight_bytes > budget) return error.Qwen4PathDoesNotFit;
            d.weights = try Placed.openPart(a, e.backend, &e.reader, &e.c, .mtp, weight_bytes, why);
            errdefer d.weights.deinitDrained();
            d.head = try Model.mtp(a, &d.weights, why);
            errdefer d.head.deinit();
            d.layers = .{d.head.layer};
            d.view = .{ .storage = undefined, .weights = &d.weights, .c = &d.c, .layers = &d.layers, .readout = d.head.readout, .head = e.model.head, .embedding = e.model.embedding };
            const lanes = try a.alloc(Lane, e.slots.len);
            errdefer a.free(lanes);
            var made: usize = 0;
            errdefer for (lanes[0..made]) |*l| d.dropLane(l);
            var state_budget = budget - weight_bytes;
            if (rows > e.o.window) {
                const bytes = try d.scratchBytes(rows, why);
                if (bytes > state_budget) return error.Qwen4PathDoesNotFit;
                d.scratch = try Scratch.open(e.backend, bytes, bytes);
                state_budget -= bytes;
            }
            errdefer if (d.scratch) |x| e.backend.release(x.buffer);
            for (lanes) |*l| {
                var state = try State.open(a, e.backend, &d.c, e.o.capacity, rows, state_budget);
                errdefer state.deinitDrained();
                const follow = try a.alloc(u32, if (rows > e.o.window) rows else 0);
                errdefer a.free(follow);
                l.* = .{ .state = state, .last = try e.backend.allocate(e.c.wide() * 2), .pend = .{ .follow = follow } };
                made += 1;
            }
            d.lanes = lanes;
            d.gpu_moe = GpuMoe.init(a, e.backend, d.head.experts);
            e.absorb_rows = rows;
            adapter.mtp_attached = true;
            return d;
        }
        fn dropLane(d: *Self, l: *Lane) void {
            d.e.backend.release(l.last);
            d.a.free(l.pend.follow);
            l.state.deinitDrained();
        }
        /// One head pass of `rows` rows and a readout row, the engine's own rule for a layer's temporaries.
        fn scratchBytes(d: *Self, rows: usize, why: *cfg.Problem) !usize {
            const g = try admission.check(&d.e.c, G.kind, why);
            const shape: admission.ScratchShape = .{ .rows = rows, .call_rows = rows, .logit_rows = 1, .streams = 1, .capacity = d.e.o.capacity };
            const bytes = try admission.scratchBytes(&d.e.c, g, G.kind, shape);
            if (!@hasDecl(B, "scratchAlignment")) return bytes;
            const pad = try std.math.mul(usize, (try d.e.backend.scratchAlignment()) - 16, 128 + 1); // as Vulkan's plan
            return std.math.add(usize, bytes, pad);
        }
        pub fn arena(d: *Self) *Scratch {
            return if (d.scratch) |*x| x else &d.e.scratch;
        }
        /// The owner drains the engine's device work before this frees the head's buffers.
        pub fn deinitDrained(d: *Self) void {
            d.adapter.mtp_attached = false;
            d.in_frame.deinit(d.e.backend);
            if (d.gpu_moe) |*gm| gm.deinit(d.a, d.e.backend);
            if (d.scratch) |x| d.e.backend.release(x.buffer);
            for (d.lanes) |*l| d.dropLane(l);
            d.a.free(d.lanes);
            d.head.deinit();
            d.weights.deinitDrained();
            d.a.destroy(d);
        }
        pub fn drafter(d: *Self) dr.Drafter {
            return .{ .kind = "Qwen4 MTP head", .ptr = d, .vtable = &vtable };
        }
        const vtable: dr.Drafter.VTable = .{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .held = held, .release = release };
        fn self(p: *anyopaque) *Self {
            return @ptrCast(@alignCast(p));
        }
        fn taps(p: *anyopaque) []const u32 {
            return &self(p).tap;
        }
        fn facts(p: *anyopaque) dr.Facts {
            const d = self(p);
            return .{ .depth = d.depth, .step_ms = 2, .stream_bytes = d.lanes[0].state.bytes + d.e.c.wide() * 2, .shared_heads = !d.lone_only };
        }
        const LaneRef = struct { lane: *Lane, slot: *E.Slot };
        fn laneOf(d: *Self, s: *L.Stream) !LaneRef {
            const slot = (try d.adapter.find(s)).slot orelse return error.Qwen4ForeignStream;
            const i = (@intFromPtr(slot) - @intFromPtr(d.e.slots.ptr)) / @sizeOf(E.Slot);
            return .{ .lane = &d.lanes[i], .slot = slot };
        }
        fn open(p: *anyopaque, s: *L.Stream) !void {
            const d = self(p);
            const x = try d.laneOf(s);
            try x.lane.state.reset();
            x.lane.absorbed = false;
            x.lane.count = 0;
            x.lane.shift = 0;
            x.lane.pend.rows = 0;
        }
        fn release(_: *anyopaque, _: *L.Stream) void {}
        fn absorb(p: *anyopaque, items: []const dr.Absorb) !void {
            const d = self(p);
            for (items) |item| {
                if (!item.stream.drafts) continue;
                if (item.rows != null) return error.Qwen4TreeUnsupported;
                const x = try d.laneOf(item.stream);
                const n: usize = item.features.rows;
                if (n == 0 or item.follow.len < n) return error.Qwen4FeatureRows;
                if (item.start < x.lane.shift) return error.Qwen4DraftRowGap;
                // A prompt step's rows wait for absorb_rows of them, or the prompt's last, then go in one pass.
                const pend = &x.lane.pend;
                const batched = d.absorb_rows > d.e.o.window and item.prompt and item.propose and n <= d.e.o.window;
                if (pend.rows > 0 and (!batched or item.start != pend.at + pend.rows or pend.rows + n > d.absorb_rows)) try d.flush(x.lane, x.slot, item.stream.prompt_len);
                if (batched) {
                    if (pend.rows == 0) pend.at = item.start;
                    @memcpy(pend.follow[pend.rows..][0..n], item.follow[0..n]);
                    pend.rows += n;
                    if (pend.rows == d.absorb_rows or item.start + n + 1 >= item.stream.prompt_len) try d.flush(x.lane, x.slot, item.stream.prompt_len);
                    continue;
                }
                if (d.lone_only and !item.propose) {
                    // No draft follows (a shared round): the cache keeps its rows before these and leaves these out.
                    const kept: usize = @min(@as(usize, @intCast(item.start - x.lane.shift)), x.lane.state.pos);
                    try x.lane.state.rewind(kept);
                    x.lane.shift = item.start + n - kept;
                    x.lane.absorbed = false;
                    x.lane.count = 0;
                    continue;
                }
                // Long rows go in window-sized passes (prompt rows: absorb_rows), each reading the slot's ring.
                const most = if (item.prompt and item.propose) d.absorb_rows else d.e.o.window;
                var at: usize = 0;
                while (at < n) {
                    const take = @min(n - at, most);
                    if (item.prompt) d.prompt_passes += 1;
                    const finish = !item.prompt or d.finishes(item.start + at + take, item.stream.prompt_len);
                    try d.pass(x.lane, .{ .ring = .{ .slot = x.slot, .start = @intCast(item.start + at) } }, item.follow[at..][0..take], @intCast(item.start + at - x.lane.shift), finish);
                    at += take;
                }
            }
        }
        /// A pass ending before row prompt_len - 1 is never read: the first draft absorbs that row in a later pass.
        fn finishes(d: *const Self, end: u64, prompt_len: u64) bool {
            return d.prompt_readout or end >= prompt_len;
        }
        /// The lane's pending prompt rows in one head pass (the ring holds them and at most one step after).
        fn flush(d: *Self, lane: *Lane, slot: *E.Slot, prompt_len: ?u64) !void {
            const n = lane.pend.rows;
            lane.pend.rows = 0;
            d.prompt_passes += 1;
            const finish = if (prompt_len) |len| d.finishes(lane.pend.at + n, len) else true;
            try d.pass(lane, .{ .ring = .{ .slot = slot, .start = @intCast(lane.pend.at) } }, lane.pend.follow[0..n], @intCast(lane.pend.at - lane.shift), finish);
        }
        fn hold(p: *anyopaque, items: []const dr.Hold) !void {
            const d = self(p);
            for (items) |item| {
                const x = try d.laneOf(item.stream);
                if (x.lane.pend.rows > 0) try d.flush(x.lane, x.slot, null);
                if (!x.lane.absorbed) return error.Qwen4NoDraftRow;
                const depth = @min(item.depth, max_depth);
                for (0..depth) |j| {
                    x.lane.held[j] = try d.readout(x.lane);
                    if (j + 1 < depth) try d.pass(x.lane, .last, x.lane.held[j .. j + 1], x.lane.state.pos, true);
                }
                x.lane.count = depth;
            }
        }
        fn held(p: *anyopaque, streams: []const *L.Stream, out: []const []u32) !void {
            const d = self(p);
            for (streams, out) |s, o| {
                const x = try d.laneOf(s);
                if (o.len > x.lane.count) return error.Qwen4FewerDrafts;
                @memcpy(o, x.lane.held[0..o.len]);
            }
        }
        pub const Source = union(enum) {
            ring: struct { slot: *E.Slot, start: usize },
            ring_rows: struct { slot: *E.Slot, start: usize, rows: []const u32 },
            last,
        };
        pub fn makeRingSource(_: *const Self, slot: *E.Slot, start: usize) Source {
            return .{ .ring = .{ .slot = slot, .start = start } };
        }
        pub fn findLane(d: *Self, s: *L.Stream) !LaneRef {
            return d.laneOf(s);
        }
        pub fn flushLane(d: *Self, lane: *Lane, slot: *E.Slot) !void {
            return d.flush(lane, slot, null);
        }
        pub fn runPass(d: *Self, lane: *Lane, src: Source, tokens: []const u32, start: usize, finish: bool) !void {
            return d.pass(lane, src, tokens, start, finish);
        }
        pub fn ops(d: *Self) Ops {
            return .{ .gpu = &d.e.gpu, .model = &d.view, .scratch = d.arena(), .host = d.a, .problem = &d.problem };
        }
        fn read(d: *Self, t: T, out: []u16) !void {
            try d.e.backend.read(t.buffer, t.offset, std.mem.sliceAsBytes(out));
        }
        /// The greedy draft after the lane's last row: the head's readout mixer and the target's lm_head.
        fn readout(d: *Self, lane: *Lane) !u32 {
            const c = &d.c;
            try d.e.gpu.begin();
            errdefer d.e.gpu.discard();
            try d.arena().rewind(0);
            var o = d.ops();
            const h = try d.arena().take(1, c.wide(), .bf16);
            try d.e.backend.copy(h.buffer, h.offset, lane.last, 0, c.wide() * 2);
            const normed = try o.hcNorm(0, .readout, h, c.hidden, c.eps);
            const low = try o.hcActivate(try o.hcProject(0, .readout, hybrid.Projection.down, normed), c.streams);
            const mixed = try o.hcMix(try o.hcProject(0, .readout, hybrid.Projection.up, low), normed, c.streams);
            const logits = try o.project(d.view.head, mixed);
            try d.e.gpu.submit();
            const row = try d.a.alloc(u16, c.vocab);
            defer d.a.free(row);
            try d.read(logits, row);
            return host.argmax(row);
        }
        pub fn encodeInFramePass(d: *Self, lane: *Lane, src: Source, xe: T, ones: T, tokens: []const u32) !void {
            const c = &d.c;
            const n = tokens.len;
            try d.arena().rewind(0);
            var o = d.ops();
            const sc = d.arena();
            const embedded = try o.project(d.head.fc_embedding, xe);
            const width = c.wide() * 2;
            const hidden = try sc.take(n, c.wide(), .bf16);
            try d.copySourceRows(lane, src, hidden, n, width);
            const sums = try sc.take(n, c.wide() / 256, .f32);
            const normed = try sc.take(n, c.wide(), .bf16);
            try d.e.gpu.hcNorm(d.head.hidden_norm, hidden, sums, normed, c.eps);
            const streams = try o.project(d.head.fc_hidden, .{ .buffer = normed.buffer, .offset = normed.offset, .rows = n * c.streams, .width = c.hidden, .kind = .bf16 });
            const input: T = .{ .buffer = streams.buffer, .offset = streams.offset, .rows = n, .width = c.wide(), .kind = .bf16 };
            try d.e.gpu.writeback(input, embedded, ones, input);
            var m: Head = .{ .o = &o, .d = d, .input = input, .finish = true };
            var ls: [1]graph.Layer = undefined;
            const geometry = try graph.geometry(c, try graph.layers(c, &ls));
            _ = try graph.forward(&m, geometry, &lane.state, tokens);
            const h = o.hidden orelse return error.Qwen4ResidualMissing;
            try d.e.backend.copy(lane.last, 0, h.buffer, h.offset + (n - 1) * width, width);
        }
        fn copySourceRows(d: *Self, lane: *Lane, src: Source, hidden: T, n: usize, width: usize) !void {
            switch (src) {
                .last => try d.e.backend.copy(hidden.buffer, hidden.offset, lane.last, 0, width),
                .ring => |r| {
                    const ring_buf = r.slot.final_rows orelse r.slot.rows.?;
                    if (d.prompt_readout) {
                        for (0..n) |i| {
                            const at = try d.e.featureRow(r.slot, r.start + i);
                            try d.e.backend.copy(hidden.buffer, hidden.offset + i * width, ring_buf, at * width, width);
                        }
                    } else {
                        const at = try d.e.featureRow(r.slot, r.start);
                        _ = try d.e.featureRow(r.slot, r.start + n - 1);
                        const first = @min(n, d.e.featureRows() - at);
                        try d.e.backend.copy(hidden.buffer, hidden.offset, ring_buf, at * width, first * width);
                        if (n > first) try d.e.backend.copy(hidden.buffer, hidden.offset + first * width, ring_buf, 0, (n - first) * width);
                    }
                },
                .ring_rows => |r| {
                    const ring_buf = r.slot.final_rows orelse r.slot.rows.?;
                    for (0..n) |i| {
                        const at = try d.e.featureRow(r.slot, r.start + r.rows[i]);
                        try d.e.backend.copy(hidden.buffer, hidden.offset + i * width, ring_buf, at * width, width);
                    }
                },
            }
        }
        /// The head's layer over `tokens` at cache rows [start, start + n); `finish`: its last row goes to `lane.last`.
        fn pass(d: *Self, lane: *Lane, src: Source, tokens: []const u32, start: usize, finish: bool) !void {
            const c = &d.c;
            const n = tokens.len;
            if (start > lane.state.pos) return error.Qwen4DraftRowGap;
            try lane.state.rewind(start);
            try lane.state.begin(n);
            try d.e.gpu.begin();
            errdefer {
                d.e.gpu.discard();
                lane.state.poison();
                lane.absorbed = false;
            }
            try d.arena().rewind(0);
            var o = d.ops();
            const sc = d.arena();
            // The embedding input: the target's row for each token, normed on the host, then fc_embedding.
            const rows = try d.a.alloc(u16, n * c.hidden);
            defer d.a.free(rows);
            const raw = try d.a.alloc(u16, c.hidden);
            defer d.a.free(raw);
            for (tokens, 0..) |token, r| {
                try d.e.model.weights.lookup(d.e.model.embedding, token, raw, &d.problem);
                host.norm(raw, d.head.embedding_norm, c.eps, rows[r * c.hidden ..][0..c.hidden]);
            }
            const xe = try sc.take(n, c.hidden, .bf16);
            try d.e.backend.write(xe.buffer, xe.offset, std.mem.sliceAsBytes(rows));
            const embedded = try o.project(d.head.fc_embedding, xe);
            // The hidden input: the target's final streams (or the head's last row), one norm, fc_hidden per stream.
            const width = c.wide() * 2;
            const hidden = try sc.take(n, c.wide(), .bf16);
            try d.copySourceRows(lane, src, hidden, n, width);
            const sums = try sc.take(n, c.wide() / 256, .f32);
            const normed = try sc.take(n, c.wide(), .bf16);
            try d.e.gpu.hcNorm(d.head.hidden_norm, hidden, sums, normed, c.eps);
            const streams = try o.project(d.head.fc_hidden, .{ .buffer = normed.buffer, .offset = normed.offset, .rows = n * c.streams, .width = c.hidden, .kind = .bf16 });
            const input: T = .{ .buffer = streams.buffer, .offset = streams.offset, .rows = n, .width = c.wide(), .kind = .bf16 };
            const ones = try sc.take(n, c.streams, .bf16);
            const unit = try d.a.alloc(u16, n * c.streams);
            defer d.a.free(unit);
            @memset(unit, host.bf16(1));
            try d.e.backend.write(ones.buffer, ones.offset, std.mem.sliceAsBytes(unit));
            // Each stream adds the one embedded row: x[s] + bf16(e * 1).
            try d.e.gpu.writeback(input, embedded, ones, input);
            var m: Head = .{ .o = &o, .d = d, .input = input, .finish = finish };
            var ls: [1]graph.Layer = undefined;
            const geometry = try graph.geometry(c, try graph.layers(c, &ls));
            _ = try graph.forward(&m, geometry, &lane.state, tokens);
            const h = o.hidden orelse return error.Qwen4ResidualMissing;
            if (finish) try d.e.backend.copy(lane.last, 0, h.buffer, h.offset + (n - 1) * width, width);
            try d.e.gpu.submit();
            try lane.state.keep(n);
            lane.absorbed = finish; // a hold drafts only from a finished row
            if (!finish) d.prompt_skips += 1;
        }
        pub fn hybridOpen(d: *Self, s: *L.Stream) !void {
            return open(d, s);
        }
        pub fn hybridRelease(d: *Self, s: *L.Stream) void {
            release(d, s);
        }
        pub fn hybridAbsorb(d: *Self, item: dr.Absorb) !void {
            return mtp_hyb.hybridAbsorb(d, item);
        }
        pub fn hybridArmStep1(d: *Self, s: *L.Stream, logical_start: u64, ring_base: u64, rows_opt: ?[]const u32, follow: []const u32) !bool {
            return mtp_hyb.armStep1(d, s, logical_start, ring_base, rows_opt, follow);
        }
        pub fn hybridEncodeStep1InFrame(d: *Self, dst_buf: B.Buffer, dst_off: usize) !void {
            return mtp_hyb.encodeStep1InFrame(d, dst_buf, dst_off);
        }
        pub fn hybridCommitStep1InFrame(d: *Self) !void {
            return mtp_hyb.commitStep1InFrame(d);
        }
        pub fn hybridAbortStep1InFrame(d: *Self) void {
            mtp_hyb.abortStep1InFrame(d);
        }
        pub fn hybridStep1Topk(d: *Self, s: *L.Stream, logical_start: u64, ring_base: u64, rows_opt: ?[]const u32, follow: []const u32, head_enc: HeadTopkEncode, head_read: HeadTopkRead, head_ctx: *anyopaque, kk: u32, out_ids: []u32, out_vals: []f32) !bool {
            return mtp_hyb.step1Topk(d, s, logical_start, ring_base, rows_opt, follow, head_enc, head_read, head_ctx, kk, out_ids, out_vals);
        }
        pub fn hybridReadoutTopk(d: *Self, s: *L.Stream, head_enc: HeadTopkEncode, head_read: HeadTopkRead, head_ctx: *anyopaque, kk: u32, out_ids: []u32, out_vals: []f32) !bool {
            return mtp_hyb.readoutTopk(d, s, head_enc, head_read, head_ctx, kk, out_ids, out_vals);
        }
        /// The routed MLP of the head's last row: GPU-resident on Metal BF16, host fallback elsewhere.
        fn experts(d: *Self, o: *Ops, x: T) !T {
            if (d.gpu_moe) |*gm| if (try gm.encode(d, o, x)) |y| return y;
            const c = &d.c;
            const l = d.head.layer;
            const y = try d.arena().take(x.rows, c.hidden, .bf16);
            try d.e.backend.zero(y.buffer, y.offset, try y.bytes());
            const last = try x.row(x.rows - 1);
            const logits = try o.project(l.router.?, last);
            const gate = try o.project(l.shared_router.?, last);
            const dense = l.dense.?;
            const shared = try o.project(dense.down, try o.swiglu(try o.project(dense.gate, last), try o.project(dense.up, last)));
            try d.e.gpu.submit();
            const scores = try d.a.alloc(u16, c.experts);
            defer d.a.free(scores);
            try d.read(logits, scores);
            var g: [1]u16 = undefined;
            try d.read(gate, &g);
            const picks = try d.a.alloc(usize, c.top_k);
            defer d.a.free(picks);
            const weights = try d.a.alloc(f32, c.top_k);
            defer d.a.free(weights);
            host.route(scores, picks, weights);
            try d.e.gpu.begin();
            const outs = try d.a.alloc(T, c.top_k);
            defer d.a.free(outs);
            for (picks, outs) |e, *out| {
                const w = d.head.experts[e];
                out.* = try o.project(w.down, try o.swiglu(try o.project(w.gate, last), try o.project(w.up, last)));
            }
            try d.e.gpu.submit();
            const values = try d.a.alloc(u16, (c.top_k + 2) * c.hidden);
            defer d.a.free(values);
            const views = try d.a.alloc([]const u16, c.top_k);
            defer d.a.free(views);
            for (outs, views, 0..) |out, *v, i| {
                const row = values[i * c.hidden ..][0..c.hidden];
                try d.read(out, row);
                v.* = row;
            }
            const base = values[c.top_k * c.hidden ..][0..c.hidden];
            try d.read(shared, base);
            const result = values[(c.top_k + 1) * c.hidden ..][0..c.hidden];
            host.combine(views, weights, base, g[0], result);
            try d.e.gpu.begin();
            try d.e.backend.write(y.buffer, y.offset + (x.rows - 1) * c.hidden * 2, std.mem.sliceAsBytes(result));
            return y;
        }
        /// The shared layer graph over the head: its input replaces the embedding, and its readout waits for a hold.
        const Head = struct {
            pub const Tensor = Ops.Tensor;
            o: *Ops,
            d: *Self,
            input: Ops.Tensor,
            finish: bool,
            pub fn embed(m: *Head, _: []const u32, _: usize, _: usize) !Ops.Tensor {
                m.o.hidden = m.input;
                m.o.layer_mark = m.o.scratch.used;
                return m.input;
            }
            pub fn hcNorm(m: *Head, layer: usize, b: hybrid.Boundary, h: Ops.Tensor, hidden: usize, eps: f32) !Ops.Tensor {
                return m.o.hcNorm(layer, b, h, hidden, eps);
            }
            pub fn hcProject(m: *Head, layer: usize, b: hybrid.Boundary, p: hybrid.Projection, x: Ops.Tensor) !Ops.Tensor {
                return m.o.hcProject(layer, b, p, x);
            }
            pub fn hcActivate(m: *Head, x: Ops.Tensor, streams: usize) !Ops.Tensor {
                return m.o.hcActivate(x, streams);
            }
            pub fn hcInjection(m: *Head, x: Ops.Tensor, streams: usize) !Ops.Tensor {
                return m.o.hcInjection(x, streams);
            }
            pub fn hcMix(m: *Head, up: Ops.Tensor, normed: Ops.Tensor, streams: usize) !Ops.Tensor {
                return m.o.hcMix(up, normed, streams);
            }
            pub fn hyper(m: *Head, layer: usize, b: hybrid.Boundary, h: Ops.Tensor, inject: bool) !?struct { mixed: Ops.Tensor, injection: ?Ops.Tensor } {
                const res = (try m.o.hyper(layer, b, h, inject)) orelse return null;
                return .{ .mixed = res.mixed, .injection = res.injection };
            }
            pub fn writeback(m: *Head, h: Ops.Tensor, branch: Ops.Tensor, injection: Ops.Tensor) !Ops.Tensor {
                return m.o.writeback(h, branch, injection);
            }
            pub fn writebackNext(m: *Head, h: Ops.Tensor, branch: Ops.Tensor, injection: Ops.Tensor, next_layer: usize, next_b: hybrid.Boundary) !Ops.Tensor {
                return m.o.writebackNext(h, branch, injection, next_layer, next_b);
            }
            pub fn indexed(m: *Head, layer: usize, state: anytype, x: Ops.Tensor) !Ops.Tensor {
                return m.o.indexed(layer, state, x);
            }
            pub fn delta(_: *Head, _: usize, _: anytype, _: Ops.Tensor) !Ops.Tensor {
                return error.Qwen4LayerKind;
            }
            pub fn ple(_: *Head, _: usize, _: anytype, _: []const u32, _: Ops.Tensor) !Ops.Tensor {
                return error.Qwen4PleMissing;
            }
            pub fn denseProject(_: *Head, _: usize, _: hybrid.Projection, _: Ops.Tensor) !Ops.Tensor {
                return error.Qwen4ProjectionRole;
            }
            pub fn swiglu(m: *Head, gate: Ops.Tensor, up: Ops.Tensor) !Ops.Tensor {
                return m.o.swiglu(gate, up);
            }
            /// Only the last row's MLP is ever read (the K/V rows are written before it); unfinished passes skip it.
            pub fn routed(m: *Head, _: usize, x: Ops.Tensor) !Ops.Tensor {
                if (m.finish) return m.d.experts(m.o, x);
                const y = try m.d.arena().take(x.rows, m.d.c.hidden, .bf16);
                try m.d.e.backend.zero(y.buffer, y.offset, try y.bytes());
                return y;
            }
            pub fn head(_: *Head, x: Ops.Tensor) !Ops.Tensor {
                return x;
            }
            pub fn finishLayer(m: *Head, h: Ops.Tensor) !void {
                return m.o.finishLayer(h);
            }
        };
    };
}
