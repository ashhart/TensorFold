//! Qwen4's MTP head as a lane-core Drafter. It only proposes: the target verifies every draft at full precision.
const std = @import("std");
const cfg = @import("config.zig");
const graph = @import("graph.zig");
const hybrid = @import("hybrid_graph");
const host = @import("mtp_host.zig");
const mtp_chain = @import("metal_mtp_chain.zig");
const chain_exec = @import("mtp_gpu_chain_exec.zig");
pub fn Drafter(comptime E: type, comptime A: type, comptime L: type) type {
    const dr = L.drafter;
    const G = E.Gpu;
    const Block = @import("mtp_block.zig");
    const MtpLayer = if (@hasDecl(G, "MtpLayer")) G.MtpLayer else void;
    const B = E.Storage;
    const Model = @import("model.zig").Model(B);
    const Placed = @import("device_weights.zig").Placed(B);
    const State = @import("state.zig").State(B);
    const Ops = @import("gpu_ops.zig").Ops(G);
    const Scratch = @import("arena.zig").Arena(B);
    const admission = @import("native_admission.zig");
    const T = Ops.Tensor;
    const has_gpu_chain = chain_exec.hasMetalChain(G, B);
    const ChainRuntime = if (has_gpu_chain) chain_exec.Runtime(G, B) else void;
    return struct {
        const Self = @This();
        /// The head's cache of one indexed layer, its last row's output (the next draft's input), rows it skipped.
        const Lane = struct { state: State, last: B.Buffer, absorbed: bool = false, held: [max_depth]u32 = undefined, count: u32 = 0, shift: u64 = 0, pend: Pending = .{}, keep: Keep = .{} };
        /// From the slot's acquire: its stream, whether open keeps the lane, and prompt rows a save absorbed early.
        const Keep = struct { owner: ?*L.Stream = null, prepared: ?*L.Stream = null, caught: u64 = 0 };
        /// Prompt rows from `at` not yet passed through the head, with the tokens that follow them.
        const Pending = struct { at: u64 = 0, rows: usize = 0, follow: []u32 = &.{} };
        pub const max_depth = 15;
        /// The default's prompt pass: rows of the target's ring a head pass reads at once (the attention calls' limit).
        pub const prompt_rows = 128;
        a: std.mem.Allocator,
        e: *E,
        adapter: *A,
        c: cfg.Config, // the target's geometry as a one-layer indexed graph
        weights: Placed,
        head: Model.Mtp,
        fp8: ?MtpLayer = null,
        proposed: bool = false,
        view: Model,
        layers: [1]Model.Layer,
        lanes: []Lane,
        depth: u32,
        /// Unpriced host-sync MTP defaults to lone rounds; shared rounds require measured multi-stream costs.
        lone_only: bool = true,
        /// The longest head pass over prompt rows (a window: one per prompt step), with its own scratch past a window.
        absorb_rows: usize,
        scratch: ?Scratch = null,
        prompt_passes: u64 = 0, // head passes over prompt rows
        prompt_skips: u64 = 0, // of those, passes no draft reads the last row of: no routed MLP, no host read
        /// Tests only: every pass finishes its last row and copies ring rows one at a time, as #6409 did.
        prompt_readout: bool = false,
        tap: [1]u32,
        problem: cfg.Problem = .{},
        gpu_chain: if (has_gpu_chain) ?ChainRuntime else void = if (has_gpu_chain) null else {},
        chain_budget: if (has_gpu_chain) u64 else void = if (has_gpu_chain) 0 else {},
        /// Loads the head beside an opened engine; `why` names the reason a checkpoint cannot draft.
        pub fn load(a: std.mem.Allocator, e: *E, adapter: *A, depth: u32, absorb_rows: usize, budget_with_ring: u64, why: *cfg.Problem) !*Self {
            try @import("mtp_config.zig").check(&e.c, why);
            if (depth == 0 or depth > max_depth) return why.reject("MTP draft depth");
            const budget = admission.mtpBudget(budget_with_ring, 0, try e.pendingDeviceReservation());
            const split = MtpLayer != void and Block.splitFp8(&e.c, &e.reader);
            const part: Placed.Part = if (split) .mtp_fp8 else .mtp;
            const schema = @import("weights.zig");
            if (split) try e.reader.checkMtpExtents(why);
            if (split) try schema.admitMtpFp8(a, &e.c, e.reader.header, why) else try schema.admitMtp(a, &e.c, e.reader.header, why);
            const d = try a.create(Self);
            errdefer a.destroy(d);
            const rows = @max(e.o.window, @min(absorb_rows, prompt_rows, e.o.capacity));
            if (rows > e.o.window and e.features) return error.Qwen4FeatureRows; // the ring is sized before it is kept
            d.* = .{ .a = a, .e = e, .adapter = adapter, .c = e.c, .weights = undefined, .head = undefined, .view = undefined, .layers = undefined, .lanes = &.{}, .depth = depth, .absorb_rows = rows, .tap = .{adapter.finalTap()} };
            d.c.layers = 1;
            d.c.kinds[0] = .indexed_attention;
            d.c.ple[0] = false;
            d.c.ple_count = 0;
            const common = try Placed.measurePart(a, &e.reader, &e.c, part, why);
            const extra = if (split) try @import("cuda_safetensors_experts.zig").mtpFp8Bytes(&e.c) else 0;
            const weight_bytes = try std.math.add(u64, common, extra);
            if (weight_bytes > budget) return error.Qwen4PathDoesNotFit;
            const scratch_bytes = if (rows > e.o.window) try d.scratchBytes(rows, why) else 0;
            if (split) {
                const layout = try @import("state_layout.zig").Layout.of(&d.c, e.o.capacity);
                try Block.checkBudget(budget - weight_bytes, scratch_bytes, e.slots.len, try layout.deviceBytes(rows), d.c.wide() * 2);
            }
            d.weights = try Placed.openPart(a, e.backend, &e.reader, &e.c, part, common, why);
            errdefer d.weights.deinitDrained();
            d.head = try Model.mtp(a, &d.weights, why);
            errdefer d.head.deinit();
            if (MtpLayer != void and split) d.fp8 = try e.gpu.loadMtpLayer(a, &e.reader, why);
            errdefer if (MtpLayer != void) if (d.fp8) |*layer| layer.deinit();
            d.layers = .{d.head.layer};
            d.view = .{ .storage = undefined, .weights = &d.weights, .c = &d.c, .layers = &d.layers, .readout = d.head.readout, .head = e.model.head, .embedding = e.model.embedding };
            const lanes = try a.alloc(Lane, e.slots.len);
            errdefer a.free(lanes);
            var made: usize = 0;
            errdefer for (lanes[0..made]) |*l| d.dropLane(l);
            var state_budget = budget - weight_bytes;
            if (rows > e.o.window) {
                const bytes = scratch_bytes;
                if (bytes > state_budget) return error.Qwen4PathDoesNotFit;
                d.scratch = try Scratch.open(e.backend, bytes, bytes);
                state_budget -= bytes;
            }
            errdefer if (d.scratch) |x| e.backend.release(x.buffer);
            for (lanes) |*l| {
                var state = try State.open(a, e.backend, &d.c, e.o.capacity, rows, state_budget);
                errdefer state.deinitDrained();
                const lane_bytes = try std.math.add(u64, try B.allocationBytes(state.bytes), try B.allocationBytes(e.c.wide() * 2));
                if (lane_bytes > state_budget) return error.Qwen4StateBudget; // every lane's state and last row, summed
                state_budget -= lane_bytes;
                const follow = try a.alloc(u32, if (rows > e.o.window) rows else 0);
                errdefer a.free(follow);
                l.* = .{ .state = state, .last = try e.backend.allocate(e.c.wide() * 2), .pend = .{ .follow = follow } };
                made += 1;
            }
            d.lanes = lanes;
            if (comptime has_gpu_chain) {
                d.chain_budget = state_budget;
                _ = try mtp_chain.requested();
            }
            e.absorb_rows = rows;
            adapter.mtp = .{ .ptr = d, .bytes = resume_.bytes, .capture = resume_.capture, .acquired = resume_.acquired };
            if (split) std.log.info("Qwen4 CUDA MTP block-FP8 attached, expert_bytes={d} lanes={d} depth_cap={d} absorb_rows={d}", .{ extra, lanes.len, depth, rows });
            return d;
        }
        fn dropLane(d: *Self, l: *Lane) void {
            d.e.backend.release(l.last);
            d.a.free(l.pend.follow);
            l.state.deinitDrained();
        }
        /// Keep the MTP preparation prefix and host expert path on their existing conservative reservation.
        fn scratchBytes(d: *Self, rows: usize, why: *cfg.Problem) !usize {
            const g = try admission.check(&d.e.c, G.kind, why);
            const shape: admission.ScratchShape = .{ .rows = rows, .call_rows = rows, .logit_rows = 1, .streams = 1, .capacity = d.e.o.capacity };
            const bytes = try admission.conservativeScratchBytes(&d.e.c, g, G.kind, shape);
            if (!@hasDecl(B, "scratchAlignment")) return bytes;
            const pad = try std.math.mul(usize, (try d.e.backend.scratchAlignment()) - 16, 128 + 1); // as Vulkan's plan
            return std.math.add(usize, bytes, pad);
        }
        pub fn arena(d: *Self) *Scratch {
            return if (d.scratch) |*x| x else &d.e.scratch;
        }
        /// The owner drains the engine's device work before this frees the head's buffers.
        pub fn deinitDrained(d: *Self) void {
            d.adapter.mtp = null;
            if (comptime has_gpu_chain) if (d.gpu_chain) |*gc| gc.deinit(d.a, d.e.backend);
            if (d.scratch) |x| d.e.backend.release(x.buffer);
            for (d.lanes) |*l| d.dropLane(l);
            d.a.free(d.lanes);
            if (MtpLayer != void) if (d.fp8) |*layer| layer.deinit();
            d.head.deinit();
            d.weights.deinitDrained();
            d.a.destroy(d);
        }
        /// Loads the 1-CB zero-sync GPU MTP chain pipelines and device buffers for this drafter.
        pub fn enableGpuChain(d: *Self, budget: u64) !void {
            if (comptime !has_gpu_chain) return error.MtpGpuChainUnsupported;
            if (d.gpu_chain != null) return;
            d.gpu_chain = try ChainRuntime.init(d.a, d, budget);
        }
        /// The 1-CB zero-sync GPU MTP chain plan sized to this drafter geometry.
        pub fn gpuChainPlan(d: *const Self, depth: u32) !mtp_chain.ChainPlan {
            return mtp_chain.ChainPlan.init(.{
                .depth = depth,
                .hidden = @intCast(d.c.hidden),
                .inter = @intCast(d.c.intermediate),
                .wide = @intCast(d.c.wide()),
                .streams = @intCast(d.c.streams),
                .vocab = @intCast(d.c.vocab),
                .num_experts = @intCast(d.c.experts),
                .top_k = @intCast(d.c.top_k),
                .eps = d.c.eps,
            });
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
        fn laneOf(d: *Self, s: *L.Stream) !struct { lane: *Lane, slot: *E.Slot } {
            const slot = (try d.adapter.find(s)).slot orelse return error.Qwen4ForeignStream;
            const i = (@intFromPtr(slot) - @intFromPtr(d.e.slots.ptr)) / @sizeOf(E.Slot);
            return .{ .lane = &d.lanes[i], .slot = slot };
        }
        fn open(p: *anyopaque, s: *L.Stream) !void {
            const d = self(p);
            const x = try d.laneOf(s);
            // The slot's acquire reset the lane for this stream, or restored the head rows its prompt state kept.
            if (x.lane.keep.prepared == s) {
                x.lane.keep.prepared = null;
                return;
            }
            try x.lane.state.reset();
            x.lane.absorbed = false;
            x.lane.count = 0;
            x.lane.shift = 0;
            x.lane.pend.rows = 0;
            x.lane.keep = .{ .owner = s };
        }
        fn release(p: *anyopaque, s: *L.Stream) void {
            const x = self(p).laneOf(s) catch return;
            x.lane.keep = .{};
        }
        const resume_ = @import("mtp_resume.zig").Hooks(Self, A, L, E);
        fn sharedRound(d: *const Self, items: []const dr.Absorb) bool {
            if (items.len > 1) return true;
            if (comptime @hasField(A, "lanes")) {
                var active: usize = 0;
                for (d.adapter.lanes) |lane| {
                    if (lane.stream != null) active += 1;
                    if (active > 1) return true;
                }
            }
            return false;
        }
        fn absorb(p: *anyopaque, items: []const dr.Absorb) !void {
            const d = self(p);
            const shared = d.sharedRound(items);
            for (items) |given| {
                if (!given.stream.drafts) continue;
                if (given.rows != null) return error.Qwen4TreeUnsupported;
                const x = try d.laneOf(given.stream);
                // Prompt rows a save already absorbed (to keep the head's rows at its mark) are not passed again.
                const skip: usize = if (given.prompt) @min(given.features.rows, x.lane.keep.caught -| given.start) else 0;
                if (skip > 0 and skip == given.features.rows) continue;
                var item = given;
                item.start += skip;
                item.features.rows -= @intCast(skip);
                if (skip > 0) item.follow = item.follow[@min(skip, item.follow.len)..];
                const n: usize = item.features.rows;
                if (n == 0 or item.follow.len < n) return error.Qwen4FeatureRows;
                // A resumed stream opens an empty head cache past row 0: anchor shift to its first absorbed row.
                if (x.lane.state.pos == 0 and x.lane.pend.rows == 0 and item.start > x.lane.shift) x.lane.shift = item.start;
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
                if (d.lone_only and !item.propose and shared) {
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
        pub fn finishes(d: *const Self, end: u64, prompt_len: u64) bool {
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
                if (!x.lane.absorbed) {
                    // Exact-hit 100% cached prompt restore before the first decode token is absorbed: return depth 0.
                    if (item.stream.cached == item.stream.prompt_len) {
                        x.lane.count = 0;
                        continue;
                    }
                    return error.Qwen4NoDraftRow;
                }
                const depth = @min(item.depth, max_depth);
                const sampled = if (item.sampling) |s| std.math.isFinite(s.temperature) and s.temperature > 0 else false;
                if (comptime has_gpu_chain) if (!sampled and depth > 0 and depth <= mtp_chain.max_draft_steps and d.e.canFusedArgmax() and x.lane.state.pos + (depth - 1) <= x.lane.state.layout.capacity and try mtp_chain.requested()) {
                    if (d.gpu_chain == null) d.enableGpuChain(d.chain_budget) catch {};
                    if (d.gpu_chain) |*gc| try gc.holdChain(d, x.lane, depth);
                    if (d.gpu_chain != null) continue;
                };
                for (0..depth) |j| {
                    x.lane.held[j] = try d.readout(x.lane, item.position + j, item.sampling, null);
                    if (j + 1 < depth) try d.pass(x.lane, .last, x.lane.held[j .. j + 1], x.lane.state.pos, true);
                }
                x.lane.count = depth;
                if (d.fp8 != null and depth != 0 and !d.proposed) {
                    d.proposed = true;
                    std.log.info("Qwen4 CUDA MTP block-FP8 first head proposal, drafts={d}", .{depth});
                }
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
        const Source = union(enum) { ring: struct { slot: *E.Slot, start: usize }, last };
        pub fn ops(d: *Self) Ops {
            return .{ .gpu = &d.e.gpu, .model = &d.view, .scratch = d.arena(), .host = d.a, .problem = &d.problem };
        }
        fn read(d: *Self, t: T, out: []u16) !void {
            try d.e.backend.read(t.buffer, t.offset, std.mem.sliceAsBytes(out));
        }
        /// The draft after the lane's last row: readout mixer, target lm_head, and greedy or keyed draw.
        fn readout(d: *Self, lane: *Lane, position: u64, sampling: ?L.Sampling, full: ?[]u16) !u32 {
            const c = &d.c;
            const sampled = if (sampling) |s| std.math.isFinite(s.temperature) and s.temperature > 0 else false;
            try d.e.gpu.begin();
            errdefer d.e.gpu.discard();
            try d.arena().rewind(0);
            var o = d.ops();
            const h = try d.arena().take(1, c.wide(), .bf16);
            try d.e.backend.copy(h.buffer, h.offset, lane.last, 0, c.wide() * 2);
            const normed = try o.hcNorm(0, .readout, h, c.hidden, c.eps);
            const low = try o.hcActivate(try o.hcProject(0, .readout, hybrid.Projection.down, normed), c.streams);
            const mixed = try o.hcMix(try o.hcProject(0, .readout, hybrid.Projection.up, low), normed, c.streams);
            if (!sampled and full == null) {
                if (comptime @hasDecl(G, "projectArgmax")) {
                    if (d.e.canFusedArgmax()) {
                        const out = try d.arena().take(1, 1, .i32);
                        try d.e.gpu.projectArgmax(d.arena(), d.view.head, mixed, out.buffer, out.offset);
                        try d.e.gpu.submit();
                        var token: [1]u32 = undefined;
                        try d.e.backend.read(out.buffer, out.offset, std.mem.sliceAsBytes(&token));
                        return token[0];
                    }
                }
            }
            const logits = try o.project(d.view.head, mixed);
            if (sampled) {
                try d.adapter.d.draw(logits, 0, &.{position}, sampling, &.{});
                try d.e.gpu.submit();
                var token: [1]u32 = undefined;
                try d.adapter.d.read(0, &token);
                return token[0];
            }
            try d.e.gpu.submit();
            const row = full orelse try d.a.alloc(u16, c.vocab);
            defer if (full == null) d.a.free(row);
            try d.read(logits, row);
            return host.argmax(row);
        }
        /// Replay one fixed hidden state at position zero and return all proposal logits to the contract runner.
        pub fn checkRow(d: *Self, hidden: []const u16, token: u32, logits: []u16) !void {
            if (hidden.len != d.c.wide() or token >= d.c.vocab or logits.len != d.c.vocab) return error.Qwen4MtpCheckShape;
            const lane = &d.lanes[0];
            try lane.state.reset();
            try d.e.backend.write(lane.last, 0, std.mem.sliceAsBytes(hidden));
            try d.pass(lane, .last, &.{token}, 0, true);
            _ = try d.readout(lane, 0, null, logits);
        }
        /// The head's layer over `tokens` at cache rows [start, start + n); `finish`: its last row goes to `lane.last`.
        pub fn pass(d: *Self, lane: *Lane, src: Source, tokens: []const u32, start: usize, finish: bool) !void {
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
            const work = try d.a.alloc(u16, if (comptime @hasDecl(G, "rmsNorm")) n * c.hidden else @max(n * c.hidden, n * c.wide()));
            defer d.a.free(work);
            const rows = work[0 .. n * c.hidden];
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
            switch (src) {
                .last => try d.e.backend.copy(hidden.buffer, hidden.offset, lane.last, 0, width),
                .ring => |r| if (d.prompt_readout) {
                    for (0..n) |i| {
                        const at = try d.e.featureRow(r.slot, r.start + i);
                        try d.e.backend.copy(hidden.buffer, hidden.offset + i * width, r.slot.rows.?, at * width, width);
                    }
                } else {
                    // Both ends held means every row between is; at most two pieces, up to the ring's end and on.
                    const at = try d.e.featureRow(r.slot, r.start);
                    _ = try d.e.featureRow(r.slot, r.start + n - 1);
                    const first = @min(n, d.e.featureRows() - at);
                    try d.e.backend.copy(hidden.buffer, hidden.offset, r.slot.rows.?, at * width, first * width);
                    if (n > first) try d.e.backend.copy(hidden.buffer, hidden.offset + first * width, r.slot.rows.?, 0, (n - first) * width);
                },
            }
            const normed = try sc.take(n, c.wide(), .bf16);
            if (comptime @hasDecl(G, "rmsNorm")) {
                try d.e.gpu.rmsNorm(d.head.hidden_norm, hidden, normed, c.eps);
            } else {
                try d.e.gpu.submit();
                const raw_h = work[0 .. n * c.wide()];
                try d.read(hidden, raw_h);
                for (0..n) |r| {
                    const row = raw_h[r * c.wide() ..][0..c.wide()];
                    host.norm(row, d.head.hidden_norm_host, c.eps, row);
                }
                try d.e.gpu.begin();
                try d.e.backend.write(normed.buffer, normed.offset, std.mem.sliceAsBytes(raw_h));
            }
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
            if (@hasDecl(G, "cacheIndexed") and !finish and d.e.trace == null) {
                // A later draft reads the cache, never these rows' attention outputs or final streams.
                try lane.state.admit(n);
                const norm = try m.hcNorm(0, .attention, input, c.hidden, c.eps);
                const low = try hybrid.downAct(&m, 0, .attention, norm, c.streams);
                const mixed = try hybrid.upMix(&m, 0, .attention, low, norm, c.streams);
                const w = d.head.layer.mixer.indexed;
                const kv = try o.packColumns(mixed, &.{ w.k, w.v, w.index }, true);
                try d.e.gpu.cacheIndexed(sc, w, &lane.state, kv);
                try lane.state.captured(0);
                try lane.state.advanced(tokens);
            } else {
                _ = try graph.forward(&m, geometry, &lane.state, tokens);
                const h = o.hidden orelse return error.Qwen4ResidualMissing;
                if (finish) try d.e.backend.copy(lane.last, 0, h.buffer, h.offset + (n - 1) * width, width);
            }
            try d.e.gpu.submit();
            try lane.state.keep(n);
            lane.absorbed = finish; // a hold drafts only from a finished row
            if (!finish) d.prompt_skips += 1;
        }
        /// Project one row directly into `dst` when non-Vulkan alignment allows, otherwise stage via copy.
        fn projectInto(d: *Self, o: *Ops, matrix: Model.Matrix, x: T, dst: T) !void {
            if (x.rows != 1 or x.width != matrix.params.k or x.kind != .bf16 or dst.rows != 1 or dst.width != matrix.params.n or dst.kind != .bf16) return error.Qwen4ProjectionShape;
            if (G.kind != .vulkan) return d.e.gpu.project(matrix, x, dst);
            const tmp = try o.project(matrix, x);
            try d.e.backend.copy(dst.buffer, dst.offset, tmp.buffer, tmp.offset, dst.width * 2);
        }
        /// Routed MLP of the head's last row; packed FP8 experts keep routing and mixing on device.
        fn experts(d: *Self, o: *Ops, x: T) !T {
            const c = &d.c;
            const l = d.head.layer;
            const y = try d.arena().take(x.rows, c.hidden, .bf16);
            if (MtpLayer != void) if (d.fp8) |*layer| {
                try Block.routeLast(d.e.backend, o, layer, x, y);
                return y;
            };
            const last = try x.row(x.rows - 1);
            try d.e.backend.zero(y.buffer, y.offset, try y.bytes());
            const packed_out = try d.arena().take(c.top_k + 1, c.hidden, .bf16);
            const route_mark = d.arena().used;
            const route_pack = try d.arena().take(1, c.experts + 1, .bf16);
            try d.projectInto(o, l.router.?, last, .{ .buffer = route_pack.buffer, .offset = route_pack.offset, .rows = 1, .width = c.experts, .kind = .bf16 });
            try d.projectInto(o, l.shared_router.?, last, .{ .buffer = route_pack.buffer, .offset = route_pack.offset + c.experts * 2, .rows = 1, .width = 1, .kind = .bf16 });
            const dense = l.dense.?;
            const shared_act = try o.swiglu(try o.project(dense.gate, last), try o.project(dense.up, last));
            try d.projectInto(o, dense.down, shared_act, try packed_out.row(c.top_k));
            try d.e.gpu.submit();
            const route_host = try d.a.alloc(u16, c.experts + 1);
            defer d.a.free(route_host);
            try d.read(route_pack, route_host);
            try d.arena().rewind(route_mark);
            const scores = route_host[0..c.experts];
            const g = route_host[c.experts];
            const picks = try d.a.alloc(usize, c.top_k);
            defer d.a.free(picks);
            const weights = try d.a.alloc(f32, c.top_k);
            defer d.a.free(weights);
            host.route(scores, picks, weights);
            try d.e.gpu.begin();
            const expert_mark = d.arena().used;
            for (picks, 0..) |e, i| {
                const w = d.head.experts[e];
                const act = try o.swiglu(try o.project(w.gate, last), try o.project(w.up, last));
                try d.projectInto(o, w.down, act, try packed_out.row(i));
                try d.arena().rewind(expert_mark);
            }
            try d.e.gpu.submit();
            const values = try d.a.alloc(u16, (c.top_k + 2) * c.hidden);
            defer d.a.free(values);
            try d.read(packed_out, values[0 .. (c.top_k + 1) * c.hidden]);
            const views = try d.a.alloc([]const u16, c.top_k);
            defer d.a.free(views);
            for (views, 0..) |*v, i| v.* = values[i * c.hidden ..][0..c.hidden];
            const base = values[c.top_k * c.hidden ..][0..c.hidden];
            const result = values[(c.top_k + 1) * c.hidden ..][0..c.hidden];
            host.combine(views, weights, base, g, result);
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
            pub fn writeback(m: *Head, h: Ops.Tensor, branch: Ops.Tensor, injection: Ops.Tensor) !Ops.Tensor {
                return m.o.writeback(h, branch, injection);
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
