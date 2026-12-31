//! Inkling 2 Mini behind the lane engine: independent visit state and exact copy-window rollback.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const Model = @import("model.zig").Model;
const snapshot = @import("snapshot.zig");
const img = @import("images.zig");
const drafter_snap = @import("drafter_snap.zig");
const policy = @import("gpu_tokens_policy.zig");
const draws = @import("draw.zig");
const prefill = @import("prefill.zig");
const flight = @import("flight.zig");
const sample = @import("sample.zig");
const be = lanes.backend;
const decode_steps = @import("backend_decode.zig");
const prof = @import("profile.zig");

pub const DrafterHandle = drafter_snap.Drafter;
pub const SavedSnap = drafter_snap.Saved;

pub const Options = policy.Options;
pub const validateTaps = policy.validateTaps;
const shared_widths = [_]usize{ 24, 32, 48, 64 };

/// The prompt cache gets the bytes left by live streams and never evicts the state being restored.
pub const Room = mtl.lane_backend.Room;

pub const Metal = struct {
    gpa: std.mem.Allocator,
    model: *Model,
    options: Options,
    scratch: st.Scratch,
    prompt: st.Scratch,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *st.Cache) = .empty,
    held: u64 = 0,
    room: ?Room = null,
    ring: flight.Ring,
    values: []f32,
    prepared: bool = false,
    prefill_chunks: bool = false,
    /// Rows a prompt chunk takes: main's 256 unless TF_INK2_PREFILL_1024=1.
    prefill_rows: u32 = st.prefill_rows.default_rows,
    sink: ?be.FeatureSink = null,
    /// A forward's ms by window width, timed by `warm` / `measure`: the depth rule prices rounds with them.
    costs: [st.window_rows]lanes.config.Cost = undefined,
    timed: usize = 0,
    shared: [shared_widths.len]lanes.config.Cost = undefined,
    shared_timed: usize = 0,
    tap_gen: u64 = 0,
    drafter: ?DrafterHandle = null,
    verify_gen: u64 = 0,
    shared_snapshots: bool = false,
    profile: ?prof.Profiler = null,
    pub var fail_first_draw_for_test: if (builtin.is_test) bool else void = if (builtin.is_test) false else {};

    fn profilingEnabled() !bool {
        return @import("sys").environment.read(bool, "TF_INK2_PROF", false);
    }

    pub fn init(gpa: std.mem.Allocator, model: *Model, options: Options) !*Metal {
        const prefill_chunks = try @import("sys").environment.read(bool, "TF_INKLING2_PREFILL_CHUNKS", false);
        const prefill_rows = st.prefill_rows.step(try @import("sys").environment.read(bool, st.prefill_rows.env, false));
        const profiling = try profilingEnabled();
        const out = try gpa.create(Metal);
        errdefer gpa.destroy(out);
        var scratch = try st.Scratch.init(model.device, st.batch_rows);
        errdefer scratch.deinit();
        var prompt = try st.Scratch.init(model.device, st.prompt_rows);
        errdefer prompt.deinit();
        var ring_state = try flight.Ring.init(gpa, model.device);
        errdefer ring_state.deinit();
        const values = try gpa.alloc(f32, model.config.text.unpadded_vocab);
        out.* = .{ .gpa = gpa, .model = model, .options = options, .scratch = scratch, .prompt = prompt, .ring = ring_state, .values = values, .profile = if (profiling) .{ .queue = model.queue } else null, .prefill_chunks = prefill_chunks, .prefill_rows = prefill_rows };
        return out;
    }

    pub fn deinit(self: *Metal) void {
        if (self.profile) |*p| p.reportRest();
        self.ring.deinit();
        var it = self.caches.valueIterator();
        while (it.next()) |cache| {
            cache.*.deinit();
            self.gpa.destroy(cache.*);
        }
        self.caches.deinit(self.gpa);
        self.scratch.deinit();
        self.prompt.deinit();
        self.gpa.free(self.values);
        self.gpa.destroy(self);
    }

    pub fn createCache(self: *Metal, capacity: usize) !*st.Cache {
        const cache = try self.gpa.create(st.Cache);
        errdefer self.gpa.destroy(cache);
        cache.* = try st.Cache.init(self.model.device, capacity, &self.model.weight_plan);
        return cache;
    }

    pub fn facts(self: *const Metal) lanes.Model {
        return .{ .exact_width = st.window_rows, .gpu_tokens = policy.target(self.options.gpu_tokens, self.prepared, self.drafter != null), .hidden_rows = true, .batch_rows = st.batch_rows, .mtp = false, .speculate = false, .speculate_early = false, .copy_drafts = self.options.copy_drafts, .drafts = 1, .max_streams = self.options.streams, .streams_exact = true, .window_costs = self.costs[0..self.timed], .shared_costs = self.shared[0..self.shared_timed] };
    }

    fn prepareFn(ptr: *anyopaque, taps: []const u32) !void {
        const self = cast(ptr);
        try self.ring.drain();
        try validateTaps(&self.model.config, taps);
        if (self.prepared) return;
        const device = self.model.device;
        const decode = self.scratch.taps orelse try device.buffer(st.captureBytes(st.batch_rows), mtl.ResourceOptions.shared);
        errdefer if (self.scratch.taps == null) decode.deinit();
        const prompt = self.prompt.taps orelse try device.buffer(st.captureBytes(st.prompt_rows), mtl.ResourceOptions.shared);
        errdefer if (self.prompt.taps == null) prompt.deinit();
        self.scratch.taps = decode;
        self.prompt.taps = prompt;
        self.prepared = true;
    }

    fn featuresFn(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
        const self = cast(ptr);
        try self.ring.drain();
        try validateTaps(&self.model.config, taps);
        if (!self.prepared) return error.UnpreparedInkling2Taps;
        const cache = try self.cacheOf(stream);
        var tp = cache.tap;
        // A prompt's rows may sit in the fill tap; a stale one is refused by generation, and the first error is kept.
        const off = st.featureOffset(tp, start, count, self.tap_gen) catch |err| blk: {
            tp = cache.fill_tap;
            break :blk st.featureOffset(tp, start, count, self.tap_gen) catch return err;
        };
        const buf = tp.buf orelse return error.Inkling2TapsNotHeld;
        return .{ .buffer = @intFromPtr(buf.id), .offset = off, .rows = count, .row_bytes = @intCast(st.feature_row_bytes), .space = .device, .dtype = .bf16 };
    }

    fn prefillFeaturesFn(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, sink: be.FeatureSink) !void {
        const self = cast(ptr);
        try validateTaps(&self.model.config, taps);
        if (!self.prepared) return error.UnpreparedInkling2Taps;
        self.sink = sink;
        defer self.sink = null;
        return prefillFn(ptr, stream);
    }

    pub fn nextTapGeneration(self: *Metal) u64 {
        self.tap_gen +%= 1;
        return self.tap_gen;
    }

    pub fn nextVerifyGeneration(self: *Metal) u64 {
        self.verify_gen +%= 1;
        return self.verify_gen;
    }

    pub fn backend(self: *Metal) be.Backend {
        return .{ .keep_full_lone = true, .chunk_invariant = self.model.experts.units != null, .ptr = self, .vtable = &.{ .prefill = prefillFn, .prefill_step = prefillStepFn, .prefill_whole_images = true, .reports_fill = true, .prepare_features = prepareFn, .features = featuresFn, .prefill_features = prefillFeaturesFn, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn, .first_row = firstRowFn, .held = heldFn } };
    }

    fn cast(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn cacheOf(self: *Metal, stream: *lanes.Stream) !*st.Cache {
        return self.caches.get(stream) orelse error.UnknownInklingStream;
    }

    pub fn vocab(self: *const Metal) usize {
        return self.model.config.text.unpadded_vocab;
    }

    pub fn logits(self: *Metal, cache: *st.Cache) []const f32 {
        return cache.logits.slice(f32, self.vocab());
    }

    pub fn draw(self: *Metal, l: []const f32, sampling: ?lanes.Sampling, position: u64, mask: []const u32) !u32 {
        if (comptime @hasDecl(mtl, "recordHostDraw")) mtl.recordHostDraw(self.model.device);
        return draws.draw(self.gpa, l, self.values, sampling, position, mask);
    }

    pub fn feed(self: *Metal, cache: *st.Cache, ids: []const u32, stream: ?*lanes.Stream, pictures: ?*img.Rows) !void {
        return prefill.feed(self, cache, ids, stream, pictures);
    }

    fn prefillFn(ptr: *anyopaque, stream: *lanes.Stream) !void {
        return prefill.whole(cast(ptr), stream);
    }

    fn prefillStepFn(ptr: *anyopaque, stream: *lanes.Stream, max_rows: u32) !bool {
        return prefill.step(cast(ptr), stream, max_rows);
    }

    pub fn restoreSnap(self: *Metal, cache: *st.Cache, stream: *lanes.Stream, snap: *const SavedSnap) !void {
        if (self.drafter) |d| try d.restoreSnap(stream, if (snap.drafter) |*dr| dr else null, snap.target.at);
        try snapshot.restore(cache, self.model.queue, &snap.target);
    }

    pub fn warm(self: *Metal) !void {
        try self.ring.drain();
        var cache = try st.Cache.init(self.model.device, st.prompt_rows + st.window_rows + 4, &self.model.weight_plan);
        defer cache.deinit();
        var ids: [st.prompt_rows]u32 = undefined;
        for (&ids, 0..) |*t, i| t.* = @intCast(1000 + i * 37 % 20000);
        try self.feed(&cache, &ids, null, null);
        const tree_parents = [_]i32{ -1, 0, 0 };
        try cache.beginTree(self.model.queue, 3, &tree_parents);
        errdefer cache.rollback(self.model.queue) catch {};
        _ = self.nextVerifyGeneration();
        try fwd.runShared(self.model, &self.scratch, &.{.{ .cache = &cache, .rows = 3, .parents = &tree_parents }}, ids[0..3], .{ .all = true });
        try cache.commitPath(self.model.queue, &.{ 0, 2 }, &self.model.tree);
        _ = self.nextVerifyGeneration();
        var warm_draws: [st.window_rows]?fwd.Draw = @splat(null);
        warm_draws[0] = .{ .how = .greedy, .out = .{ .buf = self.scratch.picks, .off = 0 } };
        warm_draws[1] = .{ .how = .{ .sampled = .{ .sampling = .{ .seed = 1, .temperature = 1.0, .top_k = 0, .top_p = 0.9 }, .position = 1 } }, .out = .{ .buf = self.scratch.picks, .off = 4 } };
        warm_draws[2] = .{ .how = .{ .sampled = .{ .sampling = .{ .seed = 2, .temperature = 1.0, .top_k = 20, .top_p = 0.95 }, .position = 2 } }, .out = .{ .buf = self.scratch.picks, .off = 8 } };
        warm_draws[3] = .{ .how = .{ .sampled = .{ .sampling = .{ .seed = 3, .temperature = 1.0, .top_k = 100, .top_p = 0.95 }, .position = 3 } }, .out = .{ .buf = self.scratch.picks, .off = 12 } };
        try fwd.run(self.model, &self.scratch, &cache, ids[0..st.window_rows], .{ .all = true, .draws = &warm_draws });
        // A window of each width after that prompt, the second of two runs timed.
        for (1..st.window_rows + 1) |rows| {
            var ms: f64 = 0;
            for (0..2) |attempt| {
                const t0 = prof.now();
                try fwd.run(self.model, &self.scratch, &cache, ids[0..rows], .{ .all = true });
                if (attempt == 1) ms = prof.now() - t0;
            }
            self.costs[rows - 1] = .{ .width = @intCast(rows), .ms = ms };
        }
        self.timed = st.window_rows;
    }

    /// Times 1..window_rows if not timed yet and 4-stream shared batches up to batch_rows.
    pub fn measure(self: *Metal) !void {
        try self.ring.drain();
        var ids: [st.batch_rows]u32 = undefined;
        for (&ids, 0..) |*x, i| x.* = @intCast(1000 + i * 7919 % 50000);
        const cap: usize = if (self.options.streams > 1) 4 else 1;
        var caches: [4]st.Cache = undefined;
        var made: usize = 0;
        defer for (caches[0..made]) |*c| c.deinit();
        for (caches[0..cap]) |*c| {
            c.* = try st.Cache.init(self.model.device, 64, &self.model.weight_plan);
            made += 1;
        }
        if (self.timed == 0) {
            for (1..st.window_rows + 1) |rows| {
                var ms: f64 = 0;
                for (0..2) |attempt| {
                    caches[0].len = 0;
                    const t0 = prof.now();
                    try fwd.run(self.model, &self.scratch, &caches[0], ids[0..rows], .{ .all = true });
                    if (attempt == 1) ms = prof.now() - t0;
                }
                self.costs[rows - 1] = .{ .width = @intCast(rows), .ms = ms };
            }
            self.timed = st.window_rows;
        }
        self.shared_timed = 0;
        if (self.options.streams > 1) {
            for (shared_widths) |rows| {
                if (rows > st.batch_rows) continue;
                const seg_rows = rows / 4;
                const segs = [_]fwd.Segment{
                    .{ .cache = &caches[0], .rows = seg_rows },
                    .{ .cache = &caches[1], .rows = seg_rows },
                    .{ .cache = &caches[2], .rows = seg_rows },
                    .{ .cache = &caches[3], .rows = seg_rows },
                };
                var ms: f64 = 0;
                for (0..2) |attempt| {
                    for (caches[0..4]) |*c| c.len = 0;
                    const t0 = prof.now();
                    try fwd.runShared(self.model, &self.scratch, &segs, ids[0..rows], .{ .all = true });
                    if (attempt == 1) ms = prof.now() - t0;
                }
                self.shared[self.shared_timed] = .{ .width = @intCast(rows), .ms = ms };
                self.shared_timed += 1;
            }
        }
    }

    fn firstFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64) !u64 {
        return cast(ptr).firstSlot(stream, position, &.{});
    }

    fn firstMaskedFn(ptr: *anyopaque, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        return cast(ptr).firstSlot(stream, position, mask);
    }

    fn drawFirstSlot(ctx: anytype, out: u64) !void {
        const self, const logits_buf, const how = ctx;
        if (comptime builtin.is_test) if (fail_first_draw_for_test) return error.GpuFailed;
        try sample.drawOne(self.model.queue, &self.model.sample, &self.model.glue, &self.scratch, .{ .buf = logits_buf }, .{ .how = how, .out = self.ring.slotOf(out) }, self.model.config.text.unpadded_vocab);
    }

    fn firstSlot(self: *Metal, stream: *lanes.Stream, position: u64, mask: []const u32) !u64 {
        const decode_start = if (self.profile != null) prof.now() else 0;
        try self.ring.drain();
        const cache = try self.cacheOf(stream);
        if (position != cache.len or cache.pending != null) return error.InvalidInklingPosition;
        if (!policy.request(self.options.gpu_tokens, self.prepared, self.drafter != null, stream) or mask.len > 0) {
            if (self.profile) |*p| p.noteRead();
            const draw_start = if (self.profile != null) prof.now() else 0;
            const handle = self.ring.put(try self.draw(self.logits(cache), stream.sampling, position, mask));
            if (self.profile) |*p| {
                const end = prof.now();
                p.host(.sampling, end - draw_start);
                _ = p.step(end - decode_start);
            }
            return handle;
        }
        return self.ring.drawSync(.{ self, cache.logits, sample.drawHow(stream.sampling, position) }, drawFirstSlot);
    }

    fn queueFn(ptr: *anyopaque, stream: *lanes.Stream, what: be.Feed, position: u64) !u64 {
        return decode_steps.queue(cast(ptr), stream, what, position);
    }
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        return decode_steps.verify(cast(ptr), windows, out);
    }

    fn readFn(ptr: *anyopaque, handle: u64) !u32 {
        const self = cast(ptr);
        return self.ring.read(handle, self.vocab());
    }

    fn firstRowFn(ptr: *anyopaque, stream: *lanes.Stream) !lanes.LogprobRow {
        const self = cast(ptr);
        try self.ring.drain();
        const l = self.logits(try self.cacheOf(stream));
        return draws.firstLogprobRow(l, self.ring.slice(), self.ring.next, stream.logprobs orelse 0);
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const self = cast(ptr);
        try self.ring.drain();
        if (windows.len != paths.len or windows.len > st.batch_rows) return error.InvalidInklingWindows;
        var caches: [st.batch_rows]*st.Cache = undefined;
        var plans: [st.batch_rows]st.Cache.CommitPlan = undefined;
        var gpu_count: usize = 0;
        for (windows, paths, 0..) |w, path, i| {
            const cache = try self.cacheOf(w.stream);
            const rows = w.rows();
            if (cache.pending == null or cache.pending.? != rows) return error.UnsupportedInklingWindow;
            if (w.parents) |ps| {
                if (ps.len != rows) return error.UnsupportedInklingWindow;
                if (cache.pending_has_tree) {
                    if (!std.mem.eql(i32, ps, cache.pending_parents[0..rows])) return error.UnsupportedInklingWindow;
                } else if (!st.isChain(ps)) return error.UnsupportedInklingWindow;
            }
            const plan_ = try cache.planCommitPath(path);
            caches[i] = cache;
            plans[i] = plan_;
            if (!plan_.needs_rollback and !plan_.full_prefix) gpu_count += 1;
        }
        if (gpu_count > 0) {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = self.model.queue.commandBuffer();
            const e = cb.compute(.serial);
            for (caches[0..windows.len], plans[0..windows.len], paths) |cache, plan_, path| {
                if (!plan_.needs_rollback and !plan_.full_prefix) {
                    cache.encodeCommitPath(e, path, plan_.is_prefix, &self.model.tree);
                }
            }
            e.end();
            cb.commit();
            // Overlap host logits snapshot copies while the single batched keep command buffer executes.
            const all = self.scratch.logits_all.slice(f32, st.batch_rows * self.vocab());
            for (caches[0..windows.len], plans[0..windows.len], paths) |cache, plan_, path| {
                if (!plan_.needs_rollback and cache.logits_gen == self.verify_gen) {
                    const last = path[path.len - 1];
                    @memcpy(cache.logits.slice(f32, self.vocab()), all[(cache.logits_base + last) * self.vocab() ..][0..self.vocab()]);
                }
            }
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("inkling2_loop cache keep batch: {s}", .{msg});
                return error.GpuFailed;
            }
        } else {
            const all = self.scratch.logits_all.slice(f32, st.batch_rows * self.vocab());
            for (caches[0..windows.len], plans[0..windows.len], paths) |cache, plan_, path| {
                if (!plan_.needs_rollback and cache.logits_gen == self.verify_gen) {
                    const last = path[path.len - 1];
                    @memcpy(cache.logits.slice(f32, self.vocab()), all[(cache.logits_base + last) * self.vocab() ..][0..self.vocab()]);
                }
            }
        }
        for (caches[0..windows.len], plans[0..windows.len], paths) |cache, plan_, path| {
            if (plan_.needs_rollback) {
                try cache.rollback(self.model.queue);
            } else {
                cache.finishCommitPath(path);
            }
        }
    }

    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        _ = ptr;
        for (requests) |r| if (r.depth != 0 or r.lanes != null or r.plan != null) return error.InklingHasNoDraftHead;
    }

    fn heldFn(_: *anyopaque, _: *lanes.Stream, out: []u32) !void {
        if (out.len > 0) return error.InklingDraftsNotHeld;
    }

    fn releaseFn(ptr: *anyopaque, stream: *lanes.Stream) void {
        const self = cast(ptr);
        self.ring.drain() catch |err| if (!builtin.is_test) std.log.err("inkling2_loop flight at release: {s}", .{@errorName(err)});
        if (self.drafter) |d| d.releasePreopened(stream);
        if (self.caches.fetchRemove(stream)) |entry| {
            const cache = entry.value;
            if (cache.pending != null) cache.rollback(self.model.queue) catch |err| std.log.err("inkling2_loop rollback at release: {s}", .{@errorName(err)});
            self.held -= st.cacheBytes(cache.capacity);
            cache.deinit();
            self.gpa.destroy(cache);
            if (self.room) |r| r.fit(r.ctx, self.options.budget - self.held, null, &.{});
        }
    }

    pub fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        const self = cast(ptr);
        return snapshot.bytes(at) + if (self.drafter) |d| d.snapBytes(at) else 0;
    }

    fn syncQueue(self: *Metal) !void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = self.model.queue.commandBuffer();
        const e = cb.compute(.serial);
        e.barrier();
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("inkling2_loop queue barrier: {s}", .{msg});
            return error.GpuFailed;
        }
    }

    pub fn drainQueue(self: *Metal) !void {
        try self.ring.drain();
        try self.syncQueue();
    }

    pub fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const self = cast(ptr);
        try self.ring.drain();
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
        const cache = try self.cacheOf(stream);
        if (cache.len != at or cache.pending != null) return error.SnapshotOutOfStep;
        if (self.prepared) try self.syncQueue();
        const snap = try self.gpa.create(SavedSnap);
        errdefer self.gpa.destroy(snap);
        snap.* = .{ .target = try snapshot.saveWithOptions(self.model.device, self.model.queue, cache, self.shared_snapshots) };
        errdefer snap.target.free();
        if (self.drafter) |d| {
            const fill_fresh = cache.fill_tap.buf != null and
                (cache.fill_tap.gen == null or cache.fill_tap.gen.? == self.tap_gen) and
                cache.fill_tap.start <= at and
                at <= cache.fill_tap.start + cache.fill_tap.rows;
            const tap_for_snap = if (fill_fresh) cache.fill_tap else cache.tap;
            snap.drafter = try d.saveSnap(stream, at, tap_for_snap, self.tap_gen);
        }
        return snap;
    }

    pub fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
        return error.BackendRestores;
    }

    pub fn snapDrop(ptr: *anyopaque, saved: *anyopaque) void {
        const snap: *SavedSnap = @ptrCast(@alignCast(saved));
        snap.free();
        cast(ptr).gpa.destroy(snap);
    }

    pub fn snapSplice(ptr: *anyopaque, saved: *anyopaque, holes: []const [2]u32) anyerror!*anyopaque {
        const self = cast(ptr);
        try self.ring.drain();
        const src: *const SavedSnap = @ptrCast(@alignCast(saved));
        const df2_splice = @import("dflash2_state_splice.zig");
        if (self.drafter) |d| switch (d) {
            .dspark, .semiar => return error.SpliceUnsupportedDrafter,
            .dflash2 => {},
        };
        const dst = try self.gpa.create(SavedSnap);
        errdefer self.gpa.destroy(dst);
        dst.* = .{ .target = try snapshot.splice(self.model.device, self.model.queue, &self.model.weight_plan, &src.target, holes) };
        errdefer dst.target.free();
        const total_del = src.target.at - dst.target.at;
        if (self.drafter) |d| switch (d) {
            .dflash2 => {
                if (total_del == 0) {
                    if (src.drafter) |*dr| switch (dr.*) {
                        .dflash2 => |*df| dst.drafter = .{ .dflash2 = try df2_splice.clone(self.model.device, self.model.queue, df) },
                        .dspark, .semiar => return error.SpliceUnsupportedDrafter,
                    };
                } else {
                    dst.drafter = .{ .dflash2 = df2_splice.emptyAt(dst.target.at) };
                }
            },
            .dspark, .semiar => return error.SpliceUnsupportedDrafter,
        };
        return dst;
    }
};

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

test "Semi-AR releasePreopened returns a restored slot on prompt failure but not after drafter open" {
    const t = std.testing;
    var s = try lanes.Stream.init(t.allocator, .{ .id = "restore", .prompt = &.{ 1, 2 }, .max_new = 8 });
    defer s.deinit(t.allocator);
    var next = try lanes.Stream.init(t.allocator, .{ .id = "next", .prompt = &.{3}, .max_new = 8 });
    defer next.deinit(t.allocator);
    var slots = [_]@import("semiar_buffers.zig").Lane{.{ .buffers = undefined }};
    var sa: @import("semiar.zig").Drafter = undefined;
    sa.slots = &slots;
    const d: DrafterHandle = .{ .semiar = &sa };
    const plan = try @import("semiar_snapshot.zig").Snap.init(0, 0, false);
    const empty: drafter_snap.Snap = .{ .semiar = .{ .plan = plan } };
    const freed: drafter_snap.Snap = .{ .semiar = .{ .plan = plan, .freed = true } };
    var m: Metal = undefined;
    m.drafter = d;
    m.caches = .empty;
    m.ring = .{ .gpa = t.allocator, .tokens = undefined, .meta = undefined };

    try t.expectError(error.SemiARSnapshotGeometry, d.restoreSnap(&s, &freed, 0));
    try t.expect(slots[0].owner == null);
    try d.restoreSnap(&s, &empty, 0);
    try t.expectError(error.SemiARStreamCapacity, sa.drafter().open(&next));
    prefill.drop(&m, &s);
    try t.expect(slots[0].owner == null);
    try d.restoreSnap(&s, &empty, 0);
    Metal.releaseFn(&m, &s);
    try t.expect(slots[0].owner == null);

    try d.restoreSnap(&s, &empty, 0);
    slots[0].end = 1;
    try sa.drafter().open(&s);
    d.releasePreopened(&s);
    prefill.drop(&m, &s);
    try t.expectEqual(@as(u32, 1), slots[0].end);
    try t.expectError(error.SemiARStreamCapacity, sa.drafter().open(&next));
    sa.drafter().release(&s);
    try sa.drafter().open(&next);
    Metal.releaseFn(&m, &s);
    try t.expect(slots[0].owner == &next);
    try t.expectEqual(@as(u32, 0), slots[0].end);
    sa.drafter().release(&next);
}

test "profiler reads TF_INK2_PROF from the process environment" {
    const sys = @import("sys");
    const name = "TF_INK2_PROF";
    const previous = if (sys.getenv(name)) |raw| try std.testing.allocator.dupeSentinel(u8, raw, 0) else null;
    defer {
        if (previous) |saved| {
            _ = sys.env.setenv(name, saved.ptr, 1);
            std.testing.allocator.free(saved);
        } else {
            _ = sys.env.unsetenv(name);
        }
    }
    _ = sys.env.unsetenv(name);
    try std.testing.expect(!try Metal.profilingEnabled());
    _ = sys.env.setenv(name, "", 1);
    try std.testing.expect(!try Metal.profilingEnabled());
    _ = sys.env.setenv(name, "0", 1);
    try std.testing.expect(!try Metal.profilingEnabled());
    _ = sys.env.setenv(name, "1", 1);
    try std.testing.expect(try Metal.profilingEnabled());
    _ = sys.env.setenv(name, "bad", 1);
    try std.testing.expectError(error.InvalidEnvironment, Metal.profilingEnabled());
}
