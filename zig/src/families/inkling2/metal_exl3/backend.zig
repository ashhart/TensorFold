//! Inkling 2 Mini behind the lane engine: independent visit state and exact copy-window rollback.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const img = @import("../metal/images.zig");
const Model = @import("model.zig").Model;
const snapshot = @import("snapshot.zig");
const dspark = @import("dspark.zig");
const dspark_state = @import("dspark_state.zig");
const dflash2 = @import("dflash2.zig");
const cfg = @import("../config.zig");
const Profile = @import("profile.zig").Profile;
const be = lanes.backend;

pub const SavedSnap = struct {
    target: snapshot.Snap,
    dspark: ?dspark_state.Snap = null,
};

pub const Options = struct { capacity: usize, streams: u32 = 4, budget: u64, images: ?img.Encoder = null, profile: Profile = Profile.bare() };
pub const ring = 4096;
pub const meta_slots = 64;
pub const Flight = struct { end: u64, cb: mtl.CommandBuffer };
pub const SlotReq = struct { rows: usize, sampling: ?lanes.Sampling, has_masks: bool, has_logprobs: bool, has_penalties: bool = false, has_logit_bias: bool = false };
pub const BatchPlan = struct { mode: fwd.LogitMode, write_logits: bool };

/// The prompt cache gets the bytes left by live streams and never evicts the state being restored.
pub const Room = struct { ctx: *anyopaque, fit: *const fn (ctx: *anyopaque, bytes: u64, restoring: ?*anyopaque, prompt: []const u32) void };

/// The attached drafter as the backend sees it: DSpark's snapshots are per-lane state.
pub const Drafter = union(enum) {
    dspark: *dspark.Drafter,
    dflash2: *dflash2.Drafter,

    pub fn resetLane(d: Drafter, stream: *lanes.Stream) void {
        switch (d) {
            inline else => |x| x.resetLane(stream),
        }
    }

    /// A drafter lane's snap beside the target's: only DSpark keeps one (DFlash2's rings refill).
    pub fn saveSnap(d: Drafter, stream: *lanes.Stream, at: u32, tap: ?mtl.Buffer, start: u64, rows: usize) !?dspark_state.Snap {
        return switch (d) {
            .dspark => |x| try x.saveSnap(stream, at, tap, start, rows),
            .dflash2 => null,
        };
    }

    /// A restored stream's rows are re-fed and absorbed: DFlash2's ring needs no state of its own here.
    pub fn restoreSnap(d: Drafter, stream: *lanes.Stream, snap: ?*const dspark_state.Snap, at: usize) !void {
        switch (d) {
            .dspark => |x| try x.restoreSnap(stream, snap, at),
            .dflash2 => {},
        }
    }

    pub fn snapBytes(d: Drafter, at: usize) u64 {
        return switch (d) {
            .dspark => dspark_state.Snap.bytes(at),
            .dflash2 => 0,
        };
    }
};

/// Mini's four visit taps in checkpoint order; `mtp_config` is optional when using an external drafter (e.g. DFlash2).
pub fn validateTaps(c: *const cfg.Config, taps: []const u32) !void {
    const expected = [_]u32{ 5, 23, 41, 48 };
    if (c.mtp) |mtp| {
        if (mtp.taps_n != expected.len or !std.mem.eql(u32, mtp.taps[0..mtp.taps_n], &expected))
            return error.UnsupportedInkling2Taps;
    }
    if (!std.mem.eql(u32, taps, &expected)) return error.UnsupportedInkling2Taps;
}

/// Drafts a stream of a shared round takes at most: four streams' rows then fill one window's 16.
pub const shared_drafts = 3;
pub const shared_widths = [_]usize{ 4, 8, 12, 16, 24, 32, 48, 64 };

pub const Metal = struct {
    gpa: std.mem.Allocator,
    model: *Model,
    options: Options,
    scratch: st.Scratch,
    prompt: st.Scratch,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *st.Cache) = .empty,
    held: u64 = 0,
    room: ?Room = null,
    tokens: mtl.Buffer,
    flight_meta: mtl.Buffer,
    flights: std.ArrayListUnmanaged(Flight) = .empty,
    next: u64 = 0,
    landed: u64 = 0,
    meta_cursor: usize = 0,
    values: []f32,
    prepared: bool = false,
    sink: ?be.FeatureSink = null,
    /// A forward's ms by window width, timed by `warm`: the depth rule prices a lone stream's drafts with them.
    costs: [st.window_rows]lanes.config.Cost = undefined,
    timed: usize = 0,
    /// Four-stream shared forward ms by total row width, timed by `warm` when multiple streams are admitted.
    shared: [shared_widths.len]lanes.config.Cost = undefined,
    shared_timed: usize = 0,
    prefill_warm_drafter: bool = false,
    tap_gen: u64 = 0,
    drafter: ?Drafter = null,
    /// Defers partial keep commits into next verify CB and consumes GPU-held DFlash2 drafts.
    fuse_cb: bool = false,
    follow: ?mtl.ResidencySet.Follow = null,

    pub fn init(gpa: std.mem.Allocator, model: *Model, options: Options) !*Metal {
        const out = try gpa.create(Metal);
        errdefer gpa.destroy(out);
        const visits: usize = model.weight_plan.n_visits;
        var scratch = try st.Scratch.initFor(model.device, st.batch_rows, st.max_attention_stride, visits, false, false);
        errdefer scratch.deinit();
        var prompt = try st.Scratch.initFor(model.device, model.prompt_rows, @min(st.max_attention_stride, st.globalStride(options.capacity)), visits, model.loop.canOtf(), model.attention.prompt_nax != null);
        errdefer prompt.deinit();
        const tokens = try model.device.buffer(ring * 4, mtl.ResourceOptions.shared);
        errdefer tokens.deinit();
        const flight_meta = try model.device.buffer(meta_slots * @sizeOf(fwd.Meta), mtl.ResourceOptions.shared);
        errdefer flight_meta.deinit();
        const values = try gpa.alloc(f32, model.config.text.unpadded_vocab);
        errdefer gpa.free(values);
        out.* = .{ .gpa = gpa, .model = model, .options = options, .scratch = scratch, .prompt = prompt, .tokens = tokens, .flight_meta = flight_meta, .values = values, .prefill_warm_drafter = options.profile.prefill_warm_drafter };
        return out;
    }

    pub fn deinit(self: *Metal) void {
        while (self.flights.items.len > 0) {
            const f = self.flights.orderedRemove(0);
            f.cb.wait();
            f.cb.release();
        }
        self.flights.deinit(self.gpa);
        var it = self.caches.valueIterator();
        while (it.next()) |cache| {
            cache.*.deinit();
            self.gpa.destroy(cache.*);
        }
        self.caches.deinit(self.gpa);
        self.scratch.deinit();
        self.prompt.deinit();
        self.tokens.deinit();
        self.flight_meta.deinit();
        self.gpa.free(self.values);
        self.gpa.destroy(self);
    }

    pub fn setResident(self: *Metal, hook: ?mtl.ResidencySet.Follow) void {
        self.follow = hook;
        var it = self.caches.valueIterator();
        while (it.next()) |cache| cache.*.setResident(hook);
    }

    pub fn createCache(self: *Metal, capacity: usize) !*st.Cache {
        const cache = try self.gpa.create(st.Cache);
        errdefer self.gpa.destroy(cache);
        cache.* = try st.Cache.initForRing(self.model.device, capacity, &self.model.weight_plan, self.model.slidingRing());
        if (self.follow) |f| cache.setResident(f);
        return cache;
    }

    pub fn facts(self: *const Metal) lanes.Model {
        return .{
            .exact_width = st.window_rows,
            .gpu_tokens = true,
            .hidden_rows = true,
            .batch_rows = st.batch_rows,
            .mtp = false,
            .speculate = false,
            .speculate_early = false,
            .drafts = 1,
            .max_streams = self.options.streams,
            .streams_exact = self.options.streams > 1,
            .window_costs = self.costs[0..self.timed],
            .window_costs_lone = true,
            .shared_costs = self.shared[0..self.shared_timed],
            // Shared rounds draft heads only when shared forward widths were timed (fail-closed otherwise).
            .shared_heads = self.options.streams <= 1 or self.shared_timed > 0,
            .shared_drafts = self.options.profile.shared_drafts,
            .copy_drafts = true,
        };
    }

    pub fn prepareFn(ptr: *anyopaque, taps: []const u32) !void {
        const self = cast(ptr);
        try validateTaps(&self.model.config, taps);
        if (self.prepared) return;
        const device = self.model.device;
        const decode = self.scratch.taps orelse try device.buffer(st.captureBytes(st.batch_rows), mtl.ResourceOptions.shared);
        errdefer if (self.scratch.taps == null) decode.deinit();
        const prompt = self.prompt.taps orelse try device.buffer(st.captureBytes(self.prompt.rows), mtl.ResourceOptions.shared);
        errdefer if (self.prompt.taps == null) prompt.deinit();
        if (self.follow) |f| {
            if (self.scratch.taps == null) f.join(f.ctx, decode);
            if (self.prompt.taps == null) f.join(f.ctx, prompt);
        }
        self.scratch.taps = decode;
        self.prompt.taps = prompt;
        self.prepared = true;
    }

    pub fn featuresFn(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
        const self = cast(ptr);
        try self.drain();
        try validateTaps(&self.model.config, taps);
        if (!self.prepared) return error.UnpreparedInkling2Taps;
        const tp = (try self.cacheOf(stream)).tap;
        const buf = tp.buf orelse return error.Inkling2TapsNotHeld;
        const off = try st.featureOffset(tp, start, count, self.tap_gen);
        return .{ .buffer = @intFromPtr(buf.id), .offset = off, .rows = count, .row_bytes = @intCast(st.feature_row_bytes), .space = .device, .dtype = .bf16 };
    }

    pub fn prefillFeaturesFn(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, sink: be.FeatureSink) !void {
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

    pub fn backend(self: *Metal) be.Backend {
        return .{ .keep_full_lone = true, .ptr = self, .vtable = &.{ .prefill = prefillFn, .prepare_features = prepareFn, .features = featuresFn, .prefill_features = prefillFeaturesFn, .first = firstFn, .first_masked = firstMaskedFn, .queue = queueFn, .read = readFn, .verify = verifyFn, .keep = keepFn, .draft = draftFn, .release = releaseFn, .first_row = firstRowFn, .held = heldFn } };
    }

    pub fn cast(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn cacheOf(self: *Metal, stream: *lanes.Stream) !*st.Cache {
        return self.cacheRaw(stream);
    }

    pub fn cacheRaw(self: *Metal, stream: *lanes.Stream) !*st.Cache {
        return self.caches.get(stream) orelse error.UnknownInklingStream;
    }

    pub fn vocab(self: *const Metal) usize {
        return self.model.config.text.unpadded_vocab;
    }

    pub fn logits(self: *Metal, cache: *st.Cache) []const f32 {
        return cache.logits.slice(f32, self.vocab());
    }

    pub fn draw(self: *Metal, l: []const f32, sampling: ?lanes.Sampling, position: u64, mask: []const u32) !u32 {
        const t = sampled(sampling) orelse {
            if (mask.len == 0) return greedyArgmax(l);
            var best: ?usize = null;
            for (l, 0..) |w, id| {
                if (!lanes.grammar.allows(mask, id)) continue;
                if (best == null or w > l[best.?]) best = id;
            }
            return @intCast(best orelse return error.InklingEmptyTokenMask);
        };
        const values = if (mask.len == 0) l else blk: {
            for (l, self.values, 0..) |w, *v, id| v.* = if (lanes.grammar.allows(mask, id)) w else -std.math.inf(f32);
            break :blk self.values;
        };
        return lanes.gpu_full.draw(self.gpa, values, t, @intCast(position), null);
    }

    pub fn sampled(sampling: ?lanes.Sampling) ?lanes.Sampling {
        const t = sampling orelse return null;
        return if (t.temperature > 0) t else null;
    }

    pub fn take(self: *Metal) u64 {
        const h = self.next;
        self.next += 1;
        return h;
    }

    pub fn put(self: *Metal, token: u32) u64 {
        const h = self.take();
        self.tokens.slice(u32, ring)[h % ring] = token;
        return h;
    }

    pub fn slotOf(self: *Metal, h: u64) st.Ref {
        return .{ .buf = self.tokens, .off = @intCast((h % ring) * 4) };
    }

    pub fn metaOf(self: *Metal, slot: usize) st.Ref {
        return .{ .buf = self.flight_meta, .off = slot * @sizeOf(fwd.Meta) };
    }

    pub fn land(self: *Metal) !void {
        const f = self.flights.orderedRemove(0);
        defer f.cb.release();
        f.cb.wait();
        if (f.cb.failure()) |msg| {
            std.log.err("inkling2_loop step: {s}", .{msg});
            return error.GpuFailed;
        }
        self.landed = @max(self.landed, f.end);
    }

    pub fn flushCommit(self: *Metal, cache: *st.Cache) !void {
        if (cache.deferred_commit == null and cache.deferred_tree == null) return;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = self.model.commandBuffer();
        const e = cb.compute(.concurrent);
        if (cache.deferred_commit) |accepted| fwd.commitHistories(self.model, e, cache, accepted);
        if (cache.deferred_tree) |dt| {
            fwd.commitTreeHistories(self.model, e, cache, dt.conv_idx);
            if (dt.compact_kv) fwd.commitTreeKv(self.model, e, cache, dt.base_pos, dt.path[0..dt.path_len]);
        }
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("inkling2_loop keep commit: {s}", .{msg});
            return error.GpuFailed;
        }
        cache.deferred_commit = null;
        cache.deferred_tree = null;
    }

    pub fn drain(self: *Metal) !void {
        while (self.flights.items.len > 0) try self.land();
    }

    const pf_mod = @import("backend_prefill.zig");
    const vf_mod = @import("backend_verify.zig");
    pub const feed = pf_mod.feed;
    pub const prefillFn = pf_mod.prefillFn;
    pub const restoreSnap = pf_mod.restoreSnap;
    pub const warm = pf_mod.warm;
    pub const now = pf_mod.now;
    pub const snapBytes = pf_mod.snapBytes;
    pub const snapSave = pf_mod.snapSave;
    pub const snapRestore = pf_mod.snapRestore;
    pub const snapDrop = pf_mod.snapDrop;
    pub const firstFn = vf_mod.firstFn;
    pub const firstMaskedFn = vf_mod.firstMaskedFn;
    pub const firstSlot = vf_mod.firstSlot;
    pub const queueFn = vf_mod.queueFn;
    pub const read = vf_mod.read;
    pub const readFn = vf_mod.readFn;
    pub const firstRowFn = vf_mod.firstRowFn;
    pub const verifyFn = vf_mod.verifyFn;
    pub const verifyPlain = vf_mod.verifyPlain;
    pub const keepFn = vf_mod.keepFn;
    pub const draftFn = vf_mod.draftFn;
    pub const heldFn = vf_mod.heldFn;
    pub const releaseFn = vf_mod.releaseFn;
};

const util = @import("backend_prefill.zig");
pub const minMaskWords = util.minMaskWords;
pub const maskStride = util.maskStride;
pub const heldWindowValid = util.heldWindowValid;
pub const planVerifyBatch = util.planVerifyBatch;
pub const greedyArgmax = util.greedyArgmax;
pub const firstLogprobRow = util.firstLogprobRow;
