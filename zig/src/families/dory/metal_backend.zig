//! Dory 1.0 on Metal behind lanes.Backend: per_loop KV caches per stream, pipelined greedy decode, verify windows.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const st = @import("metal_state.zig");
const snap_mod = @import("metal_snap.zig");
const score_mod = @import("metal_score.zig");
const prefill_mod = @import("metal_backend_prefill.zig");
const verify_mod = @import("metal_backend_verify.zig");
const fwd = @import("metal_run.zig");
const Model = @import("metal_model.zig").Model;

const be = lanes.backend;
const gpu_full = lanes.gpu_full;

pub const Options = struct {
    capacity: usize,
    streams: u32 = 4,
    budget: u64,
    r1_cascade: bool = false,
    /// Per-stream external drafter KV bytes (e.g. 2DSD-DFlash NVFP4 rings), included in poolCappedLanes.
    draft_lane_bytes: u64 = 0,
};

pub const Room = struct {
    ctx: *anyopaque,
    fit: *const fn (*anyopaque, u64, ?*anyopaque, []const u32) void,
};

pub const DrafterSnap = struct {
    ctx: *anyopaque,
    bytes: *const fn (*anyopaque, u32) u64,
    save: *const fn (*anyopaque, *lanes.Stream, u32) anyerror!?*anyopaque,
    restore: *const fn (*anyopaque, *lanes.Stream, ?*anyopaque, usize) anyerror!void,
    absorb_tap: *const fn (*anyopaque, *lanes.Stream, be.Features, u64) anyerror!void,
    reset: *const fn (*anyopaque, *lanes.Stream) void,
    release_preopened: *const fn (*anyopaque, *lanes.Stream) void,
    drop: *const fn (*anyopaque, *anyopaque) void,
    set_resident: *const fn (*anyopaque, *anyopaque, ?mtl.ResidencySet.Follow) void,
};

pub const SavedSnap = struct {
    target: snap_mod.Snap,
    dflash: ?*anyopaque = null,
};

pub const ring: usize = 4096;
const shared_widths = [_]usize{ 24, 32, 48, 64, 96, 128 };

const Flight = struct {
    end: u64,
    cb: mtl.CommandBuffer,
};

pub const Fill = struct {
    at: usize = 0,
};

pub const Metal = struct {
    gpa: std.mem.Allocator,
    model: *Model,
    options: Options,
    scratch: st.Scratch,
    /// Lazily allocated on first long prefill (`chunk.len > model.batch_rows`) to save ~550 MB during decode.
    prompt: ?st.Scratch = null,
    /// Lazy grammar bitmask buffer (`batch_rows * words * 4 B`) allocated only when a masked verify batch arrives.
    sample_masks: ?mtl.Buffer = null,
    caches: std.AutoHashMapUnmanaged(*lanes.Stream, *st.Cache) = .empty,
    fills: std.AutoHashMapUnmanaged(*lanes.Stream, Fill) = .empty,
    follow: ?mtl.ResidencySet.Follow = null,
    held_bytes: u64 = 0,
    tokens: mtl.Buffer, // shared u32 [ring]
    next: u64 = 0,
    landed: u64 = 0,
    flights: std.ArrayList(Flight) = .empty,
    values: []f32,
    sink: ?be.FeatureSink = null,
    drafter_snap: ?DrafterSnap = null,
    room: ?Room = null,
    costs: [st.window_rows]lanes.config.Cost = undefined,
    shared_costs: [st.window_rows + shared_widths.len]lanes.config.Cost = undefined,
    shared_costs_len: usize = 0,
    timed: bool = false,
    reuse_r1_prefix: bool = true,
    stats_enabled: bool = false,
    stat_verify_total: u64 = 0,
    stat_verify_reuse: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, model: *Model, options: Options) !*Metal {
        const out = try gpa.create(Metal);
        errdefer gpa.destroy(out);
        const fused = fwd.allFusedExl3(model);
        const cap_blocks = @max(st.neededBlocks(model.config, options.capacity), st.blocksFor(options.capacity));
        var scratch = try st.Scratch.initWith(
            model.device,
            model.config,
            model.batch_rows,
            model.batch_rows,
            model.exl3ScratchBytesFor(model.batch_rows, model.batch_rows),
            .{
                .fused_exl3 = fused,
                .max_blocks = cap_blocks,
                .multi_stream = true,
                .lazy_logits = true,
            },
        );
        errdefer scratch.deinit();
        const tokens = try model.device.buffer(ring * 4, mtl.ResourceOptions.shared);
        errdefer tokens.deinit();
        const values = try gpa.alloc(f32, model.config.vocab);
        errdefer gpa.free(values);
        out.* = .{
            .gpa = gpa,
            .model = model,
            .options = options,
            .scratch = scratch,
            .prompt = null,
            .tokens = tokens,
            .values = values,
            .reuse_r1_prefix = true,
            .stats_enabled = false,
        };
        return out;
    }

    pub fn ensurePrompt(self: *Metal) !*st.Scratch {
        if (self.prompt) |*p| return p;
        const m = self.model;
        var p = try st.Scratch.initWith(
            m.device,
            m.config,
            m.prompt_rows,
            1,
            m.exl3ScratchBytesFor(m.prompt_rows, 1),
            .{
                .skip_decode_parts = m.prompt_attn_m3 and m.prompt_attn != null,
                .fused_exl3 = fwd.allFusedExl3(m),
                .max_blocks = @max(st.neededBlocks(m.config, self.options.capacity), st.blocksFor(self.options.capacity)),
                .multi_stream = false,
                .lazy_logits = true,
            },
        );
        errdefer p.deinit();
        if (self.scratch.taps != null) {
            const tb = self.tapBytes();
            p.taps = try m.device.buffer(@max(m.prompt_rows * tb, 16), mtl.ResourceOptions.shared);
        }
        if (self.follow) |f| p.setResident(f, true);
        self.prompt = p;
        return &self.prompt.?;
    }

    pub fn deinit(self: *Metal) void {
        self.drain() catch {};
        self.flights.deinit(self.gpa);
        self.tokens.deinit();
        self.gpa.free(self.values);
        self.setResident(null);
        var it = self.caches.valueIterator();
        while (it.next()) |cache| {
            cache.*.deinit();
            self.gpa.destroy(cache.*);
        }
        self.caches.deinit(self.gpa);
        self.fills.deinit(self.gpa);
        self.scratch.deinit();
        if (self.prompt) |*p| p.deinit();
        if (self.sample_masks) |b| b.deinit();
        self.gpa.destroy(self);
    }

    pub fn setResident(self: *Metal, hook: ?mtl.ResidencySet.Follow) void {
        if (self.follow) |f| {
            self.scratch.setResident(f, false);
            if (self.prompt) |*p| p.setResident(f, false);
            if (self.sample_masks) |b| f.leave(f.ctx, b);
        }
        self.follow = hook;
        if (hook) |f| {
            self.scratch.setResident(f, true);
            if (self.prompt) |*p| p.setResident(f, true);
            if (self.sample_masks) |b| f.join(f.ctx, b);
        }
        var it = self.caches.valueIterator();
        while (it.next()) |cache| cache.*.setResident(hook);
    }

    pub fn poolCappedLanes(self: *const Metal) u32 {
        const per_stream = st.cacheBytesWithR1(
            self.model.config,
            self.model.sched,
            self.options.capacity,
            self.model.sliding_ring,
            self.options.r1_cascade,
        ) + self.options.draft_lane_bytes;
        const fit: u32 = @intCast(@min(@as(u64, std.math.maxInt(u32)), @max(@as(u64, 1), self.options.budget / @max(per_stream, 1))));
        return @min(self.options.streams, fit);
    }

    pub fn facts(self: *const Metal) lanes.Model {
        return .{
            .exact_width = st.window_rows,
            .gpu_tokens = true,
            .hidden_rows = true,
            .batch_rows = @intCast(self.model.batch_rows),
            .mtp = false,
            .speculate = false,
            .speculate_early = false,
            .drafts = 1,
            .max_streams = self.poolCappedLanes(),
            .streams_exact = true,
            .window_costs = if (self.timed) self.costs[0..st.window_rows] else &.{},
            .shared_costs = if (self.timed) self.shared_costs[0..self.shared_costs_len] else &.{},
        };
    }

    fn msNow() f64 {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
        return @as(f64, @floatFromInt(ts.sec)) * 1e3 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
    }

    pub fn warm(self: *Metal) !void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const b_rows = self.model.batch_rows;
        const prefix: usize = @min(@as(usize, 64), @max(@as(usize, 1), self.model.config.positions -| b_rows));
        var cache = try st.Cache.init(self.model.device, self.model.config, self.model.sched, prefix + b_rows, self.model.sliding_ring);
        defer cache.deinit();
        cache.setResident(self.follow);
        const ids: [st.max_batch_rows]u32 = @splat(1);
        try self.feed(&cache, ids[0..prefix], null);
        for (&self.costs, 1..) |*cost, width| {
            @memcpy(self.scratch.ids.slice(u32, width), ids[0..width]);
            var ms: [3]f64 = undefined;
            for (0..4) |i| {
                cache.len = prefix;
                const t0 = msNow();
                const cb = self.model.queue.commandBuffer();
                try fwd.encode(cb, self.model, &self.scratch, &.{.{ .cache = &cache, .p0 = prefix, .rows = width }}, .{
                    .head0 = 0,
                    .heads = width,
                    .argmax_dst = fwd.b(self.scratch.argmax_id),
                    .taps_dst = if (self.scratch.taps) |tb| fwd.b(tb) else null,
                    .skip_logits = true,
                });
                cb.commit();
                cb.wait();
                if (cb.failure()) |msg| {
                    std.log.err("dory warm failed: {s}", .{msg});
                    return error.GpuFailed;
                }
                if (i > 0) ms[i - 1] = msNow() - t0;
            }
            std.mem.sort(f64, &ms, {}, std.sort.asc(f64));
            cost.* = .{ .width = @intCast(width), .ms = ms[1] };
            self.shared_costs[width - 1] = cost.*;
        }
        var n_shared: usize = st.window_rows;
        for (shared_widths) |width| {
            if (width > b_rows) break;
            const n_segs = (width + st.window_rows - 1) / st.window_rows;
            var segs: [st.max_batch_rows / st.window_rows]fwd.Segment = undefined;
            var rem = width;
            var p_off = prefix;
            for (0..n_segs) |si| {
                const nr = @min(st.window_rows, rem);
                segs[si] = .{ .cache = &cache, .p0 = p_off, .rows = nr };
                p_off += nr;
                rem -= nr;
            }
            @memcpy(self.scratch.ids.slice(u32, width), ids[0..width]);
            var ms: [3]f64 = undefined;
            for (0..4) |i| {
                cache.len = prefix;
                const t0 = msNow();
                const cb = self.model.queue.commandBuffer();
                try fwd.encode(cb, self.model, &self.scratch, segs[0..n_segs], .{
                    .head0 = 0,
                    .heads = width,
                    .argmax_dst = fwd.b(self.scratch.argmax_id),
                    .taps_dst = if (self.scratch.taps) |tb| fwd.b(tb) else null,
                    .skip_logits = true,
                });
                cb.commit();
                cb.wait();
                if (cb.failure()) |msg| {
                    std.log.err("dory warm shared failed: {s}", .{msg});
                    return error.GpuFailed;
                }
                if (i > 0) ms[i - 1] = msNow() - t0;
            }
            std.mem.sort(f64, &ms, {}, std.sort.asc(f64));
            self.shared_costs[n_shared] = .{ .width = @intCast(width), .ms = ms[1] };
            n_shared += 1;
        }
        self.shared_costs_len = n_shared;
        self.timed = true;
        if (n_shared > st.window_rows + 5) {
            std.log.info("dory window costs: 1={d:.2}ms 4={d:.2}ms 8={d:.2}ms 16={d:.2}ms 32={d:.2}ms 64={d:.2}ms 128={d:.2}ms", .{
                self.costs[0].ms,
                self.costs[3].ms,
                self.costs[7].ms,
                self.costs[st.window_rows - 1].ms,
                self.shared_costs[st.window_rows + 1].ms,
                self.shared_costs[st.window_rows + 3].ms,
                self.shared_costs[st.window_rows + 5].ms,
            });
        } else {
            std.log.info("dory window costs: 1={d:.2}ms 4={d:.2}ms 8={d:.2}ms 16={d:.2}ms 32={d:.2}ms 64={d:.2}ms", .{
                self.costs[0].ms,
                self.costs[3].ms,
                self.costs[7].ms,
                self.costs[st.window_rows - 1].ms,
                self.shared_costs[st.window_rows + 1].ms,
                self.shared_costs[st.window_rows + 3].ms,
            });
        }
    }

    pub fn backend(self: *Metal) be.Backend {
        return .{
            .ptr = self,
            .vtable = &.{
                .prefill = prefill_mod.prefillFn,
                .prefill_step = prefill_mod.prefillStepFn,
                .cancel_prefill = prefill_mod.cancelPrefillFn,
                .prepare_features = prepareFn,
                .features = featuresFn,
                .prefill_features = prefillFeaturesFn,
                .first = verify_mod.firstFn,
                .first_masked = verify_mod.firstMaskedFn,
                .queue = verify_mod.queueFn,
                .read = verify_mod.readFn,
                .verify = verify_mod.verifyFn,
                .keep = verify_mod.keepFn,
                .draft = draftFn,
                .release = releaseFn,
                .first_row = verify_mod.firstRowFn,
                .score = scoreFn,
                .decide = decideFn,
                .held = heldFn,
                .reports_fill = true,
            },
        };
    }

    pub fn tapBytes(self: *const Metal) usize {
        return self.model.taps * self.model.config.hidden * 2;
    }

    fn prepareFn(ptr: *anyopaque, taps: []const u32) !void {
        const self = cast(ptr);
        try self.model.setTaps(taps);
        if (self.scratch.taps != null) return;
        const tb = self.tapBytes();
        const opts = mtl.ResourceOptions.shared;
        const decode = try self.model.device.buffer(@max(self.model.batch_rows * tb, 16), opts);
        errdefer decode.deinit();
        self.scratch.taps = decode;
        if (self.follow) |f| f.join(f.ctx, decode);
        if (self.prompt) |*p| {
            const p_taps = try self.model.device.buffer(@max(self.model.prompt_rows * tb, 16), opts);
            p.taps = p_taps;
            if (self.follow) |f| f.join(f.ctx, p_taps);
        }
    }

    fn featuresFn(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
        const self = cast(ptr);
        const tp = (try self.cacheOf(stream)).tap;
        if (taps.len != self.model.taps or tp.buf == null) return error.UnpreparedDoryTaps;
        if (count == 0 or start < tp.start or start + count > tp.start + tp.rows) return error.DoryTapsNotHeld;
        const width = self.tapBytes();
        return .{
            .buffer = @intFromPtr(tp.buf.?.id),
            .offset = tp.off + @as(usize, @intCast(start - tp.start)) * width,
            .rows = count,
            .row_bytes = @intCast(width),
            .space = .device,
            .dtype = .bf16,
        };
    }

    fn prefillFeaturesFn(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, sink: be.FeatureSink) !void {
        const self = cast(ptr);
        if (taps.len != self.model.taps) return error.UnpreparedDoryTaps;
        self.sink = sink;
        defer self.sink = null;
        return prefill_mod.prefillFn(ptr, stream);
    }

    pub fn cast(ptr: *anyopaque) *Metal {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn cacheFor(self: *Metal, stream: *lanes.Stream) !*st.Cache {
        return self.cacheOf(stream);
    }

    pub fn drainInFlight(self: *Metal) !void {
        try self.drain();
    }

    pub fn cacheOf(self: *Metal, stream: *lanes.Stream) !*st.Cache {
        return self.caches.get(stream) orelse error.UnknownDoryStream;
    }

    pub fn logits(self: *const Metal, cache: *st.Cache) []const f32 {
        return cache.logits.slice(f32, self.model.config.vocab);
    }

    pub fn sampled(sampling: ?lanes.Sampling) ?lanes.Sampling {
        const t = sampling orelse return null;
        return if (t.temperature > 0) t else null;
    }

    pub fn draw(self: *Metal, l: []const f32, sampling: ?lanes.Sampling, position: u64, mask: []const u32) !u32 {
        const t = sampled(sampling) orelse {
            var best: ?usize = null;
            for (l, 0..) |v, id| {
                if (mask.len > 0 and !lanes.grammar.allows(mask, id)) continue;
                if (best == null or v > l[best.?]) best = id;
            }
            return @intCast(best orelse 0);
        };
        for (l, self.values, 0..) |v, *dst, id| {
            dst.* = if (mask.len > 0 and !lanes.grammar.allows(mask, id)) -std.math.inf(f32) else v;
        }
        return gpu_full.draw(self.gpa, self.values, t, @intCast(position), null);
    }

    pub fn take(self: *Metal, n: usize) u64 {
        if (self.next % ring + n > ring) self.next += ring - self.next % ring;
        const h = self.next;
        self.next += n;
        return h;
    }

    pub fn slotOf(self: *Metal, h: u64) fwd.B {
        return .{ .buf = self.tokens, .off = @intCast(h % ring * 4) };
    }

    pub fn land(self: *Metal) !void {
        const f = self.flights.orderedRemove(0);
        defer f.cb.release();
        f.cb.wait();
        if (f.cb.failure()) |msg| {
            std.log.err("dory step failed: {s}", .{msg});
            return error.GpuFailed;
        }
        self.landed = @max(self.landed, f.end);
    }

    pub fn drain(self: *Metal) !void {
        while (self.flights.items.len > 0) try self.land();
    }

    pub fn ensureSampleMasks(self: *Metal, words: usize) !mtl.Buffer {
        const need = @max(self.model.batch_rows * words * 4, 16);
        if (self.sample_masks) |b| if (b.length() >= need) return b;
        const buf = try self.model.device.buffer(need, mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        if (self.sample_masks) |old| {
            if (self.follow) |f| f.leave(f.ctx, old);
            old.deinit();
        }
        if (self.follow) |f| f.join(f.ctx, buf);
        self.sample_masks = buf;
        return buf;
    }

    pub fn feed(self: *Metal, cache: *st.Cache, ids: []const u32, stream: ?*lanes.Stream) !void {
        return prefill_mod.feed(self, cache, ids, stream);
    }

    fn scoreFn(ptr: *anyopaque, prompt: []const u32, labels: []const u32, out_logits: []f64, mass: bool) !f64 {
        return score_mod.score(cast(ptr), prompt, labels, out_logits, mass);
    }

    fn decideFn(ptr: *anyopaque, trunk: []const u32, branches: []const []const u32, counts: []const usize, labels: []const u32, out_logits: []f64, problem: *[]const u8) !void {
        return score_mod.decide(cast(ptr), trunk, branches, counts, labels, out_logits, problem);
    }

    fn draftFn(_: *anyopaque, requests: []const be.DraftRequest) !void {
        for (requests) |r| if (r.depth != 0) return error.DoryHasNoDraftHead;
    }

    fn heldFn(_: *anyopaque, _: *lanes.Stream, out: []u32) !void {
        if (out.len > 0) return error.DoryDraftsNotHeld;
    }

    fn releaseFn(ptr: *anyopaque, stream: *lanes.Stream) void {
        const self = cast(ptr);
        self.drain() catch |err| std.log.err("dory: step in flight failed at release: {s}", .{@errorName(err)});
        prefill_mod.drop(self, stream);
    }

    pub fn restoreSnap(self: *Metal, cache: *st.Cache, stream: *lanes.Stream, sn: *const SavedSnap) !void {
        if (self.drafter_snap) |ds| try ds.restore(ds.ctx, stream, sn.dflash, sn.target.at);
        try snap_mod.restore(self.gpa, self.model.queue, self.model.config, self.model.sched, &sn.target, cache);
    }

    pub fn snapBytes(ptr: *anyopaque, at: u32) u64 {
        const self = cast(ptr);
        const base = snap_mod.bytes(self.model.config, self.model.sched, at);
        return base + if (self.drafter_snap) |ds| ds.bytes(ds.ctx, at) else 0;
    }

    pub fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!*anyopaque {
        const self = cast(ptr);
        try self.drain();
        const stream: *lanes.Stream = @ptrCast(@alignCast(owner orelse return error.NoStream));
        const cache = try self.cacheOf(stream);
        if (cache.len != at) return error.SnapshotOutOfStep;
        const sn = try self.gpa.create(SavedSnap);
        errdefer self.gpa.destroy(sn);
        sn.* = .{ .target = try snap_mod.save(self.gpa, self.model.device, self.model.queue, self.model.config, self.model.sched, cache) };
        errdefer sn.target.deinit();
        if (self.drafter_snap) |ds| {
            sn.dflash = try ds.save(ds.ctx, stream, at);
            errdefer if (sn.dflash) |df| ds.drop(ds.ctx, df);
        }
        if (self.follow) |f| {
            sn.target.setResident(f);
            if (self.drafter_snap) |ds| if (sn.dflash) |df| ds.set_resident(ds.ctx, df, f);
        }
        return sn;
    }

    pub fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {
        return error.BackendRestores;
    }

    pub fn snapDrop(ptr: *anyopaque, saved: *anyopaque) void {
        const self = cast(ptr);
        const sn: *SavedSnap = @ptrCast(@alignCast(saved));
        if (sn.dflash) |df| {
            if (self.drafter_snap) |ds| ds.drop(ds.ctx, df);
        }
        sn.target.deinit();
        self.gpa.destroy(sn);
    }
};
