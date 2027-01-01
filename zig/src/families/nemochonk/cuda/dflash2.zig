//! Native CUDA SM12.1 LBF11 DFlash2 drafter for NemoChonk-Nano-95B implementing `lanes.drafter.Drafter`.
const std = @import("std");
const sys = @import("sys").c;
const cuda = @import("cuda");
const lanes = @import("lanes");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const dw = @import("dflash2_weights.zig");
const dk = @import("dflash2_kernels.zig");
const dfwd = @import("dflash2_forward.zig");
const st = @import("dflash2_state.zig");
const backend_taps = @import("backend_taps.zig");
const snapshot_mod = @import("snapshot.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ref = kernels.Ref;

// Measured exact LBF11 + native MXFP4 target verify costs (ms) for rows = 1..16 on Blackwell SM12.1.
const verify_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 26.56 },
    .{ .width = 2, .ms = 30.13 },
    .{ .width = 3, .ms = 32.70 },
    .{ .width = 4, .ms = 34.39 },
    .{ .width = 5, .ms = 37.56 },
    .{ .width = 6, .ms = 40.00 },
    .{ .width = 8, .ms = 44.77 },
    .{ .width = 12, .ms = 61.05 },
    .{ .width = 16, .ms = 64.92 },
};

const draft_prior = [_]f64{ 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.16 };

fn nowMs() f64 {
    var ts: sys.timespec = undefined;
    _ = sys.clock_gettime(sys.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1e3 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}

pub const Options = struct {
    /// Use exact BF16 UTF-8 shortlist (`target.head.draft_lm_head` + LUT) inside drafter only (zero lossy quant).
    use_shortlist: bool = true,
    shortlist_vocab: u32 = 65536,
    tree_mode: bool = true,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    ctx: cuda.Context,
    stream: cuda.Stream,
    k: *const kernels.Kernels,
    target: *const weights.Model,
    loaded: dw.Loaded,
    funcs: dk.Funcs,
    scratch: st.Scratch,
    lanes: std.AutoHashMapUnmanaged(*Stream, *st.Lane) = .empty,
    free_lanes: [2]?*st.Lane = .{ null, null },
    use_shortlist: bool = true,
    shortlist_vocab: u32 = 65536,
    tree_mode: bool = true,
    step_ms: f64 = 0.40,
    block_ms: f64 = 0,

    fn ensureCtx(self: *const Drafter) !void {
        if (cuda.launch.currentContext() == self.ctx.handle and cuda.copy_source.current() == self.ctx.handle) return;
        try self.d.check(self.d.api.cuCtxSetCurrent(self.ctx.handle), "cuCtxSetCurrent");
        cuda.launch.setCurrentContext(self.ctx.handle);
        cuda.copy_source.setCurrent(self.ctx.handle);
    }

    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, ctx: cuda.Context, stream: cuda.Stream, k: *const kernels.Kernels, target: *const weights.Model, dir: []const u8, opts: Options) !*Drafter {
        const self = try gpa.create(Drafter);
        errdefer gpa.destroy(self);

        var loaded = try dw.load(gpa, io, d, stream, k, &target.c, dir);
        errdefer loaded.deinit();
        const funcs = k.df2;
        const use_short = opts.use_shortlist and target.head.draft_lm_head != null;
        const short_v: u32 = if (use_short) @min(opts.shortlist_vocab, target.head.draft_lm_head.?.rows()) else target.c.vocab;
        const head_vocab: u32 = if (use_short) short_v else target.c.vocab;
        var scratch = try st.Scratch.init(d, &loaded.config, head_vocab);
        errdefer scratch.deinit();

        self.* = .{
            .gpa = gpa,
            .d = d,
            .ctx = ctx,
            .stream = stream,
            .k = k,
            .target = target,
            .loaded = loaded,
            .funcs = funcs,
            .scratch = scratch,
            .use_shortlist = use_short,
            .shortlist_vocab = short_v,
            .tree_mode = opts.tree_mode,
        };
        try self.warm();
        std.log.info("nemochonk_cuda DFlash2: loaded {s} (layers={d}, block={d}, top_k={d}, tree={}, shortlist={}/{d}, block_ms={d:.2}, vram={d:.2} GiB)", .{
            dir,                                                                     self.loaded.config.layers, self.loaded.config.block, self.loaded.config.top,
            self.tree_mode,                                                          self.use_shortlist,        head_vocab,               self.block_ms,
            @as(f64, @floatFromInt(self.fixedBytes())) / (1024.0 * 1024.0 * 1024.0),
        });
        return self;
    }

    pub fn deinit(self: *Drafter) void {
        self.ensureCtx() catch {};
        var it = self.lanes.valueIterator();
        while (it.next()) |lp| self.dropLane(lp.*);
        self.lanes.deinit(self.gpa);
        for (&self.free_lanes) |*slot| if (slot.*) |fl| {
            self.dropLane(fl);
            slot.* = null;
        };
        self.scratch.deinit();
        self.loaded.deinit();
        self.gpa.destroy(self);
    }

    pub fn fixedBytes(self: *const Drafter) u64 {
        return self.loaded.fixedBytes() + self.scratch.total_bytes;
    }

    pub fn drafter(self: *Drafter) dr.Drafter {
        return .{
            .kind = "DFlash2",
            .fresh_only = false,
            .ptr = self,
            .vtable = &.{
                .taps = tapsFn,
                .facts = factsFn,
                .open = openFn,
                .absorb = absorbFn,
                .hold = holdFn,
                .draft_round = draftRoundFn,
                .clear_proposals = clearProposalsFn,
                .held = heldFn,
                .tree = treeFn,
                .chances = chancesFn,
                .release = releaseFn,
            },
        };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(ptr: *anyopaque) []const u32 {
        return cast(ptr).loaded.config.tapSlice();
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const self = cast(ptr);
        const depth = self.loaded.config.block - 1;
        return .{
            .fixed_block = true,
            .depth = depth,
            .step_ms = self.step_ms,
            .prior = draft_prior[0..@min(depth, draft_prior.len)],
            .plain_guard = false,
            .tree_nodes = if (self.tree_mode) depth else 0,
            .chances = true,
            .slack = depth,
            .copy_first = false,
            .stream_bytes = @intCast(st.Lane.streamBytes(&self.loaded.config)),
            .window_costs = &verify_window_costs,
            .lane_costs = &verify_window_costs,
            .prefill_warm_last_row = true,
        };
    }

    fn dropLane(self: *Drafter, l: *st.Lane) void {
        l.deinit();
        self.gpa.destroy(l);
    }

    fn borrowLane(self: *Drafter) !*st.Lane {
        for (&self.free_lanes) |*slot| if (slot.*) |fl| {
            slot.* = null;
            fl.clear();
            fl.opened_early = false;
            return fl;
        };
        const l = try self.gpa.create(st.Lane);
        l.* = .{};
        return l;
    }

    fn recycleLane(self: *Drafter, l: *st.Lane) void {
        if (l.made) {
            for (&self.free_lanes) |*slot| if (slot.* == null) {
                l.clear();
                l.opened_early = false;
                slot.* = l;
                return;
            };
        }
        self.dropLane(l);
    }

    fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        const self = cast(ptr);
        if (self.lanes.get(s)) |l| {
            if (l.opened_early) {
                l.opened_early = false;
                return;
            }
            return error.DraftStreamOpen;
        }
        const l = try self.borrowLane();
        errdefer self.recycleLane(l);
        try self.lanes.put(self.gpa, s, l);
    }

    pub fn releaseStream(ptr: *anyopaque, s: *Stream) void {
        const self = cast(ptr);
        self.ensureCtx() catch {};
        if (self.lanes.fetchRemove(s)) |entry| self.recycleLane(entry.value);
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        releaseStream(ptr, s);
    }

    pub fn snapBytes(self: *const Drafter, at_pos: u32) u64 {
        return st.Snap.byteLen(&self.loaded.config, at_pos);
    }

    /// Capture DFlash2 KV rings at `at_pos` (absorbing any pending prefill-chunk taps first if needed).
    pub fn snapSave(self: *Drafter, a: std.mem.Allocator, s: *Stream, at_pos: u32, taps: ?*const backend_taps.TapStore, slot: u32) !?st.Snap {
        if (at_pos == 0) return null;
        try self.ensureCtx();
        var l = self.lanes.get(s);
        if (l == null) {
            const ts = taps orelse return null;
            _ = ts.view(slot, self.loaded.config.tapSlice(), 0, at_pos) catch return null;
            const nl = try self.borrowLane();
            errdefer self.recycleLane(nl);
            nl.opened_early = true;
            try self.lanes.put(self.gpa, s, nl);
            l = nl;
        }
        const lane = l.?;
        try lane.makeRings(self.d, &self.loaded.config);
        if (lane.end < at_pos) {
            const ts = taps orelse return null;
            const f = ts.view(slot, self.loaded.config.tapSlice(), lane.end, @intCast(at_pos - lane.end)) catch return null;
            const item = [_]dr.Absorb{.{ .stream = s, .features = f, .start = lane.end, .follow = &.{}, .prompt = false }};
            try absorbFn(self, &item);
        }
        if (lane.end != at_pos) return null;
        return try st.Snap.capture(a, self.stream, &self.loaded.config, lane);
    }

    /// Callback wired into CudaBackend.acquire() so s.reuse.saved restores DFlash2 KV rings beside target KV.
    pub fn restoreFromSnap(ptr: *anyopaque, s: *Stream, snap: *const snapshot_mod.Snap) anyerror!void {
        const self = cast(ptr);
        if (snap.at == 0) return;
        if (snap.df2) |*df2| return self.snapRestore(s, df2);
        if (s.drafts) return error.SnapshotIncompatible;
    }

    /// Restore DFlash2 KV rings for `s` from a saved prompt-cache snapshot before prefill begins.
    pub fn snapRestore(self: *Drafter, s: *Stream, snap: *const st.Snap) !void {
        try self.ensureCtx();
        const lane = self.lanes.get(s) orelse blk: {
            const nl = try self.borrowLane();
            errdefer self.recycleLane(nl);
            nl.opened_early = true;
            try self.lanes.put(self.gpa, s, nl);
            break :blk nl;
        };
        try lane.makeRings(self.d, &self.loaded.config);
        try snap.restore(self.stream, &self.loaded.config, lane);
    }

    fn clearProposalsFn(ptr: *anyopaque, s: *Stream) void {
        if (cast(ptr).lanes.get(s)) |l| {
            l.held_len = 0;
            l.probs_valid = false;
            l.sampled = false;
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const self = cast(ptr);
        for (streams, out) |s, dst| {
            const l = self.lanes.get(s) orelse return error.DraftStreamUnknown;
            if (dst.len > l.held_len) return error.DraftHeldFewer;
            @memcpy(dst, l.held[0..dst.len]);
        }
    }

    fn treeFn(ptr: *anyopaque, s: *Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
        const self = cast(ptr);
        if (!self.tree_mode) return null;
        const l = self.lanes.get(s) orelse return null;
        if (l.held_len == 0) return null;
        const n: usize = l.held_len;
        const toks = try gpa.dupe(u32, l.held[0..n]);
        errdefer gpa.free(toks);
        const pars = try gpa.dupe(i32, l.parents[0..n]);
        return .{ .count = l.held_len, .tokens = toks, .parents = pars };
    }

    fn chancesFn(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const self = cast(ptr);
        const l = self.lanes.get(s) orelse return false;
        if (l.held_len == 0 or !l.probs_valid or out.len > l.held_len) return false;
        if (self.tree_mode) {
            for (out, l.probs[0..out.len]) |*o, p| o.* = @as(f64, p);
        } else {
            var reach: f64 = 1.0;
            for (out, l.probs[0..out.len]) |*o, p| {
                reach *= @as(f64, p);
                o.* = reach;
            }
        }
        return true;
    }

    fn runCtx(self: *const Drafter) dfwd.RunCtx {
        const multi = self.lanes.count() > 1;
        return .{
            .k = self.k,
            .target = self.target,
            .config = &self.loaded.config,
            .weights = &self.loaded.weights,
            .funcs = &self.funcs,
            .scratch = &self.scratch,
            .use_shortlist = self.use_shortlist,
            .shortlist_vocab = self.shortlist_vocab,
            .tree_mode = self.tree_mode,
            .root_branch = if (multi) 1 else 8,
            .deep_branch = if (multi) 1 else 4,
        };
    }

    pub fn absorbRows(self: *const Drafter, l: *const st.Lane, taps: Ref, start: u64, rows: u32) !void {
        try dfwd.absorbRows(self.runCtx(), self.stream, l, taps, start, rows);
    }

    pub fn encodeBlock(self: *const Drafter, l: *const st.Lane, pending: u32, anchor: u64, inv_t: f32) !void {
        try dfwd.encodeBlock(self.runCtx(), self.stream, l, pending, anchor, inv_t);
    }

    fn validateAbsorbItems(self: *Drafter, items: []const dr.Absorb) !void {
        const c = &self.loaded.config;
        const row_bytes: usize = @as(usize, c.tapWidth()) * 2;
        for (items) |it| {
            const l = self.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
            try l.makeRings(self.d, c);
            const f = it.features;
            if (f.space != .device or f.dtype != .bf16 or f.row_bytes != row_bytes or f.rows == 0)
                return error.DraftFeaturesUnsupported;
            if (it.rows) |rs| {
                if (rs.len == 0 or rs.len > c.block) return error.DraftFeaturesUnsupported;
                for (rs) |r| if (r >= f.rows) return error.DraftFeaturesUnsupported;
            }
        }
    }

    fn encodeAbsorbItems(self: *Drafter, items: []const dr.Absorb) !void {
        const c = &self.loaded.config;
        const row_bytes: usize = @as(usize, c.tapWidth()) * 2;
        const keep_window: u64 = c.maxSpan() + c.block;
        for (items) |it| {
            const l = self.lanes.get(it.stream).?;
            const f = it.features;
            const n_rows: u32 = if (it.rows) |rs| @intCast(rs.len) else f.rows;
            const end = it.start + n_rows;
            if (l.end >= end and l.from <= it.start) continue;
            if (it.start > l.end or l.end == 0) l.from = it.start;
            if (it.rows) |rs| {
                try st.gatherTapRows(self.d, self.stream, self.scratch.tap_gather, f.buffer, f.offset, row_bytes, rs);
                try self.absorbRows(l, self.scratch.ref("tap_gather"), it.start, n_rows);
            } else {
                var keep_from = if (it.prompt) @max(it.start, it.stream.prompt_len -| keep_window) else it.start;
                if (l.end > keep_from and l.end < end and l.from <= keep_from) keep_from = l.end;
                if (keep_from > it.start and l.end <= it.start) l.from = @max(l.from, keep_from);
                var pos = keep_from;
                while (pos < end) {
                    const rows: u32 = @intCast(@min(st.absorb_rows, end - pos));
                    const off = f.offset + @as(usize, @intCast(pos - it.start)) * row_bytes;
                    try self.absorbRows(l, .{ .ptr = f.buffer + off }, pos, rows);
                    pos += rows;
                }
            }
            l.end = end;
            l.held_len = 0;
            l.probs_valid = false;
            l.sampled = false;
        }
    }

    fn finishHold(self: *Drafter, l: *st.Lane, it: dr.Hold) !void {
        const c = &self.loaded.config;
        const slots = c.block - 1;
        const cap: usize = @min(it.depth, slots);
        const h_seq = self.scratch.h_seq.slice(u32)[0..c.block];
        const h_probs = self.scratch.h_probs.slice(f32)[0..slots];
        const h_tp = self.scratch.h_tree_parents.slice(i32)[0..c.block];
        try self.d.check(self.d.api.cuMemcpyDtoHAsync_v2(h_seq.ptr, self.scratch.seq.ptr, c.block * 4, self.stream.handle), "cuMemcpyDtoHAsync");
        try self.d.check(self.d.api.cuMemcpyDtoHAsync_v2(h_probs.ptr, self.scratch.probs.ptr, slots * 4, self.stream.handle), "cuMemcpyDtoHAsync");
        if (self.tree_mode) {
            try self.d.check(self.d.api.cuMemcpyDtoHAsync_v2(h_tp.ptr, self.scratch.tree_parents.ptr, c.block * 4, self.stream.handle), "cuMemcpyDtoHAsync");
        }
        try self.stream.synchronize();
        var depth: usize = cap;
        if (self.tree_mode) {
            const raw_cnt: usize = @intCast(@max(0, h_tp[15]));
            depth = @min(raw_cnt, cap);
            @memcpy(l.parents[0..depth], h_tp[0..depth]);
        } else {
            for (0..depth) |i| l.parents[i] = @as(i32, @intCast(i)) - 1;
        }
        for (h_seq[1..][0..depth], l.held[0..depth]) |tok, *dst| {
            if (tok >= c.vocab) return error.DraftNonfinite;
            dst.* = tok;
        }
        l.sampled = if (it.sampling) |sp| sp.temperature > 0 else false;
        @memcpy(l.probs[0..depth], h_probs[0..depth]);
        l.probs_valid = true;
        l.held_len = @intCast(depth);
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const self = cast(ptr);
        if (items.len == 0) return;
        if (items.len > 1) {
            for (items) |it| try absorbFn(ptr, &.{it});
            return;
        }
        try self.ensureCtx();
        try self.validateAbsorbItems(items);
        try self.encodeAbsorbItems(items);
        try self.stream.synchronize();
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const self = cast(ptr);
        try self.ensureCtx();
        for (items) |it| {
            const l = self.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
            try l.makeRings(self.d, &self.loaded.config);
            if (it.depth == 0 or it.position == 0) return error.DraftDepth;
            const anchor = it.position - 1;
            if (l.end != anchor) return error.DraftContextGap;
            const inv_t: f32 = if (it.sampling) |sp| (if (sp.temperature > 0) @floatCast(1.0 / @max(sp.temperature, 1e-6)) else 1.0) else 1.0;
            try self.encodeBlock(l, it.pending, anchor, inv_t);
            try self.finishHold(l, it);
        }
    }

    fn draftRoundFn(ptr: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) anyerror!void {
        const self = cast(ptr);
        try self.ensureCtx();
        if (holds.len == 1 and absorbs.len <= 1) {
            const it = holds[0];
            const l = self.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
            try l.makeRings(self.d, &self.loaded.config);
            if (it.depth == 0 or it.position == 0) return error.DraftDepth;
            const anchor = it.position - 1;
            if (absorbs.len == 1) {
                try self.validateAbsorbItems(absorbs);
                const a_n: u32 = if (absorbs[0].rows) |rs| @intCast(rs.len) else absorbs[0].features.rows;
                const end_after = if (absorbs[0].stream == it.stream) absorbs[0].start + a_n else l.end;
                if (end_after != anchor) return error.DraftContextGap;
                try self.encodeAbsorbItems(absorbs);
            } else if (l.end != anchor) return error.DraftContextGap;
            const inv_t: f32 = if (it.sampling) |sp| (if (sp.temperature > 0) @floatCast(1.0 / @max(sp.temperature, 1e-6)) else 1.0) else 1.0;
            try self.encodeBlock(l, it.pending, anchor, inv_t);
            try self.finishHold(l, it);
            return;
        }
        if (absorbs.len > 0) try absorbFn(ptr, absorbs);
        if (holds.len > 0) try holdFn(ptr, holds);
    }

    fn warm(self: *Drafter) !void {
        const l = try self.borrowLane();
        defer self.recycleLane(l);
        try l.makeRings(self.d, &self.loaded.config);
        var best: f64 = std.math.inf(f64);
        for (0..12) |run| {
            const t0 = nowMs();
            try self.encodeBlock(l, 2, 0, 1.0);
            try self.stream.synchronize();
            const dt = nowMs() - t0;
            if (run >= 5 and dt < best) best = dt;
        }
        self.block_ms = best;
        self.step_ms = best / @as(f64, @floatFromInt(self.loaded.config.block - 1));
    }
};

test "dflash2 monotonic clock returns finite non-decreasing milliseconds" {
    const t0 = nowMs();
    const t1 = nowMs();
    try std.testing.expect(std.math.isFinite(t0));
    try std.testing.expect(std.math.isFinite(t1));
    try std.testing.expect(t1 >= t0);
}
