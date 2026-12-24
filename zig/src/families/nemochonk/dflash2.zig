//! Native Metal 4 LBF11 DFlash2 drafter for NemoChonk-Nano-95B implementing `lanes.drafter.Drafter`.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const sioq_k = @import("sioq.zig");
const dw = @import("dflash2_weights.zig");
const dk = @import("dflash2_kernels.zig");
const dfwd = @import("dflash2_forward.zig");
const st = @import("dflash2_state.zig");
const backend_taps = @import("backend_taps.zig");
const snapshot_mod = @import("snapshot.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ref = kernels.Ref;

const dprobs = @import("dflash2_probs.zig");
const verify_window_costs = dprobs.verify_window_costs;
const sioq_verify_window_costs = dprobs.sioq_verify_window_costs;
const flash_verify_window_costs = dprobs.flash_verify_window_costs;
const draft_prior = dprobs.draft_prior;
const nowMs = dprobs.nowMs;

fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}

pub const Options = struct {
    /// Use exact BF16 ASCII_64K shortlist (`target.head.draft_head` + LUT) inside drafter only (zero lossy quant).
    use_shortlist: bool = false,
    shortlist_vocab: u32 = 65536,
    prefer_lbf11_nax: bool = true,
    tree_mode: bool = true,
};

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    target: *const weights.Model,
    loaded: dw.Loaded,
    pipes: dk.Pipelines,
    scratch: st.Scratch,
    sioq_sc: ?sioq_k.Scratch = null,
    snap_stage: ?mtl.Buffer = null,
    resident: ?mtl.ResidencySet = null,
    lanes: std.AutoHashMapUnmanaged(*Stream, *st.Lane) = .empty,
    free_lanes: [2]?*st.Lane = .{ null, null },
    use_shortlist: bool = false,
    shortlist_vocab: u32 = 65536,
    prefer_lbf11_nax: bool = true,
    tree_mode: bool = true,
    step_ms: f64 = 0.12,
    block_ms: f64 = 0,

    pub const ShortlistChoice = @import("backend_sioq.zig").ShortlistChoice;
    pub const resolveShortlist = @import("backend_sioq.zig").resolveDflash2Shortlist;

    pub fn init(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, lib: mtl.Library, k: *const kernels.Kernels, target: *const weights.Model, dir: []const u8, opts: Options) !*Drafter {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        const load_q = try device.queue();
        defer load_q.deinit();
        var loaded = try dw.load(gpa, io, device, load_q, k, &target.c, dir);
        errdefer loaded.deinit();
        const pipes = try dk.Pipelines.load(device, lib);
        errdefer {
            var tmp = pipes;
            tmp.deinit();
        }
        try dw.buildWaveEsc(&loaded, device, load_q, pipes.lbf11_wave_esc);
        const is_sioq_head = (target.head.draft_head.sioq != null or target.head.lm_head.sioq != null);
        const sc_choice = resolveShortlist(opts.use_shortlist, opts.shortlist_vocab, target.c.vocab, target.head.draft_head.N, is_sioq_head);
        const use_short = sc_choice.use;
        const short_v: u32 = @min(opts.shortlist_vocab, target.head.draft_head.N);
        const head_vocab: u32 = sc_choice.vocab;
        const scratch = try st.Scratch.init(device, &loaded.config, head_vocab);
        errdefer {
            var tmp = scratch;
            tmp.deinit();
        }
        var sioq_sc: ?sioq_k.Scratch = if (is_sioq_head)
            try sioq_k.Scratch.init(device, loaded.config.block - 1, target.c.hidden, head_vocab, loaded.config.block - 1, head_vocab)
        else
            null;
        errdefer if (sioq_sc) |*sq| sq.deinit();

        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(gpa);
        try loaded.buffers(&bufs, gpa);
        try scratch.buffers(&bufs, gpa);
        if (sioq_sc) |*sq| try sq.appendBuffers(&bufs, gpa);
        if (target.head.short_to_vocab) |lut| try bufs.append(gpa, lut);

        const resident = device.residencySet(bufs.items.len + 64) catch null;
        errdefer if (resident) |r| r.deinit();
        if (resident) |r| {
            for (bufs.items) |b| r.add(b);
            r.commit();
            r.requestResidency();
            queue.addResidencySet(r);
        }

        d.* = .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .k = k,
            .target = target,
            .loaded = loaded,
            .pipes = pipes,
            .scratch = scratch,
            .sioq_sc = sioq_sc,
            .resident = resident,
            .use_shortlist = use_short,
            .shortlist_vocab = short_v,
            .prefer_lbf11_nax = opts.prefer_lbf11_nax,
            .tree_mode = opts.tree_mode,
        };
        try d.warm();
        std.log.info("nemochonk DFlash2: loaded {s} (layers={d}, block={d}, top_k={d}, tree={}, raw_tap={}, shortlist={}/{d}, block_ms={d:.2})", .{
            dir, d.loaded.config.layers, d.loaded.config.block, d.loaded.config.top, d.tree_mode, d.loaded.config.raw_wide_readout, d.use_shortlist, head_vocab, d.block_ms,
        });
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        var it = d.lanes.valueIterator();
        while (it.next()) |lp| d.dropLane(lp.*);
        d.lanes.deinit(d.gpa);
        for (&d.free_lanes) |*slot| if (slot.*) |fl| {
            d.dropLane(fl);
            slot.* = null;
        };
        if (d.resident) |r| {
            d.queue.removeResidencySet(r);
            r.deinit();
        }
        if (d.snap_stage) |b| b.deinit();
        if (d.sioq_sc) |*sq| sq.deinit();
        d.scratch.deinit();
        d.pipes.deinit();
        d.loaded.deinit();
        d.gpa.destroy(d);
    }

    pub fn fixedBytes(d: *const Drafter) u64 {
        const hv: u32 = if (d.use_shortlist) d.shortlist_vocab else d.target.c.vocab;
        return d.loaded.fixedBytes() + st.Scratch.totalBytes(&d.loaded.config, hv);
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{
            .kind = "DFlash2",
            .fresh_only = false,
            .ptr = d,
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
        const d = cast(ptr);
        const depth = d.loaded.config.block - 1;
        const costs: []const lanes.config.Cost = if (d.loaded.config.hidden >= 4096) &flash_verify_window_costs else if (d.sioq_sc != null) &sioq_verify_window_costs else &verify_window_costs;
        return .{ .fixed_block = true, .depth = depth, .step_ms = d.step_ms, .prior = draft_prior[0..@min(depth, draft_prior.len)], .plain_guard = (d.sioq_sc != null), .tree_nodes = if (d.tree_mode) depth else 0, .chances = true, .slack = depth, .copy_first = false, .stream_bytes = @intCast(st.Lane.streamBytes(&d.loaded.config)), .window_costs = costs, .lane_costs = costs, .prefill_warm_last_row = true };
    }

    fn ensureRings(d: *Drafter, l: *st.Lane) !void {
        if (l.made) return;
        try l.makeRings(d.device, &d.loaded.config);
        if (d.resident) |r| {
            for (0..l.layers) |i| {
                r.add(l.k[i]);
                r.add(l.v[i]);
            }
            r.commit();
        }
    }

    fn dropLane(d: *Drafter, l: *st.Lane) void {
        if (l.made) if (d.resident) |r| {
            for (0..l.layers) |i| {
                r.remove(l.k[i]);
                r.remove(l.v[i]);
            }
            r.commit();
        };
        l.deinit();
        d.gpa.destroy(l);
    }

    fn borrowLane(d: *Drafter) !*st.Lane {
        for (&d.free_lanes) |*slot| if (slot.*) |fl| {
            slot.* = null;
            fl.clear();
            fl.opened_early = false;
            return fl;
        };
        const l = try d.gpa.create(st.Lane);
        l.* = .{};
        return l;
    }

    fn recycleLane(d: *Drafter, l: *st.Lane) void {
        if (l.made) {
            for (&d.free_lanes) |*slot| if (slot.* == null) {
                l.clear();
                l.opened_early = false;
                slot.* = l;
                return;
            };
        }
        d.dropLane(l);
    }

    fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        const d = cast(ptr);
        if (d.lanes.get(s)) |l| {
            if (l.opened_early) {
                l.opened_early = false;
                return;
            }
            return error.DraftStreamOpen;
        }
        const l = try d.borrowLane();
        errdefer d.recycleLane(l);
        try d.lanes.put(d.gpa, s, l);
    }

    pub fn releaseStream(ptr: *anyopaque, s: *Stream) void {
        const d = cast(ptr);
        if (d.lanes.fetchRemove(s)) |entry| d.recycleLane(entry.value);
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        releaseStream(ptr, s);
    }

    pub fn snapBytes(d: *const Drafter, at_pos: u32) u64 {
        return st.Snap.byteLen(&d.loaded.config, at_pos);
    }

    fn ensureSnapStage(d: *Drafter) !mtl.Buffer {
        if (d.snap_stage) |b| return b;
        const b = try d.device.buffer(st.snap_stage_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        d.snap_stage = b;
        return b;
    }

    /// Capture DFlash2 KV rings at `at_pos` (absorbing any pending prefill-chunk taps first if needed).
    pub fn snapSave(d: *Drafter, a: std.mem.Allocator, s: *Stream, at_pos: u32, taps: ?*const backend_taps.TapStore, slot: u32) !?st.Snap {
        if (at_pos == 0) return null;
        var l = d.lanes.get(s);
        if (l == null) {
            const ts = taps orelse return null;
            _ = ts.view(slot, d.loaded.config.tapSlice(), 0, at_pos) catch return null;
            const nl = try d.borrowLane();
            errdefer d.recycleLane(nl);
            nl.opened_early = true;
            try d.lanes.put(d.gpa, s, nl);
            l = nl;
        }
        const lane = l.?;
        try d.ensureRings(lane);
        if (lane.end < at_pos) {
            const ts = taps orelse return null;
            const f = ts.view(slot, d.loaded.config.tapSlice(), lane.end, @intCast(at_pos - lane.end)) catch return null;
            const item = [_]dr.Absorb{.{ .stream = s, .features = f, .start = lane.end, .follow = &.{}, .prompt = false }};
            try absorbFn(d, &item);
        }
        if (lane.end != at_pos) return null;
        const stage = try d.ensureSnapStage();
        return try st.Snap.capture(a, d.queue, stage, &d.loaded.config, lane);
    }

    /// Callback wired into Metal.acquire() so s.reuse.saved restores DFlash2 KV rings beside target KV.
    pub fn restoreFromSnap(ptr: *anyopaque, s: *Stream, snap: *const snapshot_mod.Snap) anyerror!void {
        const d = cast(ptr);
        if (snap.at == 0) return;
        if (snap.df2) |*df2| return d.snapRestore(s, df2);
        if (s.drafts) return error.SnapshotIncompatible;
    }

    /// Restore DFlash2 KV rings for `s` from a saved prompt-cache snapshot before prefill begins.
    pub fn snapRestore(d: *Drafter, s: *Stream, snap: *const st.Snap) !void {
        const lane = d.lanes.get(s) orelse blk: {
            const nl = try d.borrowLane();
            errdefer d.recycleLane(nl);
            nl.opened_early = true;
            try d.lanes.put(d.gpa, s, nl);
            break :blk nl;
        };
        try d.ensureRings(lane);
        const stage = try d.ensureSnapStage();
        try snap.restore(d.queue, stage, &d.loaded.config, lane);
    }

    fn clearProposalsFn(ptr: *anyopaque, s: *Stream) void {
        if (cast(ptr).lanes.get(s)) |l| {
            l.held_len = 0;
            l.probs_valid = false;
            l.sampled = false;
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(ptr);
        for (streams, out) |s, dst| {
            const l = d.lanes.get(s) orelse return error.DraftStreamUnknown;
            if (dst.len > l.held_len) return error.DraftHeldFewer;
            @memcpy(dst, l.held[0..dst.len]);
        }
    }

    fn treeFn(ptr: *anyopaque, s: *Stream, gpa: std.mem.Allocator) anyerror!?lanes.stream.Held {
        const d = cast(ptr);
        if (!d.tree_mode) return null;
        const l = d.lanes.get(s) orelse return null;
        if (l.held_len == 0) return null;
        const n: usize = l.held_len;
        const toks = try gpa.dupe(u32, l.held[0..n]);
        errdefer gpa.free(toks);
        const pars = try gpa.dupe(i32, l.parents[0..n]);
        return .{ .count = l.held_len, .tokens = toks, .parents = pars };
    }

    fn chancesFn(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const d = cast(ptr);
        const l = d.lanes.get(s) orelse return false;
        if (l.held_len == 0 or !l.probs_valid or out.len > l.held_len) return false;
        if (d.tree_mode) {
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

    fn runCtx(d: *const Drafter) dfwd.RunCtx {
        const multi = d.lanes.count() > 1;
        return .{
            .k = d.k,
            .target = d.target,
            .config = &d.loaded.config,
            .weights = &d.loaded.weights,
            .pipes = &d.pipes,
            .scratch = &d.scratch,
            .sioq_sc = if (d.sioq_sc) |*sq| sq else null,
            .use_shortlist = d.use_shortlist,
            .prefer_lbf11_nax = d.prefer_lbf11_nax,
            .shortlist_vocab = d.shortlist_vocab,
            .tree_mode = d.tree_mode,
            .root_branch = if (multi) 1 else 8,
            .deep_branch = if (multi) 1 else 4,
        };
    }

    pub fn absorbRows(d: *const Drafter, e: mtl.ComputeEncoder, l: *const st.Lane, taps: Ref, start: u64, rows: u32) void {
        dfwd.absorbRows(d.runCtx(), e, l, taps, start, rows);
    }

    fn validateAbsorbItems(d: *Drafter, items: []const dr.Absorb) !void {
        const c = &d.loaded.config;
        const row_bytes: usize = @as(usize, c.tapWidth()) * 2;
        for (items) |it| {
            const l = d.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
            try d.ensureRings(l);
            const f = it.features;
            if (f.space != .device or f.dtype != .bf16 or f.row_bytes != row_bytes or f.rows == 0)
                return error.DraftFeaturesUnsupported;
            if (it.rows) |rs| {
                if (rs.len == 0 or rs.len > c.block) return error.DraftFeaturesUnsupported;
                for (rs) |r| if (r >= f.rows) return error.DraftFeaturesUnsupported;
            }
        }
    }

    fn encodeAbsorbItems(d: *Drafter, e: mtl.ComputeEncoder, items: []const dr.Absorb) void {
        const c = &d.loaded.config;
        const row_bytes: usize = @as(usize, c.tapWidth()) * 2;
        const keep_window: u64 = c.maxSpan() + c.block;
        for (items) |it| {
            const l = d.lanes.get(it.stream).?;
            const f = it.features;
            const src = mtl.Buffer{ .id = @ptrFromInt(f.buffer) };
            const n_rows: u32 = if (it.rows) |rs| @intCast(rs.len) else f.rows;
            const end = it.start + n_rows;
            if (l.end >= end and l.from <= it.start) continue;
            if (it.start > l.end or l.end == 0) l.from = it.start;
            if (it.rows) |rs| {
                st.gatherTapRows(d.scratch.tap_gather, src, f.offset, f.rows, row_bytes, rs);
                d.absorbRows(e, l, at(d.scratch.tap_gather, 0), it.start, n_rows);
            } else {
                var keep_from = if (it.prompt) @max(it.start, it.stream.prompt_len -| keep_window) else it.start;
                if (l.end > keep_from and l.end < end and l.from <= keep_from) keep_from = l.end;
                if (keep_from > it.start and l.end <= it.start) l.from = @max(l.from, keep_from);
                var pos = keep_from;
                while (pos < end) {
                    const rows: u32 = @intCast(@min(st.absorb_rows, end - pos));
                    const off = f.offset + @as(usize, @intCast(pos - it.start)) * row_bytes;
                    d.absorbRows(e, l, at(src, off), pos, rows);
                    pos += rows;
                }
            }
            l.end = end;
            l.held_len = 0;
            l.probs_valid = false;
            l.sampled = false;
        }
    }

    pub fn encodeBlock(d: *const Drafter, e: mtl.ComputeEncoder, l: *const st.Lane, pending: u32, anchor: u64, inv_t: f32) void {
        dfwd.encodeBlock(d.runCtx(), e, l, pending, anchor, inv_t);
    }

    fn finishHold(d: *Drafter, l: *st.Lane, it: dr.Hold) !void {
        const c = &d.loaded.config;
        const slots = c.block - 1;
        const cap: usize = @min(it.depth, slots);
        var depth: usize = cap;
        if (d.tree_mode) {
            const tp = d.scratch.tree_parents.slice(i32, c.block);
            const raw_cnt: usize = @intCast(@max(0, tp[15]));
            depth = @min(raw_cnt, cap);
            @memcpy(l.parents[0..depth], tp[0..depth]);
        } else {
            for (0..depth) |i| l.parents[i] = @as(i32, @intCast(i)) - 1;
        }
        const seq = d.scratch.seq.slice(u32, c.block);
        for (seq[1..][0..depth], l.held[0..depth]) |tok, *dst| {
            if (tok >= c.vocab) return error.DraftNonfinite;
            dst.* = tok;
        }
        l.sampled = if (it.sampling) |sp| sp.temperature > 0 else false;
        const gpu_probs = d.scratch.probs.slice(f32, slots);
        @memcpy(l.probs[0..depth], gpu_probs[0..depth]);
        l.probs_valid = true;
        l.held_len = @intCast(depth);
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(ptr);
        if (items.len == 0) return;
        if (items.len > 1) {
            for (items) |it| try absorbFn(ptr, &.{it});
            return;
        }
        try d.validateAbsorbItems(items);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.queue.commandBufferUnretained();
        const e = cb.compute(.concurrent);
        d.encodeAbsorbItems(e, items);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("nemochonk DFlash2 absorb failed: {s}", .{msg});
            return error.NemochonkGpuFailed;
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        for (items) |it| {
            const l = d.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
            try d.ensureRings(l);
            if (it.depth == 0 or it.position == 0) return error.DraftDepth;
            const anchor = it.position - 1;
            if (l.end != anchor) return error.DraftContextGap;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.queue.commandBufferUnretained();
            const e = cb.compute(.concurrent);
            const inv_t: f32 = if (it.sampling) |sp| (if (sp.temperature > 0) @floatCast(1.0 / @max(sp.temperature, 1e-6)) else 1.0) else 1.0;
            d.encodeBlock(e, l, it.pending, anchor, inv_t);
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("nemochonk DFlash2 hold failed: {s}", .{msg});
                return error.NemochonkGpuFailed;
            }
            try d.finishHold(l, it);
        }
    }

    /// Single-CB fused absorb + hold for single-stream decode rounds (zero extra CPU-GPU sync).
    fn draftRoundFn(ptr: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        if (holds.len == 1 and absorbs.len <= 1) {
            const it = holds[0];
            const l = d.lanes.get(it.stream) orelse return error.DraftStreamUnknown;
            try d.ensureRings(l);
            if (it.depth == 0 or it.position == 0) return error.DraftDepth;
            const anchor = it.position - 1;
            if (absorbs.len == 1) {
                try d.validateAbsorbItems(absorbs);
                const a_n: u32 = if (absorbs[0].rows) |rs| @intCast(rs.len) else absorbs[0].features.rows;
                const end_after = if (absorbs[0].stream == it.stream) absorbs[0].start + a_n else l.end;
                if (end_after != anchor) return error.DraftContextGap;
            } else if (l.end != anchor) return error.DraftContextGap;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.queue.commandBufferUnretained();
            const e = cb.compute(.concurrent);
            const inv_t: f32 = if (it.sampling) |sp| (if (sp.temperature > 0) @floatCast(1.0 / @max(sp.temperature, 1e-6)) else 1.0) else 1.0;
            if (absorbs.len == 1 and absorbs[0].stream == it.stream and !absorbs[0].prompt and
                absorbs[0].features.rows > 0 and absorbs[0].features.rows <= st.absorb_rows)
            {
                const a0 = absorbs[0];
                const a_n: u32 = if (a0.rows) |rs| @intCast(rs.len) else a0.features.rows;
                if (a0.start > l.end or l.end == 0) l.from = a0.start;
                l.end = a0.start + a_n;
                l.held_len = 0;
                l.probs_valid = false;
                l.sampled = false;
                const src = mtl.Buffer{ .id = @ptrFromInt(a0.features.buffer) };
                const taps_ref = if (a0.rows) |rs| blk: {
                    const rb: usize = @as(usize, d.loaded.config.tapWidth()) * 2;
                    st.gatherTapRows(d.scratch.tap_gather, src, a0.features.offset, a0.features.rows, rb, rs);
                    break :blk at(d.scratch.tap_gather, 0);
                } else at(src, a0.features.offset);
                dfwd.encodeRound(d.runCtx(), e, l, .{ .taps = taps_ref, .start = a0.start, .rows = a_n }, it.pending, anchor, inv_t);
            } else {
                if (absorbs.len == 1) d.encodeAbsorbItems(e, absorbs);
                d.encodeBlock(e, l, it.pending, anchor, inv_t);
            }
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("nemochonk DFlash2 draft_round failed: {s}", .{msg});
                return error.NemochonkGpuFailed;
            }
            try d.finishHold(l, it);
            return;
        }
        if (absorbs.len > 0) try absorbFn(ptr, absorbs);
        if (holds.len > 0) try holdFn(ptr, holds);
    }

    fn warm(d: *Drafter) !void {
        const l = try d.borrowLane();
        defer d.recycleLane(l);
        try d.ensureRings(l);
        var best: f64 = std.math.inf(f64);
        for (0..25) |run| {
            const t0 = nowMs();
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.queue.commandBufferUnretained();
            const e = cb.compute(.concurrent);
            d.encodeBlock(e, l, 2, 0, 1.0);
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| {
                std.log.err("nemochonk DFlash2 warm failed: {s}", .{msg});
                return error.NemochonkGpuFailed;
            }
            const dt = nowMs() - t0;
            if (run >= 15 and dt < best) best = dt;
        }
        d.block_ms = best;
        d.step_ms = best / @as(f64, @floatFromInt(d.loaded.config.block - 1));
    }
};
