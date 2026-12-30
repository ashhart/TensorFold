//! Native Metal DFlash2 speculative drafter and target boundary TapStore for GLM-5.4 (glm_loop).
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const wt = @import("weights.zig");
const kn = @import("kernels.zig");
const cfg = @import("dflash2_config.zig");
const dw = @import("dflash2_weights.zig");
const dk = @import("dflash2_kernels.zig");
const dfwd = @import("dflash2_forward.zig");
pub const taps = @import("dflash2_taps.zig");
pub const TapCapture = taps.TapCapture;
pub const TapStore = taps.TapStore;

const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ref = wt.Ref;

/// Calibrated GLM-5.4 target verify costs (ms) for widths 1..8 and 16 (live-refined by lanes WallClock).
pub const verify_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 131.4 },
    .{ .width = 2, .ms = 145.0 },
    .{ .width = 3, .ms = 158.0 },
    .{ .width = 4, .ms = 171.0 },
    .{ .width = 5, .ms = 184.0 },
    .{ .width = 6, .ms = 197.0 },
    .{ .width = 7, .ms = 210.0 },
    .{ .width = 8, .ms = 223.0 },
    .{ .width = 12, .ms = 275.0 },
    .{ .width = 16, .ms = 325.0 },
};

/// Prior acceptance curve for 7-slot DFlash2 drafting (GSM8K/HumanEval/MT-Bench midpoint).
pub const draft_prior = [_]f64{ 0.90, 0.82, 0.74, 0.66, 0.58, 0.50, 0.43, 0.36, 0.30, 0.25, 0.20, 0.16, 0.13, 0.10, 0.08 };

fn nowMs() f64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1e3 + @as(f64, @floatFromInt(ts.nsec)) * 1e-6;
}

fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kn.Kernels,
    target: *const wt.Model,
    max_ctx: u32,
    loaded: dw.Loaded,
    pipes: dk.Pipelines,
    scratch: dfwd.Scratch,
    resident: ?mtl.ResidencySet = null,
    lanes_map: std.AutoHashMapUnmanaged(*Stream, *dfwd.Lane) = .empty,
    free_lanes: [2]?*dfwd.Lane = .{ null, null },
    step_ms: f64 = 1.0,
    block_ms: f64 = 7.0,

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: mtl.Device,
        queue: mtl.Queue,
        lib: mtl.Library,
        k: *const kn.Kernels,
        target: *const wt.Model,
        dir: []const u8,
        max_ctx: u32,
    ) !*Drafter {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        var loaded = try dw.load(gpa, io, device, &target.c, dir);
        errdefer loaded.deinit();
        var pipes = try dk.Pipelines.load(device, lib);
        errdefer pipes.deinit();
        var scratch = try dfwd.Scratch.init(device, &loaded.config, max_ctx);
        errdefer scratch.deinit();

        var bufs: std.ArrayList(mtl.Buffer) = .empty;
        defer bufs.deinit(gpa);
        try loaded.buffers(&bufs, gpa);
        try scratch.buffers(&bufs, gpa);
        const resident = device.residencySet(bufs.items.len + 32) catch null;
        if (resident) |r| {
            for (bufs.items) |b| r.add(b);
            r.commit();
            r.requestResidency();
            queue.addResidencySet(r);
        }
        errdefer if (resident) |r| {
            queue.removeResidencySet(r);
            r.deinit();
        };

        d.* = .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .k = k,
            .target = target,
            .max_ctx = max_ctx,
            .loaded = loaded,
            .pipes = pipes,
            .scratch = scratch,
            .resident = resident,
        };
        errdefer for (&d.free_lanes) |*slot| if (slot.*) |fl| {
            d.dropLane(fl);
            slot.* = null;
        };
        try d.warm();
        std.log.info("glm_loop DFlash2: loaded {s} (schema={s}, layers={d}, heads={d}/{d}, hd={d}, block={d}, taps={any}, nax={}, block_ms={d:.2})", .{
            dir,
            @tagName(d.loaded.config.schema),
            d.loaded.config.layers,
            d.loaded.config.heads,
            d.loaded.config.kv_heads,
            d.loaded.config.head_dim,
            d.loaded.config.block,
            d.loaded.config.boundarySlice(),
            d.pipes.nax_lin_bf16 != null,
            d.block_ms,
        });
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        var it = d.lanes_map.valueIterator();
        while (it.next()) |lp| d.dropLane(lp.*);
        d.lanes_map.deinit(d.gpa);
        for (&d.free_lanes) |*slot| if (slot.*) |fl| {
            d.dropLane(fl);
            slot.* = null;
        };
        if (d.resident) |r| {
            d.queue.removeResidencySet(r);
            r.deinit();
        }
        d.scratch.deinit();
        d.pipes.deinit();
        d.loaded.deinit();
        d.gpa.destroy(d);
    }

    pub fn collectBuffers(d: *const Drafter, gpa: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        try d.loaded.buffers(out, gpa);
        try d.scratch.buffers(out, gpa);
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        return .{
            .kind = "DFlash2",
            .fresh_only = true,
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
                .chances = chancesFn,
                .release = releaseFn,
            },
        };
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(ptr: *anyopaque) []const u32 {
        return cast(ptr).loaded.config.boundarySlice();
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        const c = &d.loaded.config;
        const depth = c.depth();
        return .{
            .fixed_block = true,
            .depth = depth,
            .step_ms = d.step_ms,
            .prior = draft_prior[0..@min(depth, draft_prior.len)],
            .plain_guard = false,
            .chances = true,
            .slack = depth,
            .copy_first = false,
            .stream_bytes = @intCast(dfwd.Lane.streamBytes(c, d.max_ctx)),
            .window_costs = &verify_window_costs,
            .lane_costs = &verify_window_costs,
            .prompt_reach = c.maxSpan(d.max_ctx) - 1,
            .prefill_warm_last_row = true,
        };
    }

    fn ensureRings(d: *Drafter, l: *dfwd.Lane) !void {
        if (l.made) return;
        try l.makeRings(d.device, &d.loaded.config, d.max_ctx);
        if (d.resident) |r| {
            for (0..l.layers) |i| {
                r.add(l.k[i]);
                r.add(l.v[i]);
            }
            r.commit();
        }
    }

    fn dropLane(d: *Drafter, l: *dfwd.Lane) void {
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

    fn borrowLane(d: *Drafter) !*dfwd.Lane {
        for (&d.free_lanes) |*slot| if (slot.*) |fl| {
            slot.* = null;
            fl.clear();
            return fl;
        };
        const l = try d.gpa.create(dfwd.Lane);
        l.* = .{};
        return l;
    }

    fn recycleLane(d: *Drafter, l: *dfwd.Lane) void {
        if (l.made) {
            for (&d.free_lanes) |*slot| if (slot.* == null) {
                l.clear();
                slot.* = l;
                return;
            };
        }
        d.dropLane(l);
    }

    fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        const d = cast(ptr);
        if (d.lanes_map.contains(s)) return error.DraftStreamOpen;
        const l = try d.borrowLane();
        errdefer d.recycleLane(l);
        try d.lanes_map.put(d.gpa, s, l);
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        const d = cast(ptr);
        if (d.lanes_map.fetchRemove(s)) |entry| d.recycleLane(entry.value);
    }

    fn clearProposalsFn(ptr: *anyopaque, s: *Stream) void {
        if (cast(ptr).lanes_map.get(s)) |l| {
            l.held_len = 0;
            l.probs_valid = false;
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(ptr);
        for (streams, out) |s, dst| {
            const l = d.lanes_map.get(s) orelse return error.DraftStreamUnknown;
            if (dst.len > l.held_len) return error.DraftHeldFewer;
            @memcpy(dst, l.held[0..dst.len]);
        }
    }

    fn chancesFn(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const d = cast(ptr);
        const l = d.lanes_map.get(s) orelse return false;
        if (l.held_len == 0 or !l.probs_valid or out.len > l.held_len) return false;
        var reach: f64 = 1.0;
        for (out, l.probs[0..out.len]) |*o, p| {
            reach *= @as(f64, p);
            o.* = reach;
        }
        return true;
    }

    fn runCtx(d: *const Drafter) dfwd.RunCtx {
        return .{
            .k = d.k,
            .embed = d.target.embed,
            .lm_head = d.target.lm_head,
            .config = &d.loaded.config,
            .weights = &d.loaded.weights,
            .inv_freq = d.loaded.inv_freq_buf,
            .pipes = &d.pipes,
            .scratch = &d.scratch,
            .max_ctx = d.max_ctx,
            .allow_nax = d.pipes.use_nax,
        };
    }

    fn validateAbsorb(d: *Drafter, items: []const dr.Absorb) !void {
        const c = &d.loaded.config;
        const row_bytes: usize = @as(usize, c.tapWidth()) * 2;
        for (items) |it| {
            const l = d.lanes_map.get(it.stream) orelse return error.DraftStreamUnknown;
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

    fn gatherRows(dst_buf: mtl.Buffer, src_buf: mtl.Buffer, src_off: usize, src_rows: u32, row_bytes: usize, rows: []const u32) void {
        const src = src_buf.slice(u8, src_off + @as(usize, src_rows) * row_bytes);
        const dst = dst_buf.slice(u8, rows.len * row_bytes);
        for (rows, 0..) |r, j| {
            @memcpy(dst[j * row_bytes ..][0..row_bytes], src[src_off + @as(usize, r) * row_bytes ..][0..row_bytes]);
        }
    }

    fn encodeAbsorbItems(d: *Drafter, e: mtl.ComputeEncoder, items: []const dr.Absorb) !void {
        const c = &d.loaded.config;
        const row_bytes: usize = @as(usize, c.tapWidth()) * 2;
        const keep_window: u64 = c.maxSpan(d.max_ctx) + c.block;
        for (items) |it| {
            const l = d.lanes_map.get(it.stream).?;
            const f = it.features;
            const src = mtl.Buffer{ .id = @ptrFromInt(f.buffer) };
            const n_rows: u32 = if (it.rows) |rs| @intCast(rs.len) else f.rows;
            const end = it.start + n_rows;
            if (l.end >= end and l.from <= it.start) continue;
            if (it.start > l.end or l.end == 0) l.from = it.start;
            if (it.rows) |rs| {
                gatherRows(d.scratch.tap_gather, src, f.offset, f.rows, row_bytes, rs);
                try dfwd.absorbRows(d.runCtx(), e, l, at(d.scratch.tap_gather, 0), it.start, n_rows);
            } else {
                var keep_from = if (it.prompt) @max(it.start, it.stream.prompt_len -| keep_window) else it.start;
                if (l.end > keep_from and l.end < end and l.from <= keep_from) keep_from = l.end;
                if (keep_from > it.start and l.end <= it.start) l.from = @max(l.from, keep_from);
                var pos = keep_from;
                while (pos < end) {
                    const rows: u32 = @intCast(@min(dfwd.absorb_rows, end - pos));
                    const off = f.offset + @as(usize, @intCast(pos - it.start)) * row_bytes;
                    try dfwd.absorbRows(d.runCtx(), e, l, at(src, off), pos, rows);
                    pos += rows;
                }
            }
            l.end = end;
            l.held_len = 0;
            l.probs_valid = false;
        }
    }

    fn finishHold(d: *Drafter, l: *dfwd.Lane, it: dr.Hold) !void {
        const c = &d.loaded.config;
        const slots = c.block - 1;
        const depth: usize = @min(it.depth, slots);
        if (it.sampling) |sp| if (std.math.isFinite(sp.temperature) and sp.temperature > 0) {
            try dfwd.sampleCoupledWalk(c, &d.loaded.weights, &d.scratch, it.pending, it.position, depth, sp, l.held[0..depth], l.probs[0..depth]);
            l.probs_valid = true;
            l.held_len = @intCast(depth);
            return;
        };
        const seq = d.scratch.seq.slice(u32, c.block);
        for (seq[1..][0..depth], l.held[0..depth]) |tok, *dst| {
            if (tok >= c.vocab) return error.DraftNonfinite;
            dst.* = tok;
        }
        const gpu_probs = d.scratch.probs.slice(f32, slots);
        @memcpy(l.probs[0..depth], gpu_probs[0..depth]);
        l.probs_valid = true;
        l.held_len = @intCast(depth);
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(ptr);
        if (items.len == 0) return;
        try d.validateAbsorb(items);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.queue.commandBufferUnretained();
        const e = cb.compute(.concurrent);
        d.encodeAbsorbItems(e, items) catch |err| {
            e.end();
            return err;
        };
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GlmLoopGpuFailed;
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        for (items) |it| {
            const l = d.lanes_map.get(it.stream) orelse return error.DraftStreamUnknown;
            try d.ensureRings(l);
            if (it.depth == 0 or it.position == 0) return error.DraftDepth;
            const anchor = it.position - 1;
            if (l.end != anchor) return error.DraftContextGap;
            const inv_t: f32 = if (it.sampling) |sp| (if (sp.temperature > 0) @floatCast(1.0 / @max(sp.temperature, 1e-6)) else 1.0) else 1.0;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.queue.commandBufferUnretained();
            const e = cb.compute(.concurrent);
            dfwd.encodeBlock(d.runCtx(), e, l, it.pending, anchor, inv_t) catch |err| {
                e.end();
                return err;
            };
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GlmLoopGpuFailed;
            try d.finishHold(l, it);
        }
    }

    fn draftRoundFn(ptr: *anyopaque, absorbs: []const dr.Absorb, holds: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        if (holds.len == 1 and absorbs.len == 1 and absorbs[0].stream == holds[0].stream and
            !absorbs[0].prompt and absorbs[0].features.rows > 0 and absorbs[0].features.rows <= dfwd.absorb_rows)
        {
            const a0 = absorbs[0];
            const it = holds[0];
            const l = d.lanes_map.get(it.stream) orelse return error.DraftStreamUnknown;
            try d.ensureRings(l);
            try d.validateAbsorb(absorbs);
            if (it.depth == 0 or it.position == 0) return error.DraftDepth;
            const a_n: u32 = if (a0.rows) |rs| @intCast(rs.len) else a0.features.rows;
            const anchor = it.position - 1;
            if (a0.start + a_n != anchor) return error.DraftContextGap;
            if (a0.start > l.end or l.end == 0) l.from = a0.start;
            l.end = a0.start + a_n;
            l.held_len = 0;
            l.probs_valid = false;
            const src = mtl.Buffer{ .id = @ptrFromInt(a0.features.buffer) };
            const taps_ref = if (a0.rows) |rs| blk: {
                const rb: usize = @as(usize, d.loaded.config.tapWidth()) * 2;
                gatherRows(d.scratch.tap_gather, src, a0.features.offset, a0.features.rows, rb, rs);
                break :blk at(d.scratch.tap_gather, 0);
            } else at(src, a0.features.offset);
            const inv_t: f32 = if (it.sampling) |sp| (if (sp.temperature > 0) @floatCast(1.0 / @max(sp.temperature, 1e-6)) else 1.0) else 1.0;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.queue.commandBufferUnretained();
            const e = cb.compute(.concurrent);
            dfwd.encodeRound(d.runCtx(), e, l, .{ .taps = taps_ref, .start = a0.start, .rows = a_n }, it.pending, anchor, inv_t) catch |err| {
                e.end();
                return err;
            };
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GlmLoopGpuFailed;
            return d.finishHold(l, it);
        }
        if (absorbs.len > 0) try absorbFn(ptr, absorbs);
        if (holds.len > 0) try holdFn(ptr, holds);
    }

    fn warm(d: *Drafter) !void {
        const l = try d.borrowLane();
        defer d.recycleLane(l);
        try d.ensureRings(l);
        var best: f64 = std.math.inf(f64);
        for (0..8) |run| {
            const t0 = nowMs();
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.queue.commandBufferUnretained();
            const e = cb.compute(.concurrent);
            dfwd.encodeBlock(d.runCtx(), e, l, 1, 0, 1.0) catch |err| {
                e.end();
                return err;
            };
            e.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GlmLoopGpuFailed;
            const dt = nowMs() - t0;
            if (run >= 3 and dt < best) best = dt;
        }
        d.block_ms = best;
        d.step_ms = best / @as(f64, @floatFromInt(d.loaded.config.depth()));
    }
};
