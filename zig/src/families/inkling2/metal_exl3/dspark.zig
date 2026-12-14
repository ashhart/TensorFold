//! Inkling 2 Mini DSpark: committed target features, three-layer proposal blocks, folded Markov logits.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const gpu_rule = lanes.gpu_rule;
const ck = @import("../../../core/checkpoint_metal.zig");
const Model = @import("model.zig").Model;
const fwd = @import("forward.zig");
const glue = @import("glue.zig");
const k = @import("dspark_kernels.zig");
const weight_loader = @import("dspark_weights.zig");
const state = @import("dspark_state.zig");

const dr = lanes.drafter;
const Stream = lanes.Stream;
const Ref = k.Ref;
const tap_list = [_]u32{ 5, 23, 41, 48 };
/// Drafts a hold offers at most: the block after its anchor. The depth rule prices how many a round takes.
const hold_depth: u32 = state.block - 1;
/// Streams one greedy hold can chain on the GPU; a wider hold samples on the host as sampled streams do.
const chain_streams = 16;

fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}
fn r(t: ck.Tensor) Ref {
    return .{ .buf = t.buffer, .off = t.offset };
}
/// The share of picks the target agreed with, by the pick's own softmax chance (measured on the bench prompts.
const calibration = [_][2]f32{ .{ 0, 0 }, .{ 0.15, 0.13 }, .{ 0.25, 0.19 }, .{ 0.35, 0.27 }, .{ 0.45, 0.30 }, .{ 0.55, 0.38 }, .{ 0.65, 0.50 }, .{ 0.75, 0.56 }, .{ 0.85, 0.64 }, .{ 0.925, 0.78 }, .{ 0.97, 0.80 }, .{ 1.0, 0.985 } };
const unread: f64 = 0.65;

fn calibrated(p: f32) f64 {
    if (!(p > 0)) return 0;
    for (calibration[0 .. calibration.len - 1], calibration[1..]) |lo, hi| {
        if (p <= hi[0]) return lo[1] + (hi[1] - lo[1]) * (p - lo[0]) / (hi[0] - lo[0]);
    }
    return calibration[calibration.len - 1][1];
}

fn monoMs() f64 {
    if (comptime !@import("builtin").os.tag.isDarwin()) return 0;
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1e3 + @as(f64, @floatFromInt(ts.nsec)) / 1e6;
}

fn envOn(name: [:0]const u8) bool {
    return @import("sys").environment.read(bool, name, false) catch false;
}
fn failed(cb: mtl.CommandBuffer, what: []const u8) !void {
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("inkling2_loop DSpark {s}: {s}", .{ what, msg });
        return error.GpuFailed;
    }
}

pub const Drafter = struct {
    gpa: std.mem.Allocator,
    target: *const Model,
    weights: weight_loader.Loaded,
    pipelines: k.Pipelines,
    scratch: state.Scratch,
    /// Scratch for the second and later streams of one hold; the first uses `scratch`, as absorb does.
    more: std.ArrayList(state.Scratch) = .empty,
    /// The greedy chain's kernels, and each held stream's eight tokens: the anchor, then its drafts.
    chain: k.Chain = undefined,
    chain_tokens: mtl.Buffer = undefined,
    /// TF_INK_DRAFT_CONF: each held draft's chance and lead, two floats a draft, read back with the picks.
    chain_conf: ?mtl.Buffer = null,
    /// TF_INK_DRAFT_CONF_LOG: a line a verified draft (its chance, its lead, whether the target agreed).
    conf_log: bool = false,
    /// TF_INK_DRAFT_FLOOR: a round verifies a chain's drafts while their calibrated chance of all landing is this high.
    floor: ?f64 = null,
    scores: ?mtl.Buffer = null,
    /// The block attention's tensor-unit kernels, on the chips that have the units.
    units: ?k.Units = null,
    capacity: usize = 1,
    phase: @import("rope_freq").phase.device.MetalTable(mtl) = .{},
    /// A draft's share of a full hold, timed by `measure`.
    step_ms: f64 = 0,
    contexts: std.AutoHashMapUnmanaged(*Stream, state.Lane) = .empty,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, target: *const Model, drafter_dir: []const u8) !*Drafter {
        _ = io; // Native factory convention; Checkpoint.addFile uses platform file calls.
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const d = try gpa.create(Drafter);
        errdefer gpa.destroy(d);
        d.* = .{
            .gpa = gpa,
            .target = target,
            .weights = weight_loader.load(gpa, target, drafter_dir) catch |err| return err,
            .pipelines = undefined,
            .scratch = undefined,
        };
        errdefer d.weights.deinit();
        d.phase = try @TypeOf(d.phase).init(gpa, device, 1048576 + 8, 128, 1e6, try @import("sys").environment.read(bool, "TF_DRAFT_ROPE_EXACT", false));
        errdefer d.phase.deinit();
        d.pipelines = try k.Pipelines.load(device);
        errdefer d.pipelines.deinit();
        d.scratch = try state.Scratch.init(device);
        errdefer d.scratch.deinit();
        const conf_log = envOn("TF_INK_DRAFT_CONF_LOG");
        if (@import("sys").environment.rawText("TF_INK_DRAFT_FLOOR")) |text| if (text.len > 0) {
            const floor = std.fmt.parseFloat(f64, text) catch return error.BadDraftFloor;
            if (!(floor >= 0 and floor <= 1)) return error.BadDraftFloor;
            d.floor = floor;
            std.log.info("inkling2_loop DSpark: rounds verify drafts whose chance of landing is {d:.3} or more (TF_INK_DRAFT_FLOOR)", .{floor});
        };
        const conf_on = conf_log or d.floor != null or envOn("TF_INK_DRAFT_CONF");
        d.chain = try k.Chain.loadWith(device, @import("inkling2_exl3_metal").inkling2_dspark, conf_on);
        errdefer d.chain.deinit();
        if (conf_on) {
            d.chain_conf = try device.buffer(chain_streams * 8 * 2 * @sizeOf(f32), mtl.ResourceOptions.shared);
            d.conf_log = conf_log;
            std.log.info("inkling2_loop DSpark: draft chances read back with the picks (TF_INK_DRAFT_CONF){s}", .{if (conf_log) ", logged" else ""});
        }
        errdefer if (d.chain_conf) |b| b.deinit();
        d.chain_tokens = try device.buffer(chain_streams * 8 * @sizeOf(u32), mtl.ResourceOptions.shared);
        errdefer d.chain_tokens.deinit();
        if (device.tensorUnits()) d.units = try k.Units.load(device, @import("inkling2_exl3_metal").inkling2_dspark_units);
        return d;
    }

    pub fn deinit(d: *Drafter) void {
        var it = d.contexts.valueIterator();
        while (it.next()) |lane| lane.deinit();
        d.contexts.deinit(d.gpa);
        if (d.scores) |scores| scores.deinit();
        if (d.units) |*u| u.deinit();
        d.chain_tokens.deinit();
        if (d.chain_conf) |b| b.deinit();
        d.chain.deinit();
        for (d.more.items) |*extra| extra.deinit();
        d.more.deinit(d.gpa);
        d.phase.deinit();
        d.scratch.deinit();
        d.pipelines.deinit();
        d.weights.deinit();
        d.gpa.destroy(d);
    }

    pub fn fixedBytes(d: *const Drafter) u64 {
        return d.phase.bytes() + d.weights.fixedBytes() + state.scratchBytes();
    }

    pub fn scoreBytes(capacity: usize) u64 {
        return state.scoreBytes(capacity);
    }

    pub fn streamBytes(capacity: usize) u64 {
        return state.laneBytes(capacity);
    }

    /// A stream's bytes a token of its window; its global rings round the window up by at most `ring_slack` tokens.
    pub fn tokenBytes() u64 {
        return state.laneTokenBytes();
    }
    pub const ring_slack = state.global_step - 1;

    /// The selected target window fixes every new lane's global ring and the shared attention score allocation.
    pub fn setContext(d: *Drafter, window: u32) !void {
        const capacity: usize = @intCast(window);
        if (capacity == 0 or capacity > 1048576) return error.DSparkLaneGeometry;
        if (d.contexts.count() != 0) return error.DSparkContextActive;
        const scores = try d.target.device.buffer(@intCast(state.scoreBytes(capacity)), mtl.ResourceOptions.private);
        if (d.scores) |old| old.deinit();
        d.scores = scores;
        d.capacity = capacity;
    }

    pub fn drafter(d: *Drafter) dr.Drafter {
        const plain: *const dr.Drafter.VTable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn };
        const chanced: *const dr.Drafter.VTable = &.{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .held = heldFn, .release = releaseFn, .chances = chancesFn };
        return .{ .ptr = d, .vtable = if (d.floor != null) chanced else plain };
    }

    pub fn saveSnap(d: *Drafter, stream: *Stream, at_pos: u32, last_tap: ?mtl.Buffer, last_tap_start: u64, last_tap_rows: usize) !?state.Snap {
        const lane = d.contexts.getPtr(stream) orelse return null;
        if (lane.end == at_pos) return try state.Snap.save(d.target.device, d.target.queue, lane, null);
        if (lane.end + 1 == at_pos) {
            const tap = last_tap orelse return error.SnapshotOutOfStep;
            if (last_tap_rows != 1 or last_tap_start != lane.end) return error.SnapshotOutOfStep;
            return try state.Snap.save(d.target.device, d.target.queue, lane, tap);
        }
        return error.SnapshotOutOfStep;
    }

    pub fn restoreSnap(d: *Drafter, stream: *Stream, snap: ?*const state.Snap, at_pos: usize) !void {
        const lane = d.contexts.getPtr(stream) orelse return;
        const s = snap orelse return error.DSparkSnapshotMissing;
        const expected_end = s.end + @as(u64, if (s.tail_off != null) 1 else 0);
        if (expected_end != at_pos) return error.DSparkSnapshotGeometry;
        try state.Snap.restore(lane, d.target.queue, s);
        if (s.tail_off) |tail_off| {
            errdefer {
                lane.from = 0;
                lane.end = 0;
                lane.held_len = 0;
            }
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.target.queue.commandBuffer();
            const e = cb.compute(.serial);
            d.absorbRows(e, lane, at(s.buf, tail_off), s.end, 1);
            e.end();
            cb.commit();
            try failed(cb, "restore tail");
            lane.end = s.end + 1;
            lane.held_len = 0;
        }
    }

    pub fn resetLane(d: *Drafter, stream: *Stream) void {
        if (d.contexts.getPtr(stream)) |lane| {
            lane.from = 0;
            lane.end = 0;
            lane.held_len = 0;
        }
    }

    fn cast(ptr: *anyopaque) *Drafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        return &tap_list;
    }

    fn factsFn(ptr: *anyopaque) dr.Facts {
        const d = cast(ptr);
        // No plain rounds: one draft pays from about a third landing, and the guard's estimate near that line is noise.
        return .{ .depth = hold_depth, .step_ms = d.step_ms, .plain_guard = false, .batched = true, .stream_bytes = @intCast(state.laneBytes(d.capacity)), .chances = d.floor != null, .confidence_floor = d.floor };
    }

    /// Each held draft's chance that it and every draft before it land: the product of the picks' calibrated chances.
    fn chancesFn(ptr: *anyopaque, stream: *Stream, out: []f64) anyerror!bool {
        const d = cast(ptr);
        const lane = d.contexts.getPtr(stream) orelse return false;
        var run: f64 = 1;
        for (out, 0..) |*o, j| {
            run *= if (j < lane.conf_len) calibrated(lane.conf[j]) else unread;
            o.* = run;
        }
        return true;
    }

    fn openFn(ptr: *anyopaque, stream: *Stream) anyerror!void {
        const d = cast(ptr);
        if (d.contexts.contains(stream)) return error.DraftStreamOpen;
        const lane = try state.Lane.init(d.target.device, d.capacity);
        errdefer {
            var owned = lane;
            owned.deinit();
        }
        try d.contexts.put(d.gpa, stream, lane);
    }

    fn releaseFn(ptr: *anyopaque, stream: *Stream) void {
        const d = cast(ptr);
        if (d.contexts.fetchRemove(stream)) |entry| {
            var lane = entry.value;
            lane.deinit();
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = cast(ptr);
        for (streams, out) |stream, tokens| {
            const lane = d.contexts.getPtr(stream) orelse return error.DraftStreamUnknown;
            if (tokens.len > lane.held_len) return error.DraftHeldFewer;
            @memcpy(tokens, lane.held[0..tokens.len]);
        }
    }

    fn absorbRows(d: *Drafter, e: mtl.ComputeEncoder, lane: *const state.Lane, taps: Ref, start: u64, rows: usize) void {
        const n: u32 = @intCast(rows);
        k.fuseTaps(&d.pipelines, e, taps, r(d.weights.weights.fuse), at(d.weights.dflare, 0), at(d.scratch.fused, 0), at(lane.newest, 0), n);
        for (d.weights.weights.layers, 0..) |layer, i| {
            const c = at(d.scratch.fused, i * rows * state.hidden * 2);
            fwd.dense(d.target, e, layer.k_ctx, c, at(d.scratch.ck, 0), rows);
            fwd.dense(d.target, e, layer.v_ctx, c, at(d.scratch.cv, 0), rows);
            k.commitContextTable(&d.pipelines, e, at(d.scratch.ck, 0), at(d.scratch.cv, 0), r(layer.k_norm_ctx), at(lane.k[i], 0), at(lane.v[i], 0), @intCast(start), n, @intCast(lane.rings[i]), d.phase.buffer);
        }
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = cast(ptr);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        if (items.len == 0) return;
        const cb = d.target.queue.commandBuffer();
        const e = cb.compute(.serial);
        const row_bytes = 4 * state.hidden * 2;
        for (items) |item| {
            const lane = d.contexts.getPtr(item.stream) orelse return error.DraftStreamUnknown;
            const features = item.features;
            if (features.space != .device or features.dtype != .bf16 or features.row_bytes != row_bytes) return error.DraftFeaturesUnsupported;
            if (item.rows != null) return error.TreesNotBuilt;
            if (features.rows == 0 or features.rows > 1048576) return error.DraftFeaturesUnsupported;
            if (item.start < lane.end) return error.DraftContextGap;
            if (d.conf_log and !item.prompt and item.start == lane.end) {
                // the kept rows' following tokens are the target's: draft j landed when it is the token after row j
                const n = @min(lane.conf_len, item.follow.len);
                for (0..n) |j| {
                    const hit = lane.held[j] == item.follow[j];
                    std.debug.print("DCONF j={d} p={d:.5} lead={d:.4} hit={d} of={d}\n", .{ j, lane.conf[j], lane.lead[j], @intFromBool(hit), lane.conf_len });
                    if (!hit) break;
                }
            }
            lane.conf_len = 0;
            if (item.start > lane.end) lane.from = item.start;
            const end = item.start + features.rows;
            if (end > 1048576) return error.DraftContextGap;
            const source = mtl.Buffer{ .id = @ptrFromInt(features.buffer) };
            var position = item.start;
            while (position < end) {
                const rows: usize = @intCast(@min(state.absorb_rows, end - position));
                const offset = features.offset + @as(usize, @intCast(position - item.start)) * row_bytes;
                d.absorbRows(e, lane, at(source, offset), position, rows);
                position += rows;
            }
            lane.end = end;
            lane.held_len = 0;
        }
        e.end();
        cb.commit();
        try failed(cb, "absorb");
    }

    fn encodeBlock(d: *Drafter, e: mtl.ComputeEncoder, s: *const state.Scratch, lane: *const state.Lane, pending: u32, anchor: u64, depth: u32) void {
        s.ids.slice(u32, 1)[0] = pending;
        if (d.target.embedQuant()) |q|
            glue.embedNormQuant(&d.target.glue, e, at(s.ids, 0), r(d.target.weights.embed), q, r(d.target.weights.embed_norm), at(s.x, 0), 1)
        else
            glue.embedNormMaybeFp8(&d.target.glue, e, at(s.ids, 0), r(d.target.weights.embed), d.target.embedScale(), r(d.target.weights.embed_norm), at(s.x, 0), 1);
        k.initializeRows(&d.pipelines, e, at(s.x, 0), r(d.weights.weights.mask), at(s.x, 0));
        k.residualNorm(&d.pipelines, e, at(s.x, 0), at(s.resid, 0), r(d.weights.weights.layers[0].input_norm), at(s.resid, 0), at(s.x, 0), 8, true);
        for (d.weights.weights.layers, 0..) |layer, i| {
            fwd.dense(d.target, e, layer.q, at(s.x, 0), at(s.q_raw, 0), 8);
            fwd.dense(d.target, e, layer.k, at(s.x, 0), at(s.k_raw, 0), 8);
            fwd.dense(d.target, e, layer.v, at(s.x, 0), at(s.v_raw, 0), 8);
            k.blockQkvTable(&d.pipelines, e, at(s.q_raw, 0), at(s.k_raw, 0), at(s.v_raw, 0), r(layer.q_norm), r(layer.k_norm), at(s.q, 0), at(s.kb, 0), at(s.vb, 0), @intCast(anchor), d.phase.buffer);
            if (d.units) |*u| k.attendUnits(u, e, at(s.q, 0), at(s.kb, 0), at(s.vb, 0), at(lane.k[i], 0), at(lane.v[i], 0), at(d.scores.?, 0), at(s.attn, 0), @intCast(lane.end), @intCast(lane.rings[i]), i != 1, @intCast(lane.from)) else k.attend(&d.pipelines, e, at(s.q, 0), at(s.kb, 0), at(s.vb, 0), at(lane.k[i], 0), at(lane.v[i], 0), at(d.scores.?, 0), at(s.attn, 0), @intCast(lane.end), @intCast(lane.rings[i]), i != 1, @intCast(lane.from));
            fwd.dense(d.target, e, layer.o, at(s.attn, 0), at(s.y, 0), 8);
            k.residualNorm(&d.pipelines, e, at(s.y, 0), at(s.resid, 0), r(layer.post_norm), at(s.next_resid, 0), at(s.x, 0), 8, false);
            fwd.dense(d.target, e, layer.gate, at(s.x, 0), at(s.gate, 0), 8);
            fwd.dense(d.target, e, layer.up, at(s.x, 0), at(s.up, 0), 8);
            k.swiglu(&d.pipelines, e, at(s.gate, 0), at(s.up, 0), at(s.act, 0), 8 * state.intermediate);
            fwd.dense(d.target, e, layer.down, at(s.act, 0), at(s.y, 0), 8);
            const next_norm = if (i + 1 < d.weights.weights.layers.len) d.weights.weights.layers[i + 1].input_norm else d.weights.weights.norm;
            k.residualNorm(&d.pipelines, e, at(s.y, 0), at(s.next_resid, 0), r(next_norm), at(s.resid, 0), at(s.x, 0), 8, false);
        }
        k.base(&d.pipelines, e, r(d.target.weights.unembed), at(s.x, state.hidden * 2), at(s.base, 0), depth, state.vocabulary);
        k.kappa(&d.pipelines, e, at(s.x, state.hidden * 2), at(lane.newest, 0), r(d.weights.weights.rnn), r(d.weights.weights.rnn_bias), at(s.kappa, 0), depth);
    }

    fn recurrent(d: *Drafter, e: mtl.ComputeEncoder, s: *const state.Scratch, step: usize, previous: u32, second_bank: bool) void {
        const current = if (second_bank) s.next_state else s.state;
        const next = if (second_bank) s.state else s.next_state;
        k.recurrentStep(&d.pipelines, e, at(current, 0), at(s.kappa, step * 3 * state.rank * 4), r(d.weights.weights.rnn), r(d.weights.weights.markov_w1), at(s.z, 0), at(next, 0), at(s.lambda, 0), previous);
        k.finalLogits(&d.pipelines, e, at(s.base, step * state.vocabulary * 2), at(d.weights.phi, 0), at(d.weights.beta, 0), at(s.lambda, 0), at(s.logits, 0));
    }

    fn slot(d: *Drafter, index: usize) !*const state.Scratch {
        if (index == 0) return &d.scratch;
        while (d.more.items.len < index) {
            var extra = try state.Scratch.init(d.target.device);
            errdefer extra.deinit();
            try d.more.append(d.gpa, extra);
        }
        return &d.more.items[index - 1];
    }

    /// One stream's greedy hold: its block, then each step's recurrent pass, logits and pick; `held` takes the drafts.
    fn encodeChain(d: *Drafter, e: mtl.ComputeEncoder, s: *const state.Scratch, lane: *const state.Lane, held: Ref, conf: ?Ref, pending: u32, anchor: u64, depth: usize) void {
        d.encodeBlock(e, s, lane, pending, anchor, @intCast(depth));
        var second_bank = false;
        for (0..depth) |step| {
            const current = if (second_bank) s.next_state else s.state;
            const next = if (second_bank) s.state else s.next_state;
            k.chainStep(&d.chain, e, at(current, 0), at(s.kappa, step * 3 * state.rank * 4), r(d.weights.weights.rnn), r(d.weights.weights.markov_w1), at(s.z, 0), at(next, 0), at(s.lambda, 0), held, @intCast(step));
            k.finalLogits(&d.pipelines, e, at(s.base, step * state.vocabulary * 2), at(d.weights.phi, 0), at(d.weights.beta, 0), at(s.lambda, 0), at(s.logits, 0));
            if (conf) |c| k.chainPickConf(&d.chain, e, at(s.logits, 0), held, c, @intCast(step)) else k.chainPick(&d.chain, e, at(s.logits, 0), held, @intCast(step));
            second_bank = !second_bank;
        }
    }

    /// A full hold on an empty context, the third of three runs timed: the depth rule prices a draft at its share.
    pub fn measure(d: *Drafter) !void {
        var lane = try state.Lane.init(d.target.device, d.capacity);
        defer lane.deinit();
        const held = Ref{ .buf = d.chain_tokens, .off = 0 };
        var ms: f64 = 0;
        for (0..3) |attempt| {
            const t0 = monoMs();
            @memset(d.scratch.state.slice(u16, state.rank), 0);
            d.chain_tokens.slice(u32, 8)[0] = 2;
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = d.target.queue.commandBuffer();
            const e = cb.compute(.serial);
            d.encodeChain(e, &d.scratch, &lane, held, if (d.chain_conf) |b| Ref{ .buf = b, .off = 0 } else null, 2, 0, hold_depth);
            e.end();
            cb.commit();
            try failed(cb, "timed hold");
            if (attempt == 2) ms = monoMs() - t0;
        }
        d.step_ms = ms / @as(f64, @floatFromInt(hold_depth));
    }

    /// Greedy streams: the blocks and every step in one command buffer, each draft picked on the GPU for the next.
    fn holdChained(d: *Drafter, items: []const dr.Hold) !void {
        const tokens = d.chain_tokens.slice(u32, chain_streams * 8);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.target.queue.commandBuffer();
        const e = cb.compute(.serial);
        for (items, 0..) |item, i| {
            const depth: usize = @min(item.depth, 7);
            const s = try d.slot(i);
            const lane = d.contexts.getPtr(item.stream).?;
            const held = Ref{ .buf = d.chain_tokens, .off = i * 8 * @sizeOf(u32) };
            tokens[i * 8] = item.pending;
            const conf: ?Ref = if (d.chain_conf) |b| .{ .buf = b, .off = i * 8 * 2 * @sizeOf(f32) } else null;
            d.encodeChain(e, s, lane, held, conf, item.pending, item.position - 1, depth);
        }
        e.end();
        cb.commit();
        try failed(cb, "chained block");
        for (items, 0..) |item, i| {
            const depth: usize = @min(item.depth, 7);
            const lane = d.contexts.getPtr(item.stream).?;
            for (0..depth) |step| {
                const token = tokens[i * 8 + step + 1];
                if (token >= state.vocabulary) return error.DraftNonfinite;
                lane.held[step] = token;
            }
            lane.held_len = @intCast(depth);
            if (d.chain_conf) |b| {
                const c = b.slice(f32, chain_streams * 8 * 2);
                for (0..depth) |step| {
                    lane.conf[step] = c[i * 16 + 2 * step];
                    lane.lead[step] = c[i * 16 + 2 * step + 1];
                }
                lane.conf_len = @intCast(depth);
            }
        }
    }

    /// Every stream's block and first step in one command buffer, then one command buffer a later step for all of them.
    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = cast(ptr);
        if (items.len == 0) return;
        var deepest: usize = 0;
        for (items, 0..) |item, i| {
            const lane = d.contexts.getPtr(item.stream) orelse return error.DraftStreamUnknown;
            if (item.depth == 0 or item.position == 0) return error.DraftDepth;
            if (lane.end != item.position - 1) return error.DraftContextGap;
            deepest = @max(deepest, @min(item.depth, 7));
            @memset((try d.slot(i)).state.slice(u16, state.rank), 0);
        }
        var greedy = items.len <= chain_streams;
        for (items) |item| greedy = greedy and item.sampling == null;
        if (greedy) return d.holdChained(items);
        const previous = try d.gpa.alloc(u32, items.len);
        defer d.gpa.free(previous);
        const values = try d.gpa.alloc(f32, state.vocabulary);
        defer d.gpa.free(values);
        var second_bank = false;
        for (0..deepest) |step| {
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = d.target.queue.commandBuffer();
                const e = cb.compute(.serial);
                for (items, 0..) |item, i| {
                    const depth: usize = @min(item.depth, 7);
                    if (step >= depth) continue;
                    const s = try d.slot(i);
                    if (step == 0) {
                        const lane = d.contexts.getPtr(item.stream).?;
                        d.encodeBlock(e, s, lane, item.pending, item.position - 1, @intCast(depth));
                        previous[i] = item.pending;
                    }
                    d.recurrent(e, s, step, previous[i], second_bank);
                }
                e.end();
                cb.commit();
                try failed(cb, if (step == 0) "block" else "recurrent step");
            }
            for (items, 0..) |item, i| {
                const depth: usize = @min(item.depth, 7);
                if (step >= depth) continue;
                const lane = d.contexts.getPtr(item.stream).?;
                const raw = (try d.slot(i)).logits.slice(u16, state.vocabulary);
                for (raw, values) |bits, *value| value.* = @bitCast(@as(u32, bits) << 16);
                const base_position = std.math.cast(u32, item.position) orelse return error.DraftDepth;
                const position = std.math.add(u32, base_position, @intCast(step)) catch return error.DraftDepth;
                previous[i] = try gpu_rule.sample(d.gpa, values, item.sampling, position, null);
                if (previous[i] >= state.vocabulary) return error.DraftNonfinite;
                lane.held[step] = previous[i];
                if (step + 1 == depth) lane.held_len = @intCast(depth);
            }
            second_bank = !second_bank;
        }
    }
};

test "Mini taps and block depth match checkpoint section eight" {
    try std.testing.expectEqualSlices(u32, &.{ 5, 23, 41, 48 }, &tap_list);
    try std.testing.expectEqual(@as(u32, 48), tap_list[3]);
    try std.testing.expectEqual(@as(u64, 768 * 1032), Drafter.scoreBytes(1024));
}
