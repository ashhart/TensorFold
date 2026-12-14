//! One-row asynchronous decode flight for Qwen27 Metal: pre-staged metadata blit + GPU pick handoff.
const std = @import("std");
const mtl = @import("metal");
const Runner = @import("decode_round.zig").Runner;
const Round = @import("round_plan.zig").Round;
const forward = @import("forward.zig");
const attn = @import("attention.zig");
const gpu_draw = @import("gpu_draw.zig");
const GdnPlan = @import("gdn_plan.zig").Plan;
const Ref = @import("projection.zig").Ref;

pub const flight_slots: usize = 4;
const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

const CopyOp = struct {
    src_off: usize,
    dst: mtl.Buffer,
    dst_off: usize,
    size: usize,
};

pub const FlightRing = struct {
    stages: [flight_slots]mtl.Buffer,
    cbs: [flight_slots]?mtl.CommandBuffer = @splat(null),
    event: mtl.Event,
    seq: u64 = 0,
    at: usize = 0,

    pub fn init(device: mtl.Device, attn_layers: usize) !FlightRing {
        const per_layer = (attn.planning.global_words + attn.planning.max_streams * attn.planning.stream_words) * 4 +
            attn.planning.max_streams * @sizeOf(attn.PagedPtrs);
        const bytes = 4096 + @max(attn_layers, 1) * (per_layer + 64);
        var stages: [flight_slots]mtl.Buffer = undefined;
        var made: usize = 0;
        errdefer for (stages[0..made]) |b| b.deinit();
        for (&stages) |*b| {
            b.* = try device.buffer(bytes, opts);
            made += 1;
        }
        const event = try device.event();
        return .{ .stages = stages, .event = event };
    }

    pub fn deinit(f: *FlightRing) void {
        f.drain();
        f.event.deinit();
        for (f.stages) |b| b.deinit();
    }

    pub fn drain(f: *FlightRing) void {
        for (&f.cbs) |*slot| if (slot.*) |cb| {
            cb.wait();
            cb.release();
            slot.* = null;
        };
    }

    fn acquireSlot(f: *FlightRing) usize {
        const idx = f.at % flight_slots;
        f.at += 1;
        if (f.cbs[idx]) |cb| {
            cb.wait();
            cb.release();
            f.cbs[idx] = null;
        }
        return idx;
    }

    fn appendBytes(stage: mtl.Buffer, cursor: *usize, bytes: []const u8, dst: mtl.Buffer, dst_off: usize, ops: *std.ArrayList(CopyOp), gpa: std.mem.Allocator) !void {
        const aligned = (cursor.* + 15) & ~@as(usize, 15);
        if (aligned + bytes.len > stage.length()) return error.FlightStageOverflow;
        @memcpy(stage.contents()[aligned..][0..bytes.len], bytes);
        try ops.append(gpa, .{ .src_off = aligned, .dst = dst, .dst_off = dst_off, .size = bytes.len });
        cursor.* = aligned + bytes.len;
    }

    /// Submit one 1-row decode step reading `from_slot` from `ring_picks` and drawing into `ring_picks`.
    pub fn submit(
        f: *FlightRing,
        r: *Runner,
        draw_ops: *const gpu_draw.Ops,
        slot: u32,
        ring_picks: mtl.Buffer,
        from_slot: u32,
        tail: forward.Tail,
    ) !mtl.CommandBuffer {
        if (r.failed or r.active != null or r.reduce != null) return error.RoundNotReady;
        const pos = r.offsets[slot];
        if (slot >= r.ready or pos + 1 > r.capacity) return error.CachePositionDiffers;
        const idx = f.acquireSlot();
        const stage = f.stages[idx];

        const dummy_id = [_]u32{0};
        const parent = [_]i32{-1};
        var round = try Round.init(r.allocator, &.{.{ .slot = slot, .start = pos, .capacity = r.capacity, .ids = &dummy_id, .parents = &parent }}, @intCast(r.model.config.conv_kernel), r.slots, @intCast(r.model.config.vocab));
        defer round.deinit();
        const kept_row = [_]u32{0};
        const paths = [_][]const u32{&kept_row};
        var recurrent = try round.recurrent(try r.params(1), &paths);
        defer recurrent.deinit();
        var attention_plan = try r.attentionPlan(&round);
        defer attention_plan.deinit();

        var ops: std.ArrayList(CopyOp) = .empty;
        defer ops.deinit(r.allocator);
        var cursor: usize = 0;

        // 1. Frame positions & dims (frame.ids[0] is written on GPU by tf_q27_copy_pick_to_id).
        const frame = &r.model.frame;
        const pos_i32 = [_]i32{@intCast(pos)};
        const dims_i32 = [_]i32{ 1, 16, 0, 0, 0, 0, 0, 0 };
        try appendBytes(stage, &cursor, std.mem.sliceAsBytes(&pos_i32), frame.get(.positions).buffer, frame.get(.positions).offset, &ops, r.allocator);
        try appendBytes(stage, &cursor, std.mem.sliceAsBytes(&dims_i32), frame.get(.dims).buffer, frame.get(.dims).offset, &ops, r.allocator);

        // 2. GDN metadata buffers.
        const gdn_meta = r.metadata();
        if (gdn_meta.flows) |fl| try appendBytes(stage, &cursor, std.mem.sliceAsBytes(recurrent.flows), fl.buffer, fl.offset, &ops, r.allocator);
        inline for (.{ "parents", "windows", "row_slots", "segments", "keeps", "kept_rows", "slot_steps" }) |name| {
            const ref = @field(gdn_meta, name);
            try appendBytes(stage, &cursor, std.mem.sliceAsBytes(@field(recurrent, name)), ref.buffer, ref.offset, &ops, r.allocator);
        }

        // 3. Attention scratch metadata buffers.
        try appendBytes(stage, &cursor, std.mem.sliceAsBytes(attention_plan.tile_stream), r.scratch.get(.tile_stream).buffer, 0, &ops, r.allocator);
        try appendBytes(stage, &cursor, std.mem.sliceAsBytes(attention_plan.q_rows), r.scratch.get(.q_rows).buffer, 0, &ops, r.allocator);
        try appendBytes(stage, &cursor, std.mem.sliceAsBytes(attention_plan.nodes), r.scratch.get(.nodes).buffer, 0, &ops, r.allocator);
        try appendBytes(stage, &cursor, std.mem.sliceAsBytes(attention_plan.paths), r.scratch.get(.paths).buffer, 0, &ops, r.allocator);
        try appendBytes(stage, &cursor, std.mem.sliceAsBytes(attention_plan.positions), r.scratch.get(.positions).buffer, 0, &ops, r.allocator);
        if (attention_plan.pairs > 0) try appendBytes(stage, &cursor, std.mem.sliceAsBytes(attention_plan.mates), r.scratch.get(.mates).buffer, 0, &ops, r.allocator);

        // 4. Per-attention-layer Binding meta + caches buffers.
        for (0..r.bindings.len) |ai| {
            var views: [attn.planning.max_streams]attn.Cache = undefined;
            const caches = r.layerCaches(ai, &round, &views);
            var staged = try r.bindings[ai].prepareStage(attention_plan, caches);
            const cache_bytes = if (staged.paged) std.mem.sliceAsBytes(&staged.paged_ptrs) else std.mem.sliceAsBytes(&staged.cache_ptrs);
            try appendBytes(stage, &cursor, cache_bytes, r.bindings[ai].get(.caches).buffer, 0, &ops, r.allocator);
            try appendBytes(stage, &cursor, std.mem.sliceAsBytes(&staged.meta), r.bindings[ai].get(.meta).buffer, 0, &ops, r.allocator);
        }
        // set once every upload is staged, so a stage overflow leaves no fingerprint for bytes never copied
        r.scratch.uploaded = attn.fingerprint(attention_plan);

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const queue = r.passQueue(1);
        const cb = queue.commandBuffer();
        if (f.seq > 0) cb.waitForEvent(f.event, f.seq);

        const blit = cb.blit();
        for (ops.items) |op| blit.copy(stage, op.src_off, op.dst, op.dst_off, op.size);
        blit.end();

        const enc = cb.compute(.concurrent);
        var ended = false;
        errdefer if (!ended) enc.end();

        draw_ops.encodeCopyPickToId(enc, ring_picks, from_slot, frame.get(.ids), @intCast(r.model.config.vocab));
        enc.barrier();

        r.accepted_chain = true;
        r.async_staged = true;
        r.current_round = &round;
        r.current_gdn = &recurrent;
        r.current_attention = &attention_plan;
        r.current_placed = .{};
        defer {
            r.accepted_chain = false;
            r.async_staged = false;
            r.current_round = null;
            r.current_gdn = null;
            r.current_attention = null;
            r.current_placed = .{};
        }
        var stages = forward.Stages{
            .model = r.model,
            .rows = 1,
            .hooks = .{ .ptr = r, .gdn = Runner.gdnForward, .attention = Runner.attentionForward },
            .head = .all,
            .tail = tail,
        };
        var lane = @import("core").segments.Lane{ .k = 0, .cb = cb, .enc = enc, .fence = undefined };
        try stages.begin(&lane);
        for (0..r.model.config.layers) |li| {
            try stages.pre(&lane, li);
            try stages.mixer(&lane, li);
            try stages.post(&lane, li);
        }
        try stages.finish(&lane);
        lane.enc.end();
        ended = true;

        f.seq += 1;
        cb.signalEvent(f.event, f.seq);
        cb.commit();
        r.offsets[slot] = pos + 1;
        const retained = cb.retain();
        f.cbs[idx] = cb.retain();
        return retained;
    }
};
