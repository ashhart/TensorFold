//! GPU next-token handle ring and in-command-buffer verify/advance draw orchestration for Qwen3.8-27B Metal.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const q = tf.qwen27;
const lanes = tf.lanes;
const be = lanes.backend;
const contract = tf.tree_round;
const keep = @import("qwen27_keep.zig");
const gpu_draw = q.gpu_draw;
const async_step = q.async_step;
const lb = @import("qwen27_lanes.zig");

/// Drawn tokens a handle names: streams opened together take up to three each before a round reads them.
pub const ring_len: usize = 1024;
const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

/// Planned GPU draws encoded in the verify/advance command buffer tail.
pub const DrawPlan = struct {
    greedy_any: bool = false,
    greedy_all_rows: bool = false,
    sampled_rules: [lb.batch_rows]gpu_draw.SampleRule = undefined,
    sampled_n: usize = 0,
    gpu_row: [lb.batch_rows]bool = @splat(false),
    total: usize = 0,

    pub fn active(p: *const DrawPlan) bool {
        return p.greedy_any or p.sampled_n > 0;
    }

    pub fn build(windows: []const be.Window, firsts: []const u32, vocab: u32, total: usize) DrawPlan {
        var p: DrawPlan = .{ .total = total };
        var any_non_greedy = false;
        for (windows, firsts) |w, first| {
            const rows = w.rows();
            const pens = w.stream.penalties.active();
            if (w.masks.len > 0 or pens) {
                any_non_greedy = true;
                continue;
            }
            if (w.stream.sampling) |s| {
                if (s.temperature <= 0.0) {
                    p.greedy_any = true;
                    for (0..rows) |r| p.gpu_row[first + r] = true;
                } else if (gpu_draw.supportsSampling(s.temperature, s.top_k, vocab)) {
                    any_non_greedy = true;
                    const min_log = s.minLog();
                    for (0..rows) |r| {
                        const row_idx: u32 = @intCast(first + r);
                        p.sampled_rules[p.sampled_n] = gpu_draw.SampleRule.init(
                            s.seed,
                            w.positions[r],
                            s.temperature,
                            s.top_k,
                            s.top_p,
                            s.min_p,
                            min_log,
                            vocab,
                            vocab,
                            row_idx,
                            row_idx,
                        );
                        p.sampled_n += 1;
                        p.gpu_row[row_idx] = true;
                    }
                } else {
                    any_non_greedy = true;
                }
            } else {
                p.greedy_any = true;
                for (0..rows) |r| p.gpu_row[first + r] = true;
            }
        }
        p.greedy_all_rows = p.greedy_any and !any_non_greedy;
        return p;
    }
};

pub const State = struct {
    ring_picks: mtl.Buffer,
    ring_cb: [ring_len]?mtl.CommandBuffer = @splat(null),
    next: u64 = 0,
    draw_ops: gpu_draw.Ops,
    flights: async_step.FlightRing,
    plan: DrawPlan = .{},
    single_rule: ?gpu_draw.SampleRule = null,
    single_pick_slot: u32 = 0,

    pub fn init(device: mtl.Device, attn_layers: usize) !State {
        const ring_picks = try device.buffer(ring_len * @sizeOf(gpu_draw.Pick), opts);
        errdefer ring_picks.deinit();
        @memset(ring_picks.slice(gpu_draw.Pick, ring_len), .{ .token = 0, .nonfinite = 0 });
        var draw_ops = try gpu_draw.Ops.init(device, lb.batch_rows);
        errdefer draw_ops.deinit();
        var flights = try async_step.FlightRing.init(device, attn_layers);
        errdefer flights.deinit();
        return .{ .ring_picks = ring_picks, .draw_ops = draw_ops, .flights = flights };
    }

    pub fn deinit(s: *State) void {
        s.drain() catch {};
        s.flights.deinit();
        s.draw_ops.deinit();
        s.ring_picks.deinit();
    }

    /// Wait for every in-flight handle command buffer before touching synchronous runner state.
    pub fn drain(s: *State) !void {
        var first_err: ?anyerror = null;
        for (&s.ring_cb) |*slot| if (slot.*) |cb| {
            cb.wait();
            if (q.decode_round.gpuFailed(cb, "a queued step") and first_err == null) first_err = error.DrawGpuFailure;
            cb.release();
            slot.* = null;
        };
        s.flights.drain();
        if (first_err) |err| return err;
    }

    pub fn pushHost(s: *State, token: u32) u64 {
        const h = s.next;
        const slot = h % ring_len;
        if (s.ring_cb[slot]) |cb| {
            cb.wait();
            cb.release();
            s.ring_cb[slot] = null;
        }
        s.ring_picks.slice(gpu_draw.Pick, ring_len)[slot] = .{ .token = token, .nonfinite = 0 };
        s.next += 1;
        return h;
    }

    pub fn readHandle(s: *State, handle: u64, vocab: u32) !u32 {
        if (handle >= s.next or s.next - handle > ring_len) return error.NoSuchToken;
        const slot = handle % ring_len;
        if (s.ring_cb[slot]) |cb| {
            s.ring_cb[slot] = null;
            defer cb.release();
            cb.wait();
            if (q.decode_round.gpuFailed(cb, "a queued draw")) return error.DrawGpuFailure;
        }
        const pick = s.ring_picks.slice(gpu_draw.Pick, ring_len)[slot];
        if (pick.nonfinite != 0 or pick.token == gpu_draw.invalid_token or pick.token >= vocab) return error.NonfiniteQwenLogits;
        return pick.token;
    }

    pub fn canDrawGpu(s: *const lanes.Stream, vocab: u32) bool {
        if (s.grammar != null or s.penalties.active()) return false;
        const sampling = s.sampling orelse return true;
        return gpu_draw.supportsSampling(sampling.temperature, sampling.top_k, vocab);
    }

    /// Whether `queueFn` can submit an asynchronous 1-row GPU flight without waiting on the CPU.
    pub fn canAsyncQueue(b: *lb.Metal, s: *const lanes.Stream, slot: u32) bool {
        const r = b.runner;
        const vocab: u32 = @intCast(r.model.config.vocab);
        if (r.path_b) |p| if (p.audit != null) return false;
        if (r.reduce != null or r.failed or r.active != null or r.pending_keep != null) return false;
        if (r.trace != null or r.model.ane != null or r.images != null or r.gdn.marks != null or r.capture_taps) return false;
        if (b.drafter(slot) != null or b.ringOf(slot) != null) return false;
        if (!canDrawGpu(s, vocab)) return false;
        if (slot >= r.ready or r.offsets[slot] + 1 > r.capacity) return false;
        if (r.kv != null or r.kv_step != null) return false; // paged/growing KV drains before cover/reserve
        if (r.gdn.before_slots != 0) return false;
        if (r.model.frame.standby != null and !r.model.frame.small) return false;
        return true;
    }

    /// Encode the planned verify/advance GPU draws (greedy and/or seeded) in the forward command buffer tail.
    pub fn encodeVerifyTail(ptr: *anyopaque, e: mtl.ComputeEncoder) !void {
        const b = lb.Metal.self(ptr);
        const p = &b.gpu_ring.plan;
        const logits = b.runner.model.frame.get(.logits);
        if (p.greedy_any) {
            if (p.greedy_all_rows) {
                try keep.encodeArgmaxRange(b, e, 0, p.total);
            } else {
                // Encode contiguous greedy-only spans so sampled rows in `b.picks` are never overwritten.
                var r: usize = 0;
                while (r < p.total) {
                    if (!p.gpu_row[r] or isSampledRow(p, r)) {
                        r += 1;
                        continue;
                    }
                    var n: usize = 1;
                    while (r + n < p.total and p.gpu_row[r + n] and !isSampledRow(p, r + n)) n += 1;
                    try keep.encodeArgmaxRange(b, e, r, n);
                    r += n;
                }
            }
        }
        if (p.sampled_n > 0) {
            if (p.greedy_any) e.barrier();
            try b.gpu_ring.draw_ops.encodeSampled(e, logits, b.picks, p.sampled_rules[0..p.sampled_n]);
        }
    }

    fn isSampledRow(p: *const DrawPlan, row: usize) bool {
        for (p.sampled_rules[0..p.sampled_n]) |rule| if (rule.row_in == row) return true;
        return false;
    }

    /// Encode a single 1-row GPU draw into `ring_picks[single_pick_slot]` inside an async queued command buffer.
    pub fn encodeQueuedTail(ptr: *anyopaque, e: mtl.ComputeEncoder) !void {
        const b = lb.Metal.self(ptr);
        const logits = b.runner.model.frame.get(.logits);
        const vocab: u32 = @intCast(b.runner.model.config.vocab);
        const dst_slot = b.gpu_ring.single_pick_slot;
        if (b.gpu_ring.single_rule) |rule| {
            b.gpu_ring.draw_ops.encodeSampledInline(e, logits, b.gpu_ring.ring_picks, rule);
        } else {
            try b.ops.argmaxChunks(
                e,
                .{ .buf = logits.buffer, .off = logits.offset },
                .{ .buf = b.gpu_ring.ring_picks, .off = @as(usize, dst_slot) * @sizeOf(contract.Pick) },
                .{ .rows = 1, .vocab = vocab, .stride = vocab },
            );
        }
    }

    /// Submit an async 1-row GPU step reading `feed` and writing the next pick handle without waiting.
    pub fn submitQueued(b: *lb.Metal, s: *lanes.Stream, feed: be.Feed, position: u64, slot: u32) !u64 {
        const ring = &b.gpu_ring;
        const vocab: u32 = @intCast(b.runner.model.config.vocab);
        const from_slot: u32 = switch (feed) {
            .handle => |h| blk: {
                if (h >= ring.next or ring.next - h > ring_len) return error.NoSuchToken;
                break :blk @intCast(h % ring_len);
            },
            .value => |v| @intCast(ring.pushHost(v) % ring_len),
        };
        const to_handle = ring.next;
        const to_slot: u32 = @intCast(to_handle % ring_len);
        if (ring.ring_cb[to_slot]) |cb| {
            cb.wait();
            cb.release();
            ring.ring_cb[to_slot] = null;
        }
        ring.single_pick_slot = to_slot;
        ring.single_rule = if (s.sampling) |smp| (if (smp.temperature > 0.0)
            gpu_draw.SampleRule.init(smp.seed, position, smp.temperature, smp.top_k, smp.top_p, smp.min_p, smp.minLog(), vocab, vocab, 0, to_slot)
        else
            null) else null;
        const cb = try ring.flights.submit(
            b.runner,
            &ring.draw_ops,
            slot,
            ring.ring_picks,
            from_slot,
            .{ .ptr = b, .encode = encodeQueuedTail },
        );
        ring.ring_cb[to_slot] = cb;
        ring.next += 1;
        return to_handle;
    }

    /// Synchronous GPU draw for row 0 into a fresh handle slot (used by `firstFn` for unmasked streams).
    pub fn drawFirstGpu(b: *lb.Metal, s: *const lanes.Stream, position: u64) !u64 {
        const ring = &b.gpu_ring;
        const vocab: u32 = @intCast(b.runner.model.config.vocab);
        const to_handle = ring.next;
        const to_slot: u32 = @intCast(to_handle % ring_len);
        if (ring.ring_cb[to_slot]) |cb| {
            cb.wait();
            cb.release();
            ring.ring_cb[to_slot] = null;
        }
        ring.single_pick_slot = to_slot;
        ring.single_rule = if (s.sampling) |smp| (if (smp.temperature > 0.0)
            gpu_draw.SampleRule.init(smp.seed, position, smp.temperature, smp.top_k, smp.top_p, smp.min_p, smp.minLog(), vocab, vocab, 0, to_slot)
        else
            null) else null;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = b.runner.passQueue(1).commandBuffer();
        if (ring.flights.seq > 0) cb.waitForEvent(ring.flights.event, ring.flights.seq);
        const e = cb.compute(.serial);
        try encodeQueuedTail(b, e);
        e.end();
        ring.flights.seq += 1;
        cb.signalEvent(ring.flights.event, ring.flights.seq);
        cb.commit();
        ring.ring_cb[to_slot] = cb.retain();
        ring.next += 1;
        return to_handle;
    }
};

test {
    _ = @import("qwen27_gpu_ring_test.zig");
}
