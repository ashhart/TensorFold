//! The decode feedback tests' fake driver, whose copy-stream copies wait for a sync, and their reference decoder.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const ring_mod = @import("ring.zig");
const session_mod = @import("session.zig");

/// The tests' copy stream: its D2H copies run only when a later event or the stream is synchronized.
pub const copy_stream: u32 = 2;

const Queued = struct { dst: []u8, src: []const u8, ev: usize = 0 };

pub const MockOps = struct {
    const Self = @This();
    pub const DeviceBuf = struct { id: usize, bytes: []u8 };
    pub const PinnedBuf = struct { id: usize, bytes: []u8 };
    pub const Stream = u32;
    pub const Event = struct { id: usize };

    gpa: std.mem.Allocator,
    next_id: usize = 1,
    live_dev: usize = 0,
    live_pin: usize = 0,
    live_ev: usize = 0,
    dev_alloc_calls: usize = 0,
    pin_alloc_calls: usize = 0,
    ev_create_calls: usize = 0,
    h2d_calls: usize = 0,
    d2h_calls: usize = 0,
    sync_ev_calls: usize = 0,
    record_ev_calls: usize = 0,

    fail_dev_at: ?usize = null,
    fail_pin_at: ?usize = null,
    fail_ev_at: ?usize = null,
    fail_h2d_at: ?usize = null,
    fail_d2h_at: ?usize = null,
    fail_sync_ev_at: ?usize = null,
    fail_record_ev_at: ?usize = null,
    sync_stream_calls: usize = 0,
    fail_sync_stream_at: ?usize = null,
    queued: [8]Queued = undefined,
    queued_len: usize = 0,

    // Tracks pinned buffers currently referenced by an unsynchronized H2D copy.
    pin_busy: [64]bool = @splat(false),
    ev_clears_pin_from: [64]usize = @splat(0),
    ev_clears_pin_to: [64]usize = @splat(0),
    last_h2d_pin_ids: [8]usize = @splat(0),
    last_h2d_count: usize = 0,

    pub fn allocDevice(self: *Self, bytes: usize) !DeviceBuf {
        const call = self.dev_alloc_calls;
        self.dev_alloc_calls += 1;
        if (self.fail_dev_at) |at| if (call == at) return error.OutOfDeviceMemory;
        const mem = try self.gpa.alloc(u8, bytes);
        @memset(mem, 0);
        const id = self.next_id;
        self.next_id += 1;
        self.live_dev += 1;
        return .{ .id = id, .bytes = mem };
    }

    pub fn freeDevice(self: *Self, buf: DeviceBuf) void {
        self.gpa.free(buf.bytes);
        self.live_dev -= 1;
    }

    pub fn allocPinned(self: *Self, bytes: usize) !PinnedBuf {
        const call = self.pin_alloc_calls;
        self.pin_alloc_calls += 1;
        if (self.fail_pin_at) |at| if (call == at) return error.OutOfMemory;
        const mem = try self.gpa.alloc(u8, bytes);
        @memset(mem, 0);
        const id = self.next_id;
        self.next_id += 1;
        self.live_pin += 1;
        return .{ .id = id, .bytes = mem };
    }

    pub fn freePinned(self: *Self, buf: PinnedBuf) void {
        if (buf.id < self.pin_busy.len) self.pin_busy[buf.id] = false;
        self.gpa.free(buf.bytes);
        self.live_pin -= 1;
    }

    pub fn pinnedSlice(_: *const Self, buf: PinnedBuf) []u8 {
        return buf.bytes;
    }

    pub fn deviceAddr(_: *const Self, buf: DeviceBuf) u64 {
        return @intFromPtr(buf.bytes.ptr);
    }

    pub fn createEvent(self: *Self) !Event {
        const call = self.ev_create_calls;
        self.ev_create_calls += 1;
        if (self.fail_ev_at) |at| if (call == at) return error.CudaFailed;
        const id = self.next_id;
        self.next_id += 1;
        self.live_ev += 1;
        return .{ .id = id };
    }

    pub fn destroyEvent(self: *Self, _: Event) void {
        self.live_ev -= 1;
    }

    pub fn recordEvent(self: *Self, ev: Event, stream: Stream) !void {
        const call = self.record_ev_calls;
        self.record_ev_calls += 1;
        if (self.fail_record_ev_at) |at| if (call == at) return error.CudaFailed;
        if (stream == copy_stream) for (self.queued[0..self.queued_len]) |*q| {
            if (q.ev == 0) q.ev = ev.id;
        };
        if (stream == 1 and ev.id < self.ev_clears_pin_from.len and self.last_h2d_count > 0) {
            var lo: usize = std.math.maxInt(usize);
            var hi: usize = 0;
            for (self.last_h2d_pin_ids[0..self.last_h2d_count]) |pid| {
                lo = @min(lo, pid);
                hi = @max(hi, pid);
            }
            self.ev_clears_pin_from[ev.id] = lo;
            self.ev_clears_pin_to[ev.id] = hi;
            self.last_h2d_count = 0;
        }
    }

    pub fn waitEvent(_: *Self, _: Stream, _: Event) !void {}

    pub fn syncEvent(self: *Self, ev: Event) !void {
        const call = self.sync_ev_calls;
        self.sync_ev_calls += 1;
        if (self.fail_sync_ev_at) |at| if (call == at) return error.CudaContextLost;
        var through: usize = 0;
        for (self.queued[0..self.queued_len], 1..) |q, n| {
            if (q.ev == ev.id) through = n;
        }
        self.runCopies(through);
        if (ev.id < self.ev_clears_pin_from.len and self.ev_clears_pin_from[ev.id] != 0) {
            const lo = self.ev_clears_pin_from[ev.id];
            const hi = self.ev_clears_pin_to[ev.id];
            var pid = lo;
            while (pid <= hi and pid < self.pin_busy.len) : (pid += 1) {
                self.pin_busy[pid] = false;
            }
            self.ev_clears_pin_from[ev.id] = 0;
            self.ev_clears_pin_to[ev.id] = 0;
        }
    }

    pub fn memcpyH2DAsync(self: *Self, dst: DeviceBuf, src: PinnedBuf, bytes: usize, _: Stream) !void {
        const call = self.h2d_calls;
        self.h2d_calls += 1;
        if (self.fail_h2d_at) |at| if (call == at) return error.CudaFailed;
        if (src.id < self.pin_busy.len) {
            if (self.pin_busy[src.id]) return error.InFlightSlotOverwrite;
            self.pin_busy[src.id] = true;
            if (self.last_h2d_count < self.last_h2d_pin_ids.len) {
                self.last_h2d_pin_ids[self.last_h2d_count] = src.id;
                self.last_h2d_count += 1;
            }
        }
        @memcpy(dst.bytes[0..bytes], src.bytes[0..bytes]);
    }

    pub fn memcpyD2HAsync(self: *Self, dst: PinnedBuf, src: DeviceBuf, bytes: usize, stream: Stream) !void {
        const call = self.d2h_calls;
        self.d2h_calls += 1;
        if (self.fail_d2h_at) |at| if (call == at) return error.CudaFailed;
        if (stream != copy_stream) return @memcpy(dst.bytes[0..bytes], src.bytes[0..bytes]);
        if (self.queued_len == self.queued.len) return error.CopyQueueFull;
        self.queued[self.queued_len] = .{ .dst = dst.bytes[0..bytes], .src = src.bytes[0..bytes] };
        self.queued_len += 1;
    }

    pub fn syncStream(self: *Self, stream: Stream) !void {
        const call = self.sync_stream_calls;
        self.sync_stream_calls += 1;
        if (self.fail_sync_stream_at) |at| if (call == at) return error.CudaContextLost;
        if (stream == copy_stream) self.runCopies(self.queued_len);
    }

    /// Runs the oldest `n` queued copies in stream order, reading device bytes as they are now.
    fn runCopies(self: *Self, n: usize) void {
        for (self.queued[0..n]) |q| @memcpy(q.dst, q.src);
        std.mem.copyForwards(Queued, self.queued[0 .. self.queued_len - n], self.queued[n..self.queued_len]);
        self.queued_len -= n;
    }
};

fn mix64(v: u64) u64 {
    var x = v;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

const vocab_size: usize = 32;
const max_kv: usize = 64;

pub const SimDecoder = struct {
    const Self = @This();
    kv: [8][max_kv]u64 = @splat(@splat(0)),
    slot_logprobs: [ring_mod.slot_count][8]f32 = @splat(@splat(0.0)),
    forced_stop_pos: [8]?u32 = @splat(null),
    observed_addrs: [ring_mod.slot_count]?ring_mod.SlotAddresses = @splat(null),

    pub fn stepOne(self: *Self, lane_idx: usize, input_tok: u32, pos: u32, seed: u64, temp: f32, stop_tok: u32) struct { tok: u32, lp: f32 } {
        const prev_h: u64 = if (pos > 0) self.kv[lane_idx][pos - 1] else 0x1357_9bdf_2468_ace0;
        const next_h = mix64(prev_h ^ (@as(u64, input_tok) *% 0x9E3779B97F4A7C15) ^ pos);
        self.kv[lane_idx][pos] = next_h;
        var logits: [vocab_size]f32 = undefined;
        var max_l: f32 = -std.math.inf(f32);
        for (0..vocab_size) |v| {
            const b = mix64(next_h ^ @as(u64, @intCast(v)));
            const raw: i32 = @as(i32, @intCast(b & 0xFF)) - 128;
            logits[v] = @as(f32, @floatFromInt(raw)) * 0.03125;
            if (self.forced_stop_pos[lane_idx]) |fpos| {
                if (pos == fpos and v == stop_tok) logits[v] = 16.0;
            }
            if (logits[v] > max_l) max_l = logits[v];
        }
        var sum_exp: f32 = 0.0;
        for (logits) |l| sum_exp += @exp(l - max_l);
        const lse = max_l + @log(sum_exp);
        var best_tok: u32 = 0;
        var best_score: f32 = -std.math.inf(f32);
        for (logits, 0..) |l, v| {
            const score: f32 = if (temp <= 0.0) l else blk: {
                const bits = mix64(mix64(seed +% 0x9E3779B97F4A7C15) ^ (@as(u64, pos) *% 0xD1B54A32D192ED03) ^ @as(u64, @intCast(v)));
                const u: f32 = @min((@as(f32, @floatFromInt(@as(u32, @intCast(bits >> 40)))) + 0.5) * (1.0 / 16777216.0), @as(f32, @bitCast(@as(u32, 0x3F7F_FFFF))));
                break :blk (l / temp) - @log(-@log(u));
            };
            if (score > best_score) {
                best_score = score;
                best_tok = @intCast(v);
            }
        }
        return .{ .tok = best_tok, .lp = logits[best_tok] - lse };
    }

    pub fn enqueueDecodeStep(
        self: *Self,
        _: MockOps.Stream,
        addrs: ring_mod.SlotAddresses,
        lanes: []const session_mod.LaneState,
        slot_idx: usize,
    ) !void {
        if (self.observed_addrs[slot_idx]) |prev| {
            try t.expectEqual(prev, addrs);
        } else {
            self.observed_addrs[slot_idx] = addrs;
        }
        const in_ptr: [*]const u32 = @ptrFromInt(addrs.feedback_tokens_addr);
        const out_ptr: [*]u32 = @ptrFromInt(addrs.sampled_tokens_addr);
        const pos_ptr: [*]const u32 = @ptrFromInt(addrs.positions_addr);
        for (lanes, 0..) |lane, i| {
            if (!lane.active) continue;
            const res = self.stepOne(i, in_ptr[i], pos_ptr[i], lane.seed, lane.temperature, lane.stop_token);
            out_ptr[i] = res.tok;
            self.slot_logprobs[slot_idx][i] = res.lp;
        }
    }

    pub fn lastLogprob(self: *const Self, slot_idx: usize, lane_idx: usize) f32 {
        return self.slot_logprobs[slot_idx][lane_idx];
    }

    pub fn rollbackOverrun(self: *Self, lane_idx: usize, restored_kv_pos: u32) void {
        if (restored_kv_pos < max_kv) self.kv[lane_idx][restored_kv_pos] = 0;
    }
};

pub const SyncOutcome = struct {
    emitted: std.ArrayList(session_mod.CommittedStep) = .empty,
    lanes: [8]session_mod.LaneState = @splat(.{}),
    syncs: u64 = 0,
    pub fn deinit(self: *SyncOutcome) void {
        self.emitted.deinit(a);
    }
};

pub fn runSyncBaseline(model: *SimDecoder, specs: []const session_mod.LaneSpec) !SyncOutcome {
    var out: SyncOutcome = .{};
    errdefer out.deinit();
    for (specs, 0..) |sp, i| {
        out.lanes[i] = .{
            .seq_len = sp.initial_seq_len,
            .kv_pos = sp.initial_kv_pos,
            .rng_pos = sp.initial_seq_len,
            .emitted = 0,
            .max_tokens = sp.max_tokens,
            .stop_token = sp.stop_token,
            .seed = sp.seed,
            .temperature = sp.temperature,
            .active = sp.max_tokens > 0,
            .last_token = sp.initial_token,
        };
    }
    while (true) {
        var any = false;
        for (0..specs.len) |i| if (out.lanes[i].active) {
            any = true;
            break;
        };
        if (!any) break;
        out.syncs += 1;
        for (0..specs.len) |i| {
            const l = &out.lanes[i];
            if (!l.active) continue;
            const res = model.stepOne(i, l.last_token, l.kv_pos, l.seed, l.temperature, l.stop_token);
            l.kv_pos += 1;
            l.seq_len += 1;
            l.rng_pos += 1;
            l.emitted += 1;
            l.last_token = res.tok;
            try out.emitted.append(a, .{ .lane = i, .token = res.tok, .logprob = res.lp });
            if (res.tok == l.stop_token or l.emitted >= l.max_tokens) l.active = false;
        }
    }
    return out;
}
