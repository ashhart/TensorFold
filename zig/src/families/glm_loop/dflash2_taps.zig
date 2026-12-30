//! Target boundary tap capture and per-slot TapStore for GLM-5.4 DFlash2 (zero cost when inactive).
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const cfg = @import("dflash2_config.zig");
const dk = @import("dflash2_kernels.zig");

const be = lanes.backend;
const Stream = lanes.Stream;

pub const TapCapture = struct {
    boundaries: []const u32,
    dst: mtl.Buffer,
    pipe: mtl.Pipeline,

    pub fn indexOf(tc: TapCapture, boundary: u32) ?u32 {
        for (tc.boundaries, 0..) |b, i| if (b == boundary) return @intCast(i);
        return null;
    }

    pub fn encode(tc: TapCapture, enc: mtl.ComputeEncoder, src: mtl.Buffer, rows: u32, hidden: u32, tap_idx: u32) !void {
        if (rows == 0 or hidden == 0 or tap_idx >= tc.boundaries.len) return error.InvalidDispatchDims;
        const need_src = @as(usize, rows) * hidden * 2;
        const need_dst = @as(usize, rows) * tc.boundaries.len * hidden * 2;
        if (need_src > src.length() or need_dst > tc.dst.length()) return error.BufferOutOfBounds;
        const h4 = (hidden + 3) / 4;
        const groups_x: usize = @intCast((@as(u64, h4) + 255) / 256);
        enc.setPipeline(tc.pipe);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(tc.dst, 0, 1);
        enc.setValue(dk.TapArgs{
            .rows = rows,
            .hidden = hidden,
            .ntaps = @intCast(tc.boundaries.len),
            .tap_idx = tap_idx,
        }, 2);
        enc.dispatchGroups(.{ .width = @max(groups_x, 1), .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }
};

pub const SlotTap = struct {
    buf: ?mtl.Buffer = null,
    off: usize = 0,
    start: u64 = 0,
    rows: u32 = 0,
    last_valid: bool = false,
    last_pos: u64 = 0,
};

pub const TapStore = struct {
    boundaries: [cfg.max_taps]u32 = @splat(0),
    n_taps: u32 = 0,
    row_bytes: usize,
    scratch_buf: mtl.Buffer, // [max_rows, n_taps, hidden] BF16
    last_buf: mtl.Buffer, // [max_slots, n_taps, hidden] BF16
    slots: [8]SlotTap = @splat(.{}),
    sink: ?be.FeatureSink = null,

    pub fn init(device: mtl.Device, eff_layers: u32, hidden: u32, max_rows: u32, max_slots: usize, taps: []const u32) !TapStore {
        if (taps.len == 0 or taps.len > cfg.max_taps) return error.UnsupportedGlmLoopDFlash2;
        var bs: [cfg.max_taps]u32 = @splat(0);
        for (taps, 0..) |b, i| {
            if (b > eff_layers) return error.UnsupportedGlmLoopDFlash2;
            if (i > 0 and b <= bs[i - 1]) return error.UnsupportedGlmLoopDFlash2;
            bs[i] = b;
        }
        const row_bytes: usize = taps.len * @as(usize, hidden) * 2;
        const opts = mtl.ResourceOptions.shared;
        const scratch_buf = try device.buffer(@max(@as(usize, max_rows) * row_bytes, 256), opts);
        errdefer scratch_buf.deinit();
        const last_buf = try device.buffer(@max(@max(max_slots, 1) * row_bytes, 256), opts);
        return .{
            .boundaries = bs,
            .n_taps = @intCast(taps.len),
            .row_bytes = row_bytes,
            .scratch_buf = scratch_buf,
            .last_buf = last_buf,
        };
    }

    pub fn prepare(slot_opt: *?TapStore, device: mtl.Device, eff_layers: u32, hidden: u32, max_rows: u32, max_slots: usize, taps: []const u32) !void {
        if (slot_opt.*) |*ts| {
            if (ts.matches(taps)) return;
            ts.deinit();
            slot_opt.* = null;
        }
        slot_opt.* = try init(device, eff_layers, hidden, max_rows, max_slots, taps);
    }

    pub fn deinit(ts: *TapStore) void {
        ts.last_buf.deinit();
        ts.scratch_buf.deinit();
    }

    pub fn matches(ts: *const TapStore, taps: []const u32) bool {
        return taps.len == ts.n_taps and std.mem.eql(u32, ts.boundaries[0..ts.n_taps], taps);
    }

    pub fn capture(ts: *const TapStore, pipe: mtl.Pipeline) TapCapture {
        return .{ .boundaries = ts.boundaries[0..ts.n_taps], .dst = ts.scratch_buf, .pipe = pipe };
    }

    pub fn clearSlot(ts: *TapStore, slot: u32) void {
        if (slot < ts.slots.len) ts.slots[slot] = .{};
    }

    pub fn recordChunkSpan(ts: *TapStore, s: *Stream, slot: u32, start: u64, rows: u32) !void {
        if (rows == 0 or slot >= ts.slots.len) return;
        const f = be.Features{
            .buffer = @intFromPtr(ts.scratch_buf.id),
            .offset = 0,
            .rows = rows,
            .row_bytes = @intCast(ts.row_bytes),
            .space = .device,
            .dtype = .bf16,
        };
        if (ts.sink) |sink| try sink.take(sink.ptr, s, f, start);
        ts.slots[slot].buf = ts.scratch_buf;
        ts.slots[slot].off = 0;
        ts.slots[slot].start = start;
        ts.slots[slot].rows = rows;
    }

    pub fn recordChunk(ts: *TapStore, s: *Stream, slot: u32, start: u64, rows: u32, is_final: bool) !void {
        if (rows == 0 or slot >= ts.slots.len) return;
        try ts.recordChunkSpan(s, slot, start, rows);
        if (is_final) ts.saveLastRow(slot, rows - 1, start + rows - 1);
    }

    pub fn recordVerify(ts: *TapStore, slot: u32, first_row: usize, start: u64, rows: u32) void {
        if (slot >= ts.slots.len) return;
        ts.slots[slot].buf = ts.scratch_buf;
        ts.slots[slot].off = first_row * ts.row_bytes;
        ts.slots[slot].start = start;
        ts.slots[slot].rows = rows;
    }

    pub fn recordOne(ts: *TapStore, slot: u32, pos: u64) void {
        if (slot >= ts.slots.len) return;
        ts.slots[slot].buf = ts.scratch_buf;
        ts.slots[slot].off = 0;
        ts.slots[slot].start = pos;
        ts.slots[slot].rows = 1;
        ts.saveLastRow(slot, 0, pos);
    }

    fn saveLastRow(ts: *TapStore, slot: u32, src_row: usize, pos: u64) void {
        const rb = ts.row_bytes;
        const src = ts.scratch_buf.slice(u8, (src_row + 1) * rb)[src_row * rb ..][0..rb];
        const dst = ts.last_buf.slice(u8, (@as(usize, slot) + 1) * rb)[@as(usize, slot) * rb ..][0..rb];
        @memcpy(dst, src);
        ts.slots[slot].last_valid = true;
        ts.slots[slot].last_pos = pos;
    }

    pub fn view(ts: *const TapStore, slot: u32, taps: []const u32, start: u64, count: u32) !be.Features {
        if (!ts.matches(taps)) return error.UnpreparedGlmLoopTaps;
        if (count == 0 or slot >= ts.slots.len) return error.GlmLoopTapsNotHeld;
        const st = ts.slots[slot];
        if (st.buf) |buf| {
            if (start >= st.start) {
                const rel = start - st.start;
                if (rel <= st.rows and count <= st.rows - rel) {
                    return .{
                        .buffer = @intFromPtr(buf.id),
                        .offset = st.off + @as(usize, @intCast(rel)) * ts.row_bytes,
                        .rows = count,
                        .row_bytes = @intCast(ts.row_bytes),
                        .space = .device,
                        .dtype = .bf16,
                    };
                }
            }
        }
        if (count == 1 and st.last_valid and start == st.last_pos) {
            return .{
                .buffer = @intFromPtr(ts.last_buf.id),
                .offset = @as(usize, slot) * ts.row_bytes,
                .rows = 1,
                .row_bytes = @intCast(ts.row_bytes),
                .space = .device,
                .dtype = .bf16,
            };
        }
        return error.GlmLoopTapsNotHeld;
    }

    pub fn promptHeldPos(ts: *const TapStore, slot: u32) ?u64 {
        if (slot >= ts.slots.len) return null;
        const st = ts.slots[slot];
        if (st.buf != null and st.rows > 0) return st.start;
        if (st.last_valid) return st.last_pos;
        return null;
    }
};

test "glm_loop dflash2_taps: TapStore view, recordVerify, recordChunk, promptHeldPos, and clearSlot" {
    const t = std.testing;
    const scratch_id: usize = 0x10000;
    const last_id: usize = 0x20000;
    const rb: usize = 5 * 64 * 2;
    const taps = [_]u32{ 82, 88, 94, 100, 106 };
    var ts = TapStore{
        .boundaries = .{ 82, 88, 94, 100, 106, 0, 0, 0 },
        .n_taps = 5,
        .row_bytes = rb,
        .scratch_buf = .{ .id = @ptrFromInt(scratch_id) },
        .last_buf = .{ .id = @ptrFromInt(last_id) },
    };

    try t.expect(ts.matches(&taps));
    try t.expect(!ts.matches(&.{ 82, 88, 94, 100 }));
    try t.expect(!ts.matches(&.{ 82, 88, 94, 100, 105 }));
    try t.expectEqual(@as(?u64, null), ts.promptHeldPos(0));
    try t.expectEqual(@as(?u64, null), ts.promptHeldPos(8));
    try t.expectError(error.UnpreparedGlmLoopTaps, ts.view(0, &.{ 82, 88 }, 0, 1));
    try t.expectError(error.GlmLoopTapsNotHeld, ts.view(0, &taps, 0, 0));
    try t.expectError(error.GlmLoopTapsNotHeld, ts.view(0, &taps, 0, 1));
    try t.expectError(error.GlmLoopTapsNotHeld, ts.view(8, &taps, 0, 1));

    // Verify span bookkeeping, sub-range offsets, and out-of-range/overflow refusals.
    ts.recordVerify(0, 3, 10, 8);
    try t.expectEqual(@as(?u64, 10), ts.promptHeldPos(0));
    const full = try ts.view(0, &taps, 10, 8);
    try t.expectEqual(scratch_id, full.buffer);
    try t.expectEqual(3 * rb, full.offset);
    try t.expectEqual(@as(u32, 8), full.rows);
    try t.expectEqual(@as(u32, rb), full.row_bytes);
    try t.expect(full.space == .device);
    try t.expect(full.dtype == .bf16);

    const sub = try ts.view(0, &taps, 12, 4);
    try t.expectEqual(scratch_id, sub.buffer);
    try t.expectEqual(5 * rb, sub.offset);
    try t.expectEqual(@as(u32, 4), sub.rows);
    try t.expectError(error.GlmLoopTapsNotHeld, ts.view(0, &taps, 9, 2));
    try t.expectError(error.GlmLoopTapsNotHeld, ts.view(0, &taps, 17, 2));
    try t.expectError(error.GlmLoopTapsNotHeld, ts.view(0, &taps, std.math.maxInt(u64), 1));

    // Fallback to saved last-row buffer when scratch span does not cover the requested position.
    ts.slots[1] = .{ .last_valid = true, .last_pos = 42 };
    try t.expectEqual(@as(?u64, 42), ts.promptHeldPos(1));
    const last_f = try ts.view(1, &taps, 42, 1);
    try t.expectEqual(last_id, last_f.buffer);
    try t.expectEqual(1 * rb, last_f.offset);
    try t.expectEqual(@as(u32, 1), last_f.rows);
    try t.expectError(error.GlmLoopTapsNotHeld, ts.view(1, &taps, 42, 2));
    try t.expectError(error.GlmLoopTapsNotHeld, ts.view(1, &taps, 41, 1));

    // Streaming prefill chunk forwards scratch features to sink and updates slot span.
    const SinkCtx = struct {
        calls: u32 = 0,
        last_stream: ?*Stream = null,
        last_start: u64 = 0,
        last_rows: u32 = 0,
        last_buf: usize = 0,
        fn take(ptr: *anyopaque, s: *Stream, f: be.Features, start: u64) !void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.calls += 1;
            self.last_stream = s;
            self.last_start = start;
            self.last_rows = f.rows;
            self.last_buf = f.buffer;
        }
    };
    var sink_ctx: SinkCtx = .{};
    var dummy_stream: Stream = undefined;
    ts.sink = .{ .ptr = &sink_ctx, .take = SinkCtx.take };
    try ts.recordChunkSpan(&dummy_stream, 2, 16, 4);
    try t.expectEqual(@as(u32, 1), sink_ctx.calls);
    try t.expectEqual(&dummy_stream, sink_ctx.last_stream.?);
    try t.expectEqual(@as(u64, 16), sink_ctx.last_start);
    try t.expectEqual(@as(u32, 4), sink_ctx.last_rows);
    try t.expectEqual(scratch_id, sink_ctx.last_buf);
    try t.expectEqual(@as(?u64, 16), ts.promptHeldPos(2));
    const chunk_sub = try ts.view(2, &taps, 17, 2);
    try t.expectEqual(1 * rb, chunk_sub.offset);

    ts.clearSlot(0);
    ts.clearSlot(1);
    ts.clearSlot(8);
    try t.expectEqual(@as(?u64, null), ts.promptHeldPos(0));
    try t.expectEqual(@as(?u64, null), ts.promptHeldPos(1));
    try t.expectError(error.GlmLoopTapsNotHeld, ts.view(0, &taps, 10, 1));
    try t.expectError(error.GlmLoopTapsNotHeld, ts.view(1, &taps, 42, 1));
}
