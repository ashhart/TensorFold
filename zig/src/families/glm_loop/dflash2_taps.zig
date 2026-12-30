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

    pub fn recordChunk(ts: *TapStore, s: *Stream, slot: u32, start: u64, rows: u32, is_final: bool) !void {
        if (rows == 0) return;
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
        if (is_final) ts.saveLastRow(slot, rows - 1, start + rows - 1);
    }

    pub fn recordVerify(ts: *TapStore, slot: u32, first_row: usize, start: u64, rows: u32) void {
        ts.slots[slot].buf = ts.scratch_buf;
        ts.slots[slot].off = first_row * ts.row_bytes;
        ts.slots[slot].start = start;
        ts.slots[slot].rows = rows;
    }

    pub fn recordOne(ts: *TapStore, slot: u32, pos: u64) void {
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
        if (count == 0) return error.GlmLoopTapsNotHeld;
        const st = ts.slots[slot];
        if (st.buf) |buf| {
            if (start >= st.start and start + count <= st.start + st.rows) {
                return .{
                    .buffer = @intFromPtr(buf.id),
                    .offset = st.off + @as(usize, @intCast(start - st.start)) * ts.row_bytes,
                    .rows = count,
                    .row_bytes = @intCast(ts.row_bytes),
                    .space = .device,
                    .dtype = .bf16,
                };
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
        const st = ts.slots[slot];
        if (st.buf != null and st.rows > 0) return st.start;
        if (st.last_valid) return st.last_pos;
        return null;
    }
};
