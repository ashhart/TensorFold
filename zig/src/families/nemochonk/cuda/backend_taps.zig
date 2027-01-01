//! Target feature tap store & lanes.backend feature VTable hooks for NemoChonk CUDA DFlash2 (zero cost when inactive).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const be = lanes.backend;
const taps_mod = @import("taps.zig");
const kernels = @import("kernels.zig");

const Driver = cuda.Driver;
const DeviceBuffer = cuda.DeviceBuffer;
const Stream = cuda.Stream;

pub const SlotTap = struct {
    ptr: cuda.abi.DevicePtr = 0,
    off: usize = 0,
    start: u64 = 0,
    rows: u32 = 0,
    last_valid: bool = false,
    last_pos: u64 = 0,
};

pub const TapStore = struct {
    d: *const Driver,
    plan: taps_mod.TapPlan,
    row_bytes: usize,
    scratch_buf: DeviceBuffer, // [gpu_rows, n_taps, H] BF16
    last_buf: DeviceBuffer, // [max_slots, n_taps, H] BF16
    slots: [8]SlotTap = @splat(.{}),
    sink: ?be.FeatureSink = null,

    pub fn init(d: *const Driver, num_blocks: u32, hidden: u32, gpu_rows: usize, max_slots: usize, taps: []const u32) !TapStore {
        const plan = try taps_mod.TapPlan.init(num_blocks, taps);
        const row_bytes: usize = @as(usize, plan.n_taps) * hidden * 2;
        var scratch_buf = try DeviceBuffer.alloc(d, gpu_rows * row_bytes);
        errdefer scratch_buf.free();
        const last_buf = try DeviceBuffer.alloc(d, @max(max_slots, 1) * row_bytes);
        return .{
            .d = d,
            .plan = plan,
            .row_bytes = row_bytes,
            .scratch_buf = scratch_buf,
            .last_buf = last_buf,
        };
    }

    pub fn deinit(ts: *TapStore) void {
        ts.last_buf.free();
        ts.scratch_buf.free();
    }

    pub fn clearSlot(ts: *TapStore, slot: u32) void {
        if (slot < ts.slots.len) ts.slots[slot] = .{};
    }

    pub fn encodeCtx(ts: *const TapStore, fn_tap: cuda.Function) taps_mod.TapCtx {
        return .{ .plan = &ts.plan, .dst = kernels.Ref.fromBuf(ts.scratch_buf), .fn_tap = fn_tap };
    }

    pub fn recordChunk(ts: *TapStore, stream: Stream, s: *lanes.Stream, slot: u32, start: u64, rows: u32, is_final: bool) !void {
        if (rows == 0) return;
        const f = be.Features{
            .buffer = ts.scratch_buf.ptr,
            .offset = 0,
            .rows = rows,
            .row_bytes = @intCast(ts.row_bytes),
            .space = .device,
            .dtype = .bf16,
        };
        if (ts.sink) |sink| try sink.take(sink.ptr, s, f, start);
        ts.slots[slot].ptr = ts.scratch_buf.ptr;
        ts.slots[slot].off = 0;
        ts.slots[slot].start = start;
        ts.slots[slot].rows = rows;
        if (is_final) try ts.saveLastRow(stream, slot, rows - 1, start + rows - 1);
    }

    pub fn recordVerify(ts: *TapStore, slot: u32, first_row: usize, start: u64, rows: u32) void {
        ts.slots[slot].ptr = ts.scratch_buf.ptr;
        ts.slots[slot].off = first_row * ts.row_bytes;
        ts.slots[slot].start = start;
        ts.slots[slot].rows = rows;
    }

    pub fn recordOne(ts: *TapStore, stream: Stream, slot: u32, pos: u64) !void {
        ts.slots[slot].ptr = ts.scratch_buf.ptr;
        ts.slots[slot].off = 0;
        ts.slots[slot].start = pos;
        ts.slots[slot].rows = 1;
        try ts.saveLastRow(stream, slot, 0, pos);
    }

    fn saveLastRow(ts: *TapStore, stream: Stream, slot: u32, src_row: usize, pos: u64) !void {
        const rb = ts.row_bytes;
        // Same-stream FIFO ordering keeps `last_buf` coherent for DFlash2 without stalling the host.
        try ts.d.check(ts.d.api.cuMemcpyDtoDAsync_v2(
            ts.last_buf.ptr + @as(usize, slot) * rb,
            ts.scratch_buf.ptr + src_row * rb,
            rb,
            stream.handle,
        ), "cuMemcpyDtoDAsync");
        ts.slots[slot].last_valid = true;
        ts.slots[slot].last_pos = pos;
    }

    pub fn view(ts: *const TapStore, slot: u32, taps: []const u32, start: u64, count: u32) !be.Features {
        if (!ts.plan.matches(taps)) return error.UnpreparedNemochonkTaps;
        if (count == 0) return error.NemochonkTapsNotHeld;
        const st = ts.slots[slot];
        if (st.ptr != 0) {
            if (start >= st.start and start + count <= st.start + st.rows) {
                return .{
                    .buffer = st.ptr,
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
                .buffer = ts.last_buf.ptr,
                .offset = @as(usize, slot) * ts.row_bytes,
                .rows = 1,
                .row_bytes = @intCast(ts.row_bytes),
                .space = .device,
                .dtype = .bf16,
            };
        }
        return error.NemochonkTapsNotHeld;
    }
};
