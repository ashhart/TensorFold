//! Target feature tap store & lanes.backend feature VTable hooks for NemoChonk DFlash2 (zero cost when inactive).
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const taps_mod = @import("taps.zig");
const backend = @import("backend.zig");
const prefill_mod = @import("backend_prefill.zig");

const Metal = backend.Metal;

pub const SlotTap = struct {
    buf: ?mtl.Buffer = null,
    off: usize = 0,
    start: u64 = 0,
    rows: u32 = 0,
    last_valid: bool = false,
    last_pos: u64 = 0,
};

pub const TapStore = struct {
    plan: taps_mod.TapPlan,
    row_bytes: usize,
    scratch_buf: mtl.Buffer, // [gpu_rows, n_taps, H] BF16 (Shared|Untracked)
    last_buf: mtl.Buffer, // [max_slots, n_taps, H] BF16 (Shared|Untracked)
    resident: ?mtl.ResidencySet,
    slots: [8]SlotTap = @splat(.{}),
    sink: ?be.FeatureSink = null,

    pub fn init(device: mtl.Device, queue: mtl.Queue, num_blocks: u32, hidden: u32, max_slots: usize, taps: []const u32) !TapStore {
        const plan = try taps_mod.TapPlan.init(num_blocks, taps);
        const row_bytes: usize = @as(usize, plan.n_taps) * hidden * 2;
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        const scratch_buf = try device.buffer(backend.gpu_rows * row_bytes, opts);
        errdefer scratch_buf.deinit();
        const last_buf = try device.buffer(@max(max_slots, 1) * row_bytes, opts);
        errdefer last_buf.deinit();

        const resident = device.residencySet(2) catch null;
        errdefer if (resident) |r| r.deinit();
        if (resident) |r| {
            r.add(scratch_buf);
            r.add(last_buf);
            r.commit();
            r.requestResidency();
            queue.addResidencySet(r);
        }
        return .{
            .plan = plan,
            .row_bytes = row_bytes,
            .scratch_buf = scratch_buf,
            .last_buf = last_buf,
            .resident = resident,
        };
    }

    pub fn deinit(ts: *TapStore, queue: mtl.Queue) void {
        if (ts.resident) |r| {
            queue.removeResidencySet(r);
            r.deinit();
        }
        ts.last_buf.deinit();
        ts.scratch_buf.deinit();
    }

    pub fn clearSlot(ts: *TapStore, slot: u32) void {
        if (slot < ts.slots.len) ts.slots[slot] = .{};
    }

    pub fn encodeCtx(ts: *const TapStore, pipe: mtl.Pipeline, readout_pipe: mtl.Pipeline, raw_readout: bool) taps_mod.TapCtx {
        return .{ .plan = &ts.plan, .dst = .{ .buf = ts.scratch_buf, .off = 0 }, .pipe = pipe, .readout_pipe = readout_pipe, .raw_readout = raw_readout };
    }

    /// Record a completed prefill chunk's tapped rows (plus optional sink delivery and prompt-last row retention).
    pub fn recordChunk(ts: *TapStore, s: *lanes.Stream, slot: u32, start: u64, rows: u32, is_final: bool) !void {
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

    /// Record a completed verify (tree or multi-stream) slice in `scratch_buf`.
    pub fn recordVerify(ts: *TapStore, slot: u32, first_row: usize, start: u64, rows: u32) void {
        ts.slots[slot].buf = ts.scratch_buf;
        ts.slots[slot].off = first_row * ts.row_bytes;
        ts.slots[slot].start = start;
        ts.slots[slot].rows = rows;
    }

    /// Record a single queued decode row in `scratch_buf` and mirror it into `last_buf`.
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
        if (!ts.plan.matches(taps)) return error.UnpreparedNemochonkTaps;
        if (count == 0) return error.NemochonkTapsNotHeld;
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
        return error.NemochonkTapsNotHeld;
    }
};

pub fn prepareFeatures(ptr: *anyopaque, taps: []const u32) !void {
    const m = Metal.fromPtr(ptr);
    try m.finishPendingDraft();
    if (m.taps) |*ts| {
        if (ts.plan.matches(taps)) return;
        ts.deinit(m.queue);
        m.taps = null;
    }
    m.taps = try TapStore.init(m.device, m.queue, m.graph.c.num_blocks, m.graph.c.hidden, m.slots.len, taps);
}

pub fn features(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
    const m = Metal.fromPtr(ptr);
    try m.finishPendingDraft();
    const ts = if (m.taps) |*x| x else return error.UnpreparedNemochonkTaps;
    const slot = try m.find(s);
    return ts.view(slot, taps, start, count);
}

pub fn prefillFeatures(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, sink: be.FeatureSink) !void {
    const m = Metal.fromPtr(ptr);
    const ts = if (m.taps) |*x| x else return error.UnpreparedNemochonkTaps;
    if (!ts.plan.matches(taps)) return error.UnpreparedNemochonkTaps;
    ts.sink = sink;
    defer ts.sink = null;
    return prefill_mod.prefill(ptr, s);
}

pub fn promptHeld(ptr: *anyopaque, s: *lanes.Stream) ?u64 {
    const m = Metal.fromPtr(ptr);
    const ts = if (m.taps) |*x| x else return null;
    const slot = m.find(s) catch return null;
    const st = ts.slots[slot];
    if (st.buf != null and st.rows > 0) return st.start;
    if (st.last_valid) return st.last_pos;
    return null;
}
