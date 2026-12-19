//! Host readback and arbitrary-layer tap coordination for --record on Qwen3.5 CUDA.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const E = @import("cuda_engine.zig");
const geometry = @import("cuda_geometry.zig");
const prefill = @import("cuda_prefill.zig");
const mtp_state = @import("cuda_native_mtp_state.zig");
const shapes = @import("cuda_shapes.zig");
const be = lanes.backend;

pub const max_taps = geometry.max_layers;
const stage_bytes_cap: usize = 16 << 20;
var empty_host_sentinel: u8 = 0;

/// Combined engine tap layout: drafter taps lead at 0..draft_n, recorder taps map through `slots`.
pub const TapPlan = struct {
    union_taps: [max_taps]u32 = undefined,
    union_n: usize = 0,
    slots: [max_taps]u16 = undefined,
    record_n: usize = 0,

    pub fn unionSlice(p: *const TapPlan) []const u32 {
        return p.union_taps[0..p.union_n];
    }

    pub fn slotSlice(p: *const TapPlan) []const u16 {
        return p.slots[0..p.record_n];
    }
};

/// Build the deduplicated engine tap list and slot map for optional drafter + recorder taps.
pub fn planTaps(draft_taps: []const u32, record_taps: []const u32, layer_count: usize) !TapPlan {
    if (draft_taps.len > max_taps or record_taps.len > max_taps) return error.TooManyTaps;
    var plan: TapPlan = .{ .record_n = record_taps.len };
    for (draft_taps, 0..) |layer, i| {
        if (layer >= layer_count) return error.BadTap;
        for (draft_taps[0..i]) |prev| if (prev == layer) return error.DuplicateTap;
        plan.union_taps[plan.union_n] = layer;
        plan.union_n += 1;
    }
    for (record_taps, 0..) |layer, j| {
        if (layer >= layer_count) return error.BadTap;
        for (record_taps[0..j]) |prev| if (prev == layer) return error.DuplicateTap;
        if (std.mem.indexOfScalar(u32, plan.union_taps[0..plan.union_n], layer)) |slot| {
            plan.slots[j] = @intCast(slot);
        } else {
            if (plan.union_n >= max_taps) return error.TooManyTaps;
            plan.slots[j] = @intCast(plan.union_n);
            plan.union_taps[plan.union_n] = layer;
            plan.union_n += 1;
        }
    }
    return plan;
}

/// True when `slots` already selects every source tap in exact order 0..src_taps.
pub fn slotsAreIdentity(slots: []const u16, src_taps: usize) bool {
    if (slots.len != src_taps) return false;
    for (slots, 0..) |slot, i| if (slot != i) return false;
    return true;
}

/// Pack `[rows, src_taps, hidden]` bf16 into `[rows, slots.len, hidden]` bf16 in `slots` order.
pub fn repackRows(dst: []u8, src: []const u8, rows: usize, src_taps: usize, slots: []const u16, hidden: usize) void {
    const elem_bytes = hidden * 2;
    const src_row = src_taps * elem_bytes;
    const dst_row = slots.len * elem_bytes;
    if (slotsAreIdentity(slots, src_taps)) {
        @memcpy(dst[0 .. rows * dst_row], src[0 .. rows * src_row]);
        return;
    }
    for (0..rows) |r| {
        const sr = src[r * src_row ..][0..src_row];
        const dr = dst[r * dst_row ..][0..dst_row];
        for (slots, 0..) |slot, j| {
            @memcpy(dr[j * elem_bytes ..][0..elem_bytes], sr[@as(usize, slot) * elem_bytes ..][0..elem_bytes]);
        }
    }
}

/// Read `[start, start + count)` (or tree `path` rows from `start`) out of a ring into packed host bytes.
pub fn readRingHost(
    reader: anytype,
    ring_ptr: u64,
    tap_rows: usize,
    src_taps: usize,
    slots: []const u16,
    hidden: usize,
    start: u64,
    count: usize,
    path: ?[]const u32,
    stage: []u8,
    dst: []u8,
) !void {
    if (count == 0) return;
    if (tap_rows == 0 or src_taps == 0 or slots.len == 0 or hidden == 0) return error.NoTaps;
    const src_row = try std.math.mul(usize, try std.math.mul(usize, src_taps, hidden), 2);
    const dst_row = try std.math.mul(usize, try std.math.mul(usize, slots.len, hidden), 2);
    const dst_total = try std.math.mul(usize, count, dst_row);
    if (dst.len < dst_total) return error.TapBufferTooSmall;
    if (stage.len < src_row) return error.TapStageTooSmall;
    const max_chunk = stage.len / src_row;
    if (path) |p| {
        if (p.len != count) return error.RowsNotHeld;
        var done: usize = 0;
        while (done < count) {
            const first_pos = start + p[done];
            const first_slot: usize = @intCast(first_pos % tap_rows);
            var run: usize = 1;
            while (done + run < count and run < max_chunk and first_slot + run < tap_rows and p[done + run] == p[done] + run) run += 1;
            const src_bytes = run * src_row;
            const dst_bytes = run * dst_row;
            try reader.read(ring_ptr + @as(u64, first_slot) * src_row, stage[0..src_bytes]);
            repackRows(dst[done * dst_row ..][0..dst_bytes], stage[0..src_bytes], run, src_taps, slots, hidden);
            done += run;
        }
        return;
    }
    var done: usize = 0;
    while (done < count) {
        const pos = start + done;
        const slot: usize = @intCast(pos % tap_rows);
        const run = @min(count - done, @min(tap_rows - slot, max_chunk));
        const src_bytes = run * src_row;
        const dst_bytes = run * dst_row;
        try reader.read(ring_ptr + @as(u64, slot) * src_row, stage[0..src_bytes]);
        repackRows(dst[done * dst_row ..][0..dst_bytes], stage[0..src_bytes], run, src_taps, slots, hidden);
        done += run;
    }
}

const PromptRows = struct {
    from: u64 = 0,
    rows: u64 = 0,
    bytes: std.ArrayList(u8) = .empty,
};

const KeptPath = struct {
    start: u64,
    len: usize,
    rows: [E.most_window]u32 = undefined,
};

pub const State = struct {
    taps: [max_taps]u32 = undefined,
    n_taps: usize = 0,
    slots: [max_taps]u16 = undefined,
    draft_n: usize = 0,
    draft_taps: [max_taps]u32 = undefined,
    prompts: std.AutoHashMapUnmanaged(*lanes.Stream, PromptRows) = .empty,
    paths: std.AutoHashMapUnmanaged(*lanes.Stream, KeptPath) = .empty,
    stage: ?cuda.HostBuffer = null,
    out: std.ArrayList(u8) = .empty,
    draft_rings: std.AutoHashMapUnmanaged(*E.Cache, cuda.DeviceBuffer) = .empty,

    pub fn active(s: *const State) bool {
        return s.n_taps > 0;
    }

    pub fn tapsSlice(s: *const State) []const u32 {
        return s.taps[0..s.n_taps];
    }

    pub fn slotSlice(s: *const State) []const u16 {
        return s.slots[0..s.n_taps];
    }

    pub fn deinit(s: *State, gpa: std.mem.Allocator) void {
        var pit = s.prompts.valueIterator();
        while (pit.next()) |p| p.bytes.deinit(gpa);
        s.prompts.deinit(gpa);
        s.paths.deinit(gpa);
        s.out.deinit(gpa);
        if (s.stage) |*buf| buf.free();
        s.stage = null;
        s.dropDraftRings();
        s.draft_rings.deinit(gpa);
    }

    pub fn release(s: *State, gpa: std.mem.Allocator, stream: *lanes.Stream) void {
        if (s.prompts.fetchRemove(stream)) |kv| {
            var p = kv.value;
            p.bytes.deinit(gpa);
        }
        _ = s.paths.remove(stream);
    }

    pub fn beforeVerify(s: *State, gpa: std.mem.Allocator, stream: *lanes.Stream) void {
        s.release(gpa, stream);
    }

    pub fn beginPrompt(s: *State, gpa: std.mem.Allocator, stream: *lanes.Stream, from: u64) !void {
        const gop = try s.prompts.getOrPut(gpa, stream);
        if (gop.found_existing) {
            gop.value_ptr.from = from;
            gop.value_ptr.rows = 0;
            gop.value_ptr.bytes.clearRetainingCapacity();
        } else {
            gop.value_ptr.* = .{ .from = from, .rows = 0, .bytes = .empty };
        }
        _ = s.paths.remove(stream);
    }

    /// Record non-prefix tree paths kept by `keep`; prefix paths read straight from contiguous slots.
    pub fn noteKeep(s: *State, gpa: std.mem.Allocator, stream: *lanes.Stream, start: u64, path: []const u32) !void {
        var is_prefix = true;
        for (path, 0..) |r, i| {
            if (r != i) {
                is_prefix = false;
                break;
            }
        }
        if (is_prefix or path.len == 0) {
            _ = s.paths.remove(stream);
            return;
        }
        if (path.len > E.most_window) return error.RowsNotHeld;
        var kp: KeptPath = .{ .start = start, .len = path.len };
        @memcpy(kp.rows[0..path.len], path);
        try s.paths.put(gpa, stream, kp);
    }

    /// The cache's packed drafter ring, put in the map only once allocated and zeroed: a failure leaves none.
    pub fn draftRing(s: *State, gpa: std.mem.Allocator, d: *const cuda.Driver, cache: *E.Cache, bytes: usize, stream: cuda.abi.Stream) !u64 {
        if (s.draft_rings.get(cache)) |buf| return buf.ptr;
        try s.draft_rings.ensureUnusedCapacity(gpa, 1);
        var buf = try cuda.DeviceBuffer.alloc(d, bytes);
        errdefer buf.free();
        try buf.fill8(0, stream);
        s.draft_rings.putAssumeCapacityNoClobber(cache, buf);
        return buf.ptr;
    }

    /// Frees every packed drafter ring: a new tap layout sizes them again.
    pub fn dropDraftRings(s: *State) void {
        var it = s.draft_rings.valueIterator();
        while (it.next()) |buf| buf.free();
        s.draft_rings.clearRetainingCapacity();
    }

    fn ensureStage(s: *State, e: *E.Engine) ![]u8 {
        const src_row = try std.math.mul(usize, try std.math.mul(usize, e.n_taps, e.g.hidden), 2);
        const want = @max(src_row, @min(stage_bytes_cap, try std.math.mul(usize, src_row, 64)));
        if (s.stage) |*buf| {
            if (buf.bytes.len >= src_row) return buf.bytes;
            buf.free();
            s.stage = null;
        }
        s.stage = try cuda.HostBuffer.alloc(e.d, want);
        return s.stage.?.bytes;
    }

    /// Download one completed prompt chunk's recorded tap rows into the stream's host prompt buffer.
    pub fn capturePromptChunk(s: *State, gpa: std.mem.Allocator, e: *E.Engine, stream: *lanes.Stream, cache: *const E.Cache, start: usize, count: usize) !void {
        if (!s.active() or count == 0) return;
        const p = s.prompts.getPtr(stream) orelse return;
        if (p.from + p.rows != start) return error.TapRowsOutOfOrder;
        const ring = cache.tap orelse return error.NoTaps;
        const dst_row = try std.math.mul(usize, try std.math.mul(usize, s.n_taps, e.g.hidden), 2);
        const add_bytes = try std.math.mul(usize, count, dst_row);
        const old_len = p.bytes.items.len;
        try p.bytes.resize(gpa, old_len + add_bytes);
        errdefer p.bytes.shrinkRetainingCapacity(old_len);
        const stage = try s.ensureStage(e);
        try readRingHost(CudaReader{ .e = e }, ring.ptr, e.tapRows(), e.n_taps, s.slotSlice(), e.g.hidden, start, count, null, stage, p.bytes.items[old_len..]);
        p.rows += count;
    }
};

const CudaReader = struct {
    e: *E.Engine,

    pub fn read(self: CudaReader, dev_ptr: u64, out: []u8) !void {
        try self.e.d.check(self.e.d.api.cuMemcpyDtoHAsync_v2(out.ptr, dev_ptr, out.len, self.e.stream.handle), "cuMemcpyDtoHAsync");
        try self.e.stream.synchronize();
    }
};

fn drafterTaps(l: anytype) []const u32 {
    if (l.draft) |d| return d.taps();
    if (l.mtp) |m| return m.taps();
    return &.{};
}

/// Arm tap layers for a drafter or recorder; preserves drafter taps at slots 0..draft_n.
pub fn prepareFeatures(l: anytype, taps: []const u32) !void {
    const dt = drafterTaps(l);
    if (l.record.active() and std.mem.eql(u32, taps, l.record.tapsSlice())) return;
    if (dt.len > 0 and !l.record.active() and std.mem.eql(u32, taps, dt) and std.mem.eql(u32, l.e.taps[0..l.e.n_taps], dt)) return;
    if (l.caches.count() != 0 or l.pool.items.len != 0) return error.TapsAfterStreams;
    const plan = try planTaps(dt, taps, l.e.g.layers);
    l.record.dropDraftRings();
    const changed = !std.mem.eql(u32, l.e.taps[0..l.e.n_taps], plan.unionSlice());
    try l.e.setTaps(plan.unionSlice());
    if (changed) shapes.clear(l.e);
    @memcpy(l.record.taps[0..taps.len], taps);
    l.record.n_taps = taps.len;
    @memcpy(l.record.slots[0..taps.len], plan.slotSlice());
    l.record.draft_n = dt.len;
    @memcpy(l.record.draft_taps[0..dt.len], dt);
}

/// Device bytes recording adds per stream beyond what the base engine and drafter already counted.
pub fn extraStreamBytes(l: anytype) usize {
    if (!l.record.active()) return 0;
    const row_per_tap = l.e.tapRows() * l.e.g.hidden * 2;
    if (l.draft == null and l.mtp == null) return l.e.n_taps * row_per_tap;
    if (l.e.n_taps <= l.record.draft_n) return 0;
    return l.e.n_taps * row_per_tap;
}

/// Copy the drafter's `draft_n` leading columns of `[start, start + count)` into a packed device ring.
fn packDraftRing(l: anytype, cache: *E.Cache, ring: cuda.DeviceBuffer, start: u64, count: u32) !u64 {
    const e = l.e;
    const draft_n = l.record.draft_n;
    const tap_rows = e.tapRows();
    const row_per_tap = try std.math.mul(usize, e.g.hidden, 2);
    const src_pitch = try std.math.mul(usize, e.n_taps, row_per_tap);
    const dst_pitch = try std.math.mul(usize, draft_n, row_per_tap);
    const ring_bytes = try std.math.mul(usize, tap_rows, dst_pitch);
    const dst_ptr = try l.record.draftRing(l.gpa, e.d, cache, ring_bytes, e.stream.handle);
    const copy_count = @min(@as(usize, count), tap_rows);
    const copy_start = start + (@as(usize, count) - copy_count);
    var done: usize = 0;
    while (done < copy_count) {
        const pos = copy_start + done;
        const slot: usize = @intCast(pos % tap_rows);
        const run = @min(copy_count - done, tap_rows - slot);
        const m: cuda.abi.Memcpy2D = .{
            .src = ring.ptr + @as(u64, slot) * src_pitch,
            .src_pitch = src_pitch,
            .dst = dst_ptr + @as(u64, slot) * dst_pitch,
            .dst_pitch = dst_pitch,
            .width = dst_pitch,
            .height = run,
        };
        try e.d.check(e.d.api.cuMemcpy2DAsync_v2(&m, e.stream.handle), "cuMemcpy2DAsync");
        done += run;
    }
    return dst_ptr;
}

/// Feature hook for Qwen3.5 Lanes: device ring for active drafters, host readback for recording.
pub fn features(l: anytype, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
    const dt = drafterTaps(l);
    if (dt.len > 0 and std.mem.eql(u32, taps, dt)) return deviceFeatures(l, stream, dt, start, count);
    if (l.record.active() and std.mem.eql(u32, taps, l.record.tapsSlice())) return hostFeatures(l, stream, taps, start, count);
    if (dt.len == 0 and !l.record.active() and taps.len == l.e.n_taps and std.mem.eql(u32, taps, l.e.taps[0..l.e.n_taps]))
        return deviceFeatures(l, stream, taps, start, count);
    return error.TapsMismatch;
}

fn deviceFeatures(l: anytype, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
    const cache = try l.cacheOf(stream);
    const ring = cache.tap orelse return error.NoTaps;
    const row_bytes: usize = l.e.g.hidden * 2;
    if (!l.record.active()) if (l.fills.get(stream)) |fill| if (prefill.onlySkippedMtpPrefix(start, count, fill.mtp_tap_from))
        return .{ .buffer = ring.ptr, .offset = start, .rows = 0, .row_bytes = @intCast(taps.len * row_bytes), .space = .device, .dtype = .bf16 };
    const held_from = cache.written -| l.e.tapRows();
    if (start + count > cache.written or start + count <= held_from) return error.RowsNotHeld;
    const normalized = if (!l.record.active())
        try mtp_state.normalizedFeaturesOrExpired(l.last_mtp_direct_expected, l.last_mtp_normed, l.mtp != null, stream, l.e.mtp_prompt.epoch, cache.written, start, count, l.e.x, row_bytes)
    else
        null;
    const buf_ptr = if (l.record.active() and l.e.n_taps > taps.len)
        try packDraftRing(l, cache, ring, start, count)
    else
        ring.ptr;
    return .{ .buffer = buf_ptr, .offset = start, .rows = count, .row_bytes = @intCast(taps.len * row_bytes), .space = .device, .dtype = .bf16, .normalized = normalized };
}

/// Host-ready BF16 readback for `--record` (prompt buffer or synchronized DtoH from the tap ring).
pub fn hostFeatures(l: anytype, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) !be.Features {
    if (!l.record.active() or !std.mem.eql(u32, taps, l.record.tapsSlice())) return error.TapsMismatch;
    const dst_row = try std.math.mul(usize, try std.math.mul(usize, l.record.n_taps, l.e.g.hidden), 2);
    if (count == 0)
        return .{ .buffer = @intFromPtr(&empty_host_sentinel), .offset = 0, .rows = 0, .row_bytes = @intCast(dst_row), .space = .host, .dtype = .bf16, .ready = .none };
    if (l.record.prompts.getPtr(stream)) |p| {
        if (start >= p.from and start + count <= p.from + p.rows) {
            const off = try std.math.mul(usize, @intCast(start - p.from), dst_row);
            return .{ .buffer = @intFromPtr(p.bytes.items.ptr), .offset = off, .rows = count, .row_bytes = @intCast(dst_row), .space = .host, .dtype = .bf16, .ready = .none };
        }
    }
    const cache = try l.cacheOf(stream);
    const ring = cache.tap orelse return error.NoTaps;
    const tap_rows = l.e.tapRows();
    const held_from = cache.written -| tap_rows;
    const kp = l.record.paths.get(stream);
    const path: ?[]const u32 = if (kp) |*entry| (if (entry.start == start and entry.len == count) entry.rows[0..entry.len] else null) else null;
    if (path) |p| {
        if (start < held_from or start + p[p.len - 1] + 1 > cache.written) return error.RowsNotHeld;
    } else {
        if (count > tap_rows or start < held_from or start + count > cache.written) return error.RowsNotHeld;
    }
    const total_bytes = try std.math.mul(usize, count, dst_row);
    try l.record.out.resize(l.gpa, total_bytes);
    const stage = try l.record.ensureStage(l.e);
    try readRingHost(CudaReader{ .e = l.e }, ring.ptr, tap_rows, l.e.n_taps, l.record.slotSlice(), l.e.g.hidden, start, count, path, stage, l.record.out.items);
    return .{ .buffer = @intFromPtr(l.record.out.items.ptr), .offset = 0, .rows = count, .row_bytes = @intCast(dst_row), .space = .host, .dtype = .bf16, .ready = .none };
}

pub fn readbackFn(comptime LanesT: type) *const fn (*anyopaque, *lanes.Stream, []const u32, u64, u32) anyerror!be.Features {
    return struct {
        fn f(ptr: *anyopaque, stream: *lanes.Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
            return hostFeatures(@as(*LanesT, @ptrCast(@alignCast(ptr))), stream, taps, start, count);
        }
    }.f;
}

pub fn extraBytesFn(comptime LanesT: type) *const fn (*anyopaque) usize {
    return struct {
        fn f(ptr: *anyopaque) usize {
            return extraStreamBytes(@as(*LanesT, @ptrCast(@alignCast(ptr))));
        }
    }.f;
}

test {
    _ = @import("cuda_record_readback_test.zig");
    _ = @import("cuda_record_ownership_test.zig");
}
