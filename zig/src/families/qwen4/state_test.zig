//! The real frame owner is exercised with a queued-copy recorder over owned memory, never a model fallback.
const std = @import("std");
const cfg = @import("config.zig");
const a = std.testing.allocator;
pub const Backend = struct {
    pub const Buffer = []align(16) u8;
    live: usize = 0,
    allocs: usize = 0,
    fail_alloc_at: usize = 0,
    requested_device_bytes: u64 = 0,
    resident_device_bytes: u64 = 0,
    copies: usize = 0,
    zero_offset: usize = 0,
    zero_bytes: usize = 0,
    fail_copy: bool = false,
    fail_drain: bool = false,
    pub fn allocationBytes(n: usize) !u64 {
        const padded = try std.math.add(usize, n, 255);
        return @intCast(padded & ~@as(usize, 255));
    }
    pub fn allocate(b: *Backend, n: usize) !Buffer {
        if (b.fail_alloc_at == b.allocs + 1) return error.PlantedAllocation;
        const allocated: usize = @intCast(try Backend.allocationBytes(n));
        const out = try a.alignedAlloc(u8, .@"16", allocated);
        b.live += 1;
        b.allocs += 1;
        b.requested_device_bytes += n;
        b.resident_device_bytes += allocated;
        @memset(out, 0xcc);
        return out;
    }
    pub fn release(b: *Backend, buffer: Buffer) void {
        b.resident_device_bytes -= buffer.len;
        a.free(buffer);
        b.live -= 1;
    }
    pub fn zero(b: *Backend, buffer: Buffer, offset: usize, n: usize) !void {
        b.zero_offset = offset;
        b.zero_bytes = n;
        @memset(buffer[offset..][0..n], 0);
    }
    pub fn copy(b: *Backend, to: Buffer, to_offset: usize, from: Buffer, from_offset: usize, n: usize) !void {
        b.copies += 1;
        if (b.fail_copy) return error.PlantedCopy;
        @memcpy(to[to_offset..][0..n], from[from_offset..][0..n]);
    }
    pub fn drain(b: *Backend) !void {
        if (b.fail_drain) return error.PlantedDrain;
    }
};
const State = @import("state.zig").State(Backend);
const Snap = @import("snapshot.zig").Snapshot(Backend);
fn openSplit(backend: *Backend, c: *const cfg.Config, layout: @import("state_layout.zig").Layout, window: usize, rollback_window: usize, metrics_enabled: bool) !State {
    return State.openWithRotation(a, backend, c, layout, window, rollback_window, std.math.maxInt(u64), metrics_enabled);
}
pub fn complete(s: *State, tokens: []const u32) !void {
    for (0..s.rows) |row| {
        const view = try s.row(row, .{ .bytes = s.layout.state_bytes });
        @memset(view.buffer[view.offset..][0..view.len], @intCast(17 + row));
    }
    for (0..s.layers()) |layer| try s.captured(layer);
    try s.advanced(tokens);
}
fn saveProjections(s: *State, rows: usize, only_layer: ?usize) !void {
    const per_row = try @import("state_layout.zig").Layout.gdnProjectionRowBytes(s.c);
    for (s.layout.layers[0..s.layout.count], 0..) |layer, i| {
        if (layer.recurrent.bytes == 0 or (only_layer != null and only_layer.? != i)) continue;
        const bytes = try std.math.mul(usize, per_row, rows);
        const projection = try a.alignedAlloc(u8, .@"16", bytes);
        defer a.free(projection);
        @memset(projection, @intCast(0x70 + i));
        try s.saveGdnProjection(i, rows, .{ .buffer = projection, .offset = 0, .len = bytes });
    }
}
fn stateIs(s: *State, value: u8) !void {
    const v = try s.current(.{ .bytes = s.layout.state_bytes });
    for (v.buffer[v.offset..][0..v.len]) |byte| try std.testing.expectEqual(value, byte);
}
fn kvIs(s: *State, value: u8) !void {
    const v = try s.kv(.{ .bytes = s.layout.kv_bytes });
    for (v.buffer[v.offset..][0..v.len]) |byte| try std.testing.expectEqual(value, byte);
}
test "Qwen4 frames: every partial keep and rejection picks its exact frame; another stream remains unchanged" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    var b: Backend = .{};
    var s = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer s.close() catch unreachable;
    var other = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    defer other.close() catch unreachable;
    try other.reset();
    try kvIs(&other, 0xcc);
    try std.testing.expectEqual(other.layout.kv_bytes, b.zero_offset);
    try std.testing.expectEqual(other.bytes - other.layout.kv_bytes, b.zero_bytes);
    for (0..5) |keep| {
        try s.reset();
        try kvIs(&s, 0xcc);
        try std.testing.expectEqual(s.layout.kv_bytes, b.zero_offset);
        try std.testing.expectEqual(s.bytes - s.layout.kv_bytes, b.zero_bytes);
        try stateIs(&s, 0);
        try s.begin(4);
        try complete(&s, &.{ 1, 2, 3, 4 });
        try s.keep(keep);
        try std.testing.expectEqual(keep, s.pos);
        try stateIs(&s, if (keep == 0) 0 else @intCast(16 + keep));
        try std.testing.expectEqualSlices(u32, (&[_]u32{ 1, 2, 3, 4 })[0..keep], s.history());
        try stateIs(&other, 0);
        try std.testing.expectEqual(@as(usize, 0), other.pos);
        try kvIs(&other, 0xcc);
    }
    try s.begin(2);
    try complete(&s, &.{ 5, 6 });
    try s.abort();
    try std.testing.expectEqual(@as(usize, 4), s.pos);
    try stateIs(&s, 20);
}
test "Qwen4 frames: missing rows, cancellation, phase, capacity and failed drains preserve ownership" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var b: Backend = .{};
    try std.testing.expectError(error.Qwen4StateBudget, State.open(a, &b, &c, 32, 4, 0));
    try std.testing.expectEqual(@as(usize, 0), b.allocs);
    var s = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    try std.testing.expectError(error.Qwen4StatePhase, s.begin(1));
    try s.reset();
    const n = b.copies;
    try std.testing.expectError(error.Qwen4StateCapacity, s.begin(5));
    try std.testing.expectEqual(n, b.copies);
    try s.begin(1);
    try std.testing.expectError(error.Qwen4StateMissingRow, s.advanced(&.{1}));
    try std.testing.expectEqual(@as(usize, 0), s.pos);
    s.poison();
    try s.abort();
    try stateIs(&s, 0);
    b.fail_copy = true;
    try std.testing.expectError(error.PlantedCopy, s.begin(1));
    try std.testing.expectError(error.Qwen4StateMissingBase, s.abort());
    b.fail_copy = false;
    try s.reset();
    try s.begin(1);
    try complete(&s, &.{7});
    b.fail_copy = true;
    try std.testing.expectError(error.PlantedCopy, s.keep(1));
    try std.testing.expectError(error.Qwen4StatePhase, s.begin(1));
    b.fail_copy = false;
    try s.abort();
    try stateIs(&s, 0);
    b.fail_drain = true;
    try std.testing.expectError(error.PlantedDrain, s.close());
    try std.testing.expectEqual(@as(usize, 1), b.live);
    b.fail_drain = false;
    try s.close();
    try std.testing.expectEqual(@as(usize, 0), b.live);
}

test {
    _ = @import("frames_default_test.zig");
    _ = @import("batch_in_place_test.zig");
}
test "Qwen4 recurrent copy metrics: logical payload in resident frames and snapshots" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    var b: Backend = .{};
    const layout = try @import("state_layout.zig").Layout.of(&c, 32);
    var state = try State.openWithLayout(a, &b, &c, layout, 4, std.math.maxInt(u64), true);
    defer state.close() catch unreachable;
    var restored = try State.openWithLayout(a, &b, &c, layout, 4, std.math.maxInt(u64), true);
    defer restored.close() catch unreachable;
    try state.reset();
    try restored.reset();
    try std.testing.expect(!state.hasFrameRotation());
    const payload = try state.layout.recurrentPayloadBytes();
    try std.testing.expect(payload > 0);

    try state.begin(2);
    try complete(&state, &.{ 3, 5 });
    try state.keep(1);
    try state.begin(2);
    try complete(&state, &.{ 8, 2 });
    try state.abort();

    var snapshot = try Snap.open(a, &state, @splat(91), std.math.maxInt(u64));
    defer snapshot.close() catch unreachable;
    try snapshot.capture(&state, @splat(91));
    try snapshot.restore(&restored, @splat(91));

    try std.testing.expectEqual(@as(u64, @intCast(payload * 2)), state.rotationMetrics().recurrent_copy_begin_bytes);
    try std.testing.expectEqual(@as(u64, @intCast(payload)), state.rotationMetrics().recurrent_copy_commit_bytes);
    try std.testing.expectEqual(@as(u64, @intCast(payload)), state.rotationMetrics().recurrent_copy_abort_bytes);
    try std.testing.expectEqual(@as(u64, @intCast(payload)), state.rotationMetrics().recurrent_copy_snapshot_capture_bytes);
    try std.testing.expectEqual(@as(u64, @intCast(payload)), restored.rotationMetrics().recurrent_copy_snapshot_restore_bytes);
    try std.testing.expect(state.rotationMetrics().snapshot_capture_bytes >= payload);
    try std.testing.expect(restored.rotationMetrics().snapshot_restore_bytes >= payload);
}

test "Qwen4 split frames: reservations, lazy rollback storage and commit contracts stay explicit" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    const layout = try @import("state_layout.zig").Layout.ofModeWindow(&c, 32, true, 4);
    const projection_bytes = try layout.gdnProjectionBytes(&c, 4, 4);
    try std.testing.expectEqual(@as(usize, 3), @import("state_layout.zig").Layout.gdnProjectionRows(4, 4));
    try std.testing.expectEqual(@as(usize, 15), @import("state_layout.zig").Layout.gdnProjectionRows(16, 16));
    try std.testing.expect(projection_bytes > 0);
    var b: Backend = .{};
    var s = try openSplit(&b, &c, layout, 4, 4, true);
    defer s.close() catch unreachable;
    try s.reset();
    // The M=1 graph binds resident row offsets and cannot publish a split recurrent slot.
    try std.testing.expectError(error.Qwen4StatePhase, s.beginInPlace());
    try std.testing.expectEqual(@as(u1, 0), s.parityBit());
    const frames = s.frameRotation().?.recurrent_frames.?;
    for (frames) |byte| try std.testing.expectEqual(@as(u8, 0), byte);
    try std.testing.expectEqual(try layout.frameBytes(4), s.bytes);
    const current_allocated = try std.math.add(u64, try Backend.allocationBytes(s.bytes), try Backend.allocationBytes(2 * (try layout.recurrentPayloadBytes())));
    try std.testing.expectEqual(current_allocated, s.frameRotation().?.allocated_device_bytes);
    try std.testing.expectEqual(current_allocated, b.resident_device_bytes);
    try std.testing.expectEqual(try std.math.add(u64, current_allocated, try Backend.allocationBytes(projection_bytes)), s.frameRotation().?.reserved_device_bytes);
    try std.testing.expectEqual(@as(u64, @sizeOf(State.RotationMetrics)), s.rotationMetrics().diagnostic_host_allocated_bytes);
    try std.testing.expectEqual(try Backend.allocationBytes(projection_bytes), s.rotationMetrics().rollback_reserved_projection_bytes);
    try std.testing.expect(s.frameRotation().?.rollback_projections == null);

    b.fail_alloc_at = b.allocs + 1;
    const before_failed_begin = b.copies;
    try std.testing.expectError(error.PlantedAllocation, s.beginMode(4, false, .arbitrary_prefix));
    try std.testing.expectEqual(before_failed_begin, b.copies);
    try std.testing.expect(s.frameRotation().?.rollback_projections == null);
    try s.canBeginMode(4, false);
    b.fail_alloc_at = 0;

    const before_full_or_zero = b.allocs;
    try s.beginMode(4, false, .full_or_zero);
    try std.testing.expectEqual(before_full_or_zero, b.allocs);
    try std.testing.expect(s.frameRotation().?.rollback_projections == null);
    try complete(&s, &.{ 1, 2, 3, 4 });
    try std.testing.expectError(error.Qwen4StatePhase, s.canKeep(2));
    try std.testing.expectEqual(@as(usize, 4), s.pos);
    try s.prepareRecurrentCommit(4);
    try s.keep(4);
    try std.testing.expect(s.frameRotation().?.rollback_projections == null);

    try s.beginMode(4, false, .arbitrary_prefix);
    try std.testing.expect(s.frameRotation().?.rollback_projections != null);
    try std.testing.expectEqual(s.frameRotation().?.reserved_device_bytes, s.frameRotation().?.allocated_device_bytes);
    try std.testing.expectEqual(s.frameRotation().?.reserved_device_bytes, b.resident_device_bytes);
    try std.testing.expectEqual(try Backend.allocationBytes(projection_bytes), s.rotationMetrics().peak_rollback_projection_allocated_bytes);
    try saveProjections(&s, 4, null);
    var copied_projection_bytes: usize = 0;
    for (layout.layers[0..layout.count]) |layer| if (layer.recurrent.bytes != 0) {
        copied_projection_bytes += 3 * (try @import("state_layout.zig").Layout.gdnProjectionRowBytes(s.c));
    };
    try std.testing.expectEqual(@as(u64, @intCast(copied_projection_bytes)), s.rotationMetrics().rollback_projection_copy_bytes);
    const saved = try s.gdnProjection(0, 3);
    for (saved.buffer[saved.offset..][0..saved.len]) |byte| try std.testing.expectEqual(@as(u8, 0x70), byte);
    try complete(&s, &.{ 5, 6, 7, 8 });
    try s.prepareRecurrentCommit(2);
    try s.keep(2);

    const sidecar = s.frameRotation().?.rollback_projections.?;
    const retained = try a.dupe(u8, sidecar);
    defer a.free(retained);
    const prior_generation = s.frameRotation().?.generation;
    try s.reset();
    try std.testing.expectEqual(prior_generation + 1, s.frameRotation().?.generation);
    try std.testing.expectError(error.Qwen4ProjectionStale, s.gdnProjection(0, 1));
    try std.testing.expectEqualSlices(u8, retained, sidecar);
    try std.testing.expectEqual(try Backend.allocationBytes(projection_bytes), s.rotationMetrics().rollback_resident_projection_bytes);
    const warmed_allocations = b.allocs;
    try s.beginMode(2, false, .arbitrary_prefix);
    try std.testing.expectEqual(warmed_allocations, b.allocs);
    try s.abort();
}

test "Qwen4 split metrics: report the frame baseline, actual allocations, reservations and separate diagnostics" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    const layout = try @import("state_layout.zig").Layout.ofModeWindow(&c, 32, true, 4);
    var b: Backend = .{};
    var s = try openSplit(&b, &c, layout, 4, 4, true);
    defer s.close() catch unreachable;
    const expected_candidate = try Backend.allocationBytes(2 * (try layout.recurrentPayloadBytes()));
    const expected_baseline = 6 * (try layout.recurrentPayloadBytes());
    const expected_nonrecurrent = 6 * layout.state_bytes;
    try std.testing.expectEqual(@as(u64, @intCast(expected_baseline)), s.rotationMetrics().baseline_recurrent_frame_bytes);
    try std.testing.expectEqual(expected_candidate, s.rotationMetrics().split_candidate_storage_bytes);
    try std.testing.expectEqual(@as(u64, @intCast(expected_nonrecurrent)), s.rotationMetrics().nonrecurrent_rollback_frame_bytes);
    try std.testing.expectEqual(s.frameRotation().?.allocated_device_bytes, s.rotationMetrics().device_allocated_bytes);
    try std.testing.expectEqual(s.frameRotation().?.reserved_device_bytes, s.rotationMetrics().device_reserved_bytes);
    try std.testing.expectEqual(s.frameRotation().?.allocated_device_bytes, s.rotationMetrics().allocated_high_water_by_window[4]);
    try std.testing.expectEqual(s.frameRotation().?.reserved_device_bytes, s.rotationMetrics().reserved_high_water_by_window[4]);

    const resident_layout = try @import("state_layout.zig").Layout.of(&c, 32);
    var resident_backend: Backend = .{};
    var resident = try State.openWithLayout(a, &resident_backend, &c, resident_layout, 4, std.math.maxInt(u64), true);
    defer resident.close() catch unreachable;
    const resident_recurrent = try resident_layout.recurrentPayloadBytes();
    try std.testing.expectEqual(@as(u64, @intCast(6 * resident_recurrent)), resident.rotationMetrics().baseline_recurrent_frame_bytes);
    try std.testing.expectEqual(@as(u64, @intCast(6 * (resident_layout.state_bytes - resident_recurrent))), resident.rotationMetrics().nonrecurrent_rollback_frame_bytes);
    try std.testing.expectEqual(@as(u64, 0), resident.rotationMetrics().split_candidate_storage_bytes);

    try s.reset();
    try s.beginMode(4, false, .arbitrary_prefix);
    try std.testing.expectEqual(s.frameRotation().?.allocated_device_bytes, s.rotationMetrics().device_allocated_bytes);
    try std.testing.expectEqual(s.frameRotation().?.reserved_device_bytes, s.rotationMetrics().device_allocated_bytes);
    try s.abort();

    const diagnostic_budget = try Backend.allocationBytes(4 * (try layout.recurrentPayloadBytes()));
    try s.ensureTraceRecurrent(2, (try layout.recurrentPayloadBytes()), diagnostic_budget);
    try std.testing.expectEqual(diagnostic_budget, s.rotationMetrics().diagnostic_allocated_bytes);
    try std.testing.expectEqual(diagnostic_budget, s.rotationMetrics().diagnostic_high_water_by_window[4]);
    try std.testing.expectEqual(diagnostic_budget, s.rotationMetrics().diagnostic_budget_bytes);
}

test "Qwen4 split metrics: diagnostics-off suppresses hot-path counter updates" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    const layout = try @import("state_layout.zig").Layout.ofModeWindow(&c, 32, true, 4);
    var b: Backend = .{};
    var s = try openSplit(&b, &c, layout, 4, 4, false);
    defer s.close() catch unreachable;
    try s.reset();
    try s.beginMode(2, false, .full_or_zero);
    try complete(&s, &.{ 7, 8 });
    try s.prepareRecurrentCommit(2);
    try s.keep(2);
    s.noteRecurrentD2DCopy(64, .begin);
    s.noteSnapshotCopy(64, true);
    s.noteRecurrentKernelStore(64);
    s.noteRecurrentReplay(2, 1);
    try std.testing.expectEqual(@as(u64, 0), s.rotationMetrics().recurrent_d2d_copy_bytes);
    try std.testing.expectEqual(@as(u64, 0), s.rotationMetrics().snapshot_copy_bytes);
    try std.testing.expectEqual(@as(u64, 0), s.rotationMetrics().recurrent_kernel_store_bytes);
    try std.testing.expectEqual(@as(u64, 0), s.rotationMetrics().replay_launches);
    try std.testing.expectEqual(@as(u64, 0), s.rotationMetrics().full_accepts);
    try std.testing.expectEqual(@as(u64, 0), s.rotationMetrics().device_allocated_bytes);
    try std.testing.expectEqual(@as(u64, 0), s.rotationMetrics().diagnostic_host_allocated_bytes);
}

test "Qwen4 split frames: last-only verification does not reserve unused rollback projections" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    const layout = try @import("state_layout.zig").Layout.ofModeWindow(&c, 32, true, 4);
    var b: Backend = .{};
    var s = try openSplit(&b, &c, layout, 4, 4, false);
    defer s.close() catch unreachable;
    try s.reset();
    const allocations = b.allocs;
    try s.beginMode(4, true, .arbitrary_prefix);
    try std.testing.expectEqual(allocations, b.allocs);
    try std.testing.expect(s.frameRotation().?.rollback_projections == null);
    try complete(&s, &.{ 1, 2, 3, 4 });
    try s.prepareRecurrentCommit(4);
    try s.keep(4);
    try std.testing.expect(s.frameRotation().?.rollback_projections == null);
}

test "Qwen4 split frames: accepted prefixes rotate once while zero keeps, aborts and reset preserve ownership" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    const layout = try @import("state_layout.zig").Layout.ofModeWindow(&c, 32, true, 4);
    var b: Backend = .{};
    var s = try openSplit(&b, &c, layout, 4, 4, true);
    defer s.close() catch unreachable;
    try s.reset();

    const original = try s.currentRecurrent();
    @memset(original.buffer[original.offset..][0..original.len], 0x10);
    var spare = try s.recurrentSpare(.{ .bytes = (try layout.recurrentPayloadBytes()) });
    @memset(spare.buffer[spare.offset..][0..spare.len], 0x20);
    try s.beginMode(4, false, .arbitrary_prefix);
    spare = try s.recurrentSpare(.{ .bytes = (try layout.recurrentPayloadBytes()) });
    @memset(spare.buffer[spare.offset..][0..spare.len], 0x44);
    try saveProjections(&s, 4, null);
    try complete(&s, &.{ 1, 2, 3, 4 });
    try s.prepareRecurrentCommit(2);
    try s.keep(2);
    try std.testing.expectEqual(@as(u64, 1), s.rotationMetrics().partial_accepts);
    try std.testing.expectEqual(@as(usize, 1), s.frameRotation().?.recurrent_current_slot);
    var current = try s.currentRecurrent();
    for (current.buffer[current.offset..][0..current.len]) |byte| try std.testing.expectEqual(@as(u8, 0x44), byte);

    try s.beginMode(2, false, .arbitrary_prefix);
    spare = try s.recurrentSpare(.{ .bytes = (try layout.recurrentPayloadBytes()) });
    @memset(spare.buffer[spare.offset..][0..spare.len], 0x55);
    try complete(&s, &.{ 5, 6 });
    try s.keep(0);
    try std.testing.expectEqual(@as(u64, 1), s.rotationMetrics().zero_accepts);
    try std.testing.expectEqual(@as(usize, 1), s.frameRotation().?.recurrent_current_slot);
    current = try s.currentRecurrent();
    for (current.buffer[current.offset..][0..current.len]) |byte| try std.testing.expectEqual(@as(u8, 0x44), byte);

    try s.beginMode(2, false, .full_or_zero);
    spare = try s.recurrentSpare(.{ .bytes = (try layout.recurrentPayloadBytes()) });
    @memset(spare.buffer[spare.offset..][0..spare.len], 0x66);
    try complete(&s, &.{ 7, 8 });
    try s.prepareRecurrentCommit(2);
    try s.keep(2);
    try std.testing.expectEqual(@as(u64, 1), s.rotationMetrics().full_accepts);
    try std.testing.expectEqual(@as(usize, 0), s.frameRotation().?.recurrent_current_slot);
    current = try s.currentRecurrent();
    for (current.buffer[current.offset..][0..current.len]) |byte| try std.testing.expectEqual(@as(u8, 0x66), byte);

    try s.beginMode(1, false, .full_or_zero);
    spare = try s.recurrentSpare(.{ .bytes = (try layout.recurrentPayloadBytes()) });
    @memset(spare.buffer[spare.offset..][0..spare.len], 0x77);
    try complete(&s, &.{9});
    try s.abort();
    try std.testing.expectEqual(@as(usize, 0), s.frameRotation().?.recurrent_current_slot);
    current = try s.currentRecurrent();
    for (current.buffer[current.offset..][0..current.len]) |byte| try std.testing.expectEqual(@as(u8, 0x66), byte);

    s.frameRotation().?.recurrent_current_slot = 1;
    try s.reset();
    for (s.frameRotation().?.recurrent_frames.?) |byte| try std.testing.expectEqual(@as(u8, 0), byte);
    try std.testing.expectEqual(@as(usize, 0), s.frameRotation().?.recurrent_current_slot);
}

test "Qwen4 split commit: preparation is mandatory and frame publication follows the non-recurrent copy" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    const layout = try @import("state_layout.zig").Layout.ofModeWindow(&c, 32, true, 4);
    var b: Backend = .{};
    var s = try openSplit(&b, &c, layout, 4, 4, true);
    var open = true;
    defer if (open) s.close() catch {};
    try s.reset();

    try s.beginMode(4, false, .full_or_zero);
    try complete(&s, &.{ 1, 2, 3, 4 });
    const first_copy = b.copies;
    try std.testing.expectError(error.Qwen4RecurrentUnprepared, s.keep(4));
    try std.testing.expectEqual(first_copy, b.copies);
    try std.testing.expectEqual(@as(usize, 0), s.frameRotation().?.recurrent_current_slot);
    try std.testing.expectError(error.Qwen4StatePhase, s.beginMode(1, false, .full_or_zero));

    try s.reset();
    try s.beginMode(4, false, .full_or_zero);
    try complete(&s, &.{ 1, 2, 3, 4 });
    try s.prepareRecurrentCommit(4);
    s.frameRotation().?.recurrent_commit.?.candidate_slot = 0;
    const mismatched_copy = b.copies;
    try std.testing.expectError(error.Qwen4RecurrentCommitMismatch, s.keep(4));
    try std.testing.expectEqual(mismatched_copy, b.copies);
    try std.testing.expectEqual(@as(usize, 0), s.frameRotation().?.recurrent_current_slot);

    try s.reset();
    try s.beginMode(4, false, .full_or_zero);
    try complete(&s, &.{ 1, 2, 3, 4 });
    try s.prepareRecurrentCommit(4);
    b.fail_copy = true;
    try std.testing.expectError(error.PlantedCopy, s.keep(4));
    try std.testing.expectEqual(@as(usize, 0), s.frameRotation().?.recurrent_current_slot);
    try std.testing.expectError(error.Qwen4StatePhase, s.beginMode(1, false, .full_or_zero));
    b.fail_copy = false;

    try s.reset();
    try s.beginMode(4, false, .full_or_zero);
    try complete(&s, &.{ 1, 2, 3, 4 });
    try s.prepareRecurrentCommit(4);
    try s.keep(4);
    try std.testing.expectEqual(@as(usize, 1), s.frameRotation().?.recurrent_current_slot);
    b.fail_drain = true;
    try std.testing.expectError(error.PlantedDrain, s.close());
    try std.testing.expectEqual(@as(usize, 2), b.live);
    b.fail_drain = false;
    try s.close();
    open = false;
    try std.testing.expectEqual(@as(usize, 0), b.live);
}

test "Qwen4 split projections: stale generations, omitted layers and short captures fail before commit" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    c.kinds[1] = .linear_attention;
    const layout = try @import("state_layout.zig").Layout.ofModeWindow(&c, 32, true, 4);
    try std.testing.expect(layout.layers[0].recurrent.bytes > 0);
    try std.testing.expect(layout.layers[1].recurrent.bytes > 0);
    var b: Backend = .{};
    var s = try openSplit(&b, &c, layout, 4, 4, true);
    defer s.close() catch unreachable;
    try s.reset();

    try s.beginMode(4, false, .arbitrary_prefix);
    try saveProjections(&s, 4, null);
    try complete(&s, &.{ 1, 2, 3, 4 });
    try s.abort();

    try s.beginMode(4, false, .arbitrary_prefix);
    try std.testing.expectError(error.Qwen4ProjectionStale, s.gdnProjection(0, 1));
    try saveProjections(&s, 4, 0);
    try complete(&s, &.{ 1, 2, 3, 4 });
    try std.testing.expectError(error.Qwen4ProjectionStale, s.prepareRecurrentCommit(2));
    try std.testing.expect(s.frameRotation().?.recurrent_commit == null);
    try s.abort();

    try s.beginMode(4, false, .arbitrary_prefix);
    try saveProjections(&s, 1, null);
    try complete(&s, &.{ 1, 2, 3, 4 });
    try std.testing.expectError(error.Qwen4ProjectionIncomplete, s.prepareRecurrentCommit(2));
    try std.testing.expect(s.frameRotation().?.recurrent_commit == null);
    try s.abort();
}

test "Qwen4 split frames: rollback limits fail before base writes and cannot exceed the open window" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    const limited = try @import("state_layout.zig").Layout.ofModeWindow(&c, 32, true, 2);
    var b: Backend = .{};
    var s = try openSplit(&b, &c, limited, 4, 2, true);
    defer s.close() catch unreachable;
    try s.reset();
    const copies = b.copies;
    try std.testing.expectError(error.Qwen4StateRollbackWindow, s.beginMode(4, false, .arbitrary_prefix));
    try std.testing.expectEqual(copies, b.copies);
    try s.beginMode(4, false, .full_or_zero);
    try s.abort();

    var unallocated: Backend = .{};
    try std.testing.expectError(error.Qwen4Window, openSplit(&unallocated, &c, limited, 1, 2, true));
    try std.testing.expectEqual(@as(usize, 0), unallocated.allocs);
}

test "Qwen4 split trace: per-row recurrent diagnostics preserve layer offsets and account their allocation" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &problem);
    defer c.deinit();
    c.kinds[1] = .linear_attention;
    const layout = try @import("state_layout.zig").Layout.ofModeWindow(&c, 32, true, 4);
    try std.testing.expect(layout.layers[1].recurrent.offset > layout.layers[0].recurrent.offset);
    var b: Backend = .{};
    var s = try openSplit(&b, &c, layout, 4, 4, true);
    defer s.close() catch unreachable;
    const reserved = s.frameRotation().?.reserved_device_bytes;
    const allocated = s.frameRotation().?.allocated_device_bytes;
    const trace_bytes = try std.math.mul(usize, s.window, (try layout.recurrentPayloadBytes()));
    const trace_allocation = try Backend.allocationBytes(trace_bytes);
    const pending = s.pendingDeviceReservation();
    try std.testing.expectError(error.Qwen4StateBudget, s.ensureTraceRecurrent(3, (try layout.recurrentPayloadBytes()), trace_allocation - 1));
    try std.testing.expect(s.frameRotation().?.trace_recurrent == null);
    try std.testing.expectEqual(@as(u64, 0), s.frameRotation().?.diagnostic_device_bytes);
    try std.testing.expectEqual(pending, s.pendingDeviceReservation());
    try s.ensureTraceRecurrent(3, (try layout.recurrentPayloadBytes()), trace_allocation);
    try std.testing.expectEqual(reserved, s.frameRotation().?.reserved_device_bytes);
    try std.testing.expectEqual(allocated, s.frameRotation().?.allocated_device_bytes);
    try std.testing.expectEqual(trace_allocation, s.frameRotation().?.diagnostic_device_bytes);
    try std.testing.expectEqual(trace_allocation, try Backend.allocationBytes(s.frameRotation().?.trace_recurrent.?.len));
    try std.testing.expectEqual(pending, s.pendingDeviceReservation());

    for (layout.layers[0..2], 0..) |layer, i| {
        const first = try s.traceRecurrentRow(layer.recurrent, 0);
        const middle = try s.traceRecurrentRow(layer.recurrent, 1);
        try std.testing.expectEqual(layer.recurrent.offset, first.offset);
        try std.testing.expectEqual((try layout.recurrentPayloadBytes()) + layer.recurrent.offset, middle.offset);
        try std.testing.expectEqual(layer.recurrent.bytes, middle.len);
        @memset(first.buffer[first.offset..][0..first.len], @intCast(0x61 + i));
    }
    const row_span = try s.traceRecurrentRows(layout.layers[1].recurrent, 3);
    try std.testing.expectEqual(layout.layers[1].recurrent.offset, row_span.offset);
    try std.testing.expectEqual(2 * (try layout.recurrentPayloadBytes()) + layout.layers[1].recurrent.bytes, row_span.len);
}

test {
    _ = @import("state_rotation_snapshot_test.zig");
}
