//! Metal DFlash2 tap-ring state in kept GLM prompt snapshots: exact rolling-window capture, restore and clamping.
const std = @import("std");
const mtl = @import("metal");
const snapshot = @import("snapshot.zig");

/// Ring bytes needed at `at` tokens: `[0, at)` until the ring wraps, then one full window.
pub fn ringBytes(window: u32, tap_width: u32, at: u32) usize {
    return @as(usize, @min(at, window)) * @as(usize, tap_width) * 2;
}

/// First valid tap position held in the ring at `at`: clamped to the rolling window and `at`.
pub fn origin(tap_from: u64, at: u32, window: u32) u64 {
    return @min(@max(tap_from, @as(u64, at) -| window), at);
}

/// Whether a stream's active DFlash2 tap ring holds contiguous committed taps up to `at`.
pub fn canCapture(dflash_on: bool, taps_paused: bool, committed_end: u64, tap_from: u64, at: u32) bool {
    return dflash_on and !taps_paused and committed_end == at and tap_from < at;
}

/// Extra snapshot bytes budgeted for DFlash2's tap ring when a drafter is loaded (0 without one).
pub fn bytesFor(rounds: anytype, at: u32) usize {
    const r = rounds orelse return 0;
    const c = r.model.graph.config;
    return ringBytes(c.window, c.tapWidth(), at);
}

/// Reset a stream's drafter context to absorb restored taps `[min(saved_from, at), at)` on its next draft.
pub fn applyRestored(ctx: anytype, c: anytype, at: u32, saved_from: u64) !u64 {
    const from = @min(saved_from, at);
    try ctx.reset(c, from);
    ctx.committed_end = at;
    return from;
}

/// Copy slot `slot_i`'s active DFlash2 tap ring into `snap` so resumes keep the drafter's rolling context.
pub fn capture(sl: anytype, r: anytype, slot_i: u32, at: u32, snap: *snapshot.Snap) !void {
    const sr = r.get(slot_i) orelse return;
    if (!canCapture(sr.dflash, sr.taps_paused, sr.ctx.committed_end, sr.tap_from, at)) return;
    const c = r.model.graph.config;
    const n = ringBytes(c.window, c.tapWidth(), at);
    if (n == 0 or n > sr.ctx.pending.length()) return;
    const buf = try sl.e.device.buffer(n, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
    errdefer buf.deinit();
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const x = sl.ctx(&sl.slots[slot_i]);
    const b = sl.e.begin();
    snapshot.copyWords(&x, b.enc, .{ .buf = sr.ctx.pending }, .{ .buf = buf }, n);
    try sl.e.finish(b.cb, b.enc);
    if (snap.follow) |f| f.join(f.ctx, buf);
    snap.dflash = .{ .buf = buf, .bytes = n, .from = origin(sr.tap_from, at, c.window) };
    snap.bytes += n;
}

/// Start slot `slot_i`'s DFlash2 rounds after a snapshot restore, carrying any kept tap ring into `pending`.
pub fn restore(sl: anytype, r: anytype, slot_i: u32, snap: *const snapshot.Snap, active: u64, sampled: bool) void {
    const sr = r.begin(slot_i, snap.at, active, sampled) orelse return;
    if (!sr.dflash) return;
    const df = snap.dflash orelse return;
    if (df.bytes == 0 or df.bytes > sr.ctx.pending.length() or df.from >= snap.at) return;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const x = sl.ctx(&sl.slots[slot_i]);
    const b = sl.e.begin();
    snapshot.copyWords(&x, b.enc, .{ .buf = df.buf }, .{ .buf = sr.ctx.pending }, df.bytes);
    sl.e.finishBoundary(b.cb, b.enc, false, .restore) catch |err| {
        std.log.err("glm drafter: tap-ring restore fell back to fresh context ({s})", .{@errorName(err)});
        return;
    };
    sr.tap_from = applyRestored(sr.ctx, r.model.graph.config, snap.at, df.from) catch |err| {
        std.log.err("glm drafter: context restore fell back to fresh start ({s})", .{@errorName(err)});
        return;
    };
}

test "glm prefill: Metal DFlash2 snapshot sizing, window clamping and capture guards" {
    const window: u32 = 2048;
    const tap_width: u32 = 5 * 4096;
    const row_bytes: usize = @as(usize, tap_width) * 2;
    try std.testing.expectEqual(@as(usize, 0), ringBytes(window, tap_width, 0));
    try std.testing.expectEqual(512 * row_bytes, ringBytes(window, tap_width, 512));
    try std.testing.expectEqual(window * row_bytes, ringBytes(window, tap_width, 2048));
    try std.testing.expectEqual(window * row_bytes, ringBytes(window, tap_width, 8192));

    try std.testing.expectEqual(@as(u64, 0), origin(0, 512, window));
    try std.testing.expectEqual(@as(u64, 0), origin(0, 2048, window));
    try std.testing.expectEqual(@as(u64, 2952), origin(0, 5000, window));
    try std.testing.expectEqual(@as(u64, 4000), origin(4000, 4500, window));
    try std.testing.expectEqual(@as(u64, 4500), origin(5000, 4500, window));

    try std.testing.expect(canCapture(true, false, 1024, 0, 1024));
    try std.testing.expect(!canCapture(false, false, 1024, 0, 1024));
    try std.testing.expect(!canCapture(true, true, 1024, 0, 1024));
    try std.testing.expect(!canCapture(true, false, 1000, 0, 1024));
    try std.testing.expect(!canCapture(true, false, 1024, 1024, 1024));
    const FakeCfg = struct {
        window: u32 = 2048,
        pub fn tapWidth(_: @This()) u32 {
            return 5 * 4096;
        }
    };
    const FakeRounds = struct { model: struct { graph: struct { config: FakeCfg = .{} } = .{} } = .{} };
    const rounds_stub: FakeRounds = .{};
    try std.testing.expectEqual(@as(usize, 0), bytesFor(@as(?*const FakeRounds, null), 4096));
    try std.testing.expectEqual(512 * row_bytes, bytesFor(@as(?*const FakeRounds, &rounds_stub), 512));
    try std.testing.expectEqual(window * row_bytes, bytesFor(@as(?*const FakeRounds, &rounds_stub), 4096));

    const FakeCtx = struct {
        committed_end: u64 = 0,
        reset_at: u64 = 9999,
        resets: usize = 0,
        fn reset(self: *@This(), _: u32, at: u64) !void {
            self.committed_end = at;
            self.reset_at = at;
            self.resets += 1;
        }
    };
    var ctx: FakeCtx = .{};
    const from = try applyRestored(&ctx, @as(u32, 0), 5000, 2952);
    try std.testing.expectEqual(@as(u64, 2952), from);
    try std.testing.expectEqual(@as(u64, 2952), ctx.reset_at);
    try std.testing.expectEqual(@as(u64, 5000), ctx.committed_end);
    try std.testing.expectEqual(@as(usize, 1), ctx.resets);

    const clamped = try applyRestored(&ctx, @as(u32, 0), 2048, 4096);
    try std.testing.expectEqual(@as(u64, 2048), clamped);
    try std.testing.expectEqual(@as(u64, 2048), ctx.reset_at);
    try std.testing.expectEqual(@as(u64, 2048), ctx.committed_end);
}
