//! Deterministic harnesses: the real idle-reclaim owner, a spill cap and the SSE keepalive, all on a FixedClock.
const std = @import("std");
const env_seam = @import("root.zig");
const lane_idle_reclaim = @import("lane_idle_reclaim");

const testing = std.testing;
const FixedClock = env_seam.FixedClock;
const Owner = lane_idle_reclaim.Owner;
const grace_ns = lane_idle_reclaim.grace_ns;
const s = std.time.ns_per_s;

/// Records each reclaim phase in order; `fail_next` refuses one drain to model a failed completion.
const Recorder = struct {
    phases: [16]bool = undefined,
    len: usize = 0,
    fail_next: bool = false,

    fn reclaim(ctx: *anyopaque, slots: bool) anyerror!void {
        const r: *Recorder = @ptrCast(@alignCast(ctx));
        if (r.fail_next) {
            r.fail_next = false;
            return error.PlantedDrain;
        }
        r.phases[r.len] = slots;
        r.len += 1;
    }

    fn seen(r: *const Recorder) []const bool {
        return r.phases[0..r.len];
    }

    fn owner(r: *Recorder) Owner {
        return .{ .ctx = r, .reclaim = reclaim };
    }
};

fn pollIdle(o: *Owner, clock: env_seam.Clock) void {
    o.poll(clock.nowNs(), false);
}

test "env seam harness: grace_ns - 1 reclaims nothing, grace_ns reclaims transient buffers then slots" {
    var fixed: FixedClock = .init(1000 * s);
    const c = fixed.clock();
    var rec: Recorder = .{};
    var o = rec.owner();
    pollIdle(&o, c);
    try testing.expectEqualSlices(bool, &.{}, rec.seen());
    fixed.advance(grace_ns - 1);
    pollIdle(&o, c);
    try testing.expectEqualSlices(bool, &.{}, rec.seen());
    fixed.advance(1);
    pollIdle(&o, c);
    try testing.expectEqualSlices(bool, &.{ false, true }, rec.seen());
    fixed.advance(grace_ns * 5);
    pollIdle(&o, c);
    try testing.expectEqualSlices(bool, &.{ false, true }, rec.seen());
}

test "env seam harness: work arriving mid-grace resets the timer and the episode" {
    var fixed: FixedClock = .init(0);
    const c = fixed.clock();
    var rec: Recorder = .{};
    var o = rec.owner();
    pollIdle(&o, c);
    fixed.advance(grace_ns / 2);
    o.poll(c.nowNs(), true);
    try testing.expectEqual(@as(?i96, null), o.since);
    try testing.expect(!o.transient_done);
    fixed.advance(grace_ns / 2);
    pollIdle(&o, c);
    try testing.expectEqual(@as(?i96, grace_ns), o.since);
    try testing.expectEqualSlices(bool, &.{}, rec.seen());
    fixed.advance(grace_ns - 1);
    pollIdle(&o, c);
    try testing.expectEqualSlices(bool, &.{}, rec.seen());
    fixed.advance(1);
    pollIdle(&o, c);
    try testing.expectEqualSlices(bool, &.{ false, true }, rec.seen());
}

test "env seam harness: a backward clock jump re-anchors the grace without a negative interval" {
    var fixed: FixedClock = .init(5000 * s);
    const c = fixed.clock();
    var rec: Recorder = .{};
    var o = rec.owner();
    pollIdle(&o, c);
    fixed.advance(grace_ns - 1);
    pollIdle(&o, c);
    fixed.set(5000 * s - 3 * s);
    pollIdle(&o, c);
    try testing.expectEqual(@as(?i96, 5000 * s - 3 * s), o.since);
    try testing.expectEqualSlices(bool, &.{}, rec.seen());
    fixed.advance(grace_ns - 1);
    pollIdle(&o, c);
    try testing.expectEqualSlices(bool, &.{}, rec.seen());
    fixed.advance(1);
    pollIdle(&o, c);
    try testing.expectEqualSlices(bool, &.{ false, true }, rec.seen());
}

test "env seam harness: a refused drain keeps its phase open for the next idle poll" {
    var fixed: FixedClock = .init(0);
    const c = fixed.clock();
    var rec: Recorder = .{ .fail_next = true };
    var o = rec.owner();
    pollIdle(&o, c);
    try testing.expect(rec.fail_next);
    fixed.advance(grace_ns);
    pollIdle(&o, c);
    try testing.expect(!rec.fail_next);
    try testing.expect(!o.transient_done);
    try testing.expectEqual(@as(?i96, 0), o.since);
    try testing.expectEqualSlices(bool, &.{}, rec.seen());
    pollIdle(&o, c);
    try testing.expectEqualSlices(bool, &.{ false, true }, rec.seen());
}

test "env seam harness: a mid-grace minInt to maxInt jump reclaims both phases without overflow" {
    const min_ns = std.math.minInt(i96);
    const max_ns = std.math.maxInt(i96);
    var fixed: FixedClock = .init(min_ns);
    const c = fixed.clock();
    var rec: Recorder = .{};
    var o = rec.owner();
    pollIdle(&o, c);
    try testing.expectEqualSlices(bool, &.{}, rec.seen());
    fixed.set(max_ns);
    pollIdle(&o, c);
    try testing.expectEqual(@as(?i96, min_ns), o.since);
    try testing.expectEqualSlices(bool, &.{ false, true }, rec.seen());

    var mid: Recorder = .{};
    var m = mid.owner();
    fixed.set(min_ns);
    pollIdle(&m, c);
    fixed.advance(grace_ns - 1);
    pollIdle(&m, c);
    try testing.expectEqualSlices(bool, &.{}, mid.seen());
    // Owner.poll widens the elapsed idle time to i128, so the full forward jump mid-grace cannot overflow.
    fixed.set(max_ns);
    pollIdle(&m, c);
    try testing.expectEqual(@as(?i96, min_ns), m.since);
    try testing.expectEqualSlices(bool, &.{ false, true }, mid.seen());
    pollIdle(&m, c);
    try testing.expectEqualSlices(bool, &.{ false, true }, mid.seen());

    var top: Recorder = .{};
    var t = top.owner();
    fixed.set(max_ns - grace_ns);
    pollIdle(&t, c);
    fixed.advance(grace_ns - 1);
    pollIdle(&t, c);
    try testing.expectEqualSlices(bool, &.{}, top.seen());
    fixed.advance(max_ns);
    pollIdle(&t, c);
    try testing.expectEqualSlices(bool, &.{ false, true }, top.seen());
    fixed.set(min_ns);
    pollIdle(&t, c);
    try testing.expectEqual(@as(?i96, max_ns - grace_ns), t.since);
    t.poll(c.nowNs(), true);
    pollIdle(&t, c);
    try testing.expectEqual(@as(?i96, min_ns), t.since);
    try testing.expectEqualSlices(bool, &.{ false, true }, top.seen());
    fixed.set(max_ns);
    pollIdle(&t, c);
    try testing.expectEqualSlices(bool, &.{ false, true, false, true }, top.seen());
}

/// Names a spill file from the injected clock, so the same Env always yields the same path.
fn spill(env: env_seam.Env, buf: []u8, page: u32, bytes: []const u8) ![]const u8 {
    const path = try std.fmt.bufPrint(buf, "spill/{d}-{d}.kv", .{ env.clock.nowNs(), page });
    try env.disk.writeAtomic(path, bytes);
    return path;
}

test "env seam harness: an out-of-space spill never drops resident files and remove frees quota" {
    var fs: env_seam.MemFs = .init(testing.allocator, 128);
    defer fs.deinit();
    var fixed: FixedClock = .init(77 * s);
    const env: env_seam.Env = .{ .clock = fixed.clock(), .disk = .of(&fs) };
    const a: [40]u8 = @splat(0xa1);
    const b: [40]u8 = @splat(0xb2);
    const page: [64]u8 = @splat(0xc3);
    try env.disk.writeAtomic("resident/a.kv", &a);
    try env.disk.writeAtomic("resident/b.kv", &b);

    var buf: [64]u8 = undefined;
    try testing.expectError(error.NoSpaceLeft, spill(env, &buf, 1, &page));
    try testing.expect(!env.disk.exists("spill/77000000000-1.kv"));
    try testing.expectEqual(@as(u64, 80), env.disk.totalBytes());

    fs.fail_next_write = error.NoSpaceLeft;
    try testing.expectError(error.NoSpaceLeft, env.disk.writeAtomic("resident/a.kv", "short"));
    for ([_][]const u8{ "resident/a.kv", "resident/b.kv" }, [_][]const u8{ &a, &b }) |path, want| {
        const got = try env.disk.readAlloc(testing.allocator, path);
        defer testing.allocator.free(got);
        try testing.expectEqualSlices(u8, want, got);
    }
    try testing.expectEqual(@as(u64, 80), env.disk.totalBytes());

    try env.disk.remove("resident/b.kv");
    try testing.expectEqual(@as(u64, 40), env.disk.totalBytes());
    fixed.advance(s);
    const path = try spill(env, &buf, 1, &page);
    try testing.expectEqualStrings("spill/78000000000-1.kv", path);
    try testing.expectEqual(@as(u64, 104), env.disk.totalBytes());
    try env.disk.remove(path);
    try env.disk.remove("resident/a.kv");
    try testing.expectEqual(@as(u64, 0), env.disk.totalBytes());
}

test "env seam harness: a 900 s silent thinking phase gets a keepalive every interval despite engine progress" {
    const interval = 15 * s;
    const tick = 100 * std.time.ns_per_ms;
    var fixed: FixedClock = .init(-3 * s);
    const c = fixed.clock();
    const start = c.nowNs();
    var gate: env_seam.KeepaliveGate = .init(interval, c);
    var hidden_tokens: u32 = 0;
    var keepalives: u32 = 0;
    while (c.nowNs() - start < 900 * s) {
        fixed.advance(tick);
        hidden_tokens += 1;
        if (gate.shouldEmitKeepalive(c)) {
            keepalives += 1;
            try testing.expectEqual(start + @as(i96, keepalives) * interval, c.nowNs());
            gate.noteWireBytes(c);
        }
    }
    try testing.expectEqual(@as(u32, 9000), hidden_tokens);
    try testing.expectEqual(@as(u32, 60), keepalives);

    for (0..60) |_| {
        fixed.advance(s);
        gate.noteWireBytes(c);
        try testing.expect(!gate.shouldEmitKeepalive(c));
    }
    const last_visible = c.nowNs();
    fixed.advance(interval - 1);
    try testing.expect(!gate.shouldEmitKeepalive(c));
    fixed.advance(1);
    try testing.expect(gate.shouldEmitKeepalive(c));
    try testing.expectEqual(last_visible + interval, c.nowNs());
}
