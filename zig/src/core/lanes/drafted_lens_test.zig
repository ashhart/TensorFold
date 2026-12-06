//! A target's recording hooks survive the drafted wrapper: prepare, device features and host readback.
const std = @import("std");
const be = @import("backend.zig");
const drafted = @import("drafted.zig");
const dr = @import("drafter.zig");
const Stream = @import("stream.zig").Stream;

const Target = struct {
    prepared: usize = 0,
    host_rows: u32 = 3,

    fn backend(t: *Target) be.Backend {
        return .{ .ptr = t, .vtable = &.{ .prefill = prefill, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .prepare_features = prepare, .features = features, .features_host = host, .release = release } };
    }
    fn prefill(_: *anyopaque, _: *Stream) anyerror!void {}
    fn first(_: *anyopaque, _: *Stream, _: u64) anyerror!u64 {
        return 1;
    }
    fn queue(_: *anyopaque, _: *Stream, _: be.Feed, _: u64) anyerror!u64 {
        return 1;
    }
    fn read(_: *anyopaque, _: u64) anyerror!u32 {
        return 1;
    }
    fn verify(_: *anyopaque, _: []const be.Window, _: []be.Verified) anyerror!void {}
    fn keep(_: *anyopaque, _: []const be.Window, _: []const []const u32) anyerror!void {}
    fn draft(_: *anyopaque, _: []const be.DraftRequest) anyerror!void {}
    fn prepare(p: *anyopaque, taps: []const u32) anyerror!void {
        self(p).prepared += taps.len;
    }
    fn features(_: *anyopaque, _: *Stream, _: []const u32, _: u64, count: u32) anyerror!be.Features {
        return .{ .buffer = 0, .rows = count, .row_bytes = 8, .space = .device, .dtype = .bf16 };
    }
    fn host(p: *anyopaque, _: *Stream, _: []const u32, _: u64, count: u32) anyerror!be.Features {
        return .{ .buffer = 0, .rows = if (count == 0) self(p).host_rows else count, .row_bytes = 8, .space = .host, .dtype = .bf16 };
    }
    fn release(_: *anyopaque, _: *Stream) void {}
    fn self(p: *anyopaque) *Target {
        return @ptrCast(@alignCast(p));
    }
};

const Draft = struct {
    taps_list: [2]u32 = .{ 5, 9 },
    fn taps(p: *anyopaque) []const u32 {
        const d: *Draft = @ptrCast(@alignCast(p));
        return d.taps_list[0..2];
    }
    fn facts(_: *anyopaque) dr.Facts {
        return .{ .depth = 1, .step_ms = 0 };
    }
    fn open(_: *anyopaque, _: *Stream) anyerror!void {}
    fn absorb(_: *anyopaque, _: []const dr.Absorb) anyerror!void {}
    fn hold(_: *anyopaque, _: []const dr.Hold) anyerror!void {}
    fn held(_: *anyopaque, _: []const *Stream, _: []const []u32) anyerror!void {}
    fn release(_: *anyopaque, _: *Stream) void {}
};

test "a drafted target forwards prepare_features, features and features_host" {
    var target: Target = .{};
    var d: Draft = .{};
    const drafter: dr.Drafter = .{ .ptr = &d, .vtable = &.{ .taps = Draft.taps, .facts = Draft.facts, .open = Draft.open, .absorb = Draft.absorb, .hold = Draft.hold, .held = Draft.held, .release = Draft.release } };
    var x = try drafted.Drafted.init(std.testing.allocator, target.backend(), drafter);
    defer x.deinit();
    const b = x.backend();
    try std.testing.expect(b.vtable.features != null);
    try std.testing.expect(b.vtable.features_host != null);
    try std.testing.expectEqual(@as(usize, 2), target.prepared);
    var s: Stream = undefined;
    const f = try b.hostFeatures(&s, &.{ 5, 9 }, 0, 4);
    try std.testing.expectEqual(@as(u32, 4), f.rows);
    try std.testing.expectEqual(be.Features.Space.host, f.space);
    try std.testing.expectEqual(be.Features.Space.device, (try b.features(&s, &.{ 5, 9 }, 0, 2)).space);
}

test "a target without host readback forwards no features_host" {
    var target: Target = .{};
    var d: Draft = .{};
    var table = target.backend().vtable.*;
    table.features_host = null;
    const plain: be.Backend = .{ .ptr = &target, .vtable = &table };
    const drafter: dr.Drafter = .{ .ptr = &d, .vtable = &.{ .taps = Draft.taps, .facts = Draft.facts, .open = Draft.open, .absorb = Draft.absorb, .hold = Draft.hold, .held = Draft.held, .release = Draft.release } };
    var x = try drafted.Drafted.init(std.testing.allocator, plain, drafter);
    defer x.deinit();
    try std.testing.expect(x.backend().vtable.features != null);
    try std.testing.expect(x.backend().vtable.features_host == null);
}

test "a target with features but no prepare_features does not expose a null prepare hook" {
    var target: Target = .{};
    var d: Draft = .{};
    var table = target.backend().vtable.*;
    table.prepare_features = null;
    const plain: be.Backend = .{ .ptr = &target, .vtable = &table };
    const drafter: dr.Drafter = .{ .ptr = &d, .vtable = &.{ .taps = Draft.taps, .facts = Draft.facts, .open = Draft.open, .absorb = Draft.absorb, .hold = Draft.hold, .held = Draft.held, .release = Draft.release } };
    var x = try drafted.Drafted.init(std.testing.allocator, plain, drafter);
    defer x.deinit();
    try std.testing.expect(x.backend().vtable.features != null);
    try std.testing.expect(x.backend().vtable.prepare_features == null);
}
