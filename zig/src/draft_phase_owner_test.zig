//! EXL3 DFlash2's phase table belongs to the loaded drafter: the real open, release, bind and teardown on fake objc.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const df = @import("families/inkling2/metal_exl3/dflash2.zig");
const Model = @import("families/inkling2/metal_exl3/model.zig").Model;
const Stream = @import("lanes").Stream;
const phase = @import("rope_freq").phase;

const Event = struct { what: enum { join, leave, free }, id: usize };
const Fake = struct {
    var gpa: std.mem.Allocator = undefined;
    var buffers: std.AutoHashMapUnmanaged(usize, []align(16) u8) = .empty;
    var events: std.ArrayList(Event) = .empty;
    var bound: ?usize = null;
    var mode: ?u32 = null;
};

export fn tf_fake_objc_send(self: usize, sel: [*:0]const u8, a: usize, b: usize, c: usize, _: usize) callconv(.c) usize {
    const name = std.mem.span(sel);
    if (std.mem.eql(u8, name, "newBufferWithLength:options:")) {
        const bytes = Fake.gpa.alignedAlloc(u8, .@"16", @max(a, 1)) catch return 0;
        @memset(bytes, 0);
        Fake.buffers.put(Fake.gpa, @intFromPtr(bytes.ptr), bytes) catch return 0;
        return @intFromPtr(bytes.ptr);
    }
    if (std.mem.eql(u8, name, "contents")) return if (Fake.buffers.contains(self)) self else 0;
    if (std.mem.eql(u8, name, "length")) return if (Fake.buffers.get(self)) |x| x.len else 0;
    if (std.mem.eql(u8, name, "setBuffer:offset:atIndex:") and c == 29) Fake.bound = a;
    if (std.mem.eql(u8, name, "setBytes:length:atIndex:") and c == 30 and b == 4) Fake.mode = @as(*const u32, @ptrFromInt(a)).*;
    return 0;
}

export fn tf_fake_objc_release(obj: usize) callconv(.c) void {
    const kv = Fake.buffers.fetchRemove(obj) orelse return;
    Fake.gpa.free(kv.value);
    Fake.events.append(Fake.gpa, .{ .what = .free, .id = obj }) catch {};
}

fn joined(_: *anyopaque, x: mtl.Buffer) void {
    Fake.events.append(Fake.gpa, .{ .what = .join, .id = @intFromPtr(x.id) }) catch {};
}
fn left(_: *anyopaque, x: mtl.Buffer) void {
    Fake.events.append(Fake.gpa, .{ .what = .leave, .id = @intFromPtr(x.id) }) catch {};
}

fn bindsExact(d: *const df.Drafter, words: []const f32) !void {
    Fake.bound = null;
    Fake.mode = null;
    const e: mtl.ComputeEncoder = .{ .id = @ptrFromInt(0x2000) };
    d.phasePrep(e, @as(u32, 0), &.{}, .{ 1, 1, 1 }, .{ 32, 1, 1 });
    const table = d.phase.buffer orelse return error.PhaseTableDropped;
    try std.testing.expectEqual(@intFromPtr(table.id), Fake.bound.?);
    try std.testing.expectEqual(@as(?u32, 1), Fake.mode);
    try std.testing.expect(Fake.buffers.contains(@intFromPtr(table.id)));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(words), table.contents()[0 .. words.len * 4]);
}

/// Streams A and B, A released (twice), C opened: B and C bind the same exact table until the drafter is torn down.
pub fn exl3Streams(a: std.mem.Allocator) !void {
    if (builtin.os.tag.isDarwin()) return error.SkipZigTest;
    Fake.gpa = a;
    defer {
        Fake.buffers.deinit(a);
        Fake.events.deinit(a);
        Fake.buffers = .empty;
        Fake.events = .empty;
    }
    var model: Model = undefined;
    model.device = .{ .id = @ptrFromInt(0x1000) };
    const config: df.Config = .{ .layers = 2, .heads = 4, .kv_heads = 1, .hidden = 256, .ffn = 512, .window = 120, .block = 8, .mask = 0, .rank = 0, .top = 32, .group = 1, .taps = .{ 1, 2, 3, 4 }, .theta = 1e6, .eps = 1e-6 };
    const d = try a.create(df.Drafter);
    d.* = .{ .gpa = a, .target = &model, .config = config, .checkpoint = .init(a), .w = undefined, .pipes = @splat(.{ .id = @ptrFromInt(0x3000) }), .vocab = 0 };
    for (&d.s) |*x| x.* = try model.device.buffer(16, mtl.ResourceOptions.shared);
    const positions = 4096 + df.max_block;
    d.phase = try @TypeOf(d.phase).init(a, model.device, positions, 128, config.theta, true);
    const words = try phase.table(a, positions, 128, config.theta);
    defer a.free(words);
    const table = @intFromPtr(d.phase.buffer.?.id);
    var ctx: u8 = 0;
    d.setResident(.{ .ctx = &ctx, .join = joined, .leave = left });
    var streams: [3]Stream = undefined;
    const sa, const sb, const sc = .{ &streams[0], &streams[1], &streams[2] };
    try df.Drafter.openFn(d, sa);
    try df.Drafter.openFn(d, sb);
    try bindsExact(d, words);
    df.Drafter.releaseFn(d, sa);
    df.Drafter.releaseFn(d, sa);
    try std.testing.expect(!d.lanes.contains(sa) and d.lanes.contains(sb));
    try std.testing.expectEqual(table, @intFromPtr((d.phase.buffer orelse return error.PhaseTableDropped).id));
    try bindsExact(d, words);
    try df.Drafter.openFn(d, sc);
    try bindsExact(d, words);
    df.Drafter.releaseFn(d, sb);
    df.Drafter.releaseFn(d, sc);
    try std.testing.expectEqual(@as(u32, 0), d.lanes.count());
    try bindsExact(d, words);
    for (Fake.events.items) |ev| try std.testing.expect(!(ev.id == table and ev.what != .join));
    d.deinit();
    var leave_at: ?usize = null;
    var free_at: ?usize = null;
    for (Fake.events.items, 0..) |ev, i| if (ev.id == table) switch (ev.what) {
        .join => {},
        .leave => leave_at = leave_at orelse i,
        .free => free_at = free_at orelse i,
    };
    try std.testing.expect((leave_at orelse return error.PhaseNotLeft) < (free_at orelse return error.PhaseNotFreed));
    try std.testing.expectEqual(@as(u32, 0), Fake.buffers.count());
}
