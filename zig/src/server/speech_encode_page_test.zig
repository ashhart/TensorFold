//! Ogg Opus pages of near-maximum packets: no page laces more than 255 values, and every packet and sample comes back.
const std = @import("std");
const enc = @import("speech_encode.zig");

const max_packet = 1275; // opus_encode's max_data in oggOpusWith
const Fake = struct {
    var calls: usize = 0;
    var size: i32 = max_packet;
    fn create(_: i32, _: c_int, _: c_int, _: *c_int) callconv(.c) ?*anyopaque {
        return @ptrFromInt(0x1000);
    }
    fn ctl(_: ?*anyopaque, request: c_int, ...) callconv(.c) c_int {
        if (comptime @import("builtin").cpu.arch == .aarch64) return 0; // Zig 0.17: VaList is disabled on aarch64+LLVM
        var ap = @cVaStart();
        defer @cVaEnd(&ap);
        if (request == 4027) @cVaArg(&ap, ?*i32).?.* = 312; // get_lookahead
        return 0;
    }
    fn encode(_: ?*anyopaque, _: [*]const i16, _: c_int, out: [*]u8, max: i32) callconv(.c) i32 {
        calls += 1;
        const n: usize = @intCast(@min(size, max));
        @memset(out[0..n], @truncate(calls));
        return @intCast(n);
    }
    fn destroy(_: ?*anyopaque) callconv(.c) void {}
    const table: enc.Opus = .{ .opus_encoder_create = create, .opus_encoder_ctl = ctl, .opus_encode = encode, .opus_encoder_destroy = destroy };
};

/// Each page's lacing count and checksum, then each packet's bytes in order; returns the last page's granule.
fn walk(got: []const u8, packets: *std.ArrayList([]const u8), a: std.mem.Allocator) !u64 {
    var at: usize = 0;
    var granule: u64 = 0;
    var open: ?usize = null;
    var pages: u32 = 0;
    while (at < got.len) {
        try std.testing.expectEqualSlices(u8, "OggS", got[at..][0..4]);
        try std.testing.expectEqual(pages, std.mem.readInt(u32, got[at + 18 ..][0..4], .little));
        const segs = got[at + 26];
        const lacing = got[at + 27 ..][0..segs];
        var body = at + 27 + segs;
        var size: usize = 0;
        for (lacing) |v| size += v;
        const page = try a.dupe(u8, got[at .. body + size]);
        defer a.free(page);
        const want = std.mem.readInt(u32, page[22..26], .little);
        @memset(page[22..26], 0);
        try std.testing.expectEqual(want, enc.crc(page));
        for (lacing) |v| {
            const start = open orelse body;
            body += v;
            open = if (v == 255) start else null;
            if (v < 255) try packets.append(a, got[start..body]);
        }
        granule = std.mem.readInt(u64, got[at + 6 ..][0..8], .little);
        at = body;
        pages += 1;
    }
    try std.testing.expect(open == null);
    return granule;
}

test "opus pages of 1275-byte packets split before 255 lacing values and keep every packet and sample" {
    if (comptime @import("builtin").cpu.arch == .aarch64) return error.SkipZigTest; // Zig 0.17: VaList is disabled on aarch64+LLVM
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest; // Zig 0.17 cannot read Win64 C varargs
    const a = std.testing.allocator;
    // 60 packets of 6 lacing values each: a 50-packet page would need 300, so a page ends at 42 packets
    const pcm = try a.alloc(i16, 60 * 960 - 312);
    defer a.free(pcm);
    @memset(pcm, 0x11);
    Fake.calls = 0;
    Fake.size = max_packet;
    const got = try enc.oggOpusWith(a, pcm, 48000, Fake.table);
    defer a.free(got);
    try std.testing.expectEqual(@as(usize, 60), Fake.calls);
    var packets: std.ArrayList([]const u8) = .empty;
    defer packets.deinit(a);
    try std.testing.expectEqual(@as(u64, 60 * 960), try walk(got, &packets, a));
    // head and tags, then every audio packet whole and in order
    try std.testing.expectEqual(@as(usize, 2 + 60), packets.items.len);
    for (packets.items[2..], 1..) |p, k| {
        try std.testing.expectEqual(@as(usize, max_packet), p.len);
        for (p) |b| try std.testing.expectEqual(@as(u8, @truncate(k)), b);
    }
    // pages: head, tags, 42 packets (granule 42 * 960), then the last 18
    try std.testing.expectEqual(@as(usize, 4), std.mem.count(u8, got, "OggS"));
    const tags = std.mem.indexOfPos(u8, got, 4, "OggS").?;
    const audio = std.mem.indexOfPos(u8, got, tags + 4, "OggS").?;
    try std.testing.expectEqual(@as(u8, 42 * 6), got[audio + 26]);
    try std.testing.expectEqual(@as(u64, 42 * 960), std.mem.readInt(u64, got[audio + 6 ..][0..8], .little));
}

test "opus pages of small packets keep 50 packets a page" {
    if (comptime @import("builtin").cpu.arch == .aarch64) return error.SkipZigTest; // Zig 0.17: VaList is disabled on aarch64+LLVM
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest; // Zig 0.17 cannot read Win64 C varargs
    const a = std.testing.allocator;
    const pcm = try a.alloc(i16, 60 * 960 - 312);
    defer a.free(pcm);
    @memset(pcm, 0x11);
    Fake.calls = 0;
    Fake.size = 160;
    const got = try enc.oggOpusWith(a, pcm, 48000, Fake.table);
    defer a.free(got);
    var packets: std.ArrayList([]const u8) = .empty;
    defer packets.deinit(a);
    try std.testing.expectEqual(@as(u64, 60 * 960), try walk(got, &packets, a));
    try std.testing.expectEqual(@as(usize, 2 + 60), packets.items.len);
    const tags = std.mem.indexOfPos(u8, got, 4, "OggS").?;
    const audio = std.mem.indexOfPos(u8, got, tags + 4, "OggS").?;
    try std.testing.expectEqual(@as(u8, 50), got[audio + 26]);
    try std.testing.expectEqual(@as(u64, 50 * 960), std.mem.readInt(u64, got[audio + 6 ..][0..8], .little));
}
