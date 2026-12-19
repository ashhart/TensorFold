//! Default path: with TF_QWEN4_FRAMES unset no State call, copy or byte differs from main's record.
const std = @import("std");
const cfg = @import("config.zig");
const a = std.testing.allocator;
const Sha = std.crypto.hash.sha2.Sha256;
/// Main 091805ab46's record of the sequence below: every queued call with its offsets and sizes, then each final byte.
const main_record = "1f6c4a1b05c61600e508508ffa259a876ff61333b406627f1238101681b23a01";
pub const Recorder = struct {
    pub const Buffer = []align(16) u8;
    sha: Sha = .init(.{}),
    fail_copy: bool = false,
    fn note(b: *Recorder, values: []const u64) void {
        for (values) |v| b.sha.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, v)));
    }
    pub fn allocationBytes(n: usize) !u64 {
        return n;
    }
    pub fn allocate(b: *Recorder, n: usize) !Buffer {
        b.note(&.{ 1, n });
        const out = try a.alignedAlloc(u8, .@"16", n);
        @memset(out, 0xcc);
        return out;
    }
    pub fn release(b: *Recorder, buffer: Buffer) void {
        b.note(&.{ 2, buffer.len });
        a.free(buffer);
    }
    pub fn zero(b: *Recorder, buffer: Buffer, offset: usize, n: usize) !void {
        b.note(&.{ 3, offset, n });
        @memset(buffer[offset..][0..n], 0);
    }
    pub fn copy(b: *Recorder, to: Buffer, to_offset: usize, from: Buffer, from_offset: usize, n: usize) !void {
        b.note(&.{ 4, to_offset, from_offset, n, @intFromBool(b.fail_copy) });
        if (b.fail_copy) return error.PlantedCopy;
        @memcpy(to[to_offset..][0..n], from[from_offset..][0..n]);
    }
    pub fn write(b: *Recorder, buffer: Buffer, offset: usize, bytes: []const u8) !void {
        b.note(&.{ 8, offset, bytes.len });
        @memcpy(buffer[offset..][0..bytes.len], bytes);
    }
    pub fn drain(b: *Recorder) !void {
        b.note(&.{5});
    }
};
const State = @import("state.zig").State(Recorder);
/// Each row's whole frame gets a value that depends on its row and the run, as a forward's writes would.
fn fill(s: *State, run: u8, tokens: []const u32) !void {
    for (0..s.rows) |r| {
        const v = try s.row(r, .{ .bytes = s.layout.state_bytes });
        for (v.buffer[v.offset..][0..v.len], 0..) |*byte, i| byte.* = @truncate(i *% 31 +% r *% 7 +% run);
    }
    const span = try s.rowSpan(.{ .bytes = s.layout.state_bytes });
    s.backend.note(&.{ 6, span.offset, span.len });
    for (0..s.layers()) |layer| try s.captured(layer);
    try s.advanced(tokens);
}
/// The served engine's calls: full-row runs with every keep, last-only runs past the window, abort, a failed copy.
pub fn sequence(s: *State, b: *Recorder) !void {
    try s.reset();
    var run: u8 = 1;
    for (0..5) |k| {
        try s.begin(4);
        try fill(s, run, &.{ 1, 2, 3, 4 });
        try s.keep(k);
        run += 1;
        b.note(&.{ 7, s.pos });
    }
    for ([_]usize{ 0, 3, 0, 6 }, [_]usize{ 3, 3, 6, 6 }) |k, n| {
        try s.beginMode(n, true);
        try fill(s, run, (&[_]u32{ 5, 6, 7, 8, 9, 10 })[0..n]);
        try s.keep(k);
        run += 1;
        b.note(&.{ 7, s.pos });
    }
    try s.begin(2);
    try fill(s, run, &.{ 8, 9 });
    try s.abort();
    try s.begin(1);
    try fill(s, run + 1, &.{3});
    b.fail_copy = true;
    try std.testing.expectError(error.PlantedCopy, s.keep(1));
    b.fail_copy = false;
    try s.abort();
    b.note(&.{ 7, s.pos });
    b.sha.update(s.buffer);
    b.sha.update(std.mem.sliceAsBytes(s.history()));
}
test "Qwen4 frames: unset replay keeps main's calls and bytes" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var b: Recorder = .{};
    var s = try State.open(a, &b, &c, 32, 4, std.math.maxInt(u64));
    try sequence(&s, &b);
    try s.close();
    var digest: [32]u8 = undefined;
    b.sha.final(&digest);
    const hex = std.fmt.bytesToHex(digest, .lower);
    std.debug.print("default backend calls and bytes record={s}\n", .{hex});
    try std.testing.expectEqualStrings(main_record, &hex);
}
