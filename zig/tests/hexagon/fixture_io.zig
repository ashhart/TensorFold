const std = @import("std");

pub fn readBytes(io: std.Io, path: []const u8, buf: []u8) ![]const u8 {
    const data = try std.Io.Dir.cwd().readFile(io, path, buf);
    if (data.len + 1 != buf.len) return error.InvalidFixtureLength;
    return data;
}

pub fn readWords(a: std.mem.Allocator, io: std.Io, path: []const u8, count: usize, nonfinite: anyerror) ![]const f32 {
    const buf = try a.alloc(u8, count * 4 + 1);
    defer a.free(buf);
    const raw = try readBytes(io, path, buf);
    const words = try a.alloc(f32, count);
    errdefer a.free(words);
    for (words, 0..) |*word, i| {
        word.* = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        if (!std.math.isFinite(word.*)) return nonfinite;
    }
    return words;
}

pub fn writeWords(io: std.Io, path: []const u8, words: []f32) !void {
    var file = try std.Io.Dir.cwd().createFileAtomic(io, path, .{ .replace = true });
    defer file.deinit(io);
    for (words) |*word| word.* = @bitCast(std.mem.nativeToLittle(u32, @bitCast(word.*)));
    try file.file.writePositionalAll(io, std.mem.sliceAsBytes(words), 0);
    try file.replace(io);
}
