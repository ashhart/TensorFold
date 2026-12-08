//! Run a layer 0 Gemma 4 E4B RMS fixture on the Hexagon contract provider.
const std = @import("std");

const width = 2560;
const epsilon: f32 = 1e-6;
pub const Apply = *const fn (u64, [*]const f32, [*]const f32, [*]f32, c_int, c_int, f32, c_int, c_int, *u64) callconv(.c) c_int;

pub const Fixture = struct {
    input: []const f32,
    weight: []const f32,
    output: []f32,
    path: []const u8,
    rows: c_int,
    variant: c_int,
    repeats: c_int,
    cycles: u64 = 0,

    pub fn load(arena: std.mem.Allocator, io: std.Io, args: []const [:0]const u8) !Fixture {
        if (args.len != 6) return error.InvalidRmsArguments;
        const rows = try std.fmt.parseInt(u8, args[2], 10);
        const variant = try std.fmt.parseInt(u8, args[3], 10);
        const repeats = try std.fmt.parseInt(u16, args[4], 10);
        if (rows < 1 or rows > 2 or variant > 1 or repeats < 1 or repeats > 2000) return error.InvalidRmsArguments;
        const n = @as(usize, rows) * width;
        return .{
            .input = try readWords(arena, io, args[0], n),
            .weight = try readWords(arena, io, args[1], width),
            .output = try arena.alloc(f32, n),
            .path = args[5],
            .rows = rows,
            .variant = variant,
            .repeats = repeats,
        };
    }

    pub fn run(f: *Fixture, handle: u64, apply: Apply) !u8 {
        const status = apply(handle, f.input.ptr, f.weight.ptr, f.output.ptr, f.rows, width, epsilon, f.variant, f.repeats, &f.cycles);
        if (status != 0) {
            std.debug.print("Hexagon RMS RPC returned 0x{x}\n", .{@as(u32, @bitCast(status))});
            return error.DeviceCallFailed;
        }
        return 0;
    }

    pub fn save(f: *const Fixture, io: std.Io) !void {
        var file = try std.Io.Dir.cwd().createFileAtomic(io, f.path, .{ .replace = true });
        defer file.deinit(io);
        for (f.output) |*v| v.* = @bitCast(std.mem.nativeToLittle(u32, @bitCast(v.*)));
        try file.file.writePositionalAll(io, std.mem.sliceAsBytes(f.output), 0);
        try file.replace(io);
        var out = std.Io.File.stdout().writerStreaming(io, &.{});
        try out.interface.print("rows={d} width={d} variant={d} repeats={d} cycles={d}\n", .{ f.rows, width, f.variant, f.repeats, f.cycles });
    }
};

fn readWords(arena: std.mem.Allocator, io: std.Io, path: []const u8, n: usize) ![]const f32 {
    const buf = try arena.alloc(u8, n * 4 + 1);
    defer arena.free(buf);
    const raw = try std.Io.Dir.cwd().readFile(io, path, buf);
    if (raw.len != n * 4) return error.InvalidFixtureLength;
    const words = try arena.alloc(f32, n);
    for (words, 0..) |*v, i| {
        v.* = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        if (!std.math.isFinite(v.*)) return error.NonfiniteRmsInput;
    }
    return words;
}

test "RMS fixture accepts an exact binary32 row and rejects short, long and nonfinite input" {
    const io = std.testing.io;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "row", .data = &.{ 0, 0, 0x80, 0x3f } });
    const path = try tmp.dir.realPathFileAlloc(io, "row", a);
    defer a.free(path);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const one = try readWords(arena.allocator(), io, path, 1);
    try std.testing.expectEqualSlices(f32, &.{1.0}, one);
    try std.testing.expectError(error.InvalidFixtureLength, readWords(arena.allocator(), io, path, 2));
    try tmp.dir.writeFile(io, .{ .sub_path = "row", .data = &.{ 0, 0, 0x80, 0x3f, 0 } });
    try std.testing.expectError(error.InvalidFixtureLength, readWords(arena.allocator(), io, path, 1));
    try tmp.dir.writeFile(io, .{ .sub_path = "row", .data = &.{ 0, 0, 0xc0, 0x7f } });
    try std.testing.expectError(error.NonfiniteRmsInput, readWords(arena.allocator(), io, path, 1));
}
