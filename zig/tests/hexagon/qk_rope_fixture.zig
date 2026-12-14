//! Apply layer 0 Gemma 4 E4B query or key normalization and rotation to projected rows.
const std = @import("std");
const rope_freq = @import("core").rope_freq;
const fixture_io = @import("fixture_io.zig");

const width = 256;
const max_positions = 131072;

pub const Apply = *const fn (u64, [*]const f32, [*]const f32, [*]const f32, [*]f32, c_int, c_int, c_int, c_int, *u64) callconv(.c) c_int;

const Geometry = struct {
    heads: u8,
    first: u32,
    rows: u8,
    variant: u8,
    repeats: u8,

    fn parse(args: []const [:0]const u8) !Geometry {
        const g: Geometry = .{
            .heads = try std.fmt.parseInt(u8, args[0], 10),
            .first = try std.fmt.parseInt(u32, args[1], 10),
            .rows = try std.fmt.parseInt(u8, args[2], 10),
            .variant = try std.fmt.parseInt(u8, args[3], 10),
            .repeats = try std.fmt.parseInt(u8, args[4], 10),
        };
        if ((g.heads != 2 and g.heads != 8) or g.rows == 0 or g.rows > 2 or
            g.first > max_positions - @as(u32, g.rows) or g.variant > 1 or g.repeats == 0 or g.repeats > 32)
            return error.InvalidQkRopeArguments;
        return g;
    }

    fn trigonometry(g: Geometry, table: []f32) void {
        var inv: [width / 2]f32 = undefined;
        rope_freq.inverseFrequencies(10000, width, &inv);
        for (0..g.rows) |i| {
            const position: f32 = @floatFromInt(g.first + i);
            const row = table[i * width ..][0..width];
            for (inv, row[0 .. width / 2], row[width / 2 ..]) |frequency, *c, *s| {
                const angle = position * frequency;
                c.* = @cos(angle);
                s.* = @sin(angle);
            }
        }
    }
};

pub const Fixture = struct {
    geometry: Geometry,
    input: []const f32,
    weight: []const f32,
    trig: []const f32,
    output: []f32,
    path: []const u8,
    cycles: u64 = 0,

    pub fn load(a: std.mem.Allocator, io: std.Io, args: []const [:0]const u8) !Fixture {
        if (args.len != 8) return error.InvalidQkRopeArguments;
        const g = try Geometry.parse(args[2..7]);
        const count = @as(usize, g.rows) * g.heads * width;
        const input = try fixture_io.readWords(a, io, args[0], count, error.NonfiniteQkRopeInput);
        const weight = try fixture_io.readWords(a, io, args[1], width, error.NonfiniteQkRopeInput);
        const trig = try a.alloc(f32, @as(usize, g.rows) * width);
        g.trigonometry(trig);
        return .{
            .geometry = g,
            .input = input,
            .weight = weight,
            .trig = trig,
            .output = try a.alloc(f32, count),
            .path = args[7],
        };
    }

    pub fn run(f: *Fixture, handle: u64, apply: Apply) !u8 {
        const g = f.geometry;
        const status = apply(handle, f.input.ptr, f.weight.ptr, f.trig.ptr, f.output.ptr, g.rows, g.heads, g.variant, g.repeats, &f.cycles);
        if (status != 0) {
            std.debug.print("Hexagon Q/K RoPE RPC returned 0x{x}\n", .{@as(u32, @bitCast(status))});
            return error.DeviceCallFailed;
        }
        for (f.output) |word| if (!std.math.isFinite(word)) return error.NonfiniteQkRopeOutput;
        return 0;
    }

    pub fn save(f: *const Fixture, io: std.Io) !void {
        try fixture_io.writeWords(io, f.path, f.output);
        const g = f.geometry;
        var out = std.Io.File.stdout().writerStreaming(io, &.{});
        try out.interface.print("rows={d} heads={d} first={d} variant={d} repeats={d} cycles={d}\n", .{
            g.rows, g.heads, g.first, g.variant, g.repeats, f.cycles,
        });
    }
};

test "Q/K RoPE uses distinct positions within prefill and admits the forced decode position" {
    const prefill = try Geometry.parse(&.{ "8", "0", "2", "0", "1" });
    const decode = try Geometry.parse(&.{ "2", "2", "1", "1", "32" });
    var p: [2 * width]f32 = undefined;
    var d: [width]f32 = undefined;
    prefill.trigonometry(&p);
    decode.trigonometry(&d);
    for (p[0 .. width / 2]) |c| try std.testing.expectEqual(@as(f32, 1), c);
    for (p[width / 2 .. width]) |s| try std.testing.expectEqual(@as(f32, 0), s);
    try std.testing.expectEqual(@as(f32, @cos(1.0)), p[width]);
    try std.testing.expectEqual(@as(f32, @sin(1.0)), p[width + width / 2]);
    try std.testing.expectEqual(@as(f32, @cos(2.0)), d[0]);
    try std.testing.expectEqual(@as(f32, @sin(2.0)), d[width / 2]);
    try std.testing.expectError(error.InvalidQkRopeArguments, Geometry.parse(&.{ "4", "0", "1", "0", "1" }));
    try std.testing.expectError(error.InvalidQkRopeArguments, Geometry.parse(&.{ "2", "131071", "2", "0", "1" }));
    try std.testing.expectError(error.InvalidQkRopeArguments, Geometry.parse(&.{ "2", "0", "0", "0", "1" }));
    try std.testing.expectError(error.InvalidQkRopeArguments, Geometry.parse(&.{ "2", "0", "1", "2", "1" }));
    try std.testing.expectError(error.InvalidQkRopeArguments, Geometry.parse(&.{ "2", "0", "1", "1", "33" }));
}
