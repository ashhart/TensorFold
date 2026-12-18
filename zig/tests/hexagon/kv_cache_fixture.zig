//! Exercise Gemma 4 E4B layer 0 prefill and forced decode cache writes.
const std = @import("std");
const fixture_io = @import("fixture_io.zig");

const row_words = 2 * 256;
const prefill_rows = 2;
const total_rows = 3;
const input_words = row_words * total_rows;
const output_words = 2 * row_words * (prefill_rows + total_rows) + input_words;

pub const Apply = *const fn (u64, [*]const f32, [*]const f32, [*]f32, c_int, *u64) callconv(.c) c_int;

pub const Fixture = struct {
    keys: []const f32,
    values: []const f32,
    output: []f32,
    variant: u8,
    path: []const u8,
    cycles: u64 = 0,

    pub fn load(a: std.mem.Allocator, io: std.Io, args: []const [:0]const u8) !Fixture {
        if (args.len != 4) return error.InvalidKvCacheArguments;
        const variant = try std.fmt.parseInt(u8, args[2], 10);
        if (variant > 1) return error.InvalidKvCacheArguments;
        return .{
            .keys = try fixture_io.readWords(a, io, args[0], input_words, error.NonfiniteKvCacheInput),
            .values = try fixture_io.readWords(a, io, args[1], input_words, error.NonfiniteKvCacheInput),
            .output = try a.alloc(f32, output_words),
            .variant = variant,
            .path = args[3],
        };
    }

    pub fn run(f: *Fixture, handle: u64, apply: Apply) !u8 {
        const status = apply(handle, f.keys.ptr, f.values.ptr, f.output.ptr, f.variant, &f.cycles);
        if (status != 0) {
            std.debug.print("Hexagon KV cache RPC returned 0x{x}\n", .{@as(u32, @bitCast(status))});
            return error.DeviceCallFailed;
        }
        for (f.output) |word| if (!std.math.isFinite(word)) return error.NonfiniteKvCacheOutput;
        return 0;
    }

    pub fn save(f: *const Fixture, io: std.Io) !void {
        try fixture_io.writeWords(io, f.path, f.output);
        var out = std.Io.File.stdout().writerStreaming(io, &.{});
        try out.interface.print("prefill={d} decode=1 variant={d} cycles={d}\n", .{ prefill_rows, f.variant, f.cycles });
    }
};
