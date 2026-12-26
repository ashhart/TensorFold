//! Run Gemma 4 E4B layer 0 grouped-query causal attention through the Hexagon provider.
const std = @import("std");
const fixture_io = @import("fixture_io.zig");

/// The E4B attention geometry: 8 query heads over 2 key and value heads of width 256.
pub const heads = 8;
pub const kv_heads = 2;
pub const width = 256;
pub const cache_keys = 3;
pub const query_words = heads * width;
pub const cache_words = cache_keys * kv_heads * width;

pub const Apply = *const fn (u64, [*]const f32, [*]const f32, [*]const f32, [*]f32, c_int, c_int, c_int, *u64) callconv(.c) c_int;

pub const Fixture = struct {
    query: []const f32,
    key: []const f32,
    value: []const f32,
    output: []f32,
    rows: u8,
    variant: u8,
    repeats: u8,
    path: []const u8,
    cycles: u64 = 0,

    pub fn load(a: std.mem.Allocator, io: std.Io, args: []const [:0]const u8) !Fixture {
        if (args.len != 7) return error.InvalidGqaAttnArguments;
        const rows = try std.fmt.parseInt(u8, args[3], 10);
        const variant = try std.fmt.parseInt(u8, args[4], 10);
        const repeats = try std.fmt.parseInt(u8, args[5], 10);
        if ((rows != 1 and rows != 2) or variant > 1 or repeats < 1 or repeats > 32)
            return error.InvalidGqaAttnArguments;
        return .{
            .query = try fixture_io.readWords(a, io, args[0], @as(usize, rows) * query_words, error.NonfiniteGqaInput),
            .key = try fixture_io.readWords(a, io, args[1], cache_words, error.NonfiniteGqaInput),
            .value = try fixture_io.readWords(a, io, args[2], cache_words, error.NonfiniteGqaInput),
            .output = try a.alloc(f32, @as(usize, rows) * query_words),
            .rows = rows,
            .variant = variant,
            .repeats = repeats,
            .path = args[6],
        };
    }

    pub fn run(f: *Fixture, handle: u64, apply: Apply) !u8 {
        const status = apply(handle, f.query.ptr, f.key.ptr, f.value.ptr, f.output.ptr, f.rows, f.variant, f.repeats, &f.cycles);
        if (status != 0) {
            std.debug.print("Hexagon GQA attention RPC returned 0x{x}\n", .{@as(u32, @bitCast(status))});
            return error.DeviceCallFailed;
        }
        for (f.output) |word| if (!std.math.isFinite(word)) return error.NonfiniteGqaOutput;
        return 0;
    }

    pub fn save(f: *const Fixture, io: std.Io) !void {
        try fixture_io.writeWords(io, f.path, f.output);
        var out = std.Io.File.stdout().writerStreaming(io, &.{});
        try out.interface.print("rows={d} keys={d} heads={d} variant={d} repeats={d} cycles={d}\n", .{
            f.rows, cache_keys, heads, f.variant, f.repeats, f.cycles,
        });
    }
};
