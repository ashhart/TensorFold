//! Run the Gemma 4 E4B layer 0 SwiGLU feed-forward through the Hexagon provider.
const std = @import("std");
const fixture_io = @import("fixture_io.zig");

/// The E4B intermediate width: gate and up each hold 10,240 FP32 words and the output matches them.
pub const width = 10240;

pub const Apply = *const fn (u64, [*]const f32, [*]const f32, [*]f32, c_int, c_int, *u64) callconv(.c) c_int;

pub const Fixture = struct {
    gate: []const f32,
    up: []const f32,
    output: []f32,
    variant: u8,
    repeats: u8,
    path: []const u8,
    cycles: u64 = 0,

    pub fn load(a: std.mem.Allocator, io: std.Io, args: []const [:0]const u8) !Fixture {
        if (args.len != 5) return error.InvalidSwigluArguments;
        const variant = try std.fmt.parseInt(u8, args[2], 10);
        const repeats = try std.fmt.parseInt(u8, args[3], 10);
        if (variant > 1 or repeats < 1 or repeats > 32) return error.InvalidSwigluArguments;
        return .{
            .gate = try fixture_io.readWords(a, io, args[0], width, error.NonfiniteSwigluInput),
            .up = try fixture_io.readWords(a, io, args[1], width, error.NonfiniteSwigluInput),
            .output = try a.alloc(f32, width),
            .variant = variant,
            .repeats = repeats,
            .path = args[4],
        };
    }

    pub fn run(f: *Fixture, handle: u64, apply: Apply) !u8 {
        const status = apply(handle, f.gate.ptr, f.up.ptr, f.output.ptr, f.variant, f.repeats, &f.cycles);
        if (status != 0) {
            std.debug.print("Hexagon SwiGLU RPC returned 0x{x}\n", .{@as(u32, @bitCast(status))});
            return error.DeviceCallFailed;
        }
        for (f.output) |word| if (!std.math.isFinite(word)) return error.NonfiniteSwigluOutput;
        return 0;
    }

    pub fn save(f: *const Fixture, io: std.Io) !void {
        try fixture_io.writeWords(io, f.path, f.output);
        var out = std.Io.File.stdout().writerStreaming(io, &.{});
        try out.interface.print("width={d} variant={d} repeats={d} cycles={d}\n", .{
            width, f.variant, f.repeats, f.cycles,
        });
    }
};
