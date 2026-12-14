//! Run Gemma 4 E4B layer 0 Q4_0 projection fixtures on the Hexagon provider.
const std = @import("std");
const fixture_io = @import("fixture_io.zig");

const width = 2560;
const block_bytes = 18;
pub const Apply = *const fn (u64, [*]const f32, [*]const u8, [*]f32, c_int, c_int, c_int, *u64) callconv(.c) c_int;

pub const Mode = enum(usize) {
    query = 2048,
    key_value = 512,

    pub fn parse(flag: []const u8) ?Mode {
        if (std.mem.eql(u8, flag, "--qproj")) return .query;
        if (std.mem.eql(u8, flag, "--kvproj")) return .key_value;
        return null;
    }

    pub fn lookup(mode: Mode, lib: *std.DynLib) !Apply {
        return switch (mode) {
            .query => lib.lookup(Apply, "tf_qproj_contract_run") orelse error.MissingQprojRun,
            .key_value => lib.lookup(Apply, "tf_kvproj_contract_run") orelse error.MissingKvprojRun,
        };
    }
};

pub const Fixture = struct {
    input: []const f32,
    weight: []const u8,
    output: []f32,
    path: []const u8,
    rows: c_int,
    columns: usize,
    variant: c_int,
    repeats: c_int,
    cycles: u64 = 0,

    pub fn load(arena: std.mem.Allocator, io: std.Io, mode: Mode, args: []const [:0]const u8) !Fixture {
        if (args.len != 6) return error.InvalidQprojArguments;
        const rows = try std.fmt.parseInt(u8, args[2], 10);
        const variant = try std.fmt.parseInt(u8, args[3], 10);
        const repeats = try std.fmt.parseInt(u8, args[4], 10);
        if (rows < 1 or rows > 2 or variant > 1 or repeats < 1 or repeats > 32) return error.InvalidQprojArguments;
        const input = try fixture_io.readWords(arena, io, args[0], @as(usize, rows) * width, error.NonfiniteQprojInput);
        const columns = @backingInt(mode);
        const weight_bytes = columns * (width / 32) * block_bytes;
        const weight = try fixture_io.readBytes(io, args[1], try arena.alloc(u8, weight_bytes + 1));
        try checkScales(weight);
        return .{
            .input = input,
            .weight = weight,
            .output = try arena.alloc(f32, @as(usize, rows) * columns),
            .path = args[5],
            .rows = rows,
            .columns = columns,
            .variant = variant,
            .repeats = repeats,
        };
    }

    pub fn run(f: *Fixture, handle: u64, apply: Apply) !u8 {
        const status = apply(handle, f.input.ptr, f.weight.ptr, f.output.ptr, f.rows, f.variant, f.repeats, &f.cycles);
        if (status != 0) {
            std.debug.print("Hexagon projection RPC returned 0x{x}\n", .{@as(u32, @bitCast(status))});
            return error.DeviceCallFailed;
        }
        for (f.output) |word| if (!std.math.isFinite(word)) return error.NonfiniteQprojOutput;
        return 0;
    }

    pub fn save(f: *const Fixture, io: std.Io) !void {
        try fixture_io.writeWords(io, f.path, f.output);
        var out = std.Io.File.stdout().writerStreaming(io, &.{});
        try out.interface.print("rows={d} width={d} columns={d} variant={d} repeats={d} cycles={d}\n", .{
            f.rows, width, f.columns, f.variant, f.repeats, f.cycles,
        });
    }
};

fn checkScales(weight: []const u8) !void {
    for (0..weight.len / block_bytes) |block| {
        const bits = std.mem.readInt(u16, weight[block * block_bytes ..][0..2], .little);
        if (bits & 0x7c00 == 0x7c00) return error.NonfiniteQprojScale;
    }
}

test "query projection fixture rejects a nonfinite scale in the second Q4_0 block" {
    var weight: [2 * block_bytes]u8 = @splat(0);
    weight[1] = 0x80;
    weight[block_bytes] = 1;
    try checkScales(&weight);
    weight[block_bytes + 1] = 0xfc;
    try std.testing.expectError(error.NonfiniteQprojScale, checkScales(&weight));
}
