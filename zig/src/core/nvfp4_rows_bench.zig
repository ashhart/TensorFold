//! Time warm NVFP4 row gathers. Args: row width, rows per gather, calls.
const std = @import("std");
const Table = @import("nvfp4_rows.zig").Table;
const Tensor = @import("safetensors.zig").Tensor;

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 4) return error.ExpectedWidthBatchCalls;
    const width = try std.fmt.parseInt(usize, args[1], 10);
    const batch = try std.fmt.parseInt(usize, args[2], 10);
    const calls = try std.fmt.parseInt(usize, args[3], 10);
    const rows = 4096;
    if (width == 0 or width % 16 != 0 or batch == 0 or rows % batch != 0 or calls == 0) return error.BadShape;

    var prng = std.Random.DefaultPrng.init(0xb21c);
    const codes = try a.alloc(u8, rows * (width / 2));
    const scales = try a.alloc(u8, rows * (width / 16));
    prng.random().bytes(codes);
    for (scales) |*s| s.* = prng.random().intRangeAtMost(u8, 1, 126);
    const weight: Tensor = .{ .dtype = .u8, .rank = 2, .shape = .{ rows, width / 2, 1, 1, 1 }, .bytes = codes };
    const factors: Tensor = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ rows, width / 16, 1, 1, 1 }, .bytes = scales };
    const table = try Table.init(weight, factors, 0.002375);
    var ids: [rows]usize = undefined;
    for (&ids, 0..) |*id, i| id.* = i;
    prng.random().shuffle(usize, &ids);
    const out = try a.alloc(u16, batch * width);

    var hash = std.hash.Wyhash.init(0);
    for (0..rows / batch) |i| {
        try table.gather(ids[i * batch ..][0..batch], out);
        hash.update(std.mem.sliceAsBytes(out));
    }
    const start = std.Io.Clock.awake.now(init.io);
    for (0..calls) |i| {
        const at = i % (rows / batch) * batch;
        try table.gather(ids[at..][0..batch], out);
        std.mem.doNotOptimizeAway(out);
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(init.io)).nanoseconds;
    std.debug.print("{d} {x:0>16}\n", .{ ns, hash.final() });
}
