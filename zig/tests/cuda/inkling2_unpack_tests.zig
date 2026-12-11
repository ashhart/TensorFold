//! modelopt_check.cu: the shipped NVFP4 decode() equals main's arithmetic over every code word, scale byte and outer.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");

/// The committed outers (#5572): subnormal edges, powers of two and the ordinary range up to overflow.
const outers = [_]f32{ 0x1p-126, 0x1p-125, 0x1p-64, 0x1p-8, 0.5, 1, 1.5, 3, 0x1p8, 0x1p64, 0x1p126 };
const arm_names = [_][]const u8{ "shipped decode()", "factored scales (control)", "pre-multiplied s0 x outer (control)", "flush-to-zero unpack (control)" };
/// tf_ink2_unpack_edges's words in order: -0 | +0, 6 x 448, two BF16 ties, then 2^-127 and 2^-133 with their negatives.
const edges = [_]u32{ 0x8000, 0x4528, 0x3F80, 0x3F82, 0x0040, 0x8040, 0x0001, 0x8001 };

/// `extra`: an optional raw little-endian f32 file of further outers, such as every bf(amax)/bf(den) of a checkpoint.
pub fn run(gpu: check.Gpu, extra: ?[]const u8) !void {
    var all: std.ArrayList(f32) = .empty;
    defer all.deinit(gpu.gpa);
    try all.appendSlice(gpu.gpa, &outers);
    if (extra) |path| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(gpu.io, path, gpu.gpa, .limited(1 << 24));
        defer gpu.gpa.free(bytes);
        try check.expect(bytes.len % 4 == 0 and bytes.len > 0, "inkling2 unpack: {s} is not a list of f32 outers", .{path});
        for (0..bytes.len / 4) |i| try all.append(gpu.gpa, @bitCast(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little)));
    }
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.inkling2_modelopt_check);
    defer mod.unload();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var d_outers = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(all.items));
    defer d_outers.free();
    const grid: cuda.launch.Dim3 = .{ .x = 256, .y = std.math.cast(u16, all.items.len) orelse return error.TooManyOuters, .z = 1 };
    const words: u64 = 65536 * @as(u64, grid.x) * grid.y;
    var bad: [4]u64 = undefined;
    for (0..4) |arm| {
        const zero = [2]u64{ 0, 0 };
        var counts = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.asBytes(&zero));
        defer counts.free();
        var args: cuda.Args = .{};
        args.add(d_outers.ptr);
        args.add(@as(i32, @intCast(arm)));
        args.add(counts.ptr);
        try cuda.launch.launch(try mod.function("tf_ink2_unpack_check"), .{ .grid = grid, .block = .{ .x = 256 } }, s, &args);
        try s.synchronize();
        var got: [2]u64 = undefined;
        try counts.download(0, std.mem.asBytes(&got));
        try check.expect(got[1] == 4 * words, "inkling2 unpack: {s} compared {d} pairs, expected {d}", .{ arm_names[arm], got[1], 4 * words });
        bad[arm] = got[0];
        std.debug.print("INFO inkling2 unpack {s}: {d} of {d} BF16 pairs differ from main ({d:.2}%)\n", .{ arm_names[arm], got[0], got[1], 100 * @as(f64, @floatFromInt(got[0])) / @as(f64, @floatFromInt(got[1])) });
    }
    try check.expect(bad[0] == 0, "inkling2 unpack: the shipped decode() differs from main on {d} pairs", .{bad[0]});
    for (1..4) |arm| try check.expect(bad[arm] > 0, "inkling2 unpack: control {s} went unnoticed", .{arm_names[arm]});
    var d_edges = try cuda.DeviceBuffer.alloc(gpu.d, edges.len * 4);
    defer d_edges.free();
    var eargs: cuda.Args = .{};
    eargs.add(d_edges.ptr);
    try cuda.launch.launch(try mod.function("tf_ink2_unpack_edges"), .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 1 } }, s, &eargs);
    try s.synchronize();
    var got_edges: [edges.len]u32 = undefined;
    try d_edges.download(0, std.mem.sliceAsBytes(&got_edges));
    for (edges, got_edges, 0..) |want, got, i| try check.expect(got == want, "inkling2 unpack: edge {d} decodes to {x:0>8}, expected {x:0>8}", .{ i, got, want });
    check.pass("inkling2 unpack: shipped decode() equals main on all {d} pairs ({d} outers x 256 scale bytes x 65,536 words x 4), {d} edges literal; controls differ on {d}, {d} and {d} pairs", .{ 4 * words, all.items.len, edges.len, bad[1], bad[2], bad[3] });
}
