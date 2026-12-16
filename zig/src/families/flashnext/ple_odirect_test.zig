const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const platform = @import("sys");
const ple_fp8 = @import("cuda_ple_fp8.zig");
const ple_reader = @import("cuda_ple_reader.zig");
const od = @import("ple_odirect.zig");

test "TF_THOR_PLE_ODIRECT policy: default ON when TABLE_WARM=0, OFF when TABLE_WARM=1, explicit override wins" {
    try std.testing.expect(od.wanted(null, false));
    try std.testing.expect(!od.wanted(null, true));
    try std.testing.expect(!od.wanted("0", false));
    try std.testing.expect(!od.wanted("false", false));
    try std.testing.expect(od.wanted("1", true));
    try std.testing.expect(od.wanted("true", false));
    try std.testing.expectEqual(od.default_cache_mb, od.cacheMbFrom(null));
    try std.testing.expectEqual(@as(usize, 0), od.cacheMbFrom("0"));
    try std.testing.expectEqual(@as(usize, 128), od.cacheMbFrom("128"));
    try std.testing.expectEqual(@as(usize, 512), od.cacheMbFrom("9999"));
}

test "DirectAio alignment math: aligned, unaligned, and 4 KiB boundary straddling spans" {
    const a0 = od.DirectAio.alignSpan(0, 128);
    try std.testing.expectEqual(@as(u64, 0), a0.aligned_off);
    try std.testing.expectEqual(@as(u32, 4096), a0.aligned_len);
    const a1 = od.DirectAio.alignSpan(4032, 128);
    try std.testing.expectEqual(@as(u64, 0), a1.aligned_off);
    try std.testing.expectEqual(@as(u32, 8192), a1.aligned_len);
    const a2 = od.DirectAio.alignSpan(4096, 128);
    try std.testing.expectEqual(@as(u64, 4096), a2.aligned_off);
    try std.testing.expectEqual(@as(u32, 4096), a2.aligned_len);
}

test "DirectAio FP8 live gather + bounded row cache match buffered pread bit-for-bit or fall back cleanly" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    const t = std.testing;
    const width: usize = 128;
    const rows: usize = 128;
    const header_off: usize = 73;
    const scale: f32 = 0.25;
    var lut = try ple_fp8.Lut.init(scale);
    var raw: [header_off + rows * width]u8 = undefined;
    for (&raw, 0..) |*b, i| b.* = @intCast((i * 37 + 13) % 251);
    const codes = raw[header_off..];
    const tmp_path = "/tmp/tf_ple_odirect_test.bin";
    {
        const f = try std.Io.Dir.cwd().createFile(t.io, tmp_path, .{});
        defer f.close(t.io);
        try f.writeStreamingAll(t.io, &raw);
    }
    defer std.Io.Dir.cwd().deleteFile(t.io, tmp_path) catch {};
    const file = try std.Io.Dir.cwd().openFile(t.io, tmp_path, .{});
    defer file.close(t.io);
    const weight: core.safetensors.Tensor = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ rows, width, 1, 1, 1 }, .bytes = codes };
    const table = try ple_fp8.Table.init(weight, &lut);
    const reader: ple_reader.Reader = .{ .file = file, .io = t.io, .codes_at = header_off, .scales_at = 0, .table = .{ .fp8 = table } };

    const MockFile = struct { file: struct { path: []const u8, file: std.Io.File } };
    const MockNgram = struct {
        gpa: std.mem.Allocator,
        format: enum { mlx, nvfp4, fp8 } = .fp8,
        read_mode: ple_reader.Mode = .pread,
        files: struct { items: []MockFile },
        readers: [1]ple_reader.Reader,
        hash: struct {
            shards: usize = 1,
            dh: usize = width,
            pub fn locate(_: @This(), row: i64) !struct { shard: usize, local: usize } {
                return .{ .shard = 0, .local = @intCast(row) };
            }
        } = .{},
    };
    var mf = [_]MockFile{.{ .file = .{ .path = tmp_path, .file = file } }};
    var mg: MockNgram = .{ .gpa = t.allocator, .files = .{ .items = &mf }, .readers = .{reader} };

    const prev = if (std.c.getenv(od.env)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer {
        if (prev) |v| {
            _ = platform.env.setenv(od.env, v, 1);
            t.allocator.free(v);
        } else _ = platform.env.unsetenv(od.env);
    }
    _ = platform.env.setenv(od.env, "1", 1);

    const aio = od.DirectAio.init(t.allocator, &mg) orelse return;
    defer aio.destroy();

    const ids = [_]i64{ 0, 1, 31, 32, 33, 63, 64, 95, 126, 127 };
    const heads = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var got: [ids.len * width]u16 = @splat(0xbeef);
    try aio.gather(&mg, &ids, &heads, &got);
    var want: [width]u16 = undefined;
    for (ids, 0..) |id, k| {
        try reader.read(t.allocator, @intCast(id), &want);
        try t.expectEqualSlices(u16, &want, got[k * width ..][0..width]);
    }
    try t.expect(aio.batches.load(.monotonic) >= 1);
    try t.expect(aio.pages_deduped.load(.monotonic) >= 1);
    const prev_batches = aio.batches.load(.monotonic);
    // Second identical gather hits bounded in-process row cache (zero extra NVMe AIO batches!)
    @memset(&got, 0xdead);
    try aio.gather(&mg, &ids, &heads, &got);
    for (ids, 0..) |id, k| {
        try reader.read(t.allocator, @intCast(id), &want);
        try t.expectEqualSlices(u16, &want, got[k * width ..][0..width]);
    }
    if (aio.cache_tags.len > 0) {
        try t.expectEqual(prev_batches, aio.batches.load(.monotonic));
        try t.expectEqual(@as(u64, ids.len), aio.cache_hits.load(.monotonic));
    }
}
