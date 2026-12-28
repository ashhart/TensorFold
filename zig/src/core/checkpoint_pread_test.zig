//! Lazy prefix opens, header-only spans and offset-sorted parallel positional reads over named shards.
const std = @import("std");
const t = std.testing;
const Io = std.Io;
const Checkpoint = @import("checkpoint.zig").Checkpoint;
const ReadJob = @import("checkpoint_pread.zig").ReadJob;
const st = @import("safetensors.zig");

const Item = struct { name: []const u8, dtype: []const u8, shape: []const u8, bytes: []const u8 };

fn image(a: std.mem.Allocator, entries: []const Item) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    try header.append(a, '{');
    var begin: usize = 0;
    for (entries, 0..) |e, i| {
        if (i > 0) try header.append(a, ',');
        try header.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{ e.name, e.dtype, e.shape, begin, begin + e.bytes.len });
        begin += e.bytes.len;
    }
    try header.append(a, '}');
    const out = try a.alloc(u8, 8 + header.items.len + begin);
    std.mem.writeInt(u64, out[0..8], header.items.len, .little);
    @memcpy(out[8..][0..header.items.len], header.items);
    var at = 8 + header.items.len;
    for (entries) |e| {
        @memcpy(out[at..][0..e.bytes.len], e.bytes);
        at += e.bytes.len;
    }
    return out;
}

fn writeIndex(io: Io, tmp: *std.testing.TmpDir, text: []const u8) !void {
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = text });
}

test "checkpoint pread: lazy prefix open indexes only matching names and reads spans without mapping pages" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const a0 = [8]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const a1 = [8]u8{ 9, 10, 11, 12, 13, 14, 15, 16 };
    const b0 = [8]u8{ 21, 22, 23, 24, 25, 26, 27, 28 };
    const shard0 = try image(a, &.{
        .{ .name = "language_model.w", .dtype = "U8", .shape = "8", .bytes = &a0 },
        .{ .name = "vision.x", .dtype = "U8", .shape = "8", .bytes = &a1 },
    });
    defer a.free(shard0);
    const shard1 = try image(a, &.{
        .{ .name = "language_model.b", .dtype = "U8", .shape = "8", .bytes = &b0 },
    });
    defer a.free(shard1);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00002.safetensors", .data = shard0 });
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00002-of-00002.safetensors", .data = shard1 });
    try writeIndex(io, &tmp,
        \\{"weight_map":{"language_model.w":"model-00001-of-00002.safetensors","vision.x":"model-00001-of-00002.safetensors",
        \\"language_model.b":"model-00002-of-00002.safetensors"}}
    );
    var path: [96]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    var ck = try Checkpoint.openModelLazyPrefixes(a, io, dir, &.{"language_model."});
    defer ck.close();
    try t.expect(ck.isLazy());
    try t.expect(ck.meta("language_model.w") != null);
    try t.expect(ck.meta("vision.x") == null);
    try t.expectEqual(@as(u64, 0), ck.lazyMark());
    const sp = try ck.expectSpan("language_model.b", .u8, &.{8});
    try t.expectEqual(@as(usize, 1), sp.file_idx);
    try t.expectEqual(@as(usize, 8), sp.len);
    try t.expectEqual(@as(u64, 0), ck.lazyMark());
    try t.expect(!sp.is(.u8, &.{4}));
    try t.expect(ck.meta("vision.x") == null);

    const sp0 = try ck.expectSpan("language_model.w", .u8, &.{8});
    var got: [8]u8 = undefined;
    try ck.readParallel(&.{.{ .file_idx = sp0.file_idx, .offset = sp0.offset, .dest = &got }}, 1);
    try t.expectEqualSlices(u8, &a0, &got);
    try t.expectEqual(@as(u64, 0), ck.lazyMark());
}

test "checkpoint pread: parallel reads sort shard offsets and match positional reads across shards" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const n = 3 << 20;
    const s0 = try a.alloc(u8, n);
    defer a.free(s0);
    const s1 = try a.alloc(u8, n);
    defer a.free(s1);
    for (s0, 0..) |*b, i| b.* = @truncate(i * 7 + 3);
    for (s1, 0..) |*b, i| b.* = @truncate(i * 11 + 5);
    const img0 = try image(a, &.{.{ .name = "a", .dtype = "U8", .shape = "3145728", .bytes = s0 }});
    defer a.free(img0);
    const img1 = try image(a, &.{.{ .name = "b", .dtype = "U8", .shape = "3145728", .bytes = s1 }});
    defer a.free(img1);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00002.safetensors", .data = img0 });
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00002-of-00002.safetensors", .data = img1 });
    try writeIndex(io, &tmp, "{\"weight_map\":{\"a\":\"model-00001-of-00002.safetensors\",\"b\":\"model-00002-of-00002.safetensors\"}}");
    var path: [96]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var ck = try Checkpoint.openModelLazy(a, io, dir);
    defer ck.close();
    const sa = try ck.expectSpan("a", .u8, &.{n});
    const sb = try ck.expectSpan("b", .u8, &.{n});
    const dst0 = try a.alloc(u8, n);
    defer a.free(dst0);
    const dst1 = try a.alloc(u8, n);
    defer a.free(dst1);
    const chunk = 1 << 20;
    var jobs: [6]@import("checkpoint_pread.zig").ReadJob = undefined;
    var at: usize = n;
    var k: usize = 0;
    while (at > 0) : (at -= chunk) {
        const lo = at - chunk;
        jobs[k] = .{ .file_idx = sb.file_idx, .offset = sb.offset + lo, .dest = dst1[lo..at] };
        jobs[k + 1] = .{ .file_idx = sa.file_idx, .offset = sa.offset + lo, .dest = dst0[lo..at] };
        k += 2;
    }
    try ck.readParallel(&jobs, 4);
    try t.expectEqualSlices(u8, s0, dst0);
    try t.expectEqualSlices(u8, s1, dst1);
    try t.expectEqual(@as(u64, 0), ck.lazyMark());
    try t.expectError(error.ShortRead, ck.readParallel(&.{.{ .file_idx = sa.file_idx, .offset = @intCast(sa.offset + n - 4), .dest = dst0[0..8] }}, 1));
}

test "checkpoint pread: batch validation rejects bad jobs before any read" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const src = "0123456789abcdef".*;
    const shard = try image(a, &.{.{ .name = "x", .dtype = "U8", .shape = "16", .bytes = &src }});
    defer a.free(shard);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = shard });
    var path: [96]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var ck = try Checkpoint.openModelLazy(a, io, dir);
    defer ck.close();
    const sp = try ck.expectSpan("x", .u8, &.{16});

    const untouched: [16]u8 = @splat(0xee);
    var dst = untouched;
    const dd8: [8]u8 = @splat(0xdd);
    var other = dd8;
    const valid: ReadJob = .{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = dst[0..8] };

    const bad_index = [_]ReadJob{
        valid,
        .{ .file_idx = ck.files.items.len, .offset = sp.offset, .dest = &other },
    };
    try t.expectError(error.ReadFileOutOfRange, ck.readParallel(&bad_index, 4));
    try t.expectEqualSlices(u8, &untouched, &dst);
    try t.expectEqualSlices(u8, &dd8, &other);

    const bad_len = [_]ReadJob{
        valid,
        .{ .file_idx = sp.file_idx, .offset = std.math.maxInt(u64) - 3, .dest = &other },
    };
    try t.expectError(error.ReadLengthOverflow, ck.readParallel(&bad_len, 4));
    try t.expectEqualSlices(u8, &untouched, &dst);

    const bad_off = [_]ReadJob{
        valid,
        .{ .file_idx = sp.file_idx, .offset = @as(u64, 1) << 63, .dest = other[0..1] },
    };
    try t.expectError(error.ReadOffsetOverflow, ck.readParallel(&bad_off, 4));
    try t.expectEqualSlices(u8, &untouched, &dst);

    const huge = @as(usize, 1) << (@bitSizeOf(usize) - 1);
    const p0: [*]u8 = @ptrFromInt(0x1000);
    const p1: [*]u8 = @ptrFromInt(@as(usize, 1) << (@bitSizeOf(usize) - 1));
    const bad_total = [_]ReadJob{
        .{ .file_idx = sp.file_idx, .offset = 0, .dest = p0[0..huge] },
        .{ .file_idx = sp.file_idx, .offset = 0, .dest = p1[0..huge] },
    };
    try t.expectError(error.ReadTotalOverflow, ck.readParallel(&bad_total, 4));
    try t.expectEqualSlices(u8, &untouched, &dst);
}

test "checkpoint pread: snapshot offset range is validated before reading" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const src = "0123456789abcdef".*;
    const shard = try image(a, &.{.{ .name = "x", .dtype = "U8", .shape = "16", .bytes = &src }});
    defer a.free(shard);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = shard });
    var path: [128]u8 = undefined;
    const file_path = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}/model.safetensors", .{tmp.sub_path});
    var ck: Checkpoint = .{ .gpa = a, .io = io };
    defer ck.close();
    const snap = try st.File.openHandleSnapshot(a, io, try Io.Dir.cwd().openFile(io, file_path, .{}), "snap", &.{});
    try ck.files.append(a, snap);
    const sp = try ck.expectSpan("x", .u8, &.{16});
    var dst: [8]u8 = @splat(0xee);
    try ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = &dst }}, 1);
    try t.expectEqualSlices(u8, src[0..8], &dst);
    const dd1 = [_]u8{0xdd};
    var one = dd1;
    try t.expectError(error.ShortRead, ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = std.math.maxInt(u64) - 4, .dest = &one }}, 1));
    try t.expectEqualSlices(u8, &dd1, &one);
    try t.expectError(error.ReadLengthOverflow, ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = std.math.maxInt(u64), .dest = &one }}, 1));
    var empty: [0]u8 = .{};
    try ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset + 16, .dest = &empty }}, 1);
    try t.expectError(error.ShortRead, ck.readParallel(&.{.{ .file_idx = sp.file_idx, .offset = sp.offset + 17, .dest = &empty }}, 1));
}

test "checkpoint pread: overlapping destination ranges are refused before any read" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const src = "0123456789abcdef".*;
    const shard = try image(a, &.{.{ .name = "x", .dtype = "U8", .shape = "16", .bytes = &src }});
    defer a.free(shard);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = shard });
    var path: [96]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var ck = try Checkpoint.openModelLazy(a, io, dir);
    defer ck.close();
    const sp = try ck.expectSpan("x", .u8, &.{16});

    const untouched: [16]u8 = @splat(0xee);
    var dst = untouched;
    const overlap = [_]ReadJob{
        .{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = dst[0..8] },
        .{ .file_idx = sp.file_idx, .offset = sp.offset + 8, .dest = dst[4..12] },
    };
    try t.expectError(error.OverlappingDestinations, ck.readParallel(&overlap, 4));
    try t.expectEqualSlices(u8, &untouched, &dst);

    const same = [_]ReadJob{
        .{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = dst[0..8] },
        .{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = dst[0..8] },
    };
    try t.expectError(error.OverlappingDestinations, ck.readParallel(&same, 4));
    try t.expectEqualSlices(u8, &untouched, &dst);

    const adjacent = [_]ReadJob{
        .{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = dst[0..8] },
        .{ .file_idx = sp.file_idx, .offset = sp.offset + 8, .dest = dst[8..16] },
    };
    try ck.readParallel(&adjacent, 4);
    try t.expectEqualSlices(u8, &src, &dst);
}

const fixture = @import("checkpoint_fixture.zig");
const entropy_load = @import("entropy_weight_load.zig");
const coded = @import("checkpoint_coded.zig");
const dfloat11_config = @import("dfloat11_config.zig");
const dfloat11_fixtures = @import("dfloat11_fixtures.zig");

const coded_config_text =
    \\{"dfloat11_config":{"version":"0.2.0","bytes_per_thread":8,"threads_per_block":[4],"pattern_dict":
    \\{"lm_head":[]}}}
;

fn entropyEntries(a: std.mem.Allocator) ![]fixture.Entry {
    const codes = try a.alloc(u8, 32 * 8 * 32);
    @memset(codes, 0);
    var layout: entropy_load.Layout = .{ .dtype = entropy_load.dtypeTag(.f8_e4m3), .rank = 2 };
    layout.dims[0] = 32;
    layout.dims[1] = 256;
    const written = try entropy_load.write(a, "coded.weight", .{
        .kind = .fp8,
        .shape = .{ .rows = 32, .groups = 8 },
        .codes = codes,
        .codes_layout = layout,
    });
    const out = try a.alloc(fixture.Entry, written.len);
    for (out, written) |*e, w| e.* = .{
        .name = w.name,
        .dtype = w.dtype,
        .shape = try a.dupe(usize, &.{w.len}),
        .bytes = try a.dupe(u8, w.bytes),
    };
    return out;
}

fn codedEntries(a: std.mem.Allocator) ![]fixture.Entry {
    const g = dfloat11_fixtures.groups[2];
    const split = try a.alloc(u8, 8 * g.split_positions.len);
    for (g.split_positions, 0..) |v, i| std.mem.writeInt(i64, split[8 * i ..][0..8], v, .little);
    const stored = [_]struct { []const u8, []const u8, []const u8, []const usize }{
        .{ "luts", "U8", g.luts, &.{ g.luts.len / 256, 256 } },
        .{ "encoded_exponent", "U8", g.encoded_exponent, &.{g.encoded_exponent.len} },
        .{ "sign_mantissa", "U8", g.sign_mantissa, &.{g.sign_mantissa.len} },
        .{ "output_positions", "U8", g.output_positions, &.{g.output_positions.len} },
        .{ "gaps", "U8", g.gaps, &.{g.gaps.len} },
        .{ "split_positions", "I64", split, &.{g.split_positions.len} },
    };
    var out: std.ArrayList(fixture.Entry) = .empty;
    for (stored) |s| try out.append(a, .{
        .name = try std.fmt.allocPrint(a, "lm_head.{s}", .{s[0]}),
        .dtype = s[1],
        .shape = try a.dupe(usize, s[3]),
        .bytes = s[2],
    });
    return out.toOwnedSlice(a);
}

test "checkpoint pread: expectSpan refuses virtual names by kind and absent names as MissingTensor" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tmp_e = t.tmpDir(.{});
    defer tmp_e.cleanup();
    try fixture.write(a, io, tmp_e.dir, "model.safetensors", try entropyEntries(arena.allocator()));
    var path: [96]u8 = undefined;
    const dir_e = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp_e.sub_path});
    {
        var ck = try Checkpoint.openModelLazy(a, io, dir_e);
        defer ck.close();
        try t.expect(ck.has("coded.weight"));
        try t.expectError(error.EntropyCodedRange, ck.expectSpan("coded.weight", .f8_e4m3, &.{ 32, 256 }));
        try t.expectError(error.MissingTensor, ck.expectSpan("absent.weight", .u8, &.{1}));
    }
    var tmp_c = t.tmpDir(.{});
    defer tmp_c.cleanup();
    try fixture.write(a, io, tmp_c.dir, "model.safetensors", try codedEntries(arena.allocator()));
    const dir_c = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp_c.sub_path});
    var ck = try Checkpoint.openModelLazy(a, io, dir_c);
    defer ck.close();
    try coded.attach(&ck, (try dfloat11_config.parse(arena.allocator(), coded_config_text)).?, null);
    try t.expect(ck.has("lm_head.weight"));
    try t.expectError(error.CodedRange, ck.expectSpan("lm_head.weight", .bf16, &.{1500}));
    var buf: [16]u8 = undefined;
    try t.expectError(error.CodedRange, ck.readAt("lm_head.weight", 0, &buf));
    try t.expectError(error.CodedRange, ck.locate("lm_head.weight"));
}

test "checkpoint pread: zero-length entries are validated but write nothing" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const src = "0123456789abcdef".*;
    const shard = try image(a, &.{.{ .name = "x", .dtype = "U8", .shape = "16", .bytes = &src }});
    defer a.free(shard);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = shard });
    var path: [96]u8 = undefined;
    const dir = try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var ck = try Checkpoint.openModelLazy(a, io, dir);
    defer ck.close();
    const sp = try ck.expectSpan("x", .u8, &.{16});

    const untouched: [16]u8 = @splat(0xee);
    var dst = untouched;
    const valid_zero: ReadJob = .{ .file_idx = sp.file_idx, .offset = sp.offset + 16, .dest = dst[0..0] };
    try ck.readParallel(&.{valid_zero}, 4);
    try t.expectEqualSlices(u8, &untouched, &dst);
    const zero_plus_read = [_]ReadJob{
        .{ .file_idx = sp.file_idx, .offset = sp.offset + 16, .dest = dst[0..0] },
        .{ .file_idx = sp.file_idx, .offset = sp.offset, .dest = dst[0..16] },
    };
    try ck.readParallel(&zero_plus_read, 4);
    try t.expectEqualSlices(u8, &src, &dst);
    const bad_index = [_]ReadJob{.{ .file_idx = ck.files.items.len, .offset = 0, .dest = dst[0..0] }};
    try t.expectError(error.ReadFileOutOfRange, ck.readParallel(&bad_index, 4));
    const bad_offset = [_]ReadJob{.{ .file_idx = sp.file_idx, .offset = @as(u64, 1) << 63, .dest = dst[0..0] }};
    try t.expectError(error.ReadOffsetOverflow, ck.readParallel(&bad_offset, 4));
}
