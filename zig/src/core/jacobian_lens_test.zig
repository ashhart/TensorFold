//! The Jacobian lens header reader over synthetic good and bad safetensors images.
const std = @import("std");
const jl = @import("jacobian_lens.zig");
const Allocator = std.mem.Allocator;
const expect_model = "Org/Model";

const Spec = struct { name: []const u8, dtype: []const u8 = "BF16", shape: [2]u64, size: u64 = 0 };

fn metadata(a: Allocator, hidden: u32) ![]u8 {
    return std.fmt.allocPrint(a, "\"__metadata__\":{{\"format\":\"{s}\",\"model_id\":\"{s}\",\"revision\":\"rev1\",\"hidden_size\":\"{d}\"}}", .{ jl.format, expect_model, hidden });
}

/// A safetensors header with the metadata object first and each tensor's offsets after the last.
fn header(a: Allocator, meta: []const u8, specs: []const Spec) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.append(a, '{');
    try out.appendSlice(a, meta);
    var offset: u64 = 0;
    for (specs, 0..) |s, i| {
        const size = if (s.size != 0) s.size else s.shape[0] * s.shape[1] * 2;
        if (i > 0 or meta.len > 0) try out.append(a, ',');
        try out.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ s.name, s.dtype, s.shape[0], s.shape[1], offset, offset + size });
        offset += size;
    }
    try out.append(a, '}');
    return out.toOwnedSlice(a);
}

fn layers(a: Allocator, hidden: u32, list: []const u32) ![]u8 {
    const meta = try metadata(a, hidden);
    defer a.free(meta);
    const specs = try a.alloc(Spec, list.len);
    defer a.free(specs);
    for (list, specs) |layer, *s| {
        s.* = .{ .name = try std.fmt.allocPrint(a, "J.{d}", .{layer}), .shape = .{ hidden, hidden } };
    }
    defer for (specs) |s| a.free(s.name);
    return header(a, meta, specs);
}

fn image(a: Allocator, head: []const u8, data_len: u64) ![]u8 {
    const out = try a.alloc(u8, 8 + head.len + @as(usize, @intCast(data_len)));
    std.mem.writeInt(u64, out[0..8], head.len, .little);
    @memcpy(out[8..][0..head.len], head);
    @memset(out[8 + head.len ..], 0);
    return out;
}

fn write(a: Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8, head: []const u8, data_len: u64) ![]u8 {
    const bytes = try image(a, head, data_len);
    defer a.free(bytes);
    try dir.writeFile(io, .{ .sub_path = name, .data = bytes });
    return dir.realPathFileAlloc(io, name, a);
}

fn loadFile(a: Allocator, head: []const u8, data_len: u64, want: jl.Expect) !jl.Lens {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try write(a, io, tmp.dir, "lens.safetensors", head, data_len);
    defer a.free(path);
    return jl.load(a, io, path, want);
}

fn parseHeader(a: Allocator, head: []const u8, data_len: u64, want: jl.Expect) !jl.Lens {
    return jl.parse(a, head, data_len, want);
}

test "a valid lens with every layer round-trips its sorted tap list" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const list = try a.alloc(u32, 23);
    for (list, 0..) |*layer, i| layer.* = @intCast(i);
    const head = try layers(a, 8, list);
    var lens = try parseHeader(a, head, 23 * 8 * 8 * 2, .{ .model_id = expect_model, .revision = "rev1", .hidden = 8, .layers = 23 });
    defer lens.deinit();
    try std.testing.expectEqualStrings(expect_model, lens.model_id);
    try std.testing.expectEqualStrings("rev1", lens.revision);
    try std.testing.expectEqual(@as(u32, 8), lens.hidden_size);
    try std.testing.expectEqualSlices(u32, list, lens.layers);
}

test "the lens header alone is read from a file whose payload is never allocated" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const head = try layers(a, 8, &.{ 5, 9 });
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try write(a, io, tmp.dir, "lens.safetensors", head, 8 * 8 * 2 * 2);
    defer a.free(path);
    var lens = try jl.load(a, io, path, .{ .hidden = 8, .layers = 26 });
    defer lens.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 5, 9 }, lens.layers);
}

test "a short or oversized header is refused before its JSON is parsed" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "small.safetensors", .data = "abcd" });
    const small = try tmp.dir.realPathFileAlloc(io, "small.safetensors", std.testing.allocator);
    defer std.testing.allocator.free(small);
    try std.testing.expectError(error.LensTruncated, jl.load(std.testing.allocator, io, small, .{}));
    var eight: [8]u8 = undefined;
    std.mem.writeInt(u64, &eight, jl.max_header_bytes + 1, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "huge.safetensors", .data = &eight });
    const huge = try tmp.dir.realPathFileAlloc(io, "huge.safetensors", std.testing.allocator);
    defer std.testing.allocator.free(huge);
    try std.testing.expectError(error.LensHeaderTooLong, jl.load(std.testing.allocator, io, huge, .{}));
}

test "bad headers are refused by their named reason" {
    const meta = try metadata(std.testing.allocator, 4);
    defer std.testing.allocator.free(meta);
    const four = Spec{ .name = "J.0", .shape = .{ 4, 4 } };
    const cases = [_]struct { head: []const u8, data: u64, want: jl.Error }{
        .{ .head = "{", .data = 0, .want = error.LensHeaderMalformed },
        .{ .head = "{\"J.0\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]}}", .data = 32, .want = error.LensMetadataMissing },
        .{ .head = "{\"__metadata__\":{\"format\":\"other\"}}", .data = 32, .want = error.LensMetadataInvalid },
        .{ .head = "{\"__metadata__\":{\"format\":\"tensorfold-jacobian-lens-v1\",\"model_id\":\"x\",\"revision\":\"y\",\"hidden_size\":\"abc\"}}", .data = 32, .want = error.LensMetadataInvalid },
        .{ .head = "{}", .data = 0, .want = error.LensMetadataMissing },
    };
    for (cases) |c| try std.testing.expectError(c.want, parseHeader(std.testing.allocator, c.head, c.data, .{ .hidden = 4, .layers = 4 }));
    // A valid header with a model or revision the served model does not have.
    const head = try header(std.testing.allocator, meta, &.{four});
    defer std.testing.allocator.free(head);
    try std.testing.expectError(error.LensModelMismatch, parseHeader(std.testing.allocator, head, 32, .{ .model_id = "Other/Model", .revision = "rev1", .hidden = 4, .layers = 4 }));
    try std.testing.expectError(error.LensRevisionMismatch, parseHeader(std.testing.allocator, head, 32, .{ .model_id = expect_model, .revision = "rev2", .hidden = 4, .layers = 4 }));
    try std.testing.expectError(error.LensWidthMismatch, parseHeader(std.testing.allocator, head, 32, .{ .model_id = expect_model, .revision = "rev1", .hidden = 8, .layers = 4 }));
}

test "layer names, order, range, dtype and shape are each refused by name" {
    const meta = try metadata(std.testing.allocator, 4);
    defer std.testing.allocator.free(meta);
    const bad_name = try header(std.testing.allocator, meta, &.{.{ .name = "J.01", .shape = .{ 4, 4 } }});
    defer std.testing.allocator.free(bad_name);
    try std.testing.expectError(error.LensLayerUnsupported, parseHeader(std.testing.allocator, bad_name, 32, .{ .hidden = 4, .layers = 4 }));
    const other = try header(std.testing.allocator, meta, &.{.{ .name = "W.0", .shape = .{ 4, 4 } }});
    defer std.testing.allocator.free(other);
    try std.testing.expectError(error.LensTensorNameUnsupported, parseHeader(std.testing.allocator, other, 32, .{ .hidden = 4, .layers = 4 }));
    const unsorted = try header(std.testing.allocator, meta, &.{ .{ .name = "J.2", .shape = .{ 4, 4 } }, .{ .name = "J.1", .shape = .{ 4, 4 } } });
    defer std.testing.allocator.free(unsorted);
    try std.testing.expectError(error.LensLayerUnsorted, parseHeader(std.testing.allocator, unsorted, 64, .{ .hidden = 4, .layers = 4 }));
    const range = try header(std.testing.allocator, meta, &.{.{ .name = "J.4", .shape = .{ 4, 4 } }});
    defer std.testing.allocator.free(range);
    try std.testing.expectError(error.LensLayerOutOfRange, parseHeader(std.testing.allocator, range, 32, .{ .hidden = 4, .layers = 4 }));
    const half = try header(std.testing.allocator, meta, &.{.{ .name = "J.0", .dtype = "F16", .shape = .{ 4, 4 } }});
    defer std.testing.allocator.free(half);
    try std.testing.expectError(error.LensDtypeUnsupported, parseHeader(std.testing.allocator, half, 32, .{ .hidden = 4, .layers = 4 }));
    const shape = try header(std.testing.allocator, meta, &.{.{ .name = "J.0", .shape = .{ 4, 8 } }});
    defer std.testing.allocator.free(shape);
    try std.testing.expectError(error.LensShapeMismatch, parseHeader(std.testing.allocator, shape, 64, .{ .hidden = 4, .layers = 4 }));
    const short = try header(std.testing.allocator, meta, &.{.{ .name = "J.0", .shape = .{ 4, 4 } }});
    defer std.testing.allocator.free(short);
    try std.testing.expectError(error.LensShapeMismatch, parseHeader(std.testing.allocator, short, 16, .{ .hidden = 4, .layers = 4 }));
}

test "a lens with no tensor and a duplicated layer are refused by name" {
    const meta = try metadata(std.testing.allocator, 4);
    defer std.testing.allocator.free(meta);
    const empty = try std.fmt.allocPrint(std.testing.allocator, "{{{s}}}", .{meta});
    defer std.testing.allocator.free(empty);
    try std.testing.expectError(error.LensEmpty, parseHeader(std.testing.allocator, empty, 0, .{ .hidden = 4, .layers = 4 }));
    const dup = "{\"__metadata__\":{\"format\":\"tensorfold-jacobian-lens-v1\",\"model_id\":\"Org/Model\",\"revision\":\"rev1\",\"hidden_size\":\"4\"},\"J.0\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]},\"J.0\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[32,64]}}";
    try std.testing.expectError(error.LensLayerDuplicate, parseHeader(std.testing.allocator, dup, 64, .{ .hidden = 4, .layers = 4 }));
}

test "empty model and revision strings are refused" {
    const head = "{\"__metadata__\":{\"format\":\"tensorfold-jacobian-lens-v1\",\"model_id\":\"\",\"revision\":\"rev1\",\"hidden_size\":\"4\"},\"J.0\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]}}";
    try std.testing.expectError(error.LensMetadataInvalid, parseHeader(std.testing.allocator, head, 32, .{ .hidden = 4, .layers = 4 }));
    const rev = "{\"__metadata__\":{\"format\":\"tensorfold-jacobian-lens-v1\",\"model_id\":\"Org/Model\",\"revision\":\"\",\"hidden_size\":\"4\"},\"J.0\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,32]}}";
    try std.testing.expectError(error.LensMetadataInvalid, parseHeader(std.testing.allocator, rev, 32, .{ .hidden = 4, .layers = 4 }));
}

test "a huge lens width overflows its tensor byte count, not the parser" {
    const head = "{\"__metadata__\":{\"format\":\"tensorfold-jacobian-lens-v1\",\"model_id\":\"Org/Model\",\"revision\":\"rev1\",\"hidden_size\":\"4294967295\"},\"J.0\":{\"dtype\":\"BF16\",\"shape\":[4294967295,4294967295],\"data_offsets\":[0,0]}}";
    try std.testing.expectError(error.LensShapeMismatch, parseHeader(std.testing.allocator, head, 0, .{}));
}

test "a file missing from disk is an ordinary IO error, not a lens refusal" {
    try std.testing.expect(jl.reason(error.LensModelMismatch) != null);
    try std.testing.expect(jl.reason(error.OutOfMemory) == null);
    try std.testing.expectError(error.FileNotFound, jl.load(std.testing.allocator, std.testing.io, "no/such/lens.safetensors", .{}));
}
