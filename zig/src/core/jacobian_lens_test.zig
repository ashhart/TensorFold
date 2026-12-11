const std = @import("std");
const lens = @import("jacobian_lens.zig");

const allocator = std.testing.allocator;
const io = std.testing.io;
const target: lens.Target = .{ .model_id = "example/model", .revision = "abc123", .width = 2, .layer_count = 12 };
const metadata =
    \\"__metadata__":{"model_id":"example/model","revision":"abc123","fit_settings":"1000 samples"}
;
const valid_entry = tensor("J.0", "BF16", 2, 0, 8);

fn tensor(comptime name: []const u8, comptime dtype: []const u8, comptime cols: usize, comptime begin: usize, comptime end: usize) []const u8 {
    return std.fmt.comptimePrint("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[2,{d}],\"data_offsets\":[{d},{d}]}}", .{
        name, dtype, cols, begin, end,
    });
}

fn read(header: []const u8, payload_bytes: usize, expected: lens.Target) ![]u32 {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = try allocator.alloc(u8, 8 + header.len + payload_bytes);
    defer allocator.free(bytes);
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    @memset(bytes[8 + header.len ..], 0);
    try tmp.dir.writeFile(io, .{ .sub_path = "lens.safetensors", .data = bytes });
    const path = try tmp.dir.realPathFileAlloc(io, "lens.safetensors", allocator);
    defer allocator.free(path);
    return lens.readLayers(allocator, io, path, expected);
}

test "checkpoint admission: Jacobian lens layers are returned in numeric order" {
    const header = comptime "{" ++ metadata ++ "," ++
        tensor("J.11", "BF16", 2, 0, 8) ++ "," ++
        tensor("J.2", "BF16", 2, 8, 16) ++ "," ++
        tensor("J.0", "BF16", 2, 16, 24) ++ "}";
    const layers = try read(header, 24, target);
    defer allocator.free(layers);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 11 }, layers);
}

test "checkpoint admission: Jacobian lens identity is checked by model and revision" {
    const header = "{" ++ metadata ++ "," ++ valid_entry ++ "}";
    var wrong_target = target;
    wrong_target.model_id = "example/other";
    try std.testing.expectError(error.LensModelMismatch, read(header, 8, wrong_target));
    wrong_target = target;
    wrong_target.revision = "def456";
    try std.testing.expectError(error.LensRevisionMismatch, read(header, 8, wrong_target));
}

test "checkpoint admission: Jacobian lens requires fitting metadata and at least one layer" {
    const missing_metadata = "{" ++ valid_entry ++ "}";
    const missing_fit_settings =
        \\{"__metadata__":{"model_id":"example/model","revision":"abc123"},
    ++ valid_entry ++ "}";
    try std.testing.expectError(error.BadLensMetadata, read(missing_metadata, 8, target));
    try std.testing.expectError(error.BadLensMetadata, read(missing_fit_settings, 8, target));
    try std.testing.expectError(error.EmptyLens, read("{" ++ metadata ++ "}", 0, target));
}

test "checkpoint admission: Jacobian lens layer syntax, bounds, width and dtype are checked" {
    const cases = [_]struct { entry: []const u8, size: usize, reason: anyerror }{
        .{ .entry = tensor("J.02", "BF16", 2, 0, 8), .size = 8, .reason = error.BadLensLayerName },
        .{ .entry = tensor("J.12", "BF16", 2, 0, 8), .size = 8, .reason = error.LensLayerOutOfRange },
        .{ .entry = tensor("J.2", "BF16", 3, 0, 12), .size = 12, .reason = error.LensWidthMismatch },
        .{ .entry = tensor("J.2", "F16", 2, 0, 8), .size = 8, .reason = error.LensDTypeMismatch },
    };
    for (cases) |case| {
        const header = try std.fmt.allocPrint(allocator, "{{{s},{s}}}", .{ metadata, case.entry });
        defer allocator.free(header);
        try std.testing.expectError(case.reason, read(header, case.size, target));
    }
}

test "checkpoint admission: Jacobian lens rejects a truncated tensor payload" {
    try std.testing.expectError(error.BadSafetensors, read("{" ++ metadata ++ "," ++ valid_entry ++ "}", 7, target));
}
