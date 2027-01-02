//! Streaming safetensors header parser edge-case and parity tests.
const std = @import("std");
const st = @import("safetensors.zig");

test "streaming header handles arbitrary field order, escapes, padding, and extra keys" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const json =
        \\{"__metadata__":{"nested":[1,2,{"a":"b"}]},
        \\ "layer\u002e0.weight":{"data_offsets":[0,8],"extra":{"ignored":[true,null]},"shape":[2,2],"dtype":"BF16"},
        \\ "layer.1.bias":{"shape":[4],"dtype":"U8","data_offsets":[8,12]}}
    ++ "   ";
    const h = try st.parseHeader(arena.allocator(), json, 12);
    try std.testing.expectEqual(@as(usize, 2), h.count());
    const w = h.get("layer.0.weight").?;
    try std.testing.expectEqual(st.DType.bf16, w.dtype);
    try std.testing.expectEqualSlices(usize, &.{ 2, 2 }, w.shape[0..w.rank]);
    try std.testing.expectEqual(@as(usize, 0), w.begin);
    try std.testing.expectEqual(@as(usize, 8), w.end);
    try std.testing.expectEqual(@as(usize, 8), h.get("layer.1.bias").?.begin);
}

test "streaming header preserves unsupported omit vs refuse error precedence" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const unknown_and_rank6 =
        \\{"skip_dt":{"shape":[1,1,1,1,1,1],"dtype":"F4_E2M1","data_offsets":[0,1]},
        \\ "skip_rank":{"dtype":"U8","shape":[1,1,1,1,1,-1],"data_offsets":[0,1]},
        \\ "keep":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}
    ;
    try std.testing.expectError(error.UnsupportedDType, st.parseHeader(arena.allocator(), unknown_and_rank6, 2));
    const h = try st.parseHeaderOptions(arena.allocator(), unknown_and_rank6, 2, .{ .unsupported = .omit });
    try std.testing.expectEqual(@as(usize, 1), h.count());
    try std.testing.expect(h.contains("keep"));

    const bad_dtype_type = "{\"bad\":{\"dtype\":123,\"shape\":[1],\"data_offsets\":[0,1]}}";
    try std.testing.expectError(
        error.BadSafetensors,
        st.parseHeaderOptions(arena.allocator(), bad_dtype_type, 1, .{ .unsupported = .omit }),
    );
}

test "streaming header rejects trailing tokens, negative zero, and scientific notation" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectError(
        error.SyntaxError,
        st.parseHeader(arena.allocator(), "{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}} {}", 16),
    );
    try std.testing.expectError(
        error.UnexpectedEndOfInput,
        st.parseHeader(arena.allocator(), "   ", 16),
    );
    const bad = [_][]const u8{
        "{\"a\":{\"dtype\":\"U8\",\"shape\":[-0],\"data_offsets\":[0,0]}}",
        "{\"a\":{\"dtype\":\"U8\",\"shape\":[1e1],\"data_offsets\":[0,10]}}",
        "{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1.0]}}",
    };
    for (bad) |json| {
        try std.testing.expectError(error.BadSafetensors, st.parseHeader(arena.allocator(), json, 16));
    }
}

test "streaming header detects overlap in both sorted and unsorted orders" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const sorted_overlap =
        \\{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},
        \\ "b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}
    ;
    try std.testing.expectError(error.OverlappingTensors, st.parseHeader(arena.allocator(), sorted_overlap, 6));

    const unsorted_overlap =
        \\{"c":{"dtype":"U8","shape":[2],"data_offsets":[6,8]},
        \\ "a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},
        \\ "b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}
    ;
    try std.testing.expectError(error.OverlappingTensors, st.parseHeader(arena.allocator(), unsorted_overlap, 8));

    const duplicate =
        \\{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},
        \\ "a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},
        \\ "b":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}
    ;
    try std.testing.expectError(error.DuplicateField, st.parseHeader(arena.allocator(), duplicate, 4));
}

test "streaming header rejects duplicate decoded keys even in ignored objects" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const options = st.ParseOptions{ .prefixes = &.{"a"}, .unsupported = .omit };
    const duplicates = [_][]const u8{
        "{\"a\":{\"dtype\":\"F4\"},\"\\u0061\":{}}",
        "{\"__metadata__\":{},\"__metadata__\":{}}",
        "{\"__metadata__\":[{\"x\":1,\"\\u0078\":2}]}",
        "{\"other\":{\"x\":1,\"x\":2}}",
        "{\"a\":{\"dtype\":\"U8\",\"dtyp\\u0065\":\"U8\"}}",
        "{\"a\":{\"shape\":[],\"shape\":[]}}",
        "{\"a\":{\"data_offsets\":[],\"data_offsets\":[]}}",
        "{\"a\":{\"extra\":1,\"extra\":2}}",
        "{\"a\":{\"extra\":[{\"x\":1,\"x\":2}]}}",
    };
    for (duplicates) |json| {
        try std.testing.expectError(error.DuplicateField, st.parseHeaderOptions(arena.allocator(), json, 4, options));
    }
}

test "streaming header rejects an object end inside numeric arrays" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const malformed = [_][]const u8{
        "{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1}}",
        "{\"a\":{\"dtype\":\"U8\",\"shape\":[1},\"data_offsets\":[0,1]}}",
        "{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1,2}}",
    };
    for (malformed) |json| {
        try std.testing.expectError(error.SyntaxError, st.parseHeader(arena.allocator(), json, 1));
    }
}

test "Metadata.read preserves __metadata__ while streaming tensor entries" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const hdr = "{\"__metadata__\":{\"format\":\"pt\",\"quant\":\"exl3\"},\"w\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}";
    var buf: [8 + hdr.len + 4]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8..][0..hdr.len], hdr);
    @memset(buf[8 + hdr.len ..], 7);
    try tmp.dir.writeFile(io, .{ .sub_path = "m.safetensors", .data = &buf });
    const path = try tmp.dir.realPathFileAlloc(io, "m.safetensors", a);
    defer a.free(path);

    var meta = try st.Metadata.read(a, io, path);
    defer meta.deinit();
    try std.testing.expectEqual(@as(usize, 1), meta.names.count());
    try std.testing.expectEqualStrings("exl3", meta.user_metadata.?.object.get("quant").?.string);
}
