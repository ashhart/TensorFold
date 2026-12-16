//! Safetensors admission: every whole-byte dtype's shape spans its bytes exactly and no shape overflows a count.
const std = @import("std");
const st = @import("safetensors.zig");
const t = std.testing;

const Case = struct { dtype: []const u8, shape: []const u8, span: usize };

/// Writes one shard holding tensor "w" over `span` bytes, opens it, and returns the open result.
fn open(case: Case) !void {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const hdr = try std.fmt.allocPrint(a, "{{\"w\":{{\"dtype\":\"{s}\",\"shape\":{s},\"data_offsets\":[0,{d}]}}}}", .{
        case.dtype, case.shape, case.span,
    });
    defer a.free(hdr);
    const bytes = try a.alloc(u8, 8 + hdr.len + case.span);
    defer a.free(bytes);
    @memset(bytes, 0x5a);
    std.mem.writeInt(u64, bytes[0..8], hdr.len, .little);
    @memcpy(bytes[8..][0..hdr.len], hdr);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "w.safetensors", .data = bytes });
    const path = try tmp.dir.realPathFileAlloc(t.io, "w.safetensors", a);
    defer a.free(path);
    var ck = try st.Checkpoint.openFile(a, path);
    defer ck.close();
    const w = try ck.get("w");
    try t.expectEqual(case.span, w.bytes.len);
}

test "safetensors dtype: consistent tensors of every whole-byte dtype load with their exact bytes" {
    const ok = [_]Case{
        .{ .dtype = "U16", .shape = "[3,2]", .span = 12 },  .{ .dtype = "I16", .shape = "[5]", .span = 10 },
        .{ .dtype = "U8", .shape = "[7]", .span = 7 },      .{ .dtype = "I8", .shape = "[2,2]", .span = 4 },
        .{ .dtype = "BOOL", .shape = "[3]", .span = 3 },    .{ .dtype = "F8_E4M3", .shape = "[4,4]", .span = 16 },
        .{ .dtype = "F8_E5M2", .shape = "[1]", .span = 1 }, .{ .dtype = "I32", .shape = "[2]", .span = 8 },
        .{ .dtype = "I64", .shape = "[3]", .span = 24 },    .{ .dtype = "U64", .shape = "[1,1]", .span = 8 },
        .{ .dtype = "F64", .shape = "[2]", .span = 16 },    .{ .dtype = "U32", .shape = "[2]", .span = 8 },
        .{ .dtype = "BF16", .shape = "[4]", .span = 8 },    .{ .dtype = "F32", .shape = "[]", .span = 4 },
        .{ .dtype = "U16", .shape = "[0,9]", .span = 0 },   .{ .dtype = "X9", .shape = "[2]", .span = 8 },
        .{ .dtype = "F4", .shape = "[16]", .span = 8 },     .{ .dtype = "C64", .shape = "[2]", .span = 16 },
    };
    for (ok) |case| open(case) catch |err| {
        std.debug.print("refused {s} {s} over {d} bytes: {s}\n", .{ case.dtype, case.shape, case.span, @errorName(err) });
        return err;
    };
}

test "safetensors dtype: a shape that does not span its bytes refuses for every whole-byte dtype" {
    const bad = [_]Case{
        .{ .dtype = "U16", .shape = "[1099511627776]", .span = 4 },         .{ .dtype = "I16", .shape = "[3]", .span = 4 },
        .{ .dtype = "U8", .shape = "[3]", .span = 4 },                      .{ .dtype = "BOOL", .shape = "[4]", .span = 3 },
        .{ .dtype = "I64", .shape = "[2]", .span = 8 },                     .{ .dtype = "F64", .shape = "[1]", .span = 16 },
        .{ .dtype = "F8_E4M3", .shape = "[2,2]", .span = 5 },               .{ .dtype = "I32", .shape = "[]", .span = 8 },
        .{ .dtype = "U16", .shape = "[4611686018427387904,4]", .span = 0 },
    };
    for (bad) |case| try t.expectError(error.InvalidCheckpoint, open(case));
}

test "safetensors dtype: an unknown dtype may keep any span, but not a shape whose count overflows" {
    try open(.{ .dtype = "X9", .shape = "[3]", .span = 5 });
    try t.expectError(error.InvalidCheckpoint, open(.{ .dtype = "X9", .shape = "[4294967296,4294967296,16]", .span = 8 }));
    try t.expectError(error.InvalidCheckpoint, open(.{ .dtype = "F4", .shape = "[18446744073709551615,2]", .span = 8 }));
}
