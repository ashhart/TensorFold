//! Which records of core's FITQ 2.0 reader the EXL3 kernels take: their own units and rotations of 128, no others.
const std = @import("std");
const core = @import("core");
const exl3 = @import("cuda").exl3;

const t = std.testing;
const codes = core.fitq.v2.codes;
const admit = exl3.fitq2_tiles.admit;
const Record = std.meta.Elem(@FieldType(core.fitq.v2.Head, "records"));

fn record(code: codes.Code) Record {
    return .{ .name = "w", .kind = .@"packed", .layer = 0, .role = "core", .rank = 2, .shape = .{ 256, 384 } ++ @as([@typeInfo(@FieldType(Record, "shape")).array.len - 2]usize, @splat(1)), .code2 = code, .unit = code.spec().unit32(), .rot_in = 128, .rot_out = 128 };
}

test "FITQ 2.0 admission: each width the kernels hold is taken under its format's unit" {
    for ([_]codes.Code{ .fq2, .fq2p5, .fq4, .fq6 }, [_]u32{ 4, 5, 8, 12 }) |code, h| {
        try t.expectEqual(exl3.fitq + h, try admit(&record(code)));
        try t.expectEqual(code.spec().unit32(), exl3.fitq2_tiles.unit(exl3.fitq + h).?);
    }
    try t.expectError(error.UnsupportedExl3Width, admit(&record(.fq3)));
    var r = record(.fq4);
    r.kind = .plain8;
    r.code2 = null;
    r.unit = 0;
    r.rot_out = 1;
    try t.expectEqual(exl3.fitq + 16, try admit(&r));
}

test "FITQ 2.0 admission: a record's own unit is refused, since the kernels would apply the format's" {
    var r = record(.fq4);
    const s = codes.Code.fq4.spec();
    r.unit = 0.125; // exact, normal and positive, so the reader takes it
    try t.expectEqual(@as(u32, 0xc1322000), @as(u32, @bitCast(codes.weight(s, 0, r.unit32(), 3.125))));
    try t.expectEqual(@as(u32, 0xc12b4889), @as(u32, @bitCast(codes.weight(s, 0, s.unit32(), 3.125))));
    try t.expectError(error.UnsupportedFitqUnit, admit(&r));
}

test "FITQ 2.0 admission: rotations and shapes other than whole blocks of 128 are refused" {
    for ([_][2]usize{ .{ 64, 128 }, .{ 128, 64 }, .{ 1, 128 }, .{ 128, 1 }, .{ 128, 256 } }) |rot| {
        var r = record(.fq4);
        r.rot_in, r.rot_out = rot;
        try t.expectError(error.UnsupportedFitqRotation, admit(&r));
    }
    var plain = record(.fq4);
    plain.kind = .plain8; // the head's outputs are not rotated
    try t.expectError(error.UnsupportedFitqRotation, admit(&plain));
    var narrow = record(.fq4);
    narrow.shape[0] = 144;
    try t.expectError(error.Exl3Shape, admit(&narrow));
    narrow = record(.fq4);
    narrow.kind = .exact;
    try t.expectError(error.UnsupportedExl3Width, admit(&narrow));
}
