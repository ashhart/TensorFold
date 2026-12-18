//! A FITQ 1.0 model folder as a checkpoint: `exact` records are ordinary tensors, the coded ones are looked up by name.
const std = @import("std");
pub const format = @import("fitq.zig");
const fitq = format;
const Checkpoint = @import("checkpoint.zig").Checkpoint;

/// `dir`/model.fitq in one mapping, with every header, layout, integrity and value check run.
pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Checkpoint {
    const path = try std.fs.path.join(gpa, &.{ dir, fitq.folder.model_filename });
    defer gpa.free(path);
    var why: fitq.Why = .{};
    var file = fitq.File.open(gpa, io, path, .{ .why = &why }) catch |e| {
        std.log.warn("{s}: {s}", .{ path, why.text() });
        return e;
    };
    errdefer file.close(io);
    var ck: Checkpoint = .{ .gpa = gpa, .io = io, .fitq = file.index };
    try ck.files.append(gpa, file.base);
    return ck;
}

test "FITQ checkpoint: exact records answer get, coded ones stay in the index, a flipped byte is refused" {
    const t = std.testing;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", arena.allocator());
    var f = try @import("fitq_fixture.zig").standard(arena.allocator());
    try tmp.dir.writeFile(t.io, .{ .sub_path = fitq.folder.model_filename, .data = try f.image(.{}) });
    {
        var ck = try open(t.allocator, t.io, dir);
        defer ck.close();
        const x = try ck.get("x.bf16");
        try t.expect(x.is(.bf16, &.{ 2, 3 }));
        try t.expectEqualSlices(u8, f.part("x.bf16", "data"), x.bytes);
        const packed_rows = ck.fitq.?.find("m.t4") orelse return error.TestUnexpectedResult;
        try t.expectEqualSlices(u8, f.part("m.t4", "streams"), packed_rows.parts.streams);
    }
    try tmp.dir.writeFile(t.io, .{ .sub_path = fitq.folder.model_filename, .data = try f.image(.{ .flip = .{ "x.bf16", "data", 0 } }) });
    if (open(t.allocator, t.io, dir)) |opened| {
        var ck = opened;
        ck.close();
        return error.TestExpectedError;
    } else |_| {}
}
