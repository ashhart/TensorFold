//! OrderedDict reductions allocate mutable dictionaries under the same budget as EMPTY_DICT.
const std = @import("std");
const torch = @import("torch_pth.zig");

fn int(bytes: []u8, value: u32) void {
    std.mem.writeInt(u32, bytes[0..4], value, .little);
}

/// One stored ZIP member, archive/data.pkl, sufficient for the restricted checkpoint reader.
fn archive(a: std.mem.Allocator, pickle: []const u8) ![]u8 {
    const name = "archive/data.pkl";
    const size: u32 = @intCast(pickle.len);
    const crc = std.hash.Crc32.hash(pickle);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var local: [30]u8 = @splat(0);
    @memcpy(local[0..4], "PK\x03\x04");
    local[4] = 20;
    int(local[14..18], crc);
    int(local[18..22], size);
    int(local[22..26], size);
    local[26] = name.len;
    try out.appendSlice(a, &local);
    try out.appendSlice(a, name);
    try out.appendSlice(a, pickle);
    const cd: u32 = @intCast(out.items.len);
    var central: [46]u8 = @splat(0);
    @memcpy(central[0..4], "PK\x01\x02");
    central[4] = 20;
    central[6] = 20;
    int(central[16..20], crc);
    int(central[20..24], size);
    int(central[24..28], size);
    central[28] = name.len;
    try out.appendSlice(a, &central);
    try out.appendSlice(a, name);
    const cd_size: u32 = @intCast(out.items.len - cd);
    var end: [22]u8 = @splat(0);
    @memcpy(end[0..4], "PK\x05\x06");
    end[8] = 1;
    end[10] = 1;
    int(end[12..16], cd_size);
    int(end[16..20], cd);
    try out.appendSlice(a, &end);
    return out.toOwnedSlice(a);
}

test "pickle mutable-container cap includes OrderedDict REDUCE, even when a root key is replaced" {
    const t = std.testing;
    const a = t.allocator;
    var pickle: std.ArrayList(u8) = .empty;
    defer pickle.deinit(a);
    try pickle.appendSlice(a, "\x80\x02}X\x01\x00\x00\x00kccollections\nOrderedDict\nq\x00)Rs");
    for (0..69_999) |_| try pickle.appendSlice(a, "X\x01\x00\x00\x00kh\x00)Rs");
    try pickle.append(a, '.');
    const bytes = try archive(a, pickle.items);
    defer a.free(bytes);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "state.pt", .data = bytes });
    const path = try tmp.dir.realPathFileAlloc(t.io, "state.pt", a);
    defer a.free(path);
    if (torch.Archive.openNested(a, t.io, path)) |value| {
        var opened = value;
        opened.close();
        return error.ContainerBudgetNotEnforced;
    } else |err| try t.expectEqual(error.PickleBudgetExceeded, err);
}
