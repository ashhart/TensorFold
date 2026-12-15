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

/// The tensors `openNested` names in a one-member archive of `pickle`, the reader's own memory taken from `gpa`.
fn nestedCount(gpa: std.mem.Allocator, pickle: []const u8) !u32 {
    const t = std.testing;
    const bytes = try archive(t.allocator, pickle);
    defer t.allocator.free(bytes);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "state.pt", .data = bytes });
    const path = try tmp.dir.realPathFileAlloc(t.io, "state.pt", t.allocator);
    defer t.allocator.free(path);
    var opened = try torch.Archive.openNested(gpa, t.io, path);
    defer opened.close();
    return opened.tensors.count();
}

/// Nine dict levels: each level's `fan` keys all name the one memoised dict below it, and the last level holds None.
fn sharedLevels(a: std.mem.Allocator, fan: u8) ![]u8 {
    var p: std.ArrayList(u8) = .empty;
    errdefer p.deinit(a);
    try p.appendSlice(a, "\x80\x02");
    for (0..9) |level| {
        try p.appendSlice(a, &.{ '}', 'q', @intCast(level), '(' });
        if (level < 8) try p.appendSlice(a, "X\x01\x00\x00\x00a");
    }
    for (0..fan) |i| try p.appendSlice(a, &.{ 'X', 1, 0, 0, 0, 'a' + @as(u8, @intCast(i)), 'N' });
    try p.append(a, 'u');
    var below: u8 = 8;
    while (below > 0) : (below -= 1) {
        for (1..fan) |i| try p.appendSlice(a, &.{ 'X', 1, 0, 0, 0, 'a' + @as(u8, @intCast(i)), 'h', below });
        try p.append(a, 'u');
    }
    try p.append(a, '.');
    return p.toOwnedSlice(a);
}

test "a nested root's shared dicts are walked under an entry budget, not once for every path that reaches them" {
    const a = std.testing.allocator;
    const two = try sharedLevels(a, 2);
    defer a.free(two);
    try std.testing.expectEqual(@as(u32, 0), try nestedCount(a, two));
    const six = try sharedLevels(a, 6);
    defer a.free(six);
    try std.testing.expectError(error.PickleBudgetExceeded, nestedCount(a, six));
}

/// A root of one `key_len`-byte key over `n` entries named "d": each None, or each the one memoised empty dict.
fn longKeyOver(a: std.mem.Allocator, key_len: u32, n: usize, dicts: bool) ![]u8 {
    var p: std.ArrayList(u8) = .empty;
    errdefer p.deinit(a);
    var len: [4]u8 = undefined;
    int(&len, key_len);
    try p.appendSlice(a, "\x80\x02}(X");
    try p.appendSlice(a, &len);
    try p.appendNTimes(a, 'k', key_len);
    try p.appendSlice(a, "}(");
    for (0..n) |i| {
        try p.appendSlice(a, "X\x01\x00\x00\x00d");
        try p.appendSlice(a, if (!dicts) "N" else if (i == 0) "}q\x00" else "h\x00");
    }
    try p.appendSlice(a, "uu.");
    return p.toOwnedSlice(a);
}

test "a nested root joins names for tensors and dicts only, and refuses joined names past the pickle's own byte cap" {
    const a = std.testing.allocator;
    const mib = 1 << 20;
    const plain = try longKeyOver(a, mib, 32, false);
    defer a.free(plain);
    const room = try a.alloc(u8, 16 * mib);
    defer a.free(room);
    var fixed: std.heap.FixedBufferAllocator = .init(room);
    try std.testing.expectEqual(@as(u32, 0), try nestedCount(fixed.allocator(), plain));
    const dicts = try longKeyOver(a, mib, 64, true);
    defer a.free(dicts);
    try std.testing.expectError(error.PickleBudgetExceeded, nestedCount(a, dicts));
}
