const std = @import("std");
const testing = std.testing;
const Io = std.Io;
const store_mod = @import("store.zig");
const Store = store_mod.Store;
const key_a: store_mod.BlockKey = @splat(1);
const key_b: store_mod.BlockKey = @splat(2);
const key_c: store_mod.BlockKey = @splat(3);
const key_d: store_mod.BlockKey = @splat(4);
const payload = "fault-test-block";
const block_bytes = store_mod.header_size + payload.len;
const giant: [148]u8 = @splat(0xaa);
const half_u64: u64 = 9223372036854775807;

var deny_open = false;
var deny_read = false;
var deny_delete = false;
var deny_stat = false;
var deny_rename = false;
var remove_on_stat = false;
var open_attempts: usize = 0;
var read_attempts: usize = 0;
var delete_attempts: usize = 0;
var stat_attempts: usize = 0;
var size_override_a: ?u64 = null;
var size_override_b: ?u64 = null;
var size_override_c: ?u64 = null;
var size_override_tmp: ?u64 = null;

fn openFile(userdata: ?*anyopaque, dir: Io.Dir, name: []const u8, options: Io.Dir.OpenFileOptions) Io.File.OpenError!Io.File {
    if (deny_open and std.mem.endsWith(u8, name, ".kvb")) {
        open_attempts += 1;
        return error.AccessDenied;
    }
    return testing.io.vtable.dirOpenFile(userdata, dir, name, options);
}

fn readPositional(userdata: ?*anyopaque, file: Io.File, data: []const []u8, offset: u64) Io.File.ReadPositionalError!usize {
    if (deny_read) {
        read_attempts += 1;
        return error.InputOutput;
    }
    return testing.io.vtable.fileReadPositional(userdata, file, data, offset);
}

fn deleteFile(userdata: ?*anyopaque, dir: Io.Dir, name: []const u8) Io.Dir.DeleteFileError!void {
    if (deny_delete and std.mem.endsWith(u8, name, ".kvb")) {
        delete_attempts += 1;
        return error.AccessDenied;
    }
    return testing.io.vtable.dirDeleteFile(userdata, dir, name);
}

fn overrideSizeForName(name: []const u8) ?u64 {
    if (size_override_tmp) |sz| {
        if (std.mem.endsWith(u8, name, ".tmp")) return sz;
    }
    const name_a = store_mod.blockFileName(key_a);
    if (size_override_a) |sz| {
        if (std.mem.eql(u8, name, &name_a)) return sz;
    }
    const name_b = store_mod.blockFileName(key_b);
    if (size_override_b) |sz| {
        if (std.mem.eql(u8, name, &name_b)) return sz;
    }
    const name_c = store_mod.blockFileName(key_c);
    if (size_override_c) |sz| {
        if (std.mem.eql(u8, name, &name_c)) return sz;
    }
    return null;
}

fn statFile(userdata: ?*anyopaque, dir: Io.Dir, name: []const u8, options: Io.Dir.StatFileOptions) Io.Dir.StatFileError!Io.File.Stat {
    if (std.mem.endsWith(u8, name, ".kvb")) stat_attempts += 1;
    if (remove_on_stat and std.mem.endsWith(u8, name, ".kvb")) {
        dir.deleteFile(testing.io, name) catch return error.Unexpected;
        return error.FileNotFound;
    }
    if (deny_stat and std.mem.endsWith(u8, name, ".kvb")) return error.AccessDenied;
    var stat = try testing.io.vtable.dirStatFile(userdata, dir, name, options);
    if (overrideSizeForName(name)) |override_sz| stat.size = override_sz;
    return stat;
}

fn renameFile(userdata: ?*anyopaque, old: Io.Dir, src: []const u8, new: Io.Dir, dst: []const u8) Io.Dir.RenameError!void {
    if (deny_rename) return error.AccessDenied;
    return testing.io.vtable.dirRename(userdata, old, src, new, dst);
}

fn faultTable() Io.VTable {
    var table = testing.io.vtable.*;
    table.dirOpenFile = openFile;
    table.fileReadPositional = readPositional;
    table.dirDeleteFile = deleteFile;
    table.dirStatFile = statFile;
    table.dirRename = renameFile;
    return table;
}

fn clearOverrides() void {
    size_override_a = null;
    size_override_b = null;
    size_override_c = null;
    size_override_tmp = null;
}

fn diskUsage(dir: Io.Dir) !u64 {
    var total: u64 = 0;
    var it = dir.iterate();
    while (try it.next(testing.io)) |entry| {
        if (entry.kind != .file or std.mem.eql(u8, entry.name, ".kv-brain.lock")) continue;
        total += (try dir.statFile(testing.io, entry.name, .{})).size;
    }
    return total;
}

fn expectAccounting(store: *Store, expected: u64, count: usize) !void {
    try testing.expectEqual(expected, try diskUsage(store.dir));
    try testing.expectEqual(expected, store.usedBytes());
    try testing.expectEqual(count, store.blockCount());
}

fn expectPayload(store: *Store, key: store_mod.BlockKey) !void {
    var hit = (try store.get(testing.allocator, key)).hit;
    defer hit.deinit();
    try testing.expectEqualStrings(payload, hit.payload);
}

fn corrupt(store: *Store, key: store_mod.BlockKey) !void {
    const name = store_mod.blockFileName(key);
    try store.dir.writeFile(testing.io, .{ .sub_path = &name, .data = &giant });
}

fn expectOpenError(io: Io, parent: Io.Dir, sub: []const u8, config: store_mod.Config, expected: anyerror) !void {
    if (Store.openAt(testing.allocator, io, parent, sub, config)) |opened| {
        var s = opened;
        s.deinit();
        return error.TestExpectedError;
    } else |err| try testing.expectEqual(expected, err);
}

test "generic read error on oversized block refuses other keys, rolls back failed repair, and repairs cleanly" {
    for ([_]bool{ true, false }) |unlink_corrupt| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const table = faultTable();
        const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
        var store = try Store.openAt(testing.allocator, io, tmp.dir, "readerr", .{
            .max_bytes = 220,
            .max_block_payload_bytes = 32,
            .unlink_corrupt_on_read = unlink_corrupt,
        });
        defer store.deinit();
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        try expectAccounting(&store, 100, 1);
        try corrupt(&store, key_a);
        deny_open = true;
        defer deny_open = false;
        deny_stat = true;
        defer deny_stat = false;
        deny_delete = true;
        defer deny_delete = false;
        open_attempts = 0;
        stat_attempts = 0;
        delete_attempts = 0;
        try testing.expectEqual(store_mod.MissReason.io_error, (try store.get(testing.allocator, key_a)).miss);
        try testing.expect(open_attempts > 0);
        try testing.expectEqual(@as(usize, 0), delete_attempts);
        try testing.expectEqual(@as(u64, 148), try diskUsage(store.dir));
        const admission = try store.put(key_b, payload);
        const physical = try diskUsage(store.dir);
        if (admission != .budget_exceeded or physical > 220) {
            std.debug.print("generic-read-error admission={s}; physical={d}B; budget=220B; unknown={d}\n", .{
                @tagName(admission),
                physical,
                store.unknown_size_entries,
            });
        }
        try testing.expectEqual(@as(u64, 148), physical);
        try testing.expect(physical <= 220);
        try testing.expectEqual(store_mod.PutStatus.budget_exceeded, admission);
        try testing.expect(!store.contains(key_b));
        try testing.expect(stat_attempts > 0);
        try testing.expectEqual(@as(usize, 1), store.unknown_size_entries);
        try testing.expectEqual(std.math.maxInt(u64), store.usedBytes());
        try testing.expect(store.pin(key_a));
        deny_rename = true;
        defer deny_rename = false;
        try testing.expectError(error.AccessDenied, store.put(key_a, payload));
        try testing.expectEqual(@as(usize, 1), store.unknown_size_entries);
        try testing.expectEqual(std.math.maxInt(u64), store.usedBytes());
        try testing.expectEqual(@as(u64, 148), try diskUsage(store.dir));
        try testing.expectEqual(store_mod.PutStatus.budget_exceeded, try store.put(key_b, payload));
        try testing.expectEqual(@as(u64, 148), try diskUsage(store.dir));
        deny_rename = false;
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        try testing.expectEqual(@as(usize, 0), store.unknown_size_entries);
        try testing.expectEqual(@as(u32, 1), store.pinCount(key_a));
        try expectAccounting(&store, 100, 1);
        deny_open = false;
        deny_stat = false;
        deny_delete = false;
        try expectPayload(&store, key_a);
        try testing.expectEqual(store_mod.PutStatus.already_present, try store.put(key_a, payload));
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_b, payload));
        try expectAccounting(&store, 200, 2);
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_c, payload));
        try expectAccounting(&store, 200, 2);
        try testing.expect(store.contains(key_a));
        try testing.expect(!store.contains(key_b));
        try testing.expectEqual(@as(u64, 1), store.telemetry.evictions);
        try testing.expectEqual(@as(u64, 100), store.telemetry.bytes_evicted);
        try expectPayload(&store, key_a);
        try expectPayload(&store, key_c);
    }
}

test "generic read error reconciles exact stat size, clears only on FileNotFound, and handles unindexed keys" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const table = faultTable();
    const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
    {
        var store = try Store.openAt(testing.allocator, io, tmp.dir, "stat_ok", .{
            .max_bytes = 220,
            .max_block_payload_bytes = 32,
        });
        defer store.deinit();
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        try corrupt(&store, key_a);
        deny_open = true;
        defer deny_open = false;
        deny_delete = true;
        defer deny_delete = false;
        stat_attempts = 0;
        delete_attempts = 0;
        try testing.expectEqual(store_mod.MissReason.io_error, (try store.get(testing.allocator, key_a)).miss);
        try testing.expect(stat_attempts > 0);
        try testing.expectEqual(@as(usize, 0), delete_attempts);
        try testing.expectEqual(@as(usize, 0), store.unknown_size_entries);
        try expectAccounting(&store, 148, 1);
        try testing.expectEqual(store_mod.PutStatus.budget_exceeded, try store.put(key_b, payload));
        try expectAccounting(&store, 148, 1);
        deny_delete = false;
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_b, payload));
        try expectAccounting(&store, 100, 1);
        try testing.expectEqual(@as(u64, 148), store.telemetry.bytes_evicted);
    }
    {
        var store = try Store.openAt(testing.allocator, io, tmp.dir, "io_midread", .{
            .max_bytes = 220,
            .max_block_payload_bytes = 32,
        });
        defer store.deinit();
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        try corrupt(&store, key_a);
        deny_read = true;
        defer deny_read = false;
        deny_stat = true;
        defer deny_stat = false;
        read_attempts = 0;
        try testing.expectEqual(store_mod.MissReason.io_error, (try store.get(testing.allocator, key_a)).miss);
        try testing.expect(read_attempts > 0);
        try testing.expectEqual(@as(usize, 1), store.unknown_size_entries);
        try testing.expectEqual(store_mod.PutStatus.budget_exceeded, try store.put(key_b, payload));
        deny_stat = false;
        try testing.expectEqual(store_mod.MissReason.io_error, (try store.get(testing.allocator, key_a)).miss);
        try testing.expectEqual(@as(usize, 0), store.unknown_size_entries);
        try expectAccounting(&store, 148, 1);
        remove_on_stat = true;
        defer remove_on_stat = false;
        try testing.expectEqual(store_mod.MissReason.io_error, (try store.get(testing.allocator, key_a)).miss);
        try testing.expectEqual(@as(usize, 0), store.unknown_size_entries);
        try expectAccounting(&store, 0, 0);
    }
    {
        var store = try Store.openAt(testing.allocator, io, tmp.dir, "unindexed", .{
            .max_bytes = 220,
            .max_block_payload_bytes = 32,
        });
        defer store.deinit();
        try corrupt(&store, key_a);
        deny_open = true;
        defer deny_open = false;
        deny_stat = true;
        defer deny_stat = false;
        try testing.expectEqual(store_mod.MissReason.io_error, (try store.get(testing.allocator, key_a)).miss);
        try testing.expect(store.contains(key_a));
        try testing.expectEqual(@as(usize, 1), store.unknown_size_entries);
        try testing.expectEqual(store_mod.PutStatus.budget_exceeded, try store.put(key_b, payload));
        try testing.expectEqual(@as(u64, 148), try diskUsage(store.dir));
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        try testing.expectEqual(@as(usize, 0), store.unknown_size_entries);
        try expectAccounting(&store, 100, 1);
    }
}

test "result allocator OOM reconciles retained corruption before admission and same-key repair" {
    for ([_]bool{ true, false }) |stat_fails| {
        for ([_]bool{ true, false }) |unlink_corrupt| {
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            const table = faultTable();
            const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
            var store = try Store.openAt(testing.allocator, io, tmp.dir, "result_oom", .{
                .max_bytes = 220,
                .max_block_payload_bytes = 32,
                .unlink_corrupt_on_read = unlink_corrupt,
            });
            defer store.deinit();
            try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
            try expectAccounting(&store, 100, 1);
            try corrupt(&store, key_a);
            deny_stat = stat_fails;
            defer deny_stat = false;
            deny_delete = true;
            defer deny_delete = false;
            stat_attempts = 0;
            delete_attempts = 0;
            var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
            try testing.expectError(error.OutOfMemory, store.get(failing.allocator(), key_a));
            try testing.expect(failing.has_induced_failure);
            try testing.expectEqual(@as(usize, 0), delete_attempts);
            try testing.expectEqual(@as(u64, 148), try diskUsage(store.dir));
            const admission = try store.put(key_b, payload);
            const physical = try diskUsage(store.dir);
            if (admission != .budget_exceeded or physical > 220) {
                std.debug.print("result-OOM admission={s}; physical={d}B; budget=220B; unknown={d}\n", .{
                    @tagName(admission),
                    physical,
                    store.unknown_size_entries,
                });
            }
            try testing.expect(physical <= 220);
            try testing.expectEqual(@as(u64, 148), physical);
            try testing.expectEqual(store_mod.PutStatus.budget_exceeded, admission);
            try testing.expect(!store.contains(key_b));
            try testing.expect(stat_attempts > 0);
            const unknown: usize = @intFromBool(stat_fails);
            const charged: u64 = if (stat_fails) std.math.maxInt(u64) else 148;
            try testing.expectEqual(unknown, store.unknown_size_entries);
            try testing.expectEqual(charged, store.usedBytes());
            try testing.expectEqual(@as(usize, 1), store.blockCount());
            try testing.expect(store.pin(key_a));
            deny_rename = true;
            defer deny_rename = false;
            try testing.expectError(error.AccessDenied, store.put(key_a, payload));
            try testing.expectEqual(unknown, store.unknown_size_entries);
            try testing.expectEqual(charged, store.usedBytes());
            try testing.expectEqual(@as(u32, 1), store.pinCount(key_a));
            try testing.expectEqual(@as(u64, 148), try diskUsage(store.dir));
            try testing.expectEqual(store_mod.PutStatus.budget_exceeded, try store.put(key_b, payload));
            try testing.expectEqual(@as(u64, 148), try diskUsage(store.dir));
            deny_rename = false;
            try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
            try testing.expectEqual(@as(usize, 0), store.unknown_size_entries);
            try testing.expectEqual(@as(u32, 1), store.pinCount(key_a));
            try expectAccounting(&store, 100, 1);
            deny_stat = false;
            deny_delete = false;
            try expectPayload(&store, key_a);
            try testing.expectEqual(store_mod.PutStatus.already_present, try store.put(key_a, payload));
            try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_b, payload));
            try expectAccounting(&store, 200, 2);
            try expectPayload(&store, key_b);
        }
    }
}

test "scan file-size overflow returns recoverable error without trap and releases lock" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    {
        var seed = try Store.openAt(testing.allocator, testing.io, tmp.dir, "overflow", .{});
        defer seed.deinit();
        _ = try seed.put(key_a, payload);
        _ = try seed.put(key_b, payload);
        _ = try seed.put(key_c, payload);
    }
    const table = faultTable();
    const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
    defer clearOverrides();
    size_override_a = half_u64;
    size_override_b = half_u64;
    size_override_c = 2;
    try expectOpenError(io, tmp.dir, "overflow", .{ .max_bytes = 0 }, error.Overflow);
    try expectOpenError(io, tmp.dir, "overflow", .{}, error.Overflow);
    size_override_c = 1;
    {
        var exact = try Store.openAt(testing.allocator, io, tmp.dir, "overflow", .{
            .max_bytes = std.math.maxInt(u64),
        });
        defer exact.deinit();
        try testing.expectEqual(std.math.maxInt(u64), exact.usedBytes());
        try testing.expectEqual(@as(usize, 3), exact.blockCount());
    }
    {
        var sub = try tmp.dir.openDir(testing.io, "overflow", .{ .iterate = true });
        defer sub.close(testing.io);
        try sub.writeFile(testing.io, .{ .sub_path = "stray.tmp", .data = "x" });
    }
    size_override_c = 0;
    size_override_tmp = 2;
    try expectOpenError(io, tmp.dir, "overflow", .{
        .max_bytes = 0,
        .unlink_stray_tmp_on_open = false,
    }, error.Overflow);
    clearOverrides();
    {
        var recovered = try Store.openAt(testing.allocator, io, tmp.dir, "overflow", .{});
        defer recovered.deinit();
        try expectAccounting(&recovered, block_bytes * 3, 3);
    }
    size_override_a = half_u64;
    size_override_b = half_u64;
    size_override_c = 1;
    var zero = try Store.openAt(testing.allocator, io, tmp.dir, "overflow", .{ .max_bytes = 0 });
    defer zero.deinit();
    try testing.expectEqual(@as(u64, 0), zero.usedBytes());
    try testing.expectEqual(@as(usize, 0), zero.blockCount());
    try testing.expectEqual(@as(u64, 3), zero.telemetry.evictions);
    try testing.expectEqual(std.math.maxInt(u64), zero.telemetry.bytes_evicted);
}

test "runtime reconciliation above u64 max never traps, wraps, or undercounts after eviction" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    {
        var seed = try Store.openAt(testing.allocator, testing.io, tmp.dir, "runtime_u64", .{});
        defer seed.deinit();
        _ = try seed.put(key_a, payload);
        _ = try seed.put(key_b, payload);
        _ = try seed.put(key_c, payload);
    }
    const table = faultTable();
    const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
    defer clearOverrides();
    size_override_a = half_u64;
    size_override_b = half_u64;
    size_override_c = 1;
    var store = try Store.openAt(testing.allocator, io, tmp.dir, "runtime_u64", .{
        .max_bytes = std.math.maxInt(u64),
        .max_block_payload_bytes = 32,
        .unlink_corrupt_on_read = false,
    });
    defer store.deinit();
    try testing.expectEqual(std.math.maxInt(u64), store.usedBytes());
    try testing.expect(store.pin(key_a));
    try testing.expect(store.pin(key_b));
    try corrupt(&store, key_c);
    size_override_c = 100;
    try testing.expectEqual(store_mod.MissReason.oversized_file, (try store.get(testing.allocator, key_c)).miss);
    try testing.expectEqual(std.math.maxInt(u64), store.usedBytes());
    deny_delete = true;
    defer deny_delete = false;
    try testing.expectEqual(store_mod.PutStatus.budget_exceeded, try store.put(key_d, payload));
    deny_delete = false;
    try testing.expectEqual(@as(usize, 1), store.evictToBudget());
    try testing.expect(!store.contains(key_c));
    try testing.expectEqual(@as(usize, 2), store.blockCount());
    try testing.expectEqual(half_u64 + half_u64, store.usedBytes());
    try testing.expectEqual(store_mod.PutStatus.budget_exceeded, try store.put(key_c, payload));
    try testing.expect(store.unpin(key_a));
    try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_c, payload));
    try testing.expect(!store.contains(key_a));
    try testing.expectEqual(half_u64 + block_bytes, store.usedBytes());
}
