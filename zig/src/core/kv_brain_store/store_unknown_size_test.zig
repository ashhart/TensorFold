const std = @import("std");
const testing = std.testing;
const Io = std.Io;
const store_mod = @import("store.zig");
const Store = store_mod.Store;
const key_a: store_mod.BlockKey = @splat(1);
const key_b: store_mod.BlockKey = @splat(2);
const key_c: store_mod.BlockKey = @splat(3);
const payload = "fault-test-block";
const block_bytes = store_mod.header_size + payload.len;
const giant: [148]u8 = @splat(0xaa);

var deny_delete = false;
var deny_stat = false;
var deny_rename = false;
var remove_on_stat = false;
var delete_attempts: usize = 0;
var stat_attempts: usize = 0;

fn deleteFile(userdata: ?*anyopaque, dir: Io.Dir, name: []const u8) Io.Dir.DeleteFileError!void {
    if (deny_delete and std.mem.endsWith(u8, name, ".kvb")) {
        delete_attempts += 1;
        return error.AccessDenied;
    }
    return testing.io.vtable.dirDeleteFile(userdata, dir, name);
}

fn statFile(userdata: ?*anyopaque, dir: Io.Dir, name: []const u8, options: Io.Dir.StatFileOptions) Io.Dir.StatFileError!Io.File.Stat {
    if (remove_on_stat and std.mem.endsWith(u8, name, ".kvb")) {
        dir.deleteFile(testing.io, name) catch return error.Unexpected;
        return error.FileNotFound;
    }
    if (deny_stat and std.mem.endsWith(u8, name, ".kvb")) {
        stat_attempts += 1;
        return error.AccessDenied;
    }
    return testing.io.vtable.dirStatFile(userdata, dir, name, options);
}

fn renameFile(userdata: ?*anyopaque, old: Io.Dir, src: []const u8, new: Io.Dir, dst: []const u8) Io.Dir.RenameError!void {
    if (deny_rename) return error.AccessDenied;
    return testing.io.vtable.dirRename(userdata, old, src, new, dst);
}

fn faultTable() Io.VTable {
    var table = testing.io.vtable.*;
    table.dirDeleteFile = deleteFile;
    table.dirStatFile = statFile;
    table.dirRename = renameFile;
    return table;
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

test "oversized block with denied unlink and stat refuses another key then repairs atomically" {
    for ([_]bool{ true, false }) |unlink_corrupt| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const table = faultTable();
        const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
        var store = try Store.openAt(testing.allocator, io, tmp.dir, "unknown", .{
            .max_bytes = 220,
            .max_block_payload_bytes = 32,
            .unlink_corrupt_on_read = unlink_corrupt,
        });
        defer store.deinit();
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        try expectAccounting(&store, 100, 1);
        try corrupt(&store, key_a);
        deny_delete = true;
        defer deny_delete = false;
        deny_stat = true;
        defer deny_stat = false;
        delete_attempts = 0;
        stat_attempts = 0;
        try testing.expectEqual(store_mod.MissReason.oversized_file, (try store.get(testing.allocator, key_a)).miss);
        try testing.expectEqual(unlink_corrupt, delete_attempts > 0);
        try testing.expect(stat_attempts > 0);
        try testing.expectEqual(@as(u64, 148), try diskUsage(store.dir));
        const admission = try store.put(key_b, payload);
        const physical = try diskUsage(store.dir);
        if (admission != .budget_exceeded or physical > 220) {
            std.debug.print("different-key admission={s}; physical={d}B; budget=220B\n", .{ @tagName(admission), physical });
        }
        try testing.expectEqual(@as(u64, 148), physical);
        try testing.expect(physical <= 220);
        try testing.expectEqual(store_mod.PutStatus.budget_exceeded, admission);
        try testing.expect(!store.contains(key_b));
        try testing.expect(store.pin(key_a));
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        // The field check keeps this behavior regression runnable against the earlier store implementation.
        if (@hasField(Store, "unknown_size_entries")) try testing.expectEqual(@as(usize, 0), store.unknown_size_entries);
        try testing.expectEqual(@as(u32, 1), store.pinCount(key_a));
        try expectAccounting(&store, 100, 1);
        try expectPayload(&store, key_a);
        try testing.expectEqual(store_mod.PutStatus.already_present, try store.put(key_a, payload));
        deny_delete = false;
        deny_stat = false;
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

test "failed atomic repair retains unknown size and refuses admissions until publication succeeds" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const table = faultTable();
    const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
    var store = try Store.openAt(testing.allocator, io, tmp.dir, "rollback", .{
        .max_bytes = 220,
        .max_block_payload_bytes = 32,
    });
    defer store.deinit();
    _ = try store.put(key_a, payload);
    try corrupt(&store, key_a);
    deny_delete = true;
    defer deny_delete = false;
    deny_stat = true;
    defer deny_stat = false;
    for (0..2) |_| {
        try testing.expectEqual(store_mod.MissReason.oversized_file, (try store.get(testing.allocator, key_a)).miss);
        try testing.expectEqual(@as(usize, 1), store.unknown_size_entries);
        try testing.expectEqual(std.math.maxInt(u64), store.usedBytes());
    }
    deny_rename = true;
    defer deny_rename = false;
    try testing.expectError(error.AccessDenied, store.put(key_a, payload));
    try testing.expectEqual(@as(usize, 1), store.unknown_size_entries);
    try testing.expectEqual(@as(u64, 148), try diskUsage(store.dir));
    try testing.expectEqual(store_mod.PutStatus.budget_exceeded, try store.put(key_b, payload));
    try testing.expectEqual(@as(u64, 1), store.telemetry.writes);
    try testing.expectEqual(@as(u64, 148), try diskUsage(store.dir));
    deny_rename = false;
    try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
    try testing.expectEqual(@as(usize, 0), store.unknown_size_entries);
    try expectAccounting(&store, 100, 1);
    try expectPayload(&store, key_a);
}

test "unknown size clears on exact stat, unlink, confirmed absence, readable data, or eviction" {
    const Recovery = enum { stat, unlink, missing_stat, missing_read, valid_read, short_read, eviction };
    for (std.enums.values(Recovery)) |recovery| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const table = faultTable();
        const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
        var store = try Store.openAt(testing.allocator, io, tmp.dir, "reconcile", .{
            .max_bytes = 220,
            .max_block_payload_bytes = 32,
        });
        defer store.deinit();
        _ = try store.put(key_a, payload);
        try corrupt(&store, key_a);
        deny_delete = true;
        defer deny_delete = false;
        deny_stat = true;
        defer deny_stat = false;
        try testing.expectEqual(store_mod.MissReason.oversized_file, (try store.get(testing.allocator, key_a)).miss);
        try testing.expectEqual(@as(usize, 1), store.unknown_size_entries);
        var expected_bytes: u64 = 0;
        var expected_count: usize = 0;
        switch (recovery) {
            .stat => {
                deny_stat = false;
                try testing.expectEqual(store_mod.MissReason.oversized_file, (try store.get(testing.allocator, key_a)).miss);
                expected_bytes = 148;
                expected_count = 1;
            },
            .unlink => {
                deny_delete = false;
                try testing.expectEqual(store_mod.MissReason.oversized_file, (try store.get(testing.allocator, key_a)).miss);
            },
            .missing_stat => {
                remove_on_stat = true;
                defer remove_on_stat = false;
                try testing.expectEqual(store_mod.MissReason.oversized_file, (try store.get(testing.allocator, key_a)).miss);
            },
            .missing_read => {
                const name = store_mod.blockFileName(key_a);
                try store.dir.deleteFile(testing.io, &name);
                try testing.expectEqual(store_mod.MissReason.not_found, (try store.get(testing.allocator, key_a)).miss);
            },
            .valid_read => {
                const name = store_mod.blockFileName(key_a);
                const header = store_mod.encodeHeader(key_a, payload);
                var bytes: [block_bytes]u8 = undefined;
                @memcpy(bytes[0..store_mod.header_size], &header);
                @memcpy(bytes[store_mod.header_size..], payload);
                try store.dir.writeFile(testing.io, .{ .sub_path = &name, .data = &bytes });
                try expectPayload(&store, key_a);
                expected_bytes = 100;
                expected_count = 1;
            },
            .short_read => {
                const name = store_mod.blockFileName(key_a);
                const short: [40]u8 = @splat(0);
                try store.dir.writeFile(testing.io, .{ .sub_path = &name, .data = &short });
                try testing.expectEqual(store_mod.MissReason.truncated_header, (try store.get(testing.allocator, key_a)).miss);
                expected_bytes = 40;
                expected_count = 1;
            },
            .eviction => {
                deny_delete = false;
                store.config.max_bytes = std.math.maxInt(u64);
                try testing.expectEqual(@as(usize, 1), store.evictToBudget());
                store.config.max_bytes = 220;
            },
        }
        try testing.expectEqual(@as(usize, 0), store.unknown_size_entries);
        try expectAccounting(&store, expected_bytes, expected_count);
        deny_delete = false;
        deny_stat = false;
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_b, payload));
        if (expected_bytes == 148) {
            try expectAccounting(&store, 100, 1);
            try testing.expect(!store.contains(key_a));
        } else try expectAccounting(&store, expected_bytes + 100, expected_count + 1);
        try expectPayload(&store, key_b);
    }
}

test "multiple unknown entries cannot hide one another during repair or reconciliation" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const table = faultTable();
    const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
    var store = try Store.openAt(testing.allocator, io, tmp.dir, "multiple", .{
        .max_bytes = 320,
        .max_block_payload_bytes = 32,
        .unlink_corrupt_on_read = false,
    });
    defer store.deinit();
    _ = try store.put(key_a, payload);
    _ = try store.put(key_b, payload);
    try corrupt(&store, key_a);
    try corrupt(&store, key_b);
    deny_delete = true;
    defer deny_delete = false;
    deny_stat = true;
    defer deny_stat = false;
    for ([_]store_mod.BlockKey{ key_a, key_b, key_a }) |key| {
        try testing.expectEqual(store_mod.MissReason.oversized_file, (try store.get(testing.allocator, key)).miss);
    }
    try testing.expectEqual(@as(usize, 2), store.unknown_size_entries);
    try testing.expectEqual(store_mod.PutStatus.budget_exceeded, try store.put(key_c, payload));
    try testing.expectEqual(store_mod.PutStatus.budget_exceeded, try store.put(key_a, payload));
    try testing.expectEqual(@as(u64, 296), try diskUsage(store.dir));
    deny_stat = false;
    try testing.expectEqual(store_mod.MissReason.oversized_file, (try store.get(testing.allocator, key_b)).miss);
    try testing.expectEqual(@as(usize, 1), store.unknown_size_entries);
    try testing.expectEqual(store_mod.PutStatus.budget_exceeded, try store.put(key_c, payload));
    try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
    try testing.expectEqual(@as(usize, 0), store.unknown_size_entries);
    try expectAccounting(&store, 248, 2);
    try expectPayload(&store, key_a);
    deny_delete = false;
    try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_c, payload));
    try expectAccounting(&store, 200, 2);
    try testing.expect(!store.contains(key_b));
    try testing.expectEqual(@as(u64, 148), store.telemetry.bytes_evicted);
}
