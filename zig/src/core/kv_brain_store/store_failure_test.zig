const std = @import("std");
const testing = std.testing;
const Io = std.Io;
const store_mod = @import("store.zig");
const Store = store_mod.Store;
const key_a: store_mod.BlockKey = @splat(1);
const key_b: store_mod.BlockKey = @splat(2);
const payload = "fault-test-block";
const block_bytes = store_mod.header_size + payload.len;

const StatFault = enum { none, access_denied, file_not_found };

var deny_delete = false;
var deny_rename = false;
var deny_tmp_delete = false;
var deny_sync = false;
var deny_write = false;
var stat_kvb_fault: StatFault = .none;
var stat_tmp_fault: StatFault = .none;
var deletion_attempts: usize = 0;
var stat_attempts: usize = 0;

fn deleteFile(userdata: ?*anyopaque, dir: Io.Dir, name: []const u8) Io.Dir.DeleteFileError!void {
    if (deny_tmp_delete and std.mem.endsWith(u8, name, ".tmp")) return error.AccessDenied;
    if (deny_delete and std.mem.endsWith(u8, name, ".kvb")) {
        deletion_attempts += 1;
        return error.AccessDenied;
    }
    return testing.io.vtable.dirDeleteFile(userdata, dir, name);
}

fn statFile(userdata: ?*anyopaque, dir: Io.Dir, name: []const u8, options: Io.Dir.StatFileOptions) Io.Dir.StatFileError!Io.File.Stat {
    if (stat_kvb_fault != .none and std.mem.endsWith(u8, name, ".kvb")) {
        stat_attempts += 1;
        return switch (stat_kvb_fault) {
            .access_denied => error.AccessDenied,
            .file_not_found => error.FileNotFound,
            .none => unreachable,
        };
    }
    if (stat_tmp_fault != .none and std.mem.endsWith(u8, name, ".tmp")) {
        stat_attempts += 1;
        return switch (stat_tmp_fault) {
            .access_denied => error.AccessDenied,
            .file_not_found => error.FileNotFound,
            .none => unreachable,
        };
    }
    return testing.io.vtable.dirStatFile(userdata, dir, name, options);
}

fn renameFile(userdata: ?*anyopaque, old: Io.Dir, src: []const u8, new: Io.Dir, dst: []const u8) Io.Dir.RenameError!void {
    if (deny_rename) return error.AccessDenied;
    return testing.io.vtable.dirRename(userdata, old, src, new, dst);
}

fn syncFile(userdata: ?*anyopaque, file: Io.File) Io.File.SyncError!void {
    if (deny_sync) return error.InputOutput;
    return testing.io.vtable.fileSync(userdata, file);
}

fn writeFile(userdata: ?*anyopaque, file: Io.File, header: []const u8, data: []const []const u8, splat: usize, offset: u64) Io.File.WritePositionalError!usize {
    if (deny_write) return error.InputOutput;
    return testing.io.vtable.fileWritePositional(userdata, file, header, data, splat, offset);
}

fn faultTable() Io.VTable {
    var table = testing.io.vtable.*;
    table.dirDeleteFile = deleteFile;
    table.dirStatFile = statFile;
    table.dirRename = renameFile;
    table.fileSync = syncFile;
    table.fileWritePositional = writeFile;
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

test "eviction fault refuses admission and preserves real disk accounting" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const table = faultTable();
    const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
    var store = try Store.openAt(testing.allocator, io, tmp.dir, "budget", .{ .max_bytes = block_bytes });
    defer store.deinit();
    try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
    deny_delete = true;
    defer deny_delete = false;
    deletion_attempts = 0;
    const result = try store.put(key_b, payload);
    try testing.expect(deletion_attempts > 0);
    try expectAccounting(&store, block_bytes, 1);
    try testing.expectEqual(store_mod.PutStatus.budget_exceeded, result);
    try testing.expect(store.contains(key_a));
    try testing.expect(!store.contains(key_b));
    try testing.expectEqual(@as(u64, 0), store.telemetry.evictions);
    try testing.expectEqual(@as(u64, 0), store.telemetry.bytes_evicted);
    deny_delete = false;
    try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_b, payload));
    try expectAccounting(&store, block_bytes, 1);
    try testing.expectEqual(@as(u64, 1), store.telemetry.evictions);
}

test "eviction fault on zero-budget reopen retains undeleted files and retries" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    {
        var seed = try Store.openAt(testing.allocator, testing.io, tmp.dir, "zero", .{});
        defer seed.deinit();
        _ = try seed.put(key_a, payload);
    }
    const table = faultTable();
    const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
    deny_delete = true;
    defer deny_delete = false;
    deletion_attempts = 0;
    var store = try Store.openAt(testing.allocator, io, tmp.dir, "zero", .{ .max_bytes = 0 });
    defer store.deinit();
    try testing.expect(deletion_attempts > 0);
    try expectAccounting(&store, block_bytes, 1);
    try testing.expectEqual(@as(usize, 0), store.evictToBudget());
    try testing.expectEqual(store_mod.PutStatus.budget_exceeded, try store.put(key_b, payload));
    try expectAccounting(&store, block_bytes, 1);
    try testing.expectEqual(@as(u64, 0), store.telemetry.evictions);
    deny_delete = false;
    try testing.expectEqual(@as(usize, 1), store.evictToBudget());
    try expectAccounting(&store, 0, 0);
}

fn putAllocationFailure(allocator: std.mem.Allocator) !void {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var store = try Store.openAt(allocator, testing.io, tmp.dir, "put", .{});
    defer store.deinit();
    _ = store.put(key_a, payload) catch |err| {
        try expectAccounting(&store, 0, 0);
        return err;
    };
    try expectAccounting(&store, block_bytes, 1);
}

test "put allocation failures leave no published or temporary files" {
    try testing.checkAllAllocationFailures(testing.allocator, putAllocationFailure, .{});
}

test "missing eviction target releases its accounted bytes" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var store = try Store.openAt(testing.allocator, testing.io, tmp.dir, "missing", .{ .max_bytes = block_bytes });
    defer store.deinit();
    _ = try store.put(key_a, payload);
    const name = store_mod.blockFileName(key_a);
    try store.dir.deleteFile(testing.io, &name);
    try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_b, payload));
    try expectAccounting(&store, block_bytes, 1);
    try testing.expectEqual(@as(u64, 1), store.telemetry.evictions);
    try testing.expectEqual(@as(u64, block_bytes), store.telemetry.bytes_evicted);
}

test "corrupt unlink failure and disabled unlink preserve disk budget" {
    for ([_]bool{ true, false }) |unlink_corrupt| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const table = faultTable();
        const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
        var store = try Store.openAt(testing.allocator, io, tmp.dir, "corrupt", .{
            .max_bytes = block_bytes,
            .unlink_corrupt_on_read = unlink_corrupt,
        });
        defer store.deinit();
        _ = try store.put(key_a, payload);
        const name = store_mod.blockFileName(key_a);
        var bytes: [block_bytes]u8 = @splat(0);
        try store.dir.writeFile(testing.io, .{ .sub_path = &name, .data = &bytes });
        deny_delete = true;
        defer deny_delete = false;
        const result = try store.get(testing.allocator, key_a);
        try testing.expectEqual(store_mod.MissReason.bad_magic, result.miss);
        try expectAccounting(&store, block_bytes, 1);
        try testing.expectEqual(store_mod.PutStatus.budget_exceeded, try store.put(key_b, payload));
        try expectAccounting(&store, block_bytes, 1);
    }
}

test "directory ownership blocks overlapping handles before any live temporary cleanup" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var owner = try Store.openAt(testing.allocator, testing.io, tmp.dir, "owned", .{});
    var owner_open = true;
    defer if (owner_open) owner.deinit();
    _ = try owner.put(key_a, payload);
    try owner.dir.writeFile(testing.io, .{ .sub_path = "live.tmp", .data = "live writer" });
    try testing.expectError(error.WouldBlock, Store.openAt(testing.allocator, testing.io, tmp.dir, "owned", .{}));
    try testing.expectError(error.WouldBlock, Store.openAt(testing.allocator, testing.io, owner.dir, ".", .{}));
    const live = try owner.dir.readFileAlloc(testing.io, "live.tmp", testing.allocator, .limited(64));
    defer testing.allocator.free(live);
    try testing.expectEqualStrings("live writer", live);
    owner.deinit();
    owner_open = false;
    var reopened = try Store.openAt(testing.allocator, testing.io, tmp.dir, "owned", .{});
    defer reopened.deinit();
    try expectAccounting(&reopened, block_bytes, 1);
    try testing.expectEqual(@as(u64, 1), reopened.telemetry.stray_tmp_cleaned);
}

test "exclusive temporary creation skips collisions without truncating existing files" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const hex = @import("key.zig").formatHex(key_a);
    var buffer: [96]u8 = undefined;
    const collision = try std.fmt.bufPrint(&buffer, "{s}.1.tmp", .{hex});
    try tmp.dir.writeFile(testing.io, .{ .sub_path = collision, .data = "reserved" });
    var store = try Store.openAt(testing.allocator, testing.io, tmp.dir, ".", .{
        .max_bytes = block_bytes + "reserved".len,
        .unlink_stray_tmp_on_open = false,
    });
    defer store.deinit();
    try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
    const data = try store.dir.readFileAlloc(testing.io, collision, testing.allocator, .limited(64));
    defer testing.allocator.free(data);
    try testing.expectEqualStrings("reserved", data);
    try expectAccounting(&store, block_bytes + "reserved".len, 1);
}

test "write sync and rename failures clean temporary files and keep publication atomic" {
    for (0..3) |stage| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const table = faultTable();
        const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
        var store = try Store.openAt(testing.allocator, io, tmp.dir, "atomic", .{});
        defer store.deinit();
        deny_write = stage == 0;
        deny_sync = stage == 1;
        deny_rename = stage == 2;
        defer {
            deny_write = false;
            deny_sync = false;
            deny_rename = false;
        }
        if (stage == 2) {
            try testing.expectError(error.AccessDenied, store.put(key_a, payload));
        } else {
            try testing.expectError(error.InputOutput, store.put(key_a, payload));
        }
        try expectAccounting(&store, 0, 0);
        try testing.expectEqual(@as(u64, 0), store.telemetry.writes);
        deny_write = false;
        deny_sync = false;
        deny_rename = false;
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        try expectAccounting(&store, block_bytes, 1);
    }
}

test "failed temporary cleanup is accounted and blocks writes until exclusive reopen" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const table = faultTable();
    const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
    {
        var store = try Store.openAt(testing.allocator, io, tmp.dir, "orphan", .{});
        defer store.deinit();
        deny_rename = true;
        deny_tmp_delete = true;
        defer {
            deny_rename = false;
            deny_tmp_delete = false;
        }
        try testing.expectError(error.TempCleanupFailed, store.put(key_a, payload));
        try expectAccounting(&store, block_bytes, 0);
        deny_rename = false;
        try testing.expectError(error.TempCleanupFailed, store.put(key_b, payload));
        try expectAccounting(&store, block_bytes, 0);
    }
    deny_tmp_delete = true;
    defer deny_tmp_delete = false;
    try testing.expectError(error.AccessDenied, Store.openAt(testing.allocator, io, tmp.dir, "orphan", .{}));
    deny_tmp_delete = false;
    var reopened = try Store.openAt(testing.allocator, io, tmp.dir, "orphan", .{});
    defer reopened.deinit();
    try expectAccounting(&reopened, 0, 0);
    try testing.expectEqual(store_mod.PutStatus.stored, try reopened.put(key_a, payload));
}

fn openAllocationFailure(allocator: std.mem.Allocator) !void {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    {
        var seed = try Store.openAt(testing.allocator, testing.io, tmp.dir, "scan", .{});
        defer seed.deinit();
        _ = try seed.put(key_a, payload);
    }
    var store = Store.openAt(allocator, testing.io, tmp.dir, "scan", .{}) catch |err| {
        var recovered = try Store.openAt(testing.allocator, testing.io, tmp.dir, "scan", .{});
        defer recovered.deinit();
        try expectAccounting(&recovered, block_bytes, 1);
        return err;
    };
    defer store.deinit();
    try expectAccounting(&store, block_bytes, 1);
}

test "open allocation failures release directory ownership and preserve published blocks" {
    try testing.checkAllAllocationFailures(testing.allocator, openAllocationFailure, .{});
}

fn expectOpenError(io: Io, parent: Io.Dir, sub: []const u8, config: store_mod.Config, expected: anyerror) !void {
    if (Store.openAt(testing.allocator, io, parent, sub, config)) |opened| {
        var s = opened;
        s.deinit();
        return error.TestExpectedError;
    } else |err| try testing.expectEqual(expected, err);
}

test "recovery stat failure aborts open, releases lock, and preserves zero-budget accounting" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    {
        var seed = try Store.openAt(testing.allocator, testing.io, tmp.dir, "statfail", .{ .max_bytes = block_bytes });
        defer seed.deinit();
        try testing.expectEqual(store_mod.PutStatus.stored, try seed.put(key_a, payload));
    }
    const table = faultTable();
    const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
    stat_kvb_fault = .access_denied;
    defer stat_kvb_fault = .none;
    stat_attempts = 0;
    try expectOpenError(io, tmp.dir, "statfail", .{ .max_bytes = block_bytes }, error.AccessDenied);
    try testing.expect(stat_attempts > 0);
    try expectOpenError(io, tmp.dir, "statfail", .{ .max_bytes = 0 }, error.AccessDenied);
    var sub = try tmp.dir.openDir(testing.io, "statfail", .{ .iterate = true });
    defer sub.close(testing.io);
    try testing.expectEqual(block_bytes, try diskUsage(sub));
    stat_kvb_fault = .none;
    {
        var reopened = try Store.openAt(testing.allocator, io, tmp.dir, "statfail", .{ .max_bytes = block_bytes });
        defer reopened.deinit();
        try expectAccounting(&reopened, block_bytes, 1);
        try testing.expect(reopened.contains(key_a));
        var hit = (try reopened.get(testing.allocator, key_a)).hit;
        defer hit.deinit();
        try testing.expectEqualStrings(payload, hit.payload);
        try testing.expectEqual(store_mod.PutStatus.stored, try reopened.put(key_b, payload));
        try expectAccounting(&reopened, block_bytes, 1);
        try testing.expectEqual(@as(u64, 1), reopened.telemetry.evictions);
    }
    var zero = try Store.openAt(testing.allocator, io, tmp.dir, "statfail", .{ .max_bytes = 0 });
    defer zero.deinit();
    try expectAccounting(&zero, 0, 0);
    try testing.expectEqual(@as(u64, 1), zero.telemetry.evictions);
}

test "recovery ignores confirmed missing block stat and fails closed on stray temp stat error" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    {
        var seed = try Store.openAt(testing.allocator, testing.io, tmp.dir, "missingstat", .{});
        defer seed.deinit();
        _ = try seed.put(key_a, payload);
        try seed.dir.writeFile(testing.io, .{ .sub_path = "orphan.tmp", .data = "stray" });
    }
    const table = faultTable();
    const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
    stat_tmp_fault = .access_denied;
    defer stat_tmp_fault = .none;
    try expectOpenError(io, tmp.dir, "missingstat", .{ .unlink_stray_tmp_on_open = false }, error.AccessDenied);
    stat_tmp_fault = .none;
    stat_kvb_fault = .file_not_found;
    defer stat_kvb_fault = .none;
    stat_attempts = 0;
    var opened = try Store.openAt(testing.allocator, io, tmp.dir, "missingstat", .{
        .unlink_stray_tmp_on_open = false,
    });
    defer opened.deinit();
    try testing.expect(stat_attempts > 0);
    try testing.expectEqual(@as(u64, "stray".len), opened.usedBytes());
    try testing.expectEqual(@as(usize, 0), opened.blockCount());
}

test "retained corrupt block repairs on same-key put under disabled or failing unlink" {
    for ([_]bool{ true, false }) |unlink_corrupt| {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        const table = faultTable();
        const io: Io = .{ .userdata = testing.io.userdata, .vtable = &table };
        var store = try Store.openAt(testing.allocator, io, tmp.dir, "repair", .{
            .max_bytes = block_bytes,
            .unlink_corrupt_on_read = unlink_corrupt,
        });
        defer store.deinit();
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        const name = store_mod.blockFileName(key_a);
        const raw = try store.dir.readFileAlloc(testing.io, &name, testing.allocator, .limited(256));
        defer testing.allocator.free(raw);
        raw[store_mod.header_size] ^= 0x01;
        try store.dir.writeFile(testing.io, .{ .sub_path = &name, .data = raw });
        deny_delete = true;
        defer deny_delete = false;
        const miss = try store.get(testing.allocator, key_a);
        try testing.expectEqual(store_mod.MissReason.checksum_mismatch, miss.miss);
        try expectAccounting(&store, block_bytes, 1);
        try testing.expectEqual(store_mod.PutStatus.budget_exceeded, try store.put(key_b, payload));
        deny_rename = true;
        defer deny_rename = false;
        try testing.expectError(error.AccessDenied, store.put(key_a, payload));
        try expectAccounting(&store, block_bytes, 1);
        try testing.expectEqual(store_mod.MissReason.checksum_mismatch, (try store.get(testing.allocator, key_a)).miss);
        deny_rename = false;
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        try expectAccounting(&store, block_bytes, 1);
        var hit = (try store.get(testing.allocator, key_a)).hit;
        defer hit.deinit();
        try testing.expectEqualStrings(payload, hit.payload);
        try testing.expectEqual(store_mod.PutStatus.already_present, try store.put(key_a, payload));
        deny_delete = false;
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_b, payload));
        try expectAccounting(&store, block_bytes, 1);
        try testing.expectEqual(@as(u64, 1), store.telemetry.evictions);
        try testing.expectEqual(@as(u64, block_bytes), store.telemetry.bytes_evicted);
        try testing.expectEqual(store_mod.MissReason.not_found, (try store.get(testing.allocator, key_a)).miss);
        var hit_b = (try store.get(testing.allocator, key_b)).hit;
        defer hit_b.deinit();
        try testing.expectEqualStrings(payload, hit_b.payload);
    }
}

test "short, oversized, and reopened corrupt blocks repair with exact accounting and eviction" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    {
        var store = try Store.openAt(testing.allocator, testing.io, tmp.dir, "sizes", .{
            .max_bytes = block_bytes,
            .max_block_payload_bytes = 32,
            .unlink_corrupt_on_read = false,
        });
        defer store.deinit();
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        const name = store_mod.blockFileName(key_a);
        const short_bytes: [40]u8 = @splat(0x55);
        try store.dir.writeFile(testing.io, .{ .sub_path = &name, .data = &short_bytes });
        try testing.expectEqual(store_mod.MissReason.truncated_header, (try store.get(testing.allocator, key_a)).miss);
        try expectAccounting(&store, short_bytes.len, 1);
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        try expectAccounting(&store, block_bytes, 1);
        var hit1 = (try store.get(testing.allocator, key_a)).hit;
        defer hit1.deinit();
        try testing.expectEqualStrings(payload, hit1.payload);
        const giant: [store_mod.header_size + 64]u8 = @splat(0xaa);
        try store.dir.writeFile(testing.io, .{ .sub_path = &name, .data = &giant });
        try testing.expectEqual(store_mod.MissReason.oversized_file, (try store.get(testing.allocator, key_a)).miss);
        try expectAccounting(&store, giant.len, 1);
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        try expectAccounting(&store, block_bytes, 1);
        var hit2 = (try store.get(testing.allocator, key_a)).hit;
        defer hit2.deinit();
        try testing.expectEqualStrings(payload, hit2.payload);
    }
    const name_a = store_mod.blockFileName(key_a);
    {
        var sub = try tmp.dir.openDir(testing.io, "sizes", .{ .iterate = true });
        defer sub.close(testing.io);
        const raw = try sub.readFileAlloc(testing.io, &name_a, testing.allocator, .limited(256));
        defer testing.allocator.free(raw);
        raw[store_mod.header_size] ^= 0xff;
        try sub.writeFile(testing.io, .{ .sub_path = &name_a, .data = raw });
    }
    {
        var reopened = try Store.openAt(testing.allocator, testing.io, tmp.dir, "sizes", .{
            .max_bytes = block_bytes,
            .unlink_corrupt_on_read = false,
        });
        defer reopened.deinit();
        try testing.expectEqual(store_mod.PutStatus.stored, try reopened.put(key_a, payload));
        try expectAccounting(&reopened, block_bytes, 1);
        var hit3 = (try reopened.get(testing.allocator, key_a)).hit;
        defer hit3.deinit();
        try testing.expectEqualStrings(payload, hit3.payload);
    }
    {
        var store = try Store.openAt(testing.allocator, testing.io, tmp.dir, "evictrepair", .{
            .max_bytes = block_bytes + 40,
            .unlink_corrupt_on_read = false,
        });
        defer store.deinit();
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        const short_bytes: [40]u8 = @splat(0x33);
        try store.dir.writeFile(testing.io, .{ .sub_path = &name_a, .data = &short_bytes });
        try testing.expectEqual(store_mod.MissReason.truncated_header, (try store.get(testing.allocator, key_a)).miss);
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_b, payload));
        try expectAccounting(&store, block_bytes + short_bytes.len, 2);
        try testing.expectEqual(store_mod.PutStatus.stored, try store.put(key_a, payload));
        try expectAccounting(&store, block_bytes, 1);
        try testing.expectEqual(@as(u64, 1), store.telemetry.evictions);
        try testing.expectEqual(@as(u64, block_bytes), store.telemetry.bytes_evicted);
        try testing.expectEqual(store_mod.MissReason.not_found, (try store.get(testing.allocator, key_b)).miss);
        var hit4 = (try store.get(testing.allocator, key_a)).hit;
        defer hit4.deinit();
        try testing.expectEqualStrings(payload, hit4.payload);
    }
}
