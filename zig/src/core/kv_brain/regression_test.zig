//! Regression coverage for safe fallback, payload recovery and failed filesystem cleanup.
const std = @import("std");
const kb = @import("kv_brain.zig");
const fixture = @import("kv_brain_test.zig");
const t = std.testing;
const a = t.allocator;
const io = t.io;
const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };

fn flip(dir: std.Io.Dir, key: kb.BlockKey, offset: usize) !void {
    const name = kb.store.blockFileName(key.digest);
    const raw = try dir.readFileAlloc(io, &name, a, .limited(1 << 20));
    defer a.free(raw);
    raw[offset] ^= 1;
    try dir.writeFile(io, .{ .sub_path = &name, .data = raw });
}

fn expectHit(store: *kb.KvBrainStore, seal: kb.ModelSeal, key: kb.BlockKey, kv: []const u8, rec: []const u8) !void {
    var result = try store.restore(a, seal, key, .{});
    defer switch (result) {
        .hit => |*block| block.deinit(a),
        else => {},
    };
    try t.expect(result == .hit);
    try t.expectEqualSlices(u8, kv, result.hit.kv_bytes);
    try t.expectEqualSlices(u8, rec, result.hit.recurrent_bytes);
}

fn expectDisk(store: *kb.KvBrainStore, count: usize, bytes: u64) !void {
    var it = store.dir.iterate();
    var actual_count: usize = 0;
    var actual_bytes: u64 = 0;
    while (try it.next(io)) |item| {
        if (!std.mem.endsWith(u8, item.name, ".kvb")) continue;
        const st = try store.dir.statFile(io, item.name, .{});
        try t.expectEqual(.file, st.kind);
        actual_count += 1;
        actual_bytes += st.size;
    }
    try t.expectEqual(count, actual_count);
    try t.expectEqual(bytes, actual_bytes);
    try t.expectEqual(count, store.count());
    try t.expectEqual(bytes, store.used_bytes);
}

test "R1: absent corrupt and stale deepest checkpoints skip unsafe UTF-8 fallbacks" {
    const text = "aaaaaaa\xf0\x9f\x9a\x80\xe4\xb8\xad\xc3\xa9z";
    const ends = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 9, 11, 14, 16, 17 };
    const map: kb.Utf8BoundaryMap = .{ .bytes = text, .token_end_bytes = &ends };
    const seal = fixture.baseSeal(0);
    const chain = try kb.merkle.computeBlockChain(a, seal, 4, &tokens);
    defer a.free(chain);
    for ([_]bool{ true, false }) |earlier_safe| {
        for (0..3) |fault| {
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            const root = try fixture.tmpStorePath(&tmp, "fallback");
            defer a.free(root);
            var store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = 1 << 20 });
            defer store.deinit();
            if (earlier_safe) _ = try store.put(seal, chain[0], "safe", &.{});
            _ = try store.put(seal, chain[1], "unsafe", &.{});
            if (fault > 0) {
                _ = try store.put(seal, chain[2], "deep", &.{});
                if (fault == 1) {
                    try flip(store.dir, chain[2], kb.manifest.header_size);
                } else {
                    const raw = try kb.manifest.encodeEnvelopeWithVersion(a, 99, seal, chain[2], "deep", &.{});
                    defer a.free(raw);
                    try store.dir.writeFile(io, .{ .sub_path = &kb.store.blockFileName(chain[2].digest), .data = raw });
                }
            }
            var result = try kb.restoreEditedPrefix(&store, a, seal, 4, &tokens, &tokens, map, .{});
            defer result.deinit(a);
            try t.expectEqual(@as(usize, 12), result.match.checkpoint_tokens);
            try t.expectEqual(@as(usize, if (earlier_safe) 4 else 0), result.restored_tokens);
            try t.expectEqual(@as(usize, @intFromBool(earlier_safe)), result.restored_blocks);
            try t.expectEqual(earlier_safe, result.last_block != null);
            if (result.last_block) |block| try t.expectEqualSlices(u8, "safe", block.kv_bytes);
            try t.expectEqual(@as(u64, @intFromBool(earlier_safe)), store.telemetry.restore_hits);
            try expectHit(&store, seal, chain[1], "unsafe", &.{});
        }
    }
}

test "R2: corrective put verifies indexed KV and recurrent payloads before present" {
    const seal = fixture.baseSeal(32);
    const chain = try kb.merkle.computeBlockChain(a, seal, 4, &tokens);
    defer a.free(chain);
    const kv: [20_000]u8 = @splat(0xa5);
    const rec: [32]u8 = @splat(0x5a);
    for ([_]usize{ kb.manifest.header_size + 17_000, kb.manifest.header_size + kv.len + 7 }) |offset| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try fixture.tmpStorePath(&tmp, "corrective");
        defer a.free(root);
        var store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = 1 << 20 });
        defer store.deinit();
        try t.expectEqual(kb.PutOutcome.stored, try store.put(seal, chain[0], &kv, &rec));
        try t.expectEqual(kb.PutOutcome.present, try store.put(seal, chain[0], &kv, &rec));
        try flip(store.dir, chain[0], offset);
        try t.expectEqual(kb.PutOutcome.stored, try store.put(seal, chain[0], &kv, &rec));
        try t.expectEqual(@as(u64, 0), store.telemetry.restore_hits);
        try expectHit(&store, seal, chain[0], &kv, &rec);
        try expectDisk(&store, 1, kb.manifest.header_size + kv.len + rec.len);
    }
}

test "R2: restart rejects corrupt KV and recurrent payloads before capacity eviction or corrective put" {
    const seal = fixture.baseSeal(32);
    const chain = try kb.merkle.computeBlockChain(a, seal, 4, &tokens);
    defer a.free(chain);
    const kv: [20_000]u8 = @splat(0xa5);
    const rec: [32]u8 = @splat(0x5a);
    const size = kb.manifest.header_size + kv.len + rec.len;
    for ([_]usize{ kb.manifest.header_size + 17_000, kb.manifest.header_size + kv.len + 7 }) |offset| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try fixture.tmpStorePath(&tmp, "startup");
        defer a.free(root);
        {
            var store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = size * 2 });
            defer store.deinit();
            _ = try store.put(seal, chain[0], &kv, &rec);
            _ = try store.put(seal, chain[1], &kv, &rec);
            const older = try store.dir.openFile(io, &kb.store.blockFileName(chain[0].digest), .{ .mode = .read_write });
            defer older.close(io);
            try older.setTimestamps(io, .{ .modify_timestamp = .{ .new = .fromNanoseconds(1_000_000_000) } });
            try flip(store.dir, chain[1], offset);
        }
        var reopened = try kb.KvBrainStore.openExisting(a, io, root, .{ .max_bytes = size });
        defer reopened.deinit();
        try expectDisk(&reopened, 1, size);
        try t.expectEqual(@as(u64, 1), reopened.telemetry.corrupt_unlinked);
        try t.expectEqual(@as(u64, 0), reopened.telemetry.evicted_blocks);
        try t.expectError(error.FileNotFound, reopened.dir.statFile(io, &kb.store.blockFileName(chain[1].digest), .{}));
        try t.expectEqual(kb.PutOutcome.present, try reopened.put(seal, chain[0], &kv, &rec));
        try t.expectEqual(kb.PutOutcome.stored, try reopened.put(seal, chain[1], &kv, &rec));
        try t.expectEqual(@as(u64, 0), reopened.telemetry.restore_hits);
        try expectHit(&reopened, seal, chain[1], &kv, &rec);
        try expectDisk(&reopened, 1, size);
    }
}

fn deniedDelete(_: ?*anyopaque, _: std.Io.Dir, _: []const u8) std.Io.Dir.DeleteFileError!void {
    return error.AccessDenied;
}

fn denyDeletes(table: *std.Io.VTable) std.Io {
    table.* = io.vtable.*;
    table.dirDeleteFile = deniedDelete;
    return .{ .userdata = io.userdata, .vtable = table };
}

test "R3: failed eviction preserves actual bytes and pins without publishing another block" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try fixture.tmpStorePath(&tmp, "eviction");
    defer a.free(root);
    const seal = fixture.baseSeal(0);
    const chain = try kb.merkle.computeBlockChain(a, seal, 4, &tokens);
    defer a.free(chain);
    const kv: [64]u8 = @splat(0xaa);
    const size = kb.manifest.header_size + kv.len;
    var store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = size * 2 });
    defer store.deinit();
    _ = try store.put(seal, chain[0], &kv, &.{});
    _ = try store.put(seal, chain[1], &kv, &.{});
    try t.expect(store.pin(chain[0].digest));
    var table: std.Io.VTable = undefined;
    store.io = denyDeletes(&table);
    for (0..3) |_| {
        try t.expectError(error.CleanupFailed, store.put(seal, chain[2], &kv, &.{}));
        try expectDisk(&store, 2, size * 2);
        try t.expectEqual(@as(u64, 0), store.telemetry.evicted_blocks);
        try t.expectEqual(@as(u64, 0), store.telemetry.evicted_bytes);
        try t.expectEqual(@as(u64, 2), store.telemetry.stored_blocks);
        try t.expectEqual(@as(usize, 1), store.pinnedCount());
        try t.expectError(error.FileNotFound, store.dir.statFile(io, &kb.store.blockFileName(chain[2].digest), .{}));
    }
    try t.expectEqual(@as(u64, 3), store.telemetry.cleanup_failures);
    store.io = io;
    try expectHit(&store, seal, chain[0], &kv, &.{});
    try t.expectEqual(kb.PutOutcome.stored, try store.put(seal, chain[2], &kv, &.{}));
    try expectDisk(&store, 2, size * 2);
    try t.expectEqual(@as(u64, 1), store.telemetry.evicted_blocks);
    try t.expect(store.unpin(chain[0].digest));
}

test "R3: corrupt and stale unlink failures preserve accounting until cleanup succeeds" {
    for ([_]bool{ false, true }) |stale| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try fixture.tmpStorePath(&tmp, "invalidation");
        defer a.free(root);
        const seal = fixture.baseSeal(0);
        const chain = try kb.merkle.computeBlockChain(a, seal, 4, &tokens);
        defer a.free(chain);
        const size = kb.manifest.header_size + 4;
        var store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = size });
        defer store.deinit();
        _ = try store.put(seal, chain[0], "data", &.{});
        if (!stale) try flip(store.dir, chain[0], kb.manifest.header_size);
        var requested = seal;
        if (stale) requested.loop_gear += 1;
        var table: std.Io.VTable = undefined;
        store.io = denyDeletes(&table);
        try t.expectError(error.CleanupFailed, store.restore(a, requested, chain[0], .{}));
        try expectDisk(&store, 1, size);
        try t.expectEqual(@as(u64, 0), store.telemetry.corrupt_unlinked);
        try t.expectEqual(@as(u64, 1), store.telemetry.cleanup_failures);
        if (!stale) {
            try t.expectError(error.CleanupFailed, store.put(seal, chain[0], "data", &.{}));
            try expectDisk(&store, 1, size);
        }
        try t.expectError(error.CleanupFailed, store.put(seal, chain[1], "data", &.{}));
        try expectDisk(&store, 1, size);
        store.io = io;
        const expected: kb.RestoreResult = if (stale) .miss_stale else .miss_corrupt;
        try t.expectEqual(expected, try store.restore(a, requested, chain[0], .{}));
        try expectDisk(&store, 0, 0);
        try t.expectEqual(@as(u64, 1), store.telemetry.corrupt_unlinked);
    }
}

test "R3: startup refuses failed budget and corrupt temporary or malformed file cleanup" {
    for (0..5) |fault| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try fixture.tmpStorePath(&tmp, "startup-delete");
        defer a.free(root);
        const seal = fixture.baseSeal(0);
        const chain = try kb.merkle.computeBlockChain(a, seal, 4, &tokens);
        defer a.free(chain);
        {
            var store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = 1 << 20 });
            defer store.deinit();
            _ = try store.put(seal, chain[0], "data", &.{});
            if (fault == 1) try flip(store.dir, chain[0], kb.manifest.header_size);
            if (fault == 2) try store.dir.writeFile(io, .{ .sub_path = "torn.tmp", .data = "partial" });
            if (fault == 3) try store.dir.writeFile(io, .{ .sub_path = "invalid.kvb", .data = "invalid" });
            if (fault == 4) try store.dir.writeFile(io, .{
                .sub_path = &kb.store.blockFileName(chain[0].digest),
                .data = "tiny",
            });
        }
        const dir = try std.Io.Dir.cwd().openDir(io, root, .{});
        defer dir.close(io);
        const name = kb.store.blockFileName(chain[0].digest);
        const before = try dir.readFileAlloc(io, &name, a, .limited(1 << 20));
        defer a.free(before);
        var table: std.Io.VTable = undefined;
        const bad_io = denyDeletes(&table);
        const capacity: u64 = if (fault == 0) 0 else 1 << 20;
        const result = kb.KvBrainStore.openExisting(a, bad_io, root, .{ .max_bytes = capacity });
        if (result) |opened| {
            var leaked = opened;
            leaked.deinit();
            return error.ExpectedCleanupFailure;
        } else |err| try t.expectEqual(error.CleanupFailed, err);
        const after = try dir.readFileAlloc(io, &name, a, .limited(1 << 20));
        defer a.free(after);
        try t.expectEqualSlices(u8, before, after);
        if (fault == 2) _ = try dir.statFile(io, "torn.tmp", .{});
        if (fault == 3) _ = try dir.statFile(io, "invalid.kvb", .{});
        var recovered = try kb.KvBrainStore.openExisting(a, io, root, .{ .max_bytes = capacity });
        defer recovered.deinit();
        const retained = fault == 2 or fault == 3;
        try expectDisk(&recovered, @intFromBool(retained), if (retained) kb.manifest.header_size + 4 else 0);
        try t.expectEqual(@as(u64, @intFromBool(fault == 0)), recovered.telemetry.evicted_blocks);
        try t.expectEqual(@as(u64, @intFromBool(fault > 0)), recovered.telemetry.corrupt_unlinked);
    }
}

test "R3: already absent files release accounting without counting an unlink or eviction" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try fixture.tmpStorePath(&tmp, "already-absent");
    defer a.free(root);
    const seal = fixture.baseSeal(0);
    const chain = try kb.merkle.computeBlockChain(a, seal, 4, &tokens);
    defer a.free(chain);
    const size = kb.manifest.header_size + 4;
    var store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = size });
    defer store.deinit();
    _ = try store.put(seal, chain[0], "data", &.{});
    try store.dir.deleteFile(io, &kb.store.blockFileName(chain[0].digest));
    try t.expectEqual(kb.PutOutcome.stored, try store.put(seal, chain[1], "data", &.{}));
    try expectDisk(&store, 1, size);
    try t.expectEqual(@as(u64, 0), store.telemetry.evicted_blocks);
    try store.dir.deleteFile(io, &kb.store.blockFileName(chain[1].digest));
    try t.expectEqual(kb.RestoreResult.miss_corrupt, try store.restore(a, seal, chain[1], .{}));
    try expectDisk(&store, 0, 0);
    try t.expectEqual(@as(u64, 0), store.telemetry.corrupt_unlinked);
    try t.expectEqual(@as(u64, 0), store.telemetry.cleanup_failures);
}

fn shortRead(_: ?*anyopaque, _: std.Io.File, _: []const []u8, _: u64) std.Io.File.ReadPositionalError!usize {
    return 0;
}

fn failedRead(_: ?*anyopaque, _: std.Io.File, _: []const []u8, _: u64) std.Io.File.ReadPositionalError!usize {
    return error.InputOutput;
}

test "R3: failed cleanup after short or failed reads frees the temporary buffer once" {
    for ([_]bool{ false, true }) |short| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try fixture.tmpStorePath(&tmp, "read-delete");
        defer a.free(root);
        const seal = fixture.baseSeal(0);
        const chain = try kb.merkle.computeBlockChain(a, seal, 4, &tokens);
        defer a.free(chain);
        var store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = 1 << 20 });
        defer store.deinit();
        _ = try store.put(seal, chain[0], "data", &.{});
        var table: std.Io.VTable = undefined;
        store.io = denyDeletes(&table);
        table.fileReadPositional = if (short) shortRead else failedRead;
        try t.expectError(error.CleanupFailed, store.restore(a, seal, chain[0], .{}));
        try expectDisk(&store, 1, kb.manifest.header_size + 4);
        try t.expectEqual(@as(u64, 0), store.telemetry.corrupt_unlinked);
        try t.expectEqual(@as(u64, 1), store.telemetry.cleanup_failures);
        store.io = io;
        try expectHit(&store, seal, chain[0], "data", &.{});
    }
}

const SecondDeleteBusy = struct {
    var calls: usize = 0;

    fn delete(ctx: ?*anyopaque, dir: std.Io.Dir, name: []const u8) std.Io.Dir.DeleteFileError!void {
        calls += 1;
        if (calls == 2) return error.FileBusy;
        return io.vtable.dirDeleteFile(ctx, dir, name);
    }
};

test "R3: a later busy victim preserves accounting after an earlier successful eviction" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try fixture.tmpStorePath(&tmp, "partial-eviction");
    defer a.free(root);
    const seal = fixture.baseSeal(0);
    const chain = try kb.merkle.computeBlockChain(a, seal, 4, &tokens);
    defer a.free(chain);
    const size = kb.manifest.header_size + 4;
    const large: [size * 2 - kb.manifest.header_size]u8 = @splat(0x55);
    var store = try kb.KvBrainStore.init(a, io, root, .{ .max_bytes = size * 2 });
    defer store.deinit();
    _ = try store.put(seal, chain[0], "data", &.{});
    _ = try store.put(seal, chain[1], "data", &.{});
    var table = io.vtable.*;
    table.dirDeleteFile = SecondDeleteBusy.delete;
    SecondDeleteBusy.calls = 0;
    store.io = .{ .userdata = io.userdata, .vtable = &table };
    try t.expectError(error.CleanupFailed, store.put(seal, chain[2], &large, &.{}));
    try expectDisk(&store, 1, size);
    try t.expectEqual(@as(usize, 2), SecondDeleteBusy.calls);
    try t.expectEqual(@as(u64, 1), store.telemetry.evicted_blocks);
    try t.expectEqual(@as(u64, size), store.telemetry.evicted_bytes);
    try t.expectEqual(@as(u64, 1), store.telemetry.cleanup_failures);
    try t.expectEqual(@as(u64, 2), store.telemetry.stored_blocks);
    try t.expectError(error.FileNotFound, store.dir.statFile(io, &kb.store.blockFileName(chain[2].digest), .{}));
    store.io = io;
    try expectHit(&store, seal, chain[1], "data", &.{});
    try t.expectEqual(kb.PutOutcome.stored, try store.put(seal, chain[2], &large, &.{}));
    try expectDisk(&store, 1, size * 2);
}
