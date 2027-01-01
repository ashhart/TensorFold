//! Bit-exact parity, deterministic error precedence, security refusal, and zero-leak tests for parallel shard opens.
const std = @import("std");
const builtin = @import("builtin");
const t = std.testing;
const Io = std.Io;
const Checkpoint = @import("checkpoint.zig").Checkpoint;
const Plan = @import("checkpoint_plan.zig").Plan;
const open_shards = @import("checkpoint_open_shards.zig");
const st = @import("safetensors.zig");

const Item = struct { name: []const u8, dtype: []const u8, shape: []const u8, bytes: []const u8 };

fn buildShard(a: std.mem.Allocator, entries: []const Item) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    try header.append(a, '{');
    var begin: usize = 0;
    for (entries, 0..) |e, i| {
        if (i > 0) try header.append(a, ',');
        try header.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{s}],\"data_offsets\":[{d},{d}]}}", .{
            e.name, e.dtype, e.shape, begin, begin + e.bytes.len,
        });
        begin += e.bytes.len;
    }
    try header.append(a, '}');
    const out = try a.alloc(u8, 8 + header.items.len + begin);
    std.mem.writeInt(u64, out[0..8], header.items.len, .little);
    @memcpy(out[8..][0..header.items.len], header.items);
    var at = 8 + header.items.len;
    for (entries) |e| {
        @memcpy(out[at..][0..e.bytes.len], e.bytes);
        at += e.bytes.len;
    }
    return out;
}

fn fillPattern(buf: []u8, seed: u8) void {
    for (buf, 0..) |*b, i| b.* = @truncate((i *% 37 +% seed *% 13 +% 7) & 0xff);
}

fn expectFilesEqual(serial: []const st.File, parallel: []const st.File) !void {
    try t.expectEqual(serial.len, parallel.len);
    for (serial, parallel) |*sf, *pf| {
        try t.expectEqualStrings(sf.path, pf.path);
        try t.expectEqual(sf.data, pf.data);
        try t.expectEqual(sf.filtered, pf.filtered);
        try t.expectEqual(sf.names.count(), pf.names.count());
        for (sf.names.keys(), sf.names.values(), pf.names.keys(), pf.names.values()) |sk, sv, pk, pv| {
            try t.expectEqualStrings(sk, pk);
            try t.expectEqual(sv.dtype, pv.dtype);
            try t.expectEqual(sv.rank, pv.rank);
            try t.expectEqualSlices(usize, sv.shape[0..sv.rank], pv.shape[0..pv.rank]);
            try t.expectEqual(sv.begin, pv.begin);
            try t.expectEqual(sv.end, pv.end);
            const st_t = (try sf.tensor(sk)).?;
            const pt_t = (try pf.tensor(pk)).?;
            try t.expectEqualSlices(u8, st_t.bytes, pt_t.bytes);
        }
    }
}

test "checkpoint admission: parallel shard opener bounds workers cleanly" {
    try t.expectEqual(@as(usize, 1), open_shards.workerCount(16, 0));
    try t.expectEqual(@as(usize, 1), open_shards.workerCount(16, 1));
    try t.expectEqual(@as(usize, 1), open_shards.workerCount(0, 8));
    try t.expectEqual(@as(usize, 1), open_shards.workerCount(1, 8));
    try t.expectEqual(@as(usize, 4), open_shards.workerCount(16, 4));
    try t.expectEqual(@as(usize, 3), open_shards.workerCount(3, 16));
    try t.expectEqual(open_shards.max_workers, open_shards.workerCount(64, 64));
}

test "checkpoint admission: parallel and serial multi-shard opens are bit-exact in mapped and lazy modes" {
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const shard_count = 8;
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(a);
    try index.appendSlice(a, "{\"weight_map\":{");
    var first = true;

    for (0..shard_count) |si| {
        var name_buf: [64]u8 = undefined;
        const fname = try std.fmt.bufPrint(&name_buf, "model-{d:0>5}-of-{d:0>5}.safetensors", .{ si + 1, shard_count });
        var lm_name_buf: [64]u8 = undefined;
        const lm_name = try std.fmt.bufPrint(&lm_name_buf, "language_model.layers.{d}.weight", .{si});
        var vis_name_buf: [64]u8 = undefined;
        const vis_name = try std.fmt.bufPrint(&vis_name_buf, "vision.blocks.{d}.scale", .{si});

        var lm_bytes: [64]u8 = undefined;
        var vis_bytes: [32]u8 = undefined;
        fillPattern(&lm_bytes, @intCast(si * 2 + 1));
        fillPattern(&vis_bytes, @intCast(si * 2 + 2));

        const img = try buildShard(a, &.{
            .{ .name = lm_name, .dtype = "BF16", .shape = "4,8", .bytes = &lm_bytes },
            .{ .name = vis_name, .dtype = "F32", .shape = "8", .bytes = &vis_bytes },
        });
        defer a.free(img);
        try tmp.dir.writeFile(io, .{ .sub_path = fname, .data = img });

        for ([_][]const u8{ lm_name, vis_name }) |tname| {
            if (!first) try index.append(a, ',');
            first = false;
            try index.print(a, "\"{s}\":\"{s}\"", .{ tname, fname });
        }
    }
    try index.appendSlice(a, "}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });

    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var plan = try Plan.read(a, io, dir);
    defer plan.deinit();

    const prefix_sets = [_][]const []const u8{ &.{}, &.{"language_model."} };
    for (prefix_sets) |prefixes| {
        var ser: std.ArrayList(st.File) = .empty;
        defer {
            for (ser.items) |*f| f.close(io);
            ser.deinit(a);
        }
        var par: std.ArrayList(st.File) = .empty;
        defer {
            for (par.items) |*f| f.close(io);
            par.deinit(a);
        }
        try open_shards.openAllWithWorkers(a, io, plan.paths, prefixes, .mapped, &ser, 1);
        try open_shards.openAllWithWorkers(a, io, plan.paths, prefixes, .mapped, &par, 4);
        try expectFilesEqual(ser.items, par.items);

        if (comptime builtin.os.tag != .windows) {
            var ser_lazy: std.ArrayList(st.File) = .empty;
            defer {
                for (ser_lazy.items) |*f| f.close(io);
                ser_lazy.deinit(a);
            }
            var par_lazy: std.ArrayList(st.File) = .empty;
            defer {
                for (par_lazy.items) |*f| f.close(io);
                par_lazy.deinit(a);
            }
            try open_shards.openAllWithWorkers(a, io, plan.paths, prefixes, .lazy, &ser_lazy, 1);
            try open_shards.openAllWithWorkers(a, io, plan.paths, prefixes, .lazy, &par_lazy, 4);
            try expectFilesEqual(ser_lazy.items, par_lazy.items);
        }
    }

    // End-to-end Checkpoint.openModel and openModelLazy agree and account for every tensor.
    var ck = try Checkpoint.openModel(a, io, dir);
    defer ck.close();
    for (0..shard_count) |si| {
        var lm_buf: [64]u8 = undefined;
        const lm_name = try std.fmt.bufPrint(&lm_buf, "language_model.layers.{d}.weight", .{si});
        var vis_buf: [64]u8 = undefined;
        const vis_name = try std.fmt.bufPrint(&vis_buf, "vision.blocks.{d}.scale", .{si});
        const lm = try ck.expect(lm_name, .bf16, &.{ 4, 8 });
        const vis = try ck.expect(vis_name, .f32, &.{8});
        var expected_lm: [64]u8 = undefined;
        var expected_vis: [32]u8 = undefined;
        fillPattern(&expected_lm, @intCast(si * 2 + 1));
        fillPattern(&expected_vis, @intCast(si * 2 + 2));
        try t.expectEqualSlices(u8, &expected_lm, lm.bytes);
        try t.expectEqualSlices(u8, &expected_vis, vis.bytes);
    }
    try t.expectEqual(@as(usize, 0), ck.unused());

    if (comptime builtin.os.tag != .windows) {
        var ck_lazy = try Checkpoint.openModelLazy(a, io, dir);
        defer ck_lazy.close();
        try t.expect(ck_lazy.isLazy());
        const m0 = ck_lazy.lazyMark();
        const t0 = try ck_lazy.get("language_model.layers.0.weight");
        const t7 = try ck_lazy.get("language_model.layers.7.weight");
        try t.expect(ck_lazy.lazyMark() >= m0 + 2);
        var expected0: [64]u8 = undefined;
        var expected7: [64]u8 = undefined;
        fillPattern(&expected0, 1);
        fillPattern(&expected7, 15);
        try t.expectEqualSlices(u8, &expected0, t0.bytes);
        try t.expectEqualSlices(u8, &expected7, t7.bytes);
        ck_lazy.unmapLazy(m0);
    }
}

test "checkpoint admission: parallel shard open preserves lowest-index error precedence with zero leaks" {
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const names = [_][]const u8{
        "model-00001-of-00006.safetensors",
        "model-00002-of-00006.safetensors",
        "model-00003-of-00006.safetensors",
        "model-00004-of-00006.safetensors",
        "model-00005-of-00006.safetensors",
        "model-00006-of-00006.safetensors",
    };
    const valid = try buildShard(a, &.{.{ .name = "w", .dtype = "U8", .shape = "4", .bytes = &.{ 1, 2, 3, 4 } }});
    defer a.free(valid);

    // Case 1: shard 1 is corrupt (BadSafetensors) and shard 4 is missing (FileNotFound) -> must return BadSafetensors.
    try tmp.dir.writeFile(io, .{ .sub_path = names[0], .data = valid });
    try tmp.dir.writeFile(io, .{ .sub_path = names[1], .data = "short" });
    try tmp.dir.writeFile(io, .{ .sub_path = names[2], .data = valid });
    try tmp.dir.writeFile(io, .{ .sub_path = names[3], .data = valid });
    try tmp.dir.writeFile(io, .{ .sub_path = names[5], .data = valid });

    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var paths: [names.len][:0]u8 = undefined;
    for (names, &paths) |n, *dst| dst.* = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, n }, 0);
    defer for (paths) |p| a.free(p);

    for (0..8) |_| {
        var ser: std.ArrayList(st.File) = .empty;
        defer ser.deinit(a);
        try t.expectError(error.BadSafetensors, open_shards.openAllWithWorkers(a, io, &paths, &.{}, .mapped, &ser, 1));
        try t.expectEqual(@as(usize, 0), ser.items.len);

        var par: std.ArrayList(st.File) = .empty;
        defer par.deinit(a);
        try t.expectError(error.BadSafetensors, open_shards.openAllWithWorkers(a, io, &paths, &.{}, .mapped, &par, 4));
        try t.expectEqual(@as(usize, 0), par.items.len);

        if (comptime builtin.os.tag != .windows) {
            var par_lazy: std.ArrayList(st.File) = .empty;
            defer par_lazy.deinit(a);
            try t.expectError(error.BadSafetensors, open_shards.openAllWithWorkers(a, io, &paths, &.{}, .lazy, &par_lazy, 4));
            try t.expectEqual(@as(usize, 0), par_lazy.items.len);
        }
    }

    // Case 2: shard 1 is missing (FileNotFound) and shard 4 is corrupt (BadSafetensors) -> must return FileNotFound.
    try tmp.dir.deleteFile(io, names[1]);
    try tmp.dir.writeFile(io, .{ .sub_path = names[4], .data = "short" });
    for (0..8) |_| {
        var par: std.ArrayList(st.File) = .empty;
        defer par.deinit(a);
        try t.expectError(error.FileNotFound, open_shards.openAllWithWorkers(a, io, &paths, &.{}, .mapped, &par, 4));
        try t.expectEqual(@as(usize, 0), par.items.len);
    }
}

test "checkpoint admission: parallel shard open refuses path traversal and balances every OOM" {
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    // Path traversal in index is refused before any shard opens.
    try tmp.dir.writeFile(io, .{
        .sub_path = "model.safetensors.index.json",
        .data = "{\"weight_map\":{\"a\":\"../escape.safetensors\",\"b\":\"model-00001-of-00002.safetensors\"}}",
    });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try t.expectError(error.BadIndex, Checkpoint.openModel(a, io, dir));
    if (comptime builtin.os.tag != .windows) {
        try t.expectError(error.BadIndex, Checkpoint.openModelLazy(a, io, dir));
    }

    // Valid 4-shard directory balances every induced allocation failure under parallel open.
    try tmp.dir.deleteFile(io, "model.safetensors.index.json");
    for (0..4) |si| {
        var nbuf: [64]u8 = undefined;
        const fname = try std.fmt.bufPrint(&nbuf, "model-{d:0>5}-of-00004.safetensors", .{si + 1});
        var tbuf: [32]u8 = undefined;
        const tname = try std.fmt.bufPrint(&tbuf, "t{d}", .{si});
        const img = try buildShard(a, &.{.{ .name = tname, .dtype = "U8", .shape = "8", .bytes = &.{ 0, 1, 2, 3, 4, 5, 6, 7 } }});
        defer a.free(img);
        try tmp.dir.writeFile(io, .{ .sub_path = fname, .data = img });
    }
    var plan = try Plan.read(a, io, dir);
    defer plan.deinit();

    var fail_idx: usize = 0;
    while (true) : (fail_idx += 1) {
        var failing = t.FailingAllocator.init(a, .{ .fail_index = fail_idx, .resize_fail_index = 0 });
        var files: std.ArrayList(st.File) = .empty;
        const gpa = @import("checkpoint_oom_test.zig").allocator(&failing);
        const res = open_shards.openAllWithWorkers(gpa, io, plan.paths, &.{}, .mapped, &files, 4);
        if (res) |_| {
            for (files.items) |*f| f.close(io);
            files.deinit(gpa);
        } else |err| {
            files.deinit(gpa);
            if (!failing.has_induced_failure) return err;
        }
        try t.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) break;
    }
}
