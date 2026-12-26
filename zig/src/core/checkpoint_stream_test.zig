//! Live checkpoint streaming integration tests: SHA-256 parity, lazy mode, fallbacks, >64 shards, and cancel.

const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const stream_load = @import("stream_load/root.zig");
const stream_files = @import("stream_load_files.zig");
const Checkpoint = @import("checkpoint.zig").Checkpoint;
const Layers = @import("checkpoint_direct.zig").Layers;
const st = @import("safetensors.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;
const t = std.testing;
const block = stream_load.alignment;

const Spec = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    bytes: usize,
};

fn buildShard(a: std.mem.Allocator, specs: []const Spec, seed: u64) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    try header.append(a, '{');
    var cursor: usize = 0;
    for (specs, 0..) |sp, i| {
        if (i > 0) try header.append(a, ',');
        try header.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ sp.name, sp.dtype });
        for (sp.shape, 0..) |dim, j| {
            if (j > 0) try header.append(a, ',');
            try header.print(a, "{d}", .{dim});
        }
        try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ cursor, cursor + sp.bytes });
        cursor += sp.bytes;
    }
    try header.append(a, '}');
    const out = try a.alloc(u8, 8 + header.items.len + cursor);
    std.mem.writeInt(u64, out[0..8], header.items.len, .little);
    @memcpy(out[8..][0..header.items.len], header.items);
    var prng = std.Random.DefaultPrng.init(seed);
    prng.random().bytes(out[8 + header.items.len ..]);
    return out;
}

fn sha256(bytes: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    Sha256.hash(bytes, &out, .{});
    return out;
}

fn writeMultiShardFixture(a: std.mem.Allocator, io: std.Io, tmp: *std.testing.TmpDir) !void {
    const s0 = [_]Spec{
        .{ .name = "model.layers.0.q", .dtype = "BF16", .shape = &.{ 3, block + 7 }, .bytes = 6 * (block + 7) },
        .{ .name = "model.layers.0.empty", .dtype = "I32", .shape = &.{0}, .bytes = 0 },
        .{ .name = "model.layers.1.q", .dtype = "F32", .shape = &.{block + 3}, .bytes = 4 * (block + 3) },
        .{ .name = "model.embed", .dtype = "U8", .shape = &.{137}, .bytes = 137 },
    };
    const s1 = [_]Spec{
        .{ .name = "model.layers.0.k", .dtype = "U8", .shape = &.{1}, .bytes = 1 },
        .{ .name = "model.layers.1.k", .dtype = "BF16", .shape = &.{ 2, block + 11 }, .bytes = 4 * (block + 11) },
        .{ .name = "model.layers.2.q", .dtype = "U8", .shape = &.{2 * block + 19}, .bytes = 2 * block + 19 },
    };
    const s2 = [_]Spec{
        .{ .name = "model.layers.0.v", .dtype = "F32", .shape = &.{2 * block + 5}, .bytes = 4 * (2 * block + 5) },
        .{ .name = "model.layers.2.v", .dtype = "U8", .shape = &.{17}, .bytes = 17 },
        .{ .name = "model.head", .dtype = "U8", .shape = &.{257}, .bytes = 257 },
    };
    const all = [_][]const Spec{ &s0, &s1, &s2 };
    for (all, 0..) |specs, i| {
        const img = try buildShard(a, specs, 100 + i);
        defer a.free(img);
        var name: [32]u8 = undefined;
        const sub = try std.fmt.bufPrint(&name, "model-0000{d}-of-00003.safetensors", .{i + 1});
        try tmp.dir.writeFile(io, .{ .sub_path = sub, .data = img });
    }
}

test "checkpoint stream: SHA-256 bit-exact parity across mmap, pread, direct stream_load, and buffered fallback" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeMultiShardFixture(gpa, io, &tmp);
    var dir_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    const layer_tensors = [3][]const []const u8{
        &.{ "model.layers.0.q", "model.layers.0.k", "model.layers.0.v", "model.layers.0.empty" },
        &.{ "model.layers.1.q", "model.layers.1.k" },
        &.{ "model.layers.2.q", "model.layers.2.v" },
    };

    // Baseline 1 & 2: standard mmap vs pread (Checkpoint.readAt)
    var ref_ck = try Checkpoint.openModel(gpa, io, dir);
    defer ref_ck.close();
    var ref_hashes = std.StringHashMap([32]u8).init(gpa);
    defer ref_hashes.deinit();
    var ref_ptrs = std.StringHashMap(usize).init(gpa);
    defer ref_ptrs.deinit();
    for (layer_tensors) |group| for (group) |name| {
        const mapped_t = try ref_ck.get(name);
        const h_mmap = sha256(mapped_t.bytes);
        const pread_buf = try gpa.alloc(u8, mapped_t.bytes.len);
        defer gpa.free(pread_buf);
        try ref_ck.readAt(name, 0, pread_buf);
        try t.expectEqualSlices(u8, &h_mmap, &sha256(pread_buf));
        try ref_hashes.put(name, h_mmap);
        try ref_ptrs.put(name, @intFromPtr(mapped_t.bytes.ptr));
    };

    // Streamed direct (auto) and explicit buffered fallback across serial and multi-reader modes
    for ([_]bool{ true, false }) |try_direct| {
        for ([_]usize{ 1, 4 }) |readers| {
            var ck = try Checkpoint.openModel(gpa, io, dir);
            defer ck.close();
            var layers = if (try_direct) Layers.init(gpa, &ck, readers) else Layers.initBuffered(gpa, &ck, readers);
            defer layers.deinit();
            if (try_direct and !layers.on()) continue;
            try t.expect(layers.on());
            if (!try_direct) try t.expectEqual(@as(usize, 0), layers.directShards());

            // Sequential with lookahead (layers 0 -> 1 -> 2) plus an empty layer (layer 99)
            for (layer_tensors, 0..) |group, i| {
                const next: ?usize = if (i + 1 < layer_tensors.len) i + 1 else null;
                try layers.layerAt("model.layers.{d}.", i, next);
                for (group) |name| {
                    const got = try ck.get(name);
                    try t.expectEqualSlices(u8, &ref_hashes.get(name).?, &sha256(got.bytes));
                    if (got.bytes.len > 0) try t.expect(got.bytes.ptr != @as([*]const u8, @ptrFromInt(ref_ptrs.get(name).?)));
                }
            }
            try layers.enter("model.layers.99.", null);
            layers.mapped();
            _ = try ck.get("model.embed");
            _ = try ck.get("model.head");
            try t.expectEqual(@as(usize, 0), ck.unused());
        }
    }
}

test "checkpoint stream: lazy checkpoint streams every layer via stream_load with zero lazy mmaps" {
    if (comptime !st.File.Lazy.supported) return error.SkipZigTest;
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeMultiShardFixture(gpa, io, &tmp);
    var dir_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    var ref_ck = try Checkpoint.openModel(gpa, io, dir);
    defer ref_ck.close();
    var lazy_ck = try Checkpoint.openModelLazy(gpa, io, dir);
    defer lazy_ck.close();
    var layers = Layers.initBuffered(gpa, &lazy_ck, 3);
    defer layers.deinit();
    try t.expect(layers.on());

    const names = [_][2][]const u8{
        .{ "model.layers.0.", "model.layers.0.q" },
        .{ "model.layers.1.", "model.layers.1.k" },
        .{ "model.layers.2.", "model.layers.2.q" },
    };
    for (names, 0..) |pair, i| {
        try layers.enter(pair[0], if (i + 1 < names.len) names[i + 1][0] else null);
        const got = try lazy_ck.get(pair[1]);
        const want = try ref_ck.get(pair[1]);
        try t.expectEqualSlices(u8, &sha256(want.bytes), &sha256(got.bytes));
    }
    try t.expectEqual(@as(u64, 0), lazy_ck.lazyMark());
}

test "checkpoint stream: Linux O_DIRECT EINVAL falls back cleanly to buffered reads with bit-exact SHA-256" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeMultiShardFixture(gpa, io, &tmp);
    var dir_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    var ck = try Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const paths = try gpa.alloc([:0]const u8, ck.files.items.len);
    defer gpa.free(paths);
    for (ck.files.items, paths) |*f, *p| p.* = f.path;
    var files = try stream_files.Files.open(gpa, paths);
    defer files.close();

    // Refuse the first read on each direct shard with EINVAL to trigger direct_io's live F_SETFL fallback
    const InvalSource = struct {
        files: *stream_files.Files,
        injected: [3]std.atomic.Value(bool) = .{ .init(false), .init(false), .init(false) },
        fallbacks: std.atomic.Value(usize) = .init(0),

        fn pread(ctx: *anyopaque, fd: platform.c.fd_t, buf: [*]u8, len: usize, offset: u64) isize {
            const flag: *std.atomic.Value(bool) = @ptrCast(@alignCast(ctx));
            if (flag.cmpxchgStrong(false, true, .acq_rel, .acquire) == null) {
                std.c._errno().* = @backingInt(std.c.E.INVAL);
                return -1;
            }
            return platform.c.pread(fd, buf, len, @intCast(offset));
        }

        fn read(ptr: *anyopaque, chunk: stream_load.Chunk, dst: stream_load.Buffer) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            var file = self.files.files[chunk.file];
            file.direct = self.files.live_direct[chunk.file].load(.acquire);
            var fell_back = false;
            _ = if (file.direct) try file.readVia(dst, chunk.offset, chunk.len, &self.injected[chunk.file], pread, &fell_back) else try file.readChecked(dst, chunk.offset, chunk.len, &fell_back);
            if (fell_back) {
                self.files.live_direct[chunk.file].store(false, .release);
                _ = self.fallbacks.fetchAdd(1, .monotonic);
            }
        }
    };

    var ref_ck = try Checkpoint.openModel(gpa, io, dir);
    defer ref_ck.close();
    const had_direct = files.directCount();
    var src: InvalSource = .{ .files = &files };
    var layers = Layers.initWithSource(gpa, &ck, 2, .{ .ptr = &src, .read = InvalSource.read });
    defer layers.deinit();
    for (0..3) |i| {
        try layers.layerAt("model.layers.{d}.", i, if (i + 1 < 3) i + 1 else null);
        var buf: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.q", .{i});
        const got = try ck.get(name);
        const want = try ref_ck.get(name);
        try t.expectEqualSlices(u8, &sha256(want.bytes), &sha256(got.bytes));
    }
    if (had_direct > 0) {
        try t.expectEqual(@as(usize, 0), files.directCount());
        try t.expect(src.fallbacks.load(.monotonic) >= 1);
    }
}

test "checkpoint stream: bound snapshot and unopenable shard path fall back automatically to mmap" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const specs = [_]Spec{.{ .name = "layers.0.w", .dtype = "U8", .shape = &.{block + 33}, .bytes = block + 33 }};
    const img = try buildShard(gpa, &specs, 77);
    defer gpa.free(img);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = img });
    var dir_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    // Snapshot-backed Checkpoint has no disk path to stream: Layers stays off and serves exact bytes
    {
        const raw = try tmp.dir.openFile(io, "model.safetensors", .{});
        var snap_ck: Checkpoint = .{ .gpa = gpa, .io = io };
        defer snap_ck.close();
        try snap_ck.files.append(gpa, try st.File.openHandleSnapshot(gpa, io, raw, "model.safetensors", &.{}));
        var layers = Layers.initBuffered(gpa, &snap_ck, 2);
        defer layers.deinit();
        try t.expect(!layers.on());
        try layers.enter("layers.0.", null);
        try t.expectEqualSlices(u8, &sha256(img[img.len - (block + 33) ..]), &sha256((try snap_ck.get("layers.0.w")).bytes));
    }

    // Path unlinked after mmap open: stream_load_files.Files.open fails, Layers falls back cleanly to mmap
    if (builtin.os.tag != .windows) {
        var ck = try Checkpoint.openModel(gpa, io, dir);
        defer ck.close();
        try tmp.dir.deleteFile(io, "model.safetensors");
        var layers = Layers.initBuffered(gpa, &ck, 2);
        defer layers.deinit();
        try t.expect(!layers.on());
        try layers.enter("layers.0.", null);
        try t.expectEqualSlices(u8, &sha256(img[img.len - (block + 33) ..]), &sha256((try ck.get("layers.0.w")).bytes));
    }
}

test "checkpoint stream: >64 shards (70 shards) stream cleanly past the old 64-source cap" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const count = 70;
    for (0..count) |i| {
        var unique: [32]u8 = undefined;
        const full = try std.fmt.bufPrint(&unique, "layers.{d}.w_{d}", .{ i % 2, i });
        const specs = [_]Spec{.{ .name = full, .dtype = "U8", .shape = &.{256 + i}, .bytes = 256 + i }};
        const img = try buildShard(gpa, &specs, 500 + i);
        defer gpa.free(img);
        var fname: [48]u8 = undefined;
        const sub = try std.fmt.bufPrint(&fname, "model-{d:0>5}-of-00070.safetensors", .{i + 1});
        try tmp.dir.writeFile(io, .{ .sub_path = sub, .data = img });
    }
    var dir_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    var ref_ck = try Checkpoint.openModel(gpa, io, dir);
    defer ref_ck.close();
    var ck = try Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    var layers = Layers.initBuffered(gpa, &ck, 4);
    defer layers.deinit();
    try t.expect(layers.on());
    for (0..2) |layer| {
        try layers.layerAt("layers.{d}.", layer, if (layer == 0) 1 else null);
        for (0..count) |i| if (i % 2 == layer) {
            var name_buf: [32]u8 = undefined;
            const full = try std.fmt.bufPrint(&name_buf, "layers.{d}.w_{d}", .{ layer, i });
            const got = try ck.get(full);
            const want = try ref_ck.get(full);
            try t.expectEqualSlices(u8, &sha256(want.bytes), &sha256(got.bytes));
        };
    }
}

test "checkpoint stream: mapped and out-of-order enter cancel in-flight lookahead cleanly without leaks" {
    const gpa = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeMultiShardFixture(gpa, io, &tmp);
    var dir_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});

    var ck = try Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const paths = try gpa.alloc([:0]const u8, ck.files.items.len);
    defer gpa.free(paths);
    for (ck.files.items, paths) |*f, *p| p.* = f.path;
    var files = try stream_files.Files.openBuffered(gpa, paths);
    defer files.close();

    const SlowSource = struct {
        inner: stream_load.Source,
        gate: std.Io.Event = .unset,
        hold_from_call: usize,
        calls: std.atomic.Value(usize) = .init(0),

        fn read(ptr: *anyopaque, chunk: stream_load.Chunk, dst: stream_load.Buffer) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (self.calls.fetchAdd(1, .acq_rel) >= self.hold_from_call) self.gate.waitUncancelable(t.io);
            return self.inner.read(self.inner.ptr, chunk, dst);
        }
    };

    var slow: SlowSource = .{ .inner = files.source(), .hold_from_call = 4 };
    var layers = Layers.initWithSource(gpa, &ck, 2, .{ .ptr = &slow, .read = SlowSource.read });
    defer layers.deinit();
    try layers.enter("model.layers.0.", "model.layers.1.");
    // release the gate after requesting cancel via out-of-order jump to layer 2
    const Unblock = struct {
        ev: *std.Io.Event,
        fn go(ev: *std.Io.Event) void {
            std.Io.sleep(t.io, .fromMilliseconds(5), .awake) catch {};
            ev.set(t.io);
        }
    };
    const th = try std.Thread.spawn(.{}, Unblock.go, .{&slow.gate});
    defer th.join();
    try layers.enter("model.layers.2.", null);
    var ref_ck = try Checkpoint.openModel(gpa, io, dir);
    defer ref_ck.close();
    const got = try ck.get("model.layers.2.q");
    const want = try ref_ck.get("model.layers.2.q");
    try t.expectEqualSlices(u8, &sha256(want.bytes), &sha256(got.bytes));
}

test {
    _ = @import("checkpoint_direct.zig");
}
