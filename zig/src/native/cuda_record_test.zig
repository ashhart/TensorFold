//! Host tests for CUDA --record tap resolution via core.jacobian_lens.readLayers and HostAdapter.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const record = @import("cuda_record.zig");
const t = std.testing;

const gpa = t.allocator;
const io = t.io;

fn writeLens(dir: std.Io.Dir, name: []const u8, header: []const u8, payload_bytes: usize) ![:0]u8 {
    const bytes = try gpa.alloc(u8, 8 + header.len + payload_bytes);
    defer gpa.free(bytes);
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    @memset(bytes[8 + header.len ..], 0);
    try dir.writeFile(io, .{ .sub_path = name, .data = bytes });
    return dir.realPathFileAlloc(io, name, gpa);
}

fn buildLensHeader(a: std.mem.Allocator, model_id: []const u8, revision: []const u8, layers: []const u32, width: usize, dtype: []const u8) !struct { header: []u8, payload: usize } {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    const meta = try std.fmt.allocPrint(a, "{{\"__metadata__\":{{\"model_id\":\"{s}\",\"revision\":\"{s}\",\"fit_settings\":\"wikitext-250\"}}", .{ model_id, revision });
    defer a.free(meta);
    try out.appendSlice(a, meta);
    var offset: usize = 0;
    const elem: usize = if (std.mem.eql(u8, dtype, "F32")) 4 else 2;
    const matrix_bytes = width * width * elem;
    for (layers) |layer| {
        const end = offset + matrix_bytes;
        const entry = try std.fmt.allocPrint(a, ",\"J.{d}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ layer, dtype, width, width, offset, end });
        defer a.free(entry);
        try out.appendSlice(a, entry);
        offset = end;
    }
    try out.appendSlice(a, "}");
    return .{ .header = try out.toOwnedSlice(a), .payload = offset };
}

test "cuda_record hfCacheIdentity parses POSIX and Windows HF cache snapshots and ignores plain paths" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const posix = (try record.hfCacheIdentity(a, "/cache/hub/models--Qwen--Qwen3.5-0.8B/snapshots/abc123def/")).?;
    try t.expectEqualStrings("Qwen/Qwen3.5-0.8B", posix.model_id);
    try t.expectEqualStrings("abc123def", posix.revision);
    const nested = (try record.hfCacheIdentity(a, "/hub/models--org--model--v2/snapshots/0123456789")).?;
    try t.expectEqualStrings("org/model--v2", nested.model_id);
    try t.expectEqualStrings("0123456789", nested.revision);
    try t.expect((try record.hfCacheIdentity(a, "/local/qwen3_5")) == null);
    try t.expect((try record.hfCacheIdentity(a, "/cache/models--bad/snapshots/abc")) == null);
}

test "cuda_record resolve reads 23-layer lens header in sorted order from config.json and HF snapshot" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "model");
    try tmp.dir.writeFile(io, .{ .sub_path = "model/config.json", .data = "{\"model_type\":\"qwen3_5\",\"model_id\":\"Qwen/Qwen3.5-0.8B\",\"revision\":\"rev1\"}" });
    const model_dir = try tmp.dir.realPathFileAlloc(io, "model", gpa);
    defer gpa.free(model_dir);

    // Unsorted 23 layers (22 down to 0) should come back sorted 0..22
    var unsorted: [23]u32 = undefined;
    for (&unsorted, 0..) |*v, i| v.* = @intCast(22 - i);
    const built = try buildLensHeader(a, "Qwen/Qwen3.5-0.8B", "rev1", &unsorted, 4, "BF16");
    const lens_path = try writeLens(tmp.dir, "lens.safetensors", built.header, built.payload);
    defer gpa.free(lens_path);

    const rec_dir = try std.fs.path.join(a, &.{ model_dir, "rows" });
    const default_tap = [_]u32{23};
    const Loaded = struct { taps: []const u32, record_shape: ?record.Shape };
    const loaded: Loaded = .{ .taps = &default_tap, .record_shape = .{ .width = 4, .layer_count = 24 } };
    var problem: []const u8 = "";

    var res = (try record.resolve(a, gpa, io, .{ .dir = model_dir, .model_type = "qwen3_5", .record = rec_dir, .record_lens = lens_path }, loaded, &problem)).?;
    defer res.deinit(gpa);
    try t.expectEqual(@as(usize, 23), res.taps.len);
    for (res.taps, 0..) |layer, i| try t.expectEqual(@as(u32, @intCast(i)), layer);

    // Also test HF snapshot layout without model_id/revision in config.json
    try tmp.dir.createDirPath(io, "hub/models--Qwen--Qwen3.5-0.8B/snapshots/rev1");
    try tmp.dir.writeFile(io, .{ .sub_path = "hub/models--Qwen--Qwen3.5-0.8B/snapshots/rev1/config.json", .data = "{\"model_type\":\"qwen3_5\"}" });
    const snap_dir = try tmp.dir.realPathFileAlloc(io, "hub/models--Qwen--Qwen3.5-0.8B/snapshots/rev1", gpa);
    defer gpa.free(snap_dir);
    var res2 = (try record.resolve(a, gpa, io, .{ .dir = snap_dir, .model_type = "qwen3_5", .record = rec_dir, .record_lens = lens_path }, loaded, &problem)).?;
    defer res2.deinit(gpa);
    try t.expectEqualSlices(u32, res.taps, res2.taps);

    // Without --record-lens, existing default taps remain untouched
    var plain = (try record.resolve(a, gpa, io, .{ .dir = model_dir, .model_type = "qwen3_5", .record = rec_dir }, loaded, &problem)).?;
    defer plain.deinit(gpa);
    try t.expectEqualSlices(u32, &default_tap, plain.taps);
    try t.expect(plain.owned == null);
}

test "cuda_record resolve fails closed on missing, corrupt, mismatched, out-of-range lens or unsupported family" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "model");
    try tmp.dir.writeFile(io, .{ .sub_path = "model/config.json", .data = "{\"model_type\":\"qwen3_5\",\"model_id\":\"Qwen/Qwen3.5-0.8B\",\"revision\":\"rev1\"}" });
    const model_dir = try tmp.dir.realPathFileAlloc(io, "model", gpa);
    defer gpa.free(model_dir);
    const default_tap = [_]u32{23};
    const Loaded = struct { taps: []const u32, record_shape: ?record.Shape };
    const loaded: Loaded = .{ .taps = &default_tap, .record_shape = .{ .width = 4, .layer_count = 24 } };
    const rec_dir = try std.fs.path.join(a, &.{ model_dir, "never_created" });

    var problem: []const u8 = "";
    // 1. Missing lens file
    const missing = try std.fs.path.join(a, &.{ model_dir, "missing.safetensors" });
    try t.expect((try record.resolve(a, gpa, io, .{ .dir = model_dir, .model_type = "qwen3_5", .record = rec_dir, .record_lens = missing }, loaded, &problem)) == null);
    try t.expect(std.mem.indexOf(u8, problem, "not found") != null);

    // 2. Model mismatch, revision mismatch, width mismatch, out-of-range layer, wrong dtype, truncated payload
    const bad_model = try buildLensHeader(a, "Other/Model", "rev1", &.{0}, 4, "BF16");
    const bad_rev = try buildLensHeader(a, "Qwen/Qwen3.5-0.8B", "rev2", &.{0}, 4, "BF16");
    const bad_width = try buildLensHeader(a, "Qwen/Qwen3.5-0.8B", "rev1", &.{0}, 8, "BF16");
    const bad_layer = try buildLensHeader(a, "Qwen/Qwen3.5-0.8B", "rev1", &.{24}, 4, "BF16");
    const bad_dtype = try buildLensHeader(a, "Qwen/Qwen3.5-0.8B", "rev1", &.{0}, 4, "F16");
    const ok_hdr = try buildLensHeader(a, "Qwen/Qwen3.5-0.8B", "rev1", &.{0}, 4, "BF16");
    const cases = [_]struct { name: []const u8, header: []const u8, payload: usize, needle: []const u8 }{
        .{ .name = "m.st", .header = bad_model.header, .payload = bad_model.payload, .needle = "model_id" },
        .{ .name = "r.st", .header = bad_rev.header, .payload = bad_rev.payload, .needle = "revision" },
        .{ .name = "w.st", .header = bad_width.header, .payload = bad_width.payload, .needle = "hidden_size" },
        .{ .name = "l.st", .header = bad_layer.header, .payload = bad_layer.payload, .needle = "out of range" },
        .{ .name = "d.st", .header = bad_dtype.header, .payload = bad_dtype.payload, .needle = "BF16" },
        .{ .name = "t.st", .header = ok_hdr.header, .payload = ok_hdr.payload - 1, .needle = "safetensors" },
    };
    for (cases) |c| {
        const path = try writeLens(tmp.dir, c.name, c.header, c.payload);
        defer gpa.free(path);
        problem = "";
        try t.expect((try record.resolve(a, gpa, io, .{ .dir = model_dir, .model_type = "qwen3_5", .record = rec_dir, .record_lens = path }, loaded, &problem)) == null);
        try t.expect(std.mem.indexOf(u8, problem, c.needle) != null);
    }
    // Refused lens must not create the --record output directory
    try t.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, rec_dir, .{}));

    // 3. Family without record_shape refuses --record-lens cleanly
    const ok_path = try writeLens(tmp.dir, "ok.st", ok_hdr.header, ok_hdr.payload);
    defer gpa.free(ok_path);
    const NoLens = struct { taps: []const u32 };
    try t.expect((try record.resolve(a, gpa, io, .{ .dir = model_dir, .model_type = "nemotron_h", .record = rec_dir, .record_lens = ok_path }, NoLens{ .taps = &default_tap }, &problem)) == null);
    try t.expect(std.mem.indexOf(u8, problem, "lens-selected") != null);

    // 4. --record-lens without --record refuses cleanly
    try t.expect((try record.resolve(a, gpa, io, .{ .dir = model_dir, .model_type = "qwen3_5", .record_lens = ok_path }, loaded, &problem)) == null);
    try t.expectEqualStrings("--record-lens needs --record", problem);
}

test "cuda_record arm and HostAdapter convert device features via readback and manage owned tap lifetime" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);

    const Fake = struct {
        prepared: usize = 0,
        device_calls: usize = 0,
        readback_calls: usize = 0,
        host_buf: [8]u8 = .{ 1, 2, 3, 4, 5, 6, 7, 8 },

        fn noopPrefill(_: *anyopaque, _: *lanes.Stream) anyerror!void {}
        fn noopFirst(_: *anyopaque, _: *lanes.Stream, _: u64) anyerror!u64 {
            return 0;
        }
        fn noopQueue(_: *anyopaque, _: *lanes.Stream, _: lanes.backend.Feed, _: u64) anyerror!u64 {
            return 0;
        }
        fn noopRead(_: *anyopaque, _: u64) anyerror!u32 {
            return 0;
        }
        fn noopVerify(_: *anyopaque, _: []const lanes.backend.Window, _: []lanes.backend.Verified) anyerror!void {}
        fn noopKeep(_: *anyopaque, _: []const lanes.backend.Window, _: []const []const u32) anyerror!void {}
        fn noopDraft(_: *anyopaque, _: []const lanes.backend.DraftRequest) anyerror!void {}
        fn noopRelease(_: *anyopaque, _: *lanes.Stream) void {}
        fn prep(p: *anyopaque, _: []const u32) anyerror!void {
            @as(*@This(), @ptrCast(@alignCast(p))).prepared += 1;
        }
        fn devFeat(p: *anyopaque, _: *lanes.Stream, _: []const u32, start: u64, count: u32) anyerror!lanes.backend.Features {
            @as(*@This(), @ptrCast(@alignCast(p))).device_calls += 1;
            return .{ .buffer = 0xDEADBEEF, .offset = start, .rows = count, .row_bytes = 4, .space = .device, .dtype = .bf16 };
        }
        fn hostReadback(p: *anyopaque, _: *lanes.Stream, _: []const u32, _: u64, count: u32) anyerror!lanes.backend.Features {
            const self: *@This() = @ptrCast(@alignCast(p));
            self.readback_calls += 1;
            return .{ .buffer = @intFromPtr(&self.host_buf), .offset = 0, .rows = count, .row_bytes = 4, .space = .host, .dtype = .bf16, .ready = .none };
        }
        fn extraBytes(_: *anyopaque) usize {
            return 4096;
        }
    };

    var fake_state: Fake = .{};
    const vt: lanes.backend.Backend.VTable = .{
        .prefill = Fake.noopPrefill,
        .first = Fake.noopFirst,
        .queue = Fake.noopQueue,
        .read = Fake.noopRead,
        .verify = Fake.noopVerify,
        .keep = Fake.noopKeep,
        .draft = Fake.noopDraft,
        .prepare_features = Fake.prep,
        .features = Fake.devFeat,
        .release = Fake.noopRelease,
    };
    const Loaded = struct {
        ctx: *anyopaque,
        readback: ?*const fn (*anyopaque, *lanes.Stream, []const u32, u64, u32) anyerror!lanes.backend.Features,
        record_extra_bytes: ?*const fn (*anyopaque) usize,
    };
    const loaded: Loaded = .{ .ctx = &fake_state, .readback = Fake.hostReadback, .record_extra_bytes = Fake.extraBytes };
    var served: struct { backend: lanes.backend.Backend, stream_bytes: usize } = .{ .backend = .{ .ptr = &fake_state, .vtable = &vt }, .stream_bytes = 1000 };

    const owned = try gpa.dupe(u32, &.{ 0, 5, 11 });
    var resolved: record.Resolved = .{ .taps = owned, .owned = owned };
    defer resolved.deinit(gpa);
    var problem: []const u8 = "";
    try t.expect(try record.arm(a, loaded, &served, resolved, &problem));
    try t.expectEqual(@as(usize, 1), fake_state.prepared);
    try t.expectEqual(@as(usize, 5096), served.stream_bytes);

    const rec_obj = try record.open(gpa, io, dir, &resolved, loaded, served.backend);
    defer rec_obj.free(gpa);
    try t.expect(resolved.owned == null);
    try t.expectEqual(@as(usize, 2), fake_state.prepared);

    var stream: lanes.Stream = undefined;
    const f = try rec_obj.recorded.backend().features(&stream, &.{ 0, 5, 11 }, 0, 2);
    try t.expectEqual(lanes.backend.Features.Space.host, f.space);
    try t.expectEqual(@as(usize, 1), fake_state.device_calls);
    try t.expectEqual(@as(usize, 1), fake_state.readback_calls);
}

test "cuda_record accepts checkpoint configs above eight MiB without losing identity" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const head = "{\"model_id\":\"fixture/large\",\"revision\":\"revision\"}";
    for ([_]usize{ 8_668_620, 9 << 20 }) |size| {
        const bytes = try a.alloc(u8, size);
        @memset(bytes, ' ');
        @memcpy(bytes[0..head.len], head);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = bytes });
        var problem: []const u8 = "";
        const identity = (try record.checkpointIdentity(a, io, dir, "lens", &problem)) orelse return error.MissingIdentity;
        try t.expectEqualStrings("fixture/large", identity.model_id);
        try t.expectEqualStrings("revision", identity.revision);
    }
}
