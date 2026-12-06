//! Kindling AI Tessa: complete release-header placement and the stored head's integrity boundary.
const std = @import("std");
const plan = @import("src/families/qwen_shared/exlr8_plan.zig");
const reader = @import("src/families/qwen_shared/exlr8_reader.zig");
const ex = @import("src/core/exlr8.zig");
const R = reader.Reader(ex);
const a = std.testing.allocator;
const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    packet: std.json.Value,
    manifest: std.json.Value,
    fn open() !Fixture {
        const path = @import("tessa_inputs").packet;
        if (path.len == 0) return error.SkipZigTest;
        var arena = std.heap.ArenaAllocator.init(a);
        errdefer arena.deinit();
        const gpa = arena.allocator();
        const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, gpa, .limited(4 << 20));
        const p = try std.json.parseFromSliceLeaky(std.json.Value, gpa, text, .{});
        const m = p.object.get("small").?.object.get("manifests/exlr8-manifest-bit215.json").?.string;
        return .{ .arena = arena, .packet = p, .manifest = try std.json.parseFromSliceLeaky(std.json.Value, gpa, m, .{}) };
    }
    fn inspect(f: *Fixture, why: *plan.Problem) !plan.Plan {
        return plan.inspect(f.arena.allocator(), f.packet.object.get("headers").?, f.manifest, "bit215", why);
    }
};
test "Tessa EXLR8 complete pinned inventory binds every text tensor" {
    var f = try Fixture.open();
    defer f.arena.deinit();
    var why: plan.Problem = .{};
    const p = f.inspect(&why) catch |err| {
        std.debug.print("{s}\n", .{why.text()});
        return err;
    };
    try std.testing.expectEqual(@as(usize, 427), p.entries.len);
    try std.testing.expectEqual(@as(usize, 1229), p.physical);
    try std.testing.expectEqual(@as(usize, 200), p.matrices);
    var widths: [5]usize = @splat(0);
    for (p.entries) |e| {
        try std.testing.expect(e.role == .target or e.role == .vocab);
        widths[e.width] += 1;
    }
    try std.testing.expectEqual(@as(usize, 145), widths[2]);
    try std.testing.expectEqual(@as(usize, 55), widths[3]);
    try std.testing.expectEqualSlices(usize, &.{ 248320, 4096 }, p.find("lm_head.weight").?.shape);
    const headers = f.packet.object.get("headers").?.object;
    for (headers.keys(), headers.values()) |file, h| for (h.object.keys()) |name| {
        if (std.mem.eql(u8, name, "__metadata__")) continue;
        var hits: usize = 0;
        for (p.entries) |e| {
            if (std.mem.eql(u8, e.file, file) and std.mem.startsWith(u8, name, e.stored) and (name.len == e.stored.len or name[e.stored.len] == '.')) hits += 1;
        }
        try std.testing.expectEqual(@as(usize, 1), hits);
    };
}
test "Tessa EXLR8 default and explicit bit215 select the only manifest; unknown variants refuse by name" {
    var f = try Fixture.open();
    defer f.arena.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(std.testing.io, "manifests", .default_dir);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "manifests/exlr8-manifest-bit215.json", .data = f.packet.object.get("small").?.object.get("manifests/exlr8-manifest-bit215.json").?.string });
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(root);
    for ([_]?[]const u8{ null, "bit215" }) |v| {
        const got = (try R.selected(a, std.testing.io, root, v)).?;
        defer a.free(got);
        try std.testing.expectEqualStrings("bit215", got);
    }
    var why: plan.Problem = .{};
    try std.testing.expectError(error.QwenExlr8Profile, R.open(a, std.testing.io, root, "k4", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "k4") != null);
}
test "Tessa EXLR8 missing selected records and checksums, wrong head scales and unknown variants refuse by name" {
    var f = try Fixture.open();
    defer f.arena.deinit();
    const gpa = f.arena.allocator();
    const headers = f.packet.object.get("headers").?;
    var h = headers.object.get("dense/exlr8-dense-000.safetensors").?.object;
    var why: plan.Problem = .{};
    const n = "mlp.down_proj.k2.checksum";
    const removed = h.fetchSwapRemove(n).?;
    headers.object.getPtr("dense/exlr8-dense-000.safetensors").?.object = h;
    try std.testing.expectError(error.QwenExlr8MissingTensor, f.inspect(&why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), n) != null);
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "dense-000") != null);
    try h.put(gpa, removed.key, removed.value);
    // Object-map removal changes its count; put the edited map back in the catalog.
    headers.object.getPtr("dense/exlr8-dense-000.safetensors").?.object = h;
    _ = try f.inspect(&why);
    const rec_name = "mlp.down_proj.k2.record";
    const rec = h.fetchSwapRemove(rec_name).?;
    headers.object.getPtr("dense/exlr8-dense-000.safetensors").?.object = h;
    try std.testing.expectError(error.QwenExlr8MissingTensor, f.inspect(&why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), rec_name) != null);
    try h.put(gpa, rec.key, rec.value);
    headers.object.getPtr("dense/exlr8-dense-000.safetensors").?.object = h;
    _ = try f.inspect(&why);
    const scales = headers.object.get("dense/exlr8-vocab.safetensors").?.object.get("lm_head.s4").?.object.get("shape").?;
    scales.array.items[1] = .{ .integer = 127 };
    try std.testing.expectError(error.QwenExlr8Shape, f.inspect(&why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "lm_head.s4") != null);
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "exlr8-vocab.safetensors") != null);
    scales.array.items[1] = .{ .integer = 128 };
    try std.testing.expectError(error.QwenExlr8Profile, plan.inspect(gpa, headers, f.manifest, "bit999", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "bit999") != null);
}
test "Tessa EXLR8 publisher identity refuses changed file size and bytes by filename" {
    var why: plan.Problem = .{};
    try std.testing.expectError(error.QwenExlr8Hash, reader.tessa_head.verify("bad bytes", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), reader.tessa_head.file) != null);
    const original = "synthetic head bytes";
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(original, &hash, .{});
    const line = try std.fmt.allocPrint(a, "{s} {d}", .{ std.fmt.bytesToHex(hash, .lower), original.len });
    defer a.free(line);
    try reader.verifyHash(line, reader.tessa_head.file, original, &why);
    try std.testing.expectError(error.QwenExlr8Hash, reader.verifyHash(line, reader.tessa_head.file, "synthetic head byteX", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), reader.tessa_head.file) != null);
    try std.testing.expectError(error.QwenExlr8Hash, reader.verifyHash(reader.tessa_head.sha256 ++ " 19", reader.tessa_head.file, original, &why));
}
test "Tessa EXLR8 packed int4 head keeps codes and F16 scales and decodes every nibble exactly" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const fixture = @import("src/core/exlr8_layer_fixture.zig");
    var b = try fixture.Builder.init(gpa, "{\"format\":\"exlr8-v4\"}");
    const fields = [8]i64{ 2, 256, 128, 0, 0, 0, 0, 0 };
    var codes: [256 * 64]u8 = undefined;
    for (&codes, 0..) |*v, i| v.* = @truncate(i * 37);
    var scales: [256 * 4]f16 = undefined;
    for (&scales, 0..) |*v, i| v.* = @as(f16, @floatFromInt(1 + i % 7)) / 8;
    _ = try b.add("lm_head.record", "I64", &.{8}, std.mem.sliceAsBytes(&fields), 64);
    _ = try b.add("lm_head.q4", "U8", &.{ 256, 64 }, &codes, codes.len);
    _ = try b.add("lm_head.s4", "F16", &.{ 256, 4 }, std.mem.sliceAsBytes(&scales), scales.len * 2);
    try b.write(tmp.dir, "head.safetensors");
    const self = try a.create(R);
    self.* = .{ .allocator = a, .arena = std.heap.ArenaAllocator.init(a) };
    defer self.deinit(std.testing.io);
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/head.safetensors", .{tmp.sub_path});
    const file = try ex.safetensors.File.open(a, std.testing.io, path);
    try self.files.append(a, .{ .relative = reader.tessa_head.file, .file = file, .view = try ex.metadata.View.parse(self.arena.allocator(), file.map.memory) });
    const e: plan.Entry = .{ .file = reader.tessa_head.file, .stored = "lm_head", .canonical = "lm_head.weight", .role = .vocab, .layer = null, .shape = &.{ 256, 128 }, .packed_head = true };
    var why: plan.Problem = .{};
    try std.testing.expectError(error.QwenExlr8Hash, self.matrix(e, &why));
    // This fixture models the state after a file hash passes; it is not a receipt for the real publisher payload.
    self.head_verified = true;
    const m = try self.matrix(e, &why);
    var p = ex.pack.Pack.init(a);
    defer p.deinit();
    const t = (try p.linear(m, .{ 0, 256 }, .{ 0, 128 })).rows;
    const j = p.dense_jobs.items[t.job];
    try std.testing.expectEqual(@as(u32, 2), j.format);
    try std.testing.expectEqualSlices(u8, &codes, p.bytes.items[j.w..][0..codes.len]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&scales), p.bytes.items[j.s..][0 .. scales.len * 2]);
    const decoded = try gpa.alloc(f32, 256 * 128);
    try m.rows(0, 256, decoded);
    for (decoded, 0..) |got, i| {
        const q: i32 = if (i % 2 == 0) codes[i / 2] & 15 else codes[i / 2] >> 4;
        const want: f32 = @as(f32, @floatFromInt(q - 8)) * @as(f32, scales[i / 32]);
        try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
    }
    const groups = try ex.job.denseGroups(gpa, p.dense_jobs.items);
    try std.testing.expectEqual(@as(usize, 8), groups.len);
    for (groups, 0..) |group, i| try std.testing.expectEqual([2]u32{ 0, @intCast(i) }, group);
}
test "Tessa EXLR8 K2 and K3 still require their own record and checksum after head verification" {
    const fixture = @import("src/core/exlr8_layer_fixture.zig");
    for ([_]u8{ 2, 3 }) |width| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const gpa = arena.allocator();
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const base = try std.fmt.allocPrint(gpa, "mlp.up_proj.k{d}", .{width});
        const rec = [8]i64{ 1, 128, 128, width, 1, 128, 0, 0 };
        const data = try gpa.alloc(u8, 128 * 128 * @as(usize, width) / 8);
        @memset(data, 0x71);
        const scales: [128]f16 = @splat(0.5);
        var h = ex.xxhash64.Hasher.init(0);
        h.update(data);
        h.update(std.mem.sliceAsBytes(&scales));
        h.update(std.mem.sliceAsBytes(&scales));
        const sums = [_]u64{h.final()};
        for ([_][]const u8{ "good", "bad", "missing" }) |case| {
            var builder = try fixture.Builder.init(gpa, "{\"format\":\"exlr8-v4\",\"codebooks\":\"pmcgx V2 L20 0xCBAC1FED 0xBCA14C51, E4M3 rounding\"}");
            _ = try builder.add(try std.mem.concat(gpa, u8, &.{ base, ".record" }), "I64", &.{8}, std.mem.sliceAsBytes(&rec), 64);
            _ = try builder.add(try std.mem.concat(gpa, u8, &.{ base, ".trellis.pmcgx" }), "U8", &.{ 1, data.len }, data, data.len);
            _ = try builder.add(try std.mem.concat(gpa, u8, &.{ base, ".suh" }), "F16", &.{128}, std.mem.sliceAsBytes(&scales), 256);
            _ = try builder.add(try std.mem.concat(gpa, u8, &.{ base, ".svh" }), "F16", &.{128}, std.mem.sliceAsBytes(&scales), 256);
            const sum = [_]u64{sums[0] ^ @intFromBool(std.mem.eql(u8, case, "bad"))};
            if (!std.mem.eql(u8, case, "missing")) _ = try builder.add(try std.mem.concat(gpa, u8, &.{ base, ".checksum" }), "U64", &.{1}, std.mem.sliceAsBytes(&sum), 8);
            const filename = try std.fmt.allocPrint(gpa, "{s}.safetensors", .{case});
            try builder.write(tmp.dir, filename);
        }
        const self = try a.create(R);
        self.* = .{ .allocator = a, .arena = std.heap.ArenaAllocator.init(a), .head_verified = true };
        defer self.deinit(std.testing.io);
        for ([_][]const u8{ "good", "bad", "missing" }) |case| {
            const rel = try std.fmt.allocPrint(gpa, "{s}.safetensors", .{case});
            const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, rel });
            const file = try ex.safetensors.File.open(a, std.testing.io, path);
            try self.files.append(a, .{ .relative = rel, .file = file, .view = try ex.metadata.View.parse(self.arena.allocator(), file.map.memory) });
        }
        var e: plan.Entry = .{ .file = "good.safetensors", .stored = base, .canonical = "unused", .role = .target, .layer = 0, .shape = &.{ 128, 128 }, .width = width };
        var why: plan.Problem = .{};
        _ = try self.matrix(e, &why);
        e.width = if (width == 2) 3 else 2;
        try std.testing.expectError(error.QwenExlr8Shape, self.matrix(e, &why));
        e.width = width;
        e.file = "bad.safetensors";
        try std.testing.expectError(error.Exlr8ChecksumMismatch, self.matrix(e, &why));
        e.file = "missing.safetensors";
        try std.testing.expectError(error.NoExlr8Checksums, self.matrix(e, &why));
    }
}
