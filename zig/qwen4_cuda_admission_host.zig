//! Real TFQ release headers exercise CUDA admission without checkpoint payloads or a device.
const std = @import("std");
const family = @import("qwen4").family;
const C = @import("cuda");
const F = C.tfq6_format;
const Pack = family.cuda_tfq6_pack.Pack(C);
const a = std.testing.allocator;
const fixture = "src/families/qwen4/fixtures/";
const Value = std.json.Value;

fn evidence() !std.json.Parsed(Value) {
    return std.json.parseFromSlice(Value, a, @embedFile(fixture ++ "tfq-cuda-preflight.json"), .{});
}

fn row(doc: Value, pack: []const u8, layer: usize) ![]const Value {
    for (doc.object.get("rows").?.array.items) |entry| {
        const fields = entry.array.items;
        if (std.mem.eql(u8, fields[0].string, pack) and number(fields[2]) == layer) return fields;
    }
    return error.MissingTfq6Fixture;
}

fn number(v: Value) u64 {
    return @intCast(v.integer);
}

fn prefix(doc: Value, fields: []const Value) ![64 + 771 * 128]u8 {
    var raw = std.mem.zeroes([64 + 771 * 128]u8);
    const header = doc.object.get("header").?.array.items;
    var h = std.mem.zeroes(F.Tfp6Header);
    h.magic = @intCast(number(header[0]));
    h.version = @intCast(number(header[1]));
    h.num_tensors = @intCast(number(header[2]));
    h.flags = @intCast(number(header[3]));
    h.off_meta = number(header[4]);
    h.off_scales = number(header[5]);
    h.off_weights = number(fields[4]);
    @memcpy(raw[0..64], std.mem.asBytes(&h));
    const templates = doc.object.get("tensor_templates").?.array.items;
    const rates = fields[6].string;
    try std.testing.expectEqual(@as(usize, 771), rates.len);
    const metas = std.mem.bytesAsSlice(F.Tfp6TensorMeta, raw[64..]);
    for (metas, rates, 0..) |*m, rate, i| {
        const t = templates[i % 3].array.items;
        const name = if (i < 768)
            try std.fmt.bufPrint(&m.name, "e{d:0>3}.{s}", .{ i / 3, t[0].string })
        else
            try std.fmt.bufPrint(&m.name, "shared.{s}", .{t[0].string});
        @memset(m.name[name.len..], 0);
        m.r = @intCast(number(t[1]));
        m.c = @intCast(number(t[2]));
        m.orig_r = @intCast(number(t[3]));
        m.orig_c = @intCast(number(t[4]));
        m.flags = @intCast(number(t[5]));
        m.rate_x2 = try std.fmt.charToDigit(rate, 16);
    }
    return raw;
}

fn config(old: bool, p: *family.Problem) !family.Config {
    return family.config.parse(a, if (old) @embedFile(fixture ++ "tfq-ultra-config.json") else @embedFile(fixture ++ "tfq-v2b-config.json"), p);
}

fn shard(tmp: std.testing.TmpDir, raw: []const u8, layer: usize, len: u64) !void {
    var name: [48]u8 = undefined;
    const file = try tmp.dir.createFile(std.testing.io, try std.fmt.bufPrint(&name, "moe_L{d:0>2}.tffp6", .{layer}), .{});
    defer file.close(std.testing.io);
    try file.writePositionalAll(std.testing.io, raw, 0);
    try file.setLength(std.testing.io, len);
}

test "Qwen4 CUDA TFQ admission: real V2b and Ultra expert metadata use the existing rate range" {
    const io = std.testing.io;
    const doc = try evidence();
    defer doc.deinit();
    for ([_]bool{ false, true }) |old| {
        var p: family.Problem = .{};
        var c = try config(old, &p);
        defer c.deinit();
        _ = try family.native_admission.check(&c, .cuda, &p);
        c.layers = 1;
        const fields = try row(doc.value, if (old) "ultra" else "4.60", 0);
        const raw = try prefix(doc.value, fields);
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try shard(tmp, &raw, 0, number(fields[5]));
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        const bytes = try Pack.bytes(a, io, dir, &c, &p);
        try std.testing.expectEqual(number(fields[5]) + 257 * @sizeOf(F.ExpertMeta), bytes);
        const metas = std.mem.bytesAsSlice(F.Tfp6TensorMeta, raw[64..]);
        try std.testing.expectEqual(@as(usize, 771), metas.len);
        for (metas) |*m| {
            try std.testing.expect(m.hasA8());
            try std.testing.expect(!m.isMixed());
            try std.testing.expect(F.validRateX2(m.rate_x2));
        }
    }
    for (6..13) |rate| try std.testing.expect(F.validRateX2(@intCast(rate)));
}

test "Qwen4 CUDA TFQ admission: planted layout mismatch refuses before dense placement and names the tensor" {
    const io = std.testing.io;
    var p: family.Problem = .{};
    var c = try config(false, &p);
    defer c.deinit();
    c.layers = 1;
    const doc = try evidence();
    defer doc.deinit();
    const fields = try row(doc.value, "4.60", 0);
    const original = try prefix(doc.value, fields);
    for (0..3) |plant| {
        var raw = original;
        const m = std.mem.bytesAsSlice(F.Tfp6TensorMeta, raw[64..]);
        switch (plant) {
            0 => m[0].orig_r -= 1,
            1 => m[0].rate_x2 = 13,
            else => m[0].flags &= ~F.flag_a8_hadamard,
        }
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try shard(tmp, &raw, 0, number(fields[5]));
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        try std.testing.expectError(error.UnsupportedQwen4, Pack.bytes(a, io, dir, &c, &p));
        try std.testing.expect(std.mem.indexOf(u8, p.name(), "moe_L00.tffp6/e000.gate") != null);
    }
}

test "Qwen4 CUDA TFQ admission: every layer of all five pinned V2b packs passes preflight" {
    const doc = try evidence();
    defer doc.deinit();
    try std.testing.expectEqual(@as(usize, 201), doc.value.object.get("rows").?.array.items.len);
    const packs = [_][]const u8{ "4.05", "3.00", "2.50", "2.00", "4.60" };
    const revisions = [_][]const u8{ "00db803b63", "998d66fbec", "3767450bb1", "e452f940f1", "ecc9af014a" };
    for (packs, revisions) |pack, revision| {
        var p: family.Problem = .{};
        var c = try config(false, &p);
        defer c.deinit();
        try std.testing.expect(c.tfq_v2b);
        try std.testing.expectEqual(@as(usize, 40), c.layers);
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var expected: u64 = 0;
        for (0..40) |layer| {
            const fields = try row(doc.value, pack, layer);
            try std.testing.expectEqualStrings(revision, fields[1].string);
            try std.testing.expectEqual(@as(usize, 64), fields[3].string.len);
            const raw = try prefix(doc.value, fields);
            try shard(tmp, &raw, layer, number(fields[5]));
            expected += number(fields[5]) + 257 * @sizeOf(F.ExpertMeta);
        }
        const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
        defer a.free(dir);
        try std.testing.expectEqual(expected, try Pack.bytes(a, std.testing.io, dir, &c, &p));
    }
}

test "Qwen4 CUDA TFQ admission: one bad field in pack 2.50 layer 17 refuses by shard tensor and error" {
    const doc = try evidence();
    defer doc.deinit();
    var p: family.Problem = .{};
    var c = try config(false, &p);
    defer c.deinit();
    c.layers = 18;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    for (0..18) |layer| {
        const fields = try row(doc.value, "2.50", layer);
        var raw = try prefix(doc.value, fields);
        if (layer == 17) std.mem.bytesAsSlice(F.Tfp6TensorMeta, raw[64..])[389].rate_x2 = 13;
        try shard(tmp, &raw, layer, number(fields[5]));
    }
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    try std.testing.expectError(error.UnsupportedQwen4, Pack.bytes(a, std.testing.io, dir, &c, &p));
    try std.testing.expectEqualStrings("moe_L17.tffp6/e129.down: InvalidTfq6Rate", p.name());
}

test "Qwen4 CUDA TFQ admission: metadata offset and table length must fit the inspected file" {
    const doc = try evidence();
    defer doc.deinit();
    const fields = try row(doc.value, "4.60", 0);
    const len = number(fields[5]);
    var p: family.Problem = .{};
    var c = try config(false, &p);
    defer c.deinit();
    c.layers = 1;
    for (0..2) |plant| {
        var raw = try prefix(doc.value, fields);
        var h = std.mem.bytesToValue(F.Tfp6Header, raw[0..64]);
        h.off_meta = if (plant == 0) len + 1 else len - 771 * 128 + 1;
        h.off_scales = h.off_meta + 771 * 128;
        @memcpy(raw[0..64], std.mem.asBytes(&h));
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try shard(tmp, &raw, 0, len);
        const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
        defer a.free(dir);
        try std.testing.expectError(error.InvalidTfq6Shard, Pack.bytes(a, std.testing.io, dir, &c, &p));
        try std.testing.expectEqualStrings("moe_L00.tffp6: InvalidTfq6Shard", p.name());
    }
}

test "Qwen4 CUDA TFQ admission: full real six-shard safetensors inventory admits and damaged Q8 refuses by name" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: family.Problem = .{};
    var c = try config(false, &p);
    defer c.deinit();
    const st = @import("core").safetensors;
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, mem, @embedFile(fixture ++ "tfq-v2b-headers.json"), .{});
    var map: st.Header = .empty;
    for (doc.object.values()) |file| {
        const raw = try std.json.Stringify.valueAlloc(mem, file, .{});
        const header = try st.parseHeader(mem, raw, std.math.maxInt(usize));
        for (header.keys(), header.values()) |name, entry| try map.put(mem, name, entry);
    }
    const ns = try family.reader.namespace(map, &p);
    const stats = try family.weights.admitLayout(a, &c, ns, map, .tfp6, &p);
    _ = try family.native_admission.check(&c, .cuda, &p);
    try std.testing.expectEqual(@as(usize, 2227), map.count());
    try std.testing.expectEqual(@as(usize, 1675), stats.tensors);
    const name = "model.language_model.layers.0.linear_attn.in_proj_qkv.scales";
    try std.testing.expect(map.swapRemove(name));
    try std.testing.expectError(error.UnsupportedQwen4, family.weights.admitLayout(a, &c, ns, map, .tfp6, &p));
    try std.testing.expectEqualStrings(name, p.name());
}
