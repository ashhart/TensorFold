//! Multi-shard parallel verification tests for FITQ 2.0 container open.

const std = @import("std");
const t = std.testing;
const Sha256 = std.crypto.hash.sha2.Sha256;
const fitq = @import("fitq.zig");
const fitq2 = @import("fitq2.zig");

const StPart = struct { st_name: []const u8, dtype: []const u8, shape: []const usize, data: []const u8 };
const zeros64 = "0000000000000000000000000000000000000000000000000000000000000000";

fn shaHex(data: []const u8) [64]u8 {
    var dig: [32]u8 = undefined;
    Sha256.hash(data, &dig, .{});
    return std.fmt.bytesToHex(dig, .lower);
}

fn buildShard(a: std.mem.Allocator, parts: []const StPart) !struct { bytes: []u8, data_offset: u64, sha_hex: [64]u8 } {
    var hdr: std.ArrayList(u8) = .empty;
    try hdr.append(a, '{');
    var off: usize = 0;
    for (parts, 0..) |p, i| {
        if (i > 0) try hdr.append(a, ',');
        try hdr.print(a, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ p.st_name, p.dtype });
        for (p.shape, 0..) |d, di| {
            if (di > 0) try hdr.append(a, ',');
            try hdr.print(a, "{d}", .{d});
        }
        try hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, off + p.data.len });
        off += p.data.len;
    }
    try hdr.append(a, '}');
    const pad_total = std.mem.alignForward(usize, 8 + hdr.items.len, 256);
    const out = try a.alloc(u8, pad_total + off);
    std.mem.writeInt(u64, out[0..8], pad_total - 8, .little);
    @memcpy(out[8..][0..hdr.items.len], hdr.items);
    @memset(out[8 + hdr.items.len .. pad_total], ' ');
    var cur = pad_total;
    for (parts) |p| {
        @memcpy(out[cur..][0..p.data.len], p.data);
        cur += p.data.len;
    }
    return .{ .bytes = out, .data_offset = pad_total, .sha_hex = shaHex(out) };
}

fn signManifest(a: std.mem.Allocator, unsigned: []const u8) ![]u8 {
    const hex = shaHex(unsigned);
    const needle = "\"signature\":\"" ++ zeros64 ++ "\"";
    const at = std.mem.indexOf(u8, unsigned, needle) orelse return error.TestUnexpectedResult;
    const out = try a.dupe(u8, unsigned);
    @memcpy(out[at + "\"signature\":\"".len ..][0..64], &hex);
    return out;
}

fn writeTwoShard(a: std.mem.Allocator, io: std.Io, tmp: std.testing.TmpDir, sub: []const u8, tamper0: bool, tamper1: bool) ![]const u8 {
    try tmp.dir.createDirPath(io, sub);
    var d = try tmp.dir.openDir(io, sub, .{});
    defer d.close(io);
    try d.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"test_v2\",\"quantization_config\":{\"manifest\":\"fitq_manifest.json\",\"quant_method\":\"fitq\",\"tile_order\":\"input_major\",\"version\":\"2.0-dev\"}}" });
    try d.writeFile(io, .{ .sub_path = "tokenizer.json", .data = "{\"version\":\"1.0\"}" });

    const d0 = [_]u8{ 0x00, 0x3F, 0x80, 0x3F, 0x00, 0x40, 0x40, 0x40 };
    const d1 = [_]u8{ 0x80, 0x40, 0xA0, 0x40, 0xC0, 0x40, 0xE0, 0x40 };
    const sh0 = try buildShard(a, &.{.{ .st_name = "a.exact", .dtype = "BF16", .shape = &.{4}, .data = &d0 }});
    const sh1 = try buildShard(a, &.{.{ .st_name = "b.exact", .dtype = "BF16", .shape = &.{4}, .data = &d1 }});
    const s0 = try a.dupe(u8, sh0.bytes);
    const s1 = try a.dupe(u8, sh1.bytes);
    if (tamper0) s0[s0.len - 1] ^= 1;
    if (tamper1) s1[s1.len - 1] ^= 1;
    try d.writeFile(io, .{ .sub_path = "model-00001-of-00002.safetensors", .data = s0 });
    try d.writeFile(io, .{ .sub_path = "model-00002-of-00002.safetensors", .data = s1 });

    const h0 = shaHex(&d0);
    const h1 = shaHex(&d1);
    const tsha = try std.fmt.allocPrint(a, "{{\"a.exact\":\"{s}\",\"b.exact\":\"{s}\"}}", .{ h0, h1 });
    const logical = try std.fmt.allocPrint(a, "{{\"tensor_sha256\":{s},\"tensors\":{{\"a.exact\":{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"native\",\"shape\":[4]}},\"b.exact\":{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"role\":\"native\",\"shape\":[4]}}}}}}", .{tsha});
    const wsha = shaHex(logical);
    const unsigned = try std.fmt.allocPrint(a, "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{{\"embedding\":\"e\",\"experts\":\"x\",\"head\":\"h\",\"layers\":\"l\"}},\"partial\":null,\"shards\":[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"model-00001-of-00002.safetensors\",\"group\":\"core\",\"sha256\":\"{s}\"}},{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"model-00002-of-00002.safetensors\",\"group\":\"core\",\"sha256\":\"{s}\"}}],\"signature\":\"{s}\",\"snapshot\":\"2.0-dev\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{{\"a.exact\":{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{{\"data\":\"a.exact\"}},\"role\":\"native\",\"shape\":[4],\"shard\":0}},\"b.exact\":{{\"dtype\":\"BF16\",\"kind\":\"exact\",\"layer\":-1,\"parts\":{{\"data\":\"b.exact\"}},\"role\":\"native\",\"shape\":[4],\"shard\":1}}}},\"tile_order\":\"input_major\",\"version\":2}}", .{ sh0.bytes.len, sh0.data_offset, sh0.sha_hex, sh1.bytes.len, sh1.data_offset, sh1.sha_hex, zeros64, tsha, wsha });
    try d.writeFile(io, .{ .sub_path = fitq2.manifest_filename, .data = try signManifest(a, unsigned) });
    return d.realPathFileAlloc(io, ".", a);
}

test "FITQ 2.0 parallel shard verify: catches bad shard 1 and reports lowest bad shard index" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const clean = try writeTwoShard(a, io, tmp, "clean", false, false);
    const bad1 = try writeTwoShard(a, io, tmp, "bad1", false, true);
    const bad_both = try writeTwoShard(a, io, tmp, "bad_both", true, true);

    var why: fitq.Why = .{};
    for ([_]usize{ 1, 2, 4 }) |nt| {
        var c = try fitq2.open(t.allocator, io, clean, .{ .threads = nt, .why = &why });
        c.close(io);

        why = .{};
        try t.expectError(error.ShardHashMismatch, fitq2.open(t.allocator, io, bad1, .{ .threads = nt, .why = &why }));
        try t.expect(std.mem.indexOf(u8, why.text(), "meta.shards[1]") != null);

        why = .{};
        try t.expectError(error.ShardHashMismatch, fitq2.open(t.allocator, io, bad_both, .{ .threads = nt, .why = &why }));
        try t.expect(std.mem.indexOf(u8, why.text(), "meta.shards[0]") != null);
    }
}
