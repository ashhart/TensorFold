//! Host unit tests for pure-SIOQ0001 multi-shard zero-copy reading without safetensors.
const std = @import("std");
const builtin = @import("builtin");
const st = @import("core").safetensors;
const cfg = @import("config.zig");
const sioq_reader = @import("sioq_reader.zig");

const Crc32c = std.hash.crc.@"CRC-32/ISCSI";
const header_size = sioq_reader.header_size;
const desc_size = sioq_reader.desc_size;

fn alignUp(v: u64, al: u64) u64 {
    return (v + al - 1) & ~(al - 1);
}

const TestDesc = struct {
    name: []const u8,
    shard_idx: u32,
    tier: u32,
    rows: u32,
    cols: u32,
    bytes: []const u8,
};

fn writeSyntheticShard(
    a: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    shard_idx: u32,
    shard_count: u32,
    descs: []const TestDesc,
    all_descs: []const TestDesc,
) !void {
    const al: u64 = 16384;
    const table_off: u64 = header_size;
    const table_bytes: u64 = if (shard_idx == 0) @as(u64, all_descs.len) * desc_size else 0;
    const payload_off: u64 = alignUp(table_off + table_bytes, al);

    var cursor: u64 = payload_off;
    const offs = try a.alloc(u64, descs.len);
    defer a.free(offs);
    for (descs, 0..) |d, i| {
        offs[i] = cursor;
        cursor = alignUp(cursor + d.bytes.len, al);
    }
    const img = try a.alloc(u8, @intCast(cursor));
    defer a.free(img);
    @memset(img, 0);

    for (descs, 0..) |d, i| {
        @memcpy(img[@intCast(offs[i])..][0..d.bytes.len], d.bytes);
    }

    if (shard_idx == 0) {
        var cursors = try a.alloc(u64, shard_count);
        defer a.free(cursors);
        cursors[0] = payload_off;
        for (1..shard_count) |si| cursors[si] = alignUp(header_size, al);

        for (all_descs, 0..) |d, i| {
            var raw: [desc_size]u8 = @splat(0);
            @memcpy(raw[0..d.name.len], d.name);
            const off = cursors[d.shard_idx];
            cursors[d.shard_idx] = alignUp(off + d.bytes.len, al);
            std.mem.writeInt(u32, raw[128..132], d.shard_idx, .little);
            std.mem.writeInt(u32, raw[132..136], d.tier, .little);
            std.mem.writeInt(u32, raw[156..160], d.rows, .little);
            std.mem.writeInt(u32, raw[160..164], d.cols, .little);
            std.mem.writeInt(u32, raw[164..168], 1, .little);
            std.mem.writeInt(u64, raw[172..180], off, .little);
            std.mem.writeInt(u64, raw[180..188], d.bytes.len, .little);
            @memcpy(img[@intCast(table_off + i * desc_size)..][0..desc_size], &raw);
        }
    }

    var hdr: [header_size]u8 = @splat(0);
    std.mem.writeInt(u64, hdr[0..8], sioq_reader.sioq_magic, .little);
    std.mem.writeInt(u16, hdr[8..10], 9, .little);
    std.mem.writeInt(u16, hdr[10..12], 8, .little);
    std.mem.writeInt(u32, hdr[12..16], header_size, .little);
    std.mem.writeInt(u32, hdr[20..24], shard_idx, .little);
    std.mem.writeInt(u32, hdr[24..28], shard_count, .little);
    std.mem.writeInt(u32, hdr[28..32], if (shard_idx == 0) @intCast(all_descs.len) else 0, .little);
    std.mem.writeInt(u64, hdr[32..40], cursor, .little);
    std.mem.writeInt(u64, hdr[40..48], table_off, .little);
    std.mem.writeInt(u64, hdr[48..56], payload_off, .little);
    std.mem.writeInt(u64, hdr[56..64], cursor - payload_off, .little);
    std.mem.writeInt(u32, hdr[168..172], 1, .little);
    std.mem.writeInt(u32, hdr[172..176], @intCast(al), .little);
    const crc = Crc32c.hash(&hdr);
    std.mem.writeInt(u32, hdr[68..72], crc, .little);
    @memcpy(img[0..header_size], &hdr);

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const sp = try sioq_reader.shardPath(&pbuf, dir, shard_idx);
    const f = try std.Io.Dir.cwd().createFile(io, sp, .{});
    defer f.close(io);
    try f.writePositionalAll(io, img, 0);
}

fn writeMinimalSafetensors(a: std.mem.Allocator, io: std.Io, path: []const u8, name: []const u8, dtype: []const u8, shape: []const usize, data: []const u8) !void {
    var jbuf: std.ArrayList(u8) = .empty;
    defer jbuf.deinit(a);
    try jbuf.appendSlice(a, "{\"");
    try jbuf.appendSlice(a, name);
    try jbuf.appendSlice(a, "\":{\"dtype\":\"");
    try jbuf.appendSlice(a, dtype);
    try jbuf.appendSlice(a, "\",\"shape\":[");
    for (shape, 0..) |d, i| {
        if (i > 0) try jbuf.append(a, ',');
        var nb: [32]u8 = undefined;
        try jbuf.appendSlice(a, try std.fmt.bufPrint(&nb, "{d}", .{d}));
    }
    var ob: [64]u8 = undefined;
    try jbuf.appendSlice(a, try std.fmt.bufPrint(&ob, "],\"data_offsets\":[0,{d}]}}}}", .{data.len}));

    const out = try a.alloc(u8, 8 + jbuf.items.len + data.len);
    defer a.free(out);
    std.mem.writeInt(u64, out[0..8], jbuf.items.len, .little);
    @memcpy(out[8..][0..jbuf.items.len], jbuf.items);
    @memcpy(out[8 + jbuf.items.len ..][0..data.len], data);

    const f = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    try f.writePositionalAll(io, out, 0);
}

test "pure-sioq multi-shard reader loads BF16/I64/conv1d zero-copy, skips visual/mtp, enforces quantized refusal and external PLE" {
    if (builtin.os.tag != .macos and builtin.os.tag != .linux) return error.SkipZigTest;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    var dbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dbuf[0..try tmp.dir.realPath(io, &dbuf)];

    var embed_bytes: [8 * 4 * 2]u8 = undefined;
    for (&embed_bytes, 0..) |*b, i| b.* = @truncate(i * 3 + 1);
    var norm_bytes: [4 * 2]u8 = .{ 0x00, 0x3F, 0x80, 0x3F, 0x00, 0x40, 0x40, 0x40 };
    var conv_bytes: [2 * 4 * 2]u8 = undefined;
    for (&conv_bytes, 0..) |*b, i| b.* = @truncate(i + 7);
    var mult_bytes: [3 * 8]u8 = undefined;
    std.mem.writeInt(i64, mult_bytes[0..8], 11, .little);
    std.mem.writeInt(i64, mult_bytes[8..16], 23, .little);
    std.mem.writeInt(i64, mult_bytes[16..24], 37, .little);
    const quant_dummy: [64]u8 = @splat(0xAA);
    const skip_dummy: [16]u8 = @splat(0x55);

    const shard0_descs = [_]TestDesc{
        .{ .name = "model.embed_tokens.weight", .shard_idx = 0, .tier = 0, .rows = 8, .cols = 4, .bytes = &embed_bytes },
        .{ .name = "model.layers.0.linear_attn.conv1d.weight", .shard_idx = 0, .tier = 0, .rows = 2, .cols = 4, .bytes = &conv_bytes },
        .{ .name = "model.layers.0.self_attn.q_proj.weight", .shard_idx = 0, .tier = 23, .rows = 4, .cols = 4, .bytes = &quant_dummy },
        .{ .name = "model.visual.patch_embed.weight", .shard_idx = 0, .tier = 0, .rows = 2, .cols = 4, .bytes = &skip_dummy },
        .{ .name = "mtp.fc_embedding.weight", .shard_idx = 0, .tier = 0, .rows = 2, .cols = 4, .bytes = &skip_dummy },
        .{ .name = "model.layers.0.mlp.experts.gate_up_proj", .shard_idx = 0, .tier = 18, .rows = 4, .cols = 4, .bytes = &quant_dummy },
    };
    const shard1_descs = [_]TestDesc{
        .{ .name = "model.hyper_connection_mixer.hc_norm.weight", .shard_idx = 1, .tier = 0, .rows = 1, .cols = 4, .bytes = &norm_bytes },
        .{ .name = "model.layers.1.ple.ple_embedding.layer_multipliers", .shard_idx = 1, .tier = 0, .rows = 1, .cols = 3, .bytes = &mult_bytes },
        .{ .name = "lm_head", .shard_idx = 1, .tier = 19, .rows = 8, .cols = 4, .bytes = &quant_dummy },
    };
    const all_descs = shard0_descs ++ shard1_descs;

    try writeSyntheticShard(a, io, dir, 0, 2, &shard0_descs, &all_descs);
    try writeSyntheticShard(a, io, dir, 1, 2, &shard1_descs, &all_descs);

    const idx_json =
        \\{"weight_map":{"model.embed_tokens.weight":"model-00000.sioq","model.hyper_connection_mixer.hc_norm.weight":"model-00001.sioq"}}
    ;
    const idxf = try tmp.dir.createFile(io, sioq_reader.index_filename, .{});
    defer idxf.close(io);
    try idxf.writePositionalAll(io, idx_json, 0);

    try std.testing.expect(sioq_reader.hasPureSioq(io, dir));

    var c: cfg.Config = undefined;
    c.ple_count = 1;
    var p: cfg.Problem = .{};

    var hdr_miss: st.Header = .empty;
    defer hdr_miss.deinit(a);
    try std.testing.expectError(error.UnsupportedQwen4, sioq_reader.Store.open(a, io, dir, &c, null, &hdr_miss, &p));
    try std.testing.expect(std.mem.indexOf(u8, p.name(), "--ple-dir") != null);

    var ple_tmp = std.testing.tmpDir(.{});
    defer ple_tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const ple_dir = pbuf[0..try ple_tmp.dir.realPath(io, &pbuf)];
    const ple_path = try std.fs.path.join(a, &.{ ple_dir, "model-00001-of-00001.safetensors" });
    defer a.free(ple_path);
    const ple_data = [_]u8{ 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88 };
    try writeMinimalSafetensors(
        a,
        io,
        ple_path,
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "BF16",
        &.{ 2, 2 },
        &ple_data,
    );

    var hdr: st.Header = .empty;
    defer hdr.deinit(a);
    p = .{};
    var store = try sioq_reader.Store.open(a, io, dir, &c, ple_dir, &hdr, &p);
    defer store.close();

    try std.testing.expectEqual(@as(u32, 1), store.header_info.layout_abi);
    try std.testing.expectEqual(@as(u32, 16384), store.header_info.eff_align);
    try std.testing.expectEqual(@as(u32, all_descs.len), store.header_info.tensor_count);
    try std.testing.expectEqual(all_descs.len * desc_size, store.tableSlice().len);

    const emb = try store.get("model.embed_tokens.weight");
    try std.testing.expect(emb.is(.bf16, &.{ 8, 4 }));
    try std.testing.expectEqualSlices(u8, &embed_bytes, emb.bytes);

    const nrm = try store.get("model.hyper_connection_mixer.hc_norm.weight");
    try std.testing.expect(nrm.is(.bf16, &.{4}));
    try std.testing.expectEqualSlices(u8, &norm_bytes, nrm.bytes);

    const cnv = try store.get("model.layers.0.linear_attn.conv1d.weight");
    try std.testing.expect(cnv.is(.bf16, &.{ 2, 1, 4 }));
    try std.testing.expectEqualSlices(u8, &conv_bytes, cnv.bytes);

    const mult = try store.get("model.layers.1.ple.ple_embedding.layer_multipliers");
    try std.testing.expect(mult.is(.i64, &.{3}));
    try std.testing.expectEqualSlices(u8, &mult_bytes, mult.bytes);

    const ple_t = try store.get("model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight");
    try std.testing.expect(ple_t.is(.bf16, &.{ 2, 2 }));
    try std.testing.expectEqualSlices(u8, &ple_data, ple_t.bytes);

    try std.testing.expect(!hdr.contains("model.visual.patch_embed.weight"));
    try std.testing.expect(!hdr.contains("mtp.fc_embedding.weight"));
    try std.testing.expect(!hdr.contains("model.layers.0.mlp.experts.gate_up_proj"));

    try std.testing.expect(hdr.contains("lm_head.weight"));
    try std.testing.expect(store.isQuantized("lm_head.weight"));
    try std.testing.expectError(error.SioqQuantizedTensor, store.get("lm_head.weight"));
    try std.testing.expectError(error.SioqQuantizedTensor, store.get("model.layers.0.self_attn.q_proj.weight"));

    const stf = try tmp.dir.createFile(io, "extra.safetensors", .{});
    stf.close(io);
    try std.testing.expect(!sioq_reader.hasPureSioq(io, dir));
}
