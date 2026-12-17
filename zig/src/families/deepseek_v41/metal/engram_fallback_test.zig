//! Zero-bloat missing-manifest Engram fallback startup regression across all published layouts.
const std = @import("std");
const host = @import("dsv41");
const sys = @import("sys");
const boot = @import("boot.zig");
const direct = @import("engram_safetensors.zig");
const fixture = @import("engram_release_fixture.zig");

const t = std.testing;
const eh = host.engram_host;
const eh_hash = host.engram_hash;
const em = host.engram_manifest;
const er = host.engram_rows;
const pk = host.pack;

const map_header_bytes: usize = 96;
const map_layer_bytes: usize = 232;
const map_payload_offset: usize = map_header_bytes + eh_hash.layers.len * map_layer_bytes;
const map_total_bytes: usize = map_payload_offset + eh_hash.raw_vocab * 4;
const tokenizer_sha = [_]u8{
    0xc9, 0x0d, 0xfa, 0x01, 0x24, 0x9d, 0xb1, 0xbe, 0x42, 0x45, 0x78, 0x0a, 0x05, 0x2e, 0xde, 0x75,
    0x2e, 0x13, 0x61, 0xc6, 0x12, 0xac, 0x6d, 0x08, 0xe2, 0xbd, 0xad, 0xa7, 0xd5, 0x99, 0x47, 0x6b,
};
const published_profiles = [_][]const u8{
    "TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.00bpw",
    "TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Micro-1.15bpw",
    "TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Pro-4.00bpw",
    "TensorFold/DeepSeek-V4.1-Flash-1214-TFQ-Ultra-4.60bpw",
};
const sample_lookback = [_]u32{ 17, 99 };
const sample_window = [_]u32{ 20, 800, 2, 129279 };

const SavedEnv = struct {
    name: [*:0]const u8,
    saved: ?[:0]u8,

    fn save(name: [*:0]const u8) !SavedEnv {
        const cur = sys.environment.Process.get(.{}, std.mem.span(name));
        return .{ .name = name, .saved = if (cur) |v| try t.allocator.dupeSentinel(u8, v, 0) else null };
    }

    fn restore(self: SavedEnv) void {
        const rc = if (self.saved) |v| sys.env.setenv(self.name, v.ptr, 1) else sys.env.unsetenv(self.name);
        std.debug.assert(rc == 0);
        if (self.saved) |v| t.allocator.free(v);
    }
};

fn buildFixtureTokenMap(a: std.mem.Allocator) ![]u8 {
    const blob = try a.alloc(u8, map_total_bytes);
    @memset(blob, 0);
    @memcpy(blob[0..8], "DSENGR01");
    const hdr = [_]u32{
        eh_hash.raw_vocab,
        eh_hash.compressed_vocab,
        eh_hash.pad_id,
        eh_hash.order,
        eh_hash.heads,
        eh_hash.layers.len,
    };
    for (hdr, 0..) |v, i| std.mem.writeInt(u32, blob[8 + i * 4 ..][0..4], v, .little);
    @memcpy(blob[32..64], &tokenizer_sha);
    for (eh_hash.layers, 0..) |meta, i| {
        const at = map_header_bytes + i * map_layer_bytes;
        std.mem.writeInt(u32, blob[at..][0..4], meta.layer_id, .little);
        std.mem.writeInt(u32, blob[at + 4 ..][0..4], meta.rows, .little);
        for (meta.multipliers, 0..) |v, j| std.mem.writeInt(u64, blob[at + 8 + j * 8 ..][0..8], v, .little);
        for (meta.primes, 0..) |v, j| std.mem.writeInt(u32, blob[at + 40 + j * 4 ..][0..4], v, .little);
        for (meta.offsets, 0..) |v, j| std.mem.writeInt(u32, blob[at + 136 + j * 4 ..][0..4], v, .little);
    }
    const payload = blob[map_payload_offset..];
    for (0..eh_hash.raw_vocab) |tok| {
        const mapped: u32 = if (tok == eh_hash.pad_id)
            eh_hash.pad_id
        else
            @intCast((tok * 2654435761 + 17) % eh_hash.compressed_vocab);
        std.mem.writeInt(u32, payload[tok * 4 ..][0..4], mapped, .little);
    }
    return blob;
}

fn deriveHistoryRows(a: std.mem.Allocator, map: eh_hash.TokenMap, li: usize) ![]i64 {
    var history: eh_hash.History = .{};
    const meta = eh_hash.layers[li];
    for (sample_lookback) |tok| _ = try history.push(@intCast(try map.get(tok)), meta);
    const ids = try a.alloc(i64, sample_window.len * eh_hash.columns);
    errdefer a.free(ids);
    for (sample_window, 0..) |tok, wi| {
        const cols = try history.push(@intCast(try map.get(tok)), meta);
        for (cols, 0..) |row, ci| ids[wi * eh_hash.columns + ci] = @intCast(row);
    }
    return ids;
}

fn verifySelectedStartup(
    plan: boot.EngramPlan,
    dir: std.Io.Dir,
    path: []const u8,
    pack: *const pk.Pack,
    expected_map: []const u8,
    plant: bool,
) !void {
    const a = t.allocator;
    const io = t.io;
    const rows_dir: ?[]const u8 = switch (plan) {
        .packed_rows => |d| d,
        .safetensors => null,
    };
    if (plan == .safetensors) try t.expect(rows_dir == null);
    const bytes = try boot.tokenMapBytes(a, io, path, rows_dir, null);
    defer a.free(bytes);
    try t.expectEqualSlices(u8, expected_map, bytes);
    var layers: [eh.max_layers]u32 = undefined;
    try t.expectError(error.InvalidEngramTokenMap, eh.Host.load(bytes, 8, 2, 16000000, &layers));
    const token_map = eh_hash.TokenMap{ .bytes = bytes[map_payload_offset..] };
    const eng = try eh.Host.fromTokenMap(token_map, &layers);
    try t.expectEqualSlices(u32, &fixture.layers, eng.layer_ids);
    try t.expectEqual(@as(u32, eh_hash.columns), eng.cols());
    switch (plan) {
        .safetensors => {
            var hist_ids: [fixture.layers.len][]i64 = undefined;
            var derived: usize = 0;
            defer for (hist_ids[0..derived]) |ids| a.free(ids);
            for (eng.layer_ids, 0..) |layer, li| {
                hist_ids[li] = try deriveHistoryRows(a, token_map, li);
                derived += 1;
                const shard_ids = try eng.shardIndex(a, &sample_window, &sample_lookback, layer, 0, 1);
                defer a.free(shard_ids);
                try t.expectEqualSlices(i64, hist_ids[li], shard_ids);
                if (plant) try fixture.plantQueries(dir, li, hist_ids[li]);
            }
            for ([_]u32{ 0, 2 }) |workers| {
                const reader = try direct.SafetensorsRows.open(a, pack, eng.layer_ids, .{ .cache_slots = 64, .workers = workers });
                defer reader.close();
                try fixture.checkRows(reader);
                for (eng.layer_ids, 0..) |layer, li| {
                    try fixture.checkQueries(reader, li, hist_ids[li]);
                    const via_source = try a.alloc(u16, hist_ids[li].len * er.values);
                    defer a.free(via_source);
                    try eng.windowRows(a, reader.source(), &sample_window, &sample_lookback, layer, 0, 1, er.values, via_source);
                    const direct_out = try a.alloc(u16, hist_ids[li].len * er.values);
                    defer a.free(direct_out);
                    try reader.rows(li, hist_ids[li], er.values, direct_out);
                    try t.expectEqualSlices(u16, direct_out, via_source);
                }
            }
        },
        .packed_rows => |d| {
            _ = try em.check(a, io, path, d, false);
        },
    }
}

fn checkFallbackProfile(release: []const u8, fixture_map: []const u8) !void {
    const a = t.allocator;
    const io = t.io;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, fixture.metadata, .{});
    defer parsed.deinit();
    for (parsed.value.object.get("releases").?.array.items) |item| {
        if (std.mem.eql(u8, item.string, release)) break;
    } else return error.UnknownPublishedRelease;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.writeCheckpoint(tmp.dir);
    try t.expectError(error.FileNotFound, tmp.dir.access(io, em.filename, .{}));
    try tmp.dir.writeFile(io, .{ .sub_path = boot.token_map, .data = fixture_map });
    const path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(path);

    var pack = try pk.Pack.open(a, io, path);
    defer pack.deinit();
    const selected = try boot.selectEngramSource(a, io, path, &pack, &fixture.layers, null, ".");
    defer selected.deinit(a);
    try t.expect(selected == .safetensors);
    try verifySelectedStartup(selected, tmp.dir, path, &pack, fixture_map, true);

    try tmp.dir.deleteFile(io, fixture.shard_names[1]);
    try t.expectError(error.EngramOpenFailed, verifySelectedStartup(selected, tmp.dir, path, &pack, fixture_map, false));

    var missing_pack = try pk.Pack.open(a, io, path);
    defer missing_pack.deinit();
    const missing = try boot.selectEngramSource(a, io, path, &missing_pack, &fixture.layers, null, ".");
    defer missing.deinit(a);
    try t.expect(missing == .safetensors);
    try t.expectError(error.MissingTensor, verifySelectedStartup(missing, tmp.dir, path, &missing_pack, fixture_map, false));

    try fixture.writeCheckpoint(tmp.dir);
    try fixture.checkPackedRefusal(tmp.dir, path, &pack);
    const broken = try boot.selectEngramSource(a, io, path, &pack, &fixture.layers, null, ".");
    defer broken.deinit(a);
    try t.expect(broken == .packed_rows);
    try t.expectError(error.EngramShardCorrupt, verifySelectedStartup(broken, tmp.dir, path, &pack, fixture_map, false));
}

test "dsv41 engram safetensors: missing-manifest startup loads checkpoint token map, hashes rows, refuses missing shards" {
    const a = t.allocator;
    const saved_dir = try SavedEnv.save("TF_DSV41_ENGRAM_DIR");
    defer saved_dir.restore();
    const saved_assets = try SavedEnv.save("TF_DSV41_ASSETS");
    defer saved_assets.restore();
    try t.expectEqual(@as(c_int, 0), sys.env.unsetenv("TF_DSV41_ENGRAM_DIR"));
    try t.expectEqual(@as(c_int, 0), sys.env.unsetenv("TF_DSV41_ASSETS"));
    const fixture_map = try buildFixtureTokenMap(a);
    defer a.free(fixture_map);
    for (published_profiles) |profile| {
        errdefer std.debug.print("engram fallback profile: {s}\n", .{profile});
        try checkFallbackProfile(profile, fixture_map);
    }
}
