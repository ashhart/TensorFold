//! Host tests for opt-in Qwen4 sparse-index state persistence in exact SSD prompt cache images.
const std = @import("std");
const t = std.testing;
const env = @import("sys").environment;
const sss = @import("ssd_sparse_state.zig");

const test_specs = [_]sss.LayerSpec{
    .{ .layer_index = 3, .index_heads = 4, .index_dim = 16, .index_budget = 64, .index_ratio = 8 },
    .{ .layer_index = 7, .index_heads = 4, .index_dim = 16, .index_budget = 64, .index_ratio = 8 },
    .{ .layer_index = 11, .index_heads = 4, .index_dim = 16, .index_budget = 64, .index_ratio = 8 },
    .{ .layer_index = 15, .index_heads = 4, .index_dim = 16, .index_budget = 64, .index_ratio = 8 },
};

const rev_a: [32]u8 = @splat(0x42);

fn makeBaseImage(a: std.mem.Allocator, len: usize) ![]u8 {
    const buf = try a.alloc(u8, len);
    for (buf, 0..) |*b, i| b.* = @truncate((i *% 131 +% 17) ^ (i >> 3));
    return buf;
}

fn makeLayerIndexBf16(a: std.mem.Allocator, layer_id: u32, tokens: u32, dim: u32) ![]u8 {
    const buf = try a.alloc(u8, @as(usize, tokens) * @as(usize, dim) * 2);
    for (0..tokens) |pos| {
        for (0..dim) |d| {
            const sign: u16 = if (((pos + d + layer_id) & 7) == 0) 0x8000 else 0;
            const exp: u16 = @as(u16, @intCast(124 + ((pos * 3 + d + layer_id) % 5))) << 7;
            const mant: u16 = @intCast((pos * 17 + d * 11 + layer_id * 29) & 0x7f);
            const bf16: u16 = sign | exp | mant;
            std.mem.writeInt(u16, buf[(pos * dim + d) * 2 ..][0..2], bf16, .little);
        }
    }
    return buf;
}

fn buildAccumulated(
    a: std.mem.Allocator,
    raw_layers: []const []const u8,
    tokens: u32,
    chunks: []const u32,
) ![]sss.ChunkedAccumulator {
    const accs = try a.alloc(sss.ChunkedAccumulator, test_specs.len);
    for (accs, test_specs) |*acc, spec| acc.* = .{ .spec = spec };
    errdefer {
        for (accs) |*acc| acc.deinit(a);
        a.free(accs);
    }
    var pos: u32 = 0;
    for (chunks) |chunk| {
        const take = @min(chunk, tokens - pos);
        if (take == 0) break;
        for (accs, raw_layers) |*acc, raw| {
            const row_bytes = @as(usize, acc.spec.index_dim) * 2;
            const start = @as(usize, pos) * row_bytes;
            try acc.appendChunk(a, raw[start..][0 .. @as(usize, take) * row_bytes], take);
        }
        pos += take;
    }
    try t.expectEqual(tokens, pos);
    return accs;
}

fn resignSection(img: []u8, sec_start: usize) void {
    const tr_start = img.len - sss.trailer_bytes;
    const body = img[sec_start..tr_start];
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(body, &digest, .{});
    @memcpy(img[tr_start..][0..32], &digest);
    std.mem.writeInt(u32, img[tr_start + 32 ..][0..4], std.hash.Crc32.hash(body), .little);
}

fn makeIdentity(tokens: u32, chunk_size: u32) sss.Identity {
    return .{
        .layout_tag = sss.Identity.computeLayoutTag(&test_specs, 4, 128, chunk_size),
        .quant_pack = .exl3,
        .rank = 0,
        .world_size = 1,
        .checkpoint_revision = rev_a,
        .token_pos = tokens,
        .chunk_size = chunk_size,
    };
}

test "Qwen4 SSD sparse state: bit-exact round-trip across multi-layer and multi-chunk schedules" {
    const a = t.allocator;
    const tokens: u32 = 1030;
    const base = try makeBaseImage(a, 1536);
    defer a.free(base);

    var raw_layers: [test_specs.len][]u8 = undefined;
    for (test_specs, 0..) |spec, i| raw_layers[i] = try makeLayerIndexBf16(a, spec.layer_index, tokens, spec.index_dim);
    defer for (raw_layers) |buf| a.free(buf);

    // One-shot reference live unspilled state vs chunked 256, 1024, 4096, and irregular chunk schedules.
    const one_shot = try buildAccumulated(a, &raw_layers, tokens, &.{tokens});
    defer {
        for (one_shot) |*acc| acc.deinit(a);
        a.free(one_shot);
    }

    const schedules = [_][]const u32{
        &.{ 256, 256, 256, 256, 6 },
        &.{ 1024, 6 },
        &.{4096},
        &.{ 17, 63, 257, 511, 182 },
    };
    const id = makeIdentity(tokens, 256);

    var views: [test_specs.len]sss.LayerState = undefined;
    for (one_shot, 0..) |*acc, i| views[i] = acc.view();
    const encoded_ref = try sss.encodeImage(a, true, base, id, &views, sss.flag_has_pooled | sss.flag_chunked_assembly);
    defer a.free(encoded_ref);

    for (schedules) |sched| {
        const chunked = try buildAccumulated(a, &raw_layers, tokens, sched);
        defer {
            for (chunked) |*acc| acc.deinit(a);
            a.free(chunked);
        }
        var cviews: [test_specs.len]sss.LayerState = undefined;
        for (chunked, 0..) |*acc, i| {
            cviews[i] = acc.view();
            try t.expectEqualSlices(u8, views[i].index_bytes, cviews[i].index_bytes);
            try t.expectEqualSlices(u8, views[i].pooled_bytes, cviews[i].pooled_bytes);
        }
        const encoded = try sss.encodeImage(a, true, base, id, &cviews, sss.flag_has_pooled | sss.flag_chunked_assembly);
        defer a.free(encoded);
        try t.expectEqualSlices(u8, encoded_ref, encoded);

        var restored = try sss.decodeImage(a, true, encoded, id, &test_specs);
        defer restored.deinit(a);
        try t.expect(restored.sparse_present);
        try t.expectEqualSlices(u8, base, restored.base_image);
        try t.expectEqual(test_specs.len, restored.layers.len);
        for (restored.layers, views) |got, want| {
            try t.expectEqual(want.spec, got.spec);
            try t.expectEqualSlices(u8, want.index_bytes, got.index_bytes);
            try t.expectEqualSlices(u8, want.pooled_bytes, got.pooled_bytes);
        }
    }

    // Atomic restoreInto copies exact base, index, and pooled bytes into caller buffers.
    const dest_base = try a.alloc(u8, base.len);
    defer a.free(dest_base);
    var dest_idx: [test_specs.len][]u8 = undefined;
    var dest_pool: [test_specs.len][]u8 = undefined;
    for (views, 0..) |v, i| {
        dest_idx[i] = try a.alloc(u8, v.index_bytes.len);
        dest_pool[i] = try a.alloc(u8, v.pooled_bytes.len);
    }
    defer for (0..test_specs.len) |i| {
        a.free(dest_idx[i]);
        a.free(dest_pool[i]);
    };
    try t.expect(try sss.restoreInto(true, encoded_ref, id, &test_specs, dest_base, &dest_idx, &dest_pool));
    try t.expectEqualSlices(u8, base, dest_base);
    for (views, 0..) |v, i| {
        try t.expectEqualSlices(u8, v.index_bytes, dest_idx[i]);
        try t.expectEqualSlices(u8, v.pooled_bytes, dest_pool[i]);
    }
}

test "Qwen4 SSD sparse state: legacy image compatibility when default off and fail-closed when opt-in" {
    const a = t.allocator;
    const tokens: u32 = 64;
    const base = try makeBaseImage(a, 512);
    defer a.free(base);
    const id = makeIdentity(tokens, 64);

    // Default off (enabled=false): encode emits exact legacy bytes; decode returns legacy bytes with zero sparse work.
    const legacy = try sss.encodeImage(a, false, base, id, &.{}, 0);
    defer a.free(legacy);
    try t.expectEqualSlices(u8, base, legacy);

    var dec_off = try sss.decodeImage(a, false, legacy, id, &test_specs);
    defer dec_off.deinit(a);
    try t.expect(!dec_off.sparse_present);
    try t.expectEqual(@as(usize, 0), dec_off.layers.len);
    try t.expectEqualSlices(u8, base, dec_off.base_image);

    // Opt-in enabled reading a legacy image fails closed to cold_recompute (MissingSparseSection).
    switch (sss.restoreOrCold(a, true, legacy, id, &test_specs)) {
        .cold_recompute => |err| try t.expectEqual(error.MissingSparseSection, err),
        .restored => return error.TestUnexpectedResult,
    }
}

test "Qwen4 SSD sparse state: >=16 planted corruption, tag, truncation, and overflow faults fail closed" {
    const a = t.allocator;
    const tokens: u32 = 64;
    const base = try makeBaseImage(a, 256);
    defer a.free(base);

    var raw_layers: [test_specs.len][]u8 = undefined;
    for (test_specs, 0..) |spec, i| raw_layers[i] = try makeLayerIndexBf16(a, spec.layer_index, tokens, spec.index_dim);
    defer for (raw_layers) |buf| a.free(buf);
    const accs = try buildAccumulated(a, &raw_layers, tokens, &.{tokens});
    defer {
        for (accs) |*acc| acc.deinit(a);
        a.free(accs);
    }
    var views: [test_specs.len]sss.LayerState = undefined;
    for (accs, 0..) |*acc, i| views[i] = acc.view();

    const id = makeIdentity(tokens, 64);
    const good = try sss.encodeImage(a, true, base, id, &views, sss.flag_has_pooled);
    defer a.free(good);
    const sec_start = base.len;

    // Sentinel destination buffers must remain 100% untouched on EVERY fault (zero partial state).
    const dest_base = try a.alloc(u8, base.len);
    defer a.free(dest_base);
    var dest_idx: [test_specs.len][]u8 = undefined;
    var dest_pool: [test_specs.len][]u8 = undefined;
    for (views, 0..) |v, i| {
        dest_idx[i] = try a.alloc(u8, v.index_bytes.len);
        dest_pool[i] = try a.alloc(u8, v.pooled_bytes.len);
    }
    defer for (0..test_specs.len) |i| {
        a.free(dest_idx[i]);
        a.free(dest_pool[i]);
    };

    const expectUntouched = struct {
        fn check(db: []u8, di: []const []u8, dp: []const []u8) !void {
            for (db) |b| try t.expectEqual(@as(u8, 0xcd), b);
            for (di) |s| for (s) |b| try t.expectEqual(@as(u8, 0xcd), b);
            for (dp) |s| for (s) |b| try t.expectEqual(@as(u8, 0xcd), b);
        }
        fn fill(db: []u8, di: []const []u8, dp: []const []u8) void {
            @memset(db, 0xcd);
            for (di) |s| @memset(s, 0xcd);
            for (dp) |s| @memset(s, 0xcd);
        }
    };

    const expectFault = struct {
        fn run(
            alloc: std.mem.Allocator,
            img: []const u8,
            want_id: sss.Identity,
            want_specs: []const sss.LayerSpec,
            want_err: sss.Error,
            db: []u8,
            di: []const []u8,
            dp: []const []u8,
        ) !void {
            expectUntouched.fill(db, di, dp);
            try t.expectError(want_err, sss.restoreInto(true, img, want_id, want_specs, db, di, dp));
            try expectUntouched.check(db, di, dp);
            switch (sss.restoreOrCold(alloc, true, img, want_id, want_specs)) {
                .cold_recompute => |err| try t.expectEqual(want_err, err),
                .restored => return error.TestUnexpectedResult,
            }
        }
    }.run;

    // 1. Bad quant_pack.
    var bad_pack = id;
    bad_pack.quant_pack = .bf16;
    try expectFault(a, good, bad_pack, &test_specs, error.QuantPackMismatch, dest_base, &dest_idx, &dest_pool);

    // 2. Bad rank / world_size topology.
    var bad_rank = id;
    bad_rank.world_size = 2;
    bad_rank.rank = 1;
    try expectFault(a, good, bad_rank, &test_specs, error.TopologyMismatch, dest_base, &dest_idx, &dest_pool);

    // 3. Bad checkpoint revision (single-bit flip).
    var bad_rev = id;
    bad_rev.checkpoint_revision[31] ^= 0x01;
    try expectFault(a, good, bad_rev, &test_specs, error.CheckpointRevisionMismatch, dest_base, &dest_idx, &dest_pool);

    // 4. Bad layout_tag.
    var bad_layout = id;
    bad_layout.layout_tag ^= 1;
    try expectFault(a, good, bad_layout, &test_specs, error.LayoutTagMismatch, dest_base, &dest_idx, &dest_pool);

    // 5. Bad token_pos.
    var bad_pos = id;
    bad_pos.token_pos = tokens + 1;
    try expectFault(a, good, bad_pos, &test_specs, error.TokenPositionMismatch, dest_base, &dest_idx, &dest_pool);

    // 6. Bad layer count.
    try expectFault(a, good, id, test_specs[0..3], error.LayerCountMismatch, dest_base, &dest_idx, &dest_pool);

    // 7. Bad layer geometry (altered index_dim).
    var bad_specs = test_specs;
    bad_specs[2].index_dim = 32;
    try expectFault(a, good, id, &bad_specs, error.LayerGeometryMismatch, dest_base, &dest_idx, &dest_pool);

    // 8. Flipped byte in base image payload -> BaseImageChecksumMismatch.
    const f_base = try a.dupe(u8, good);
    defer a.free(f_base);
    f_base[17] ^= 0x80;
    try expectFault(a, f_base, id, &test_specs, error.BaseImageChecksumMismatch, dest_base, &dest_idx, &dest_pool);

    // 9. Flipped byte in sparse layer index payload -> SectionCrcMismatch.
    const f_idx = try a.dupe(u8, good);
    defer a.free(f_idx);
    const first_pay = sec_start + sss.header_bytes + test_specs.len * sss.layer_desc_bytes;
    f_idx[first_pay + 13] ^= 0x04;
    try expectFault(a, f_idx, id, &test_specs, error.SectionCrcMismatch, dest_base, &dest_idx, &dest_pool);

    // 10. Flipped byte with forged section CRC32 -> SectionSha256Mismatch.
    const f_sha = try a.dupe(u8, f_idx);
    defer a.free(f_sha);
    const tr_start = f_sha.len - sss.trailer_bytes;
    std.mem.writeInt(u32, f_sha[tr_start + 32 ..][0..4], std.hash.Crc32.hash(f_sha[sec_start..tr_start]), .little);
    try expectFault(a, f_sha, id, &test_specs, error.SectionSha256Mismatch, dest_base, &dest_idx, &dest_pool);

    // 11. Flipped byte with forged section CRC32 + SHA-256 -> LayerCrcMismatch.
    const f_lcrc = try a.dupe(u8, f_idx);
    defer a.free(f_lcrc);
    resignSection(f_lcrc, sec_start);
    try expectFault(a, f_lcrc, id, &test_specs, error.LayerCrcMismatch, dest_base, &dest_idx, &dest_pool);

    // 12. Truncated tail (1 byte off trailer, and mid-payload truncation).
    try expectFault(a, good[0 .. good.len - 1], id, &test_specs, error.CorruptTrailerMagic, dest_base, &dest_idx, &dest_pool);
    try expectFault(a, good[0 .. first_pay + 10], id, &test_specs, error.CorruptTrailerMagic, dest_base, &dest_idx, &dest_pool);

    // 13. Trailing extra byte appended -> CorruptTrailerMagic.
    const f_extra = try a.alloc(u8, good.len + 1);
    defer a.free(f_extra);
    @memcpy(f_extra[0..good.len], good);
    f_extra[good.len] = 0x00;
    try expectFault(a, f_extra, id, &test_specs, error.CorruptTrailerMagic, dest_base, &dest_idx, &dest_pool);

    // 14. Unsupported trailer version & unsupported header version.
    const f_tver = try a.dupe(u8, good);
    defer a.free(f_tver);
    std.mem.writeInt(u32, f_tver[tr_start + 36 ..][0..4], 99, .little);
    try expectFault(a, f_tver, id, &test_specs, error.UnsupportedVersion, dest_base, &dest_idx, &dest_pool);

    const f_hver = try a.dupe(u8, good);
    defer a.free(f_hver);
    std.mem.writeInt(u32, f_hver[sec_start + 8 ..][0..4], 2, .little);
    resignSection(f_hver, sec_start);
    try expectFault(a, f_hver, id, &test_specs, error.UnsupportedVersion, dest_base, &dest_idx, &dest_pool);

    // 15. Unknown flags bit & corrupt header magic.
    const f_flags = try a.dupe(u8, good);
    defer a.free(f_flags);
    std.mem.writeInt(u32, f_flags[sec_start + 12 ..][0..4], 0x8000_0000, .little);
    resignSection(f_flags, sec_start);
    try expectFault(a, f_flags, id, &test_specs, error.UnknownFlags, dest_base, &dest_idx, &dest_pool);

    const f_hmag = try a.dupe(u8, good);
    defer a.free(f_hmag);
    f_hmag[sec_start] = 'X';
    resignSection(f_hmag, sec_start);
    try expectFault(a, f_hmag, id, &test_specs, error.CorruptHeaderMagic, dest_base, &dest_idx, &dest_pool);

    // 16. Dimension overflow in LayerSpec and total_section_bytes overflow in trailer.
    const huge_spec: sss.LayerSpec = .{
        .layer_index = 0,
        .index_heads = 1,
        .index_dim = std.math.maxInt(u32),
        .index_budget = 8,
        .index_ratio = 8,
    };
    try t.expectError(error.DimensionOverflow, huge_spec.expectedIndexBytes(std.math.maxInt(u32)));
    const f_tlen = try a.dupe(u8, good);
    defer a.free(f_tlen);
    std.mem.writeInt(u64, f_tlen[tr_start + 40 ..][0..8], std.math.maxInt(u64), .little);
    try expectFault(a, f_tlen, id, &test_specs, error.TruncatedImage, dest_base, &dest_idx, &dest_pool);
}

test "Qwen4 SSD sparse state: mutation sweep across every image region is 100% detected" {
    const a = t.allocator;
    const tokens: u32 = 32;
    const base = try makeBaseImage(a, 128);
    defer a.free(base);
    var raw_layers: [test_specs.len][]u8 = undefined;
    for (test_specs, 0..) |spec, i| raw_layers[i] = try makeLayerIndexBf16(a, spec.layer_index, tokens, spec.index_dim);
    defer for (raw_layers) |buf| a.free(buf);
    const accs = try buildAccumulated(a, &raw_layers, tokens, &.{tokens});
    defer {
        for (accs) |*acc| acc.deinit(a);
        a.free(accs);
    }
    var views: [test_specs.len]sss.LayerState = undefined;
    for (accs, 0..) |*acc, i| views[i] = acc.view();
    const id = makeIdentity(tokens, 32);
    const good = try sss.encodeImage(a, true, base, id, &views, sss.flag_has_pooled);
    defer a.free(good);

    const probes = [_]usize{
        0,
        base.len / 2,
        base.len - 1,
        base.len,
        base.len + 64,
        base.len + sss.header_bytes + 4,
        base.len + sss.header_bytes + test_specs.len * sss.layer_desc_bytes,
        good.len - sss.trailer_bytes - 1,
        good.len - sss.trailer_bytes,
        good.len - 1,
    };
    for (probes) |offset| {
        const mutated = try a.dupe(u8, good);
        defer a.free(mutated);
        mutated[offset] ^= 0x01;
        switch (sss.restoreOrCold(a, true, mutated, id, &test_specs)) {
            .cold_recompute => {},
            .restored => return error.TestUnexpectedResult,
        }
    }
}

test "Qwen4 SSD sparse state: TF_QWEN4_SSD_SPARSE_STATE is strict default-off and refuses live 1 and malformed values" {
    const a = t.allocator;
    const Fixture = struct {
        raw: ?[]const u8,
        pub fn get(f: @This(), key: []const u8) ?[]const u8 {
            return if (std.mem.eql(u8, key, sss.env_name)) f.raw else null;
        }
    };
    try t.expect(!env.rule(sss.env_name).blank_default);
    try t.expectEqual(false, try sss.parseFlag(null));
    try t.expectEqual(false, try sss.parseFlag("0"));
    try t.expectEqual(true, try sss.parseFlag("1"));
    try t.expect((try sss.liveRefusalFrom(a, null)) == null);
    try t.expect((try sss.liveRefusalFrom(a, "0")) == null);

    // Live opt-in ("1") fails closed by name until GPU persistence is wired.
    const live_why = (try sss.liveRefusalFrom(a, "1")).?;
    defer a.free(live_why);
    try t.expect(std.mem.indexOf(u8, live_why, sss.env_name) != null);

    const malformed = [_][]const u8{ "", " ", "\t", "2", "true", "on", " 1", "1 ", "01" };
    for (malformed) |raw| {
        try t.expectError(error.InvalidEnvironment, sss.parseFlag(raw));
        try t.expectError(error.InvalidEnvironment, env.parse(sss.env_name, raw));
        const live_bad = (try sss.liveRefusalFrom(a, raw)).?;
        defer a.free(live_bad);
        try t.expect(std.mem.indexOf(u8, live_bad, sss.env_name) != null);
        for ([_]env.Flags{ .{ .cuda = true }, .{ .metal = true } }) |flags| {
            const why = (try env.refusal(a, Fixture{ .raw = raw }, flags)).?;
            defer a.free(why);
            try t.expect(std.mem.indexOf(u8, why, sss.env_name) != null);
        }
    }
}
