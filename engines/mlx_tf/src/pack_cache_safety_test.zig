//! Standalone host safety tests for `.mlxtf` packed weight cache validation and layout.
const std = @import("std");
const pcv = @import("pack_cache_validate.zig");

const page_size = pcv.page_size;
const FileHeader = pcv.FileHeader;
const BufDesc = pcv.BufDesc;
const LayerDesc = pcv.LayerDesc;
const QkDesc = pcv.QkDesc;

const valid_qk: QkDesc = .{ .ref = .{ .buf_idx = 0, .off = 512 }, .n = 32, .k = 64 };

fn makeValidHeader() FileHeader {
    return .{
        .arch = 0,
        .num_buffers = 1,
        .num_layers = 4,
        .config_hash = 0xCAFEBABE12345678,
        .total_bytes = page_size,
        .embed_codes = .{ .buf_idx = 0, .off = 0 },
        .embed_scales = .{ .buf_idx = 0, .off = 64 },
        .embed_biases = .{ .buf_idx = 0, .off = 128 },
        .final_norm = .{ .buf_idx = 0, .off = 256 },
        .lm_head = .{ .ref = .{ .buf_idx = 0, .off = 512 }, .n = 64, .k = 64 },
    };
}

fn makeValidLayers() [4]LayerDesc {
    return .{
        .{
            .kind = 0,
            .gate_up = valid_qk,
            .down_proj = valid_qk,
            .lin_in_proj = valid_qk,
            .lin_out_proj = valid_qk,
        },
        .{
            .kind = 1,
            .has_qkv_bias = 1,
            .gate_up = valid_qk,
            .down_proj = valid_qk,
            .full_qkv = valid_qk,
            .full_o = valid_qk,
            .full_qkv_bias = .{ .buf_idx = 0, .off = 1024 },
        },
        .{
            .kind = 2,
            .gate_up = valid_qk,
            .down_proj = valid_qk,
            .mamba_in_proj = valid_qk,
            .mamba_out_proj = valid_qk,
        },
        .{
            .kind = 3,
            .gate_up = valid_qk,
            .down_proj = valid_qk,
            .moe_shared_up = valid_qk,
            .moe_shared_down = valid_qk,
            .moe_fc1_experts = .{ .buf_idx = 0, .off = 2048 },
            .moe_fc2_experts = .{ .buf_idx = 0, .off = 4096 },
            .moe_fc1_stride = 2304,
            .moe_fc2_stride = 2304,
        },
    };
}

fn buildCache(
    a: std.mem.Allocator,
    hdr: FileHeader,
    bufs: []const BufDesc,
    layers: []const LayerDesc,
    total_len: usize,
) ![]u8 {
    const out = try a.alloc(u8, total_len);
    @memset(out, 0);
    @memcpy(out[0..@sizeOf(FileHeader)], std.mem.asBytes(&hdr));
    const b_off = @sizeOf(FileHeader);
    const b_bytes = bufs.len * @sizeOf(BufDesc);
    if (b_bytes > 0) @memcpy(out[b_off..][0..b_bytes], std.mem.sliceAsBytes(bufs));
    const l_off = b_off + b_bytes;
    const l_bytes = layers.len * @sizeOf(LayerDesc);
    if (l_bytes > 0) @memcpy(out[l_off..][0..l_bytes], std.mem.sliceAsBytes(layers));
    return out;
}

test "pack cache safety: valid descriptors pass and invalid QkDesc geometry or span refuses" {
    const a = std.testing.allocator;
    const base_hdr = makeValidHeader();
    const base_bufs = [_]BufDesc{.{ .file_off = page_size, .byte_len = page_size }};
    const base_layers = makeValidLayers();

    const good = try buildCache(a, base_hdr, &base_bufs, &base_layers, 2 * page_size);
    defer a.free(good);
    const ok = try pcv.validateMappedCache(good, base_hdr.config_hash, 0, 4, false);
    try std.testing.expectEqual(@as(usize, 1), ok.buf_descs.len);
    try std.testing.expectEqual(@as(usize, 4), ok.layer_descs.len);

    // Zero or unaligned QkDesc dimensions must refuse before QkMatrix.byteSize or Metal dispatch.
    const bad_qks = [_]QkDesc{
        .{ .ref = .{ .buf_idx = 0, .off = 512 }, .n = 0, .k = 64 },
        .{ .ref = .{ .buf_idx = 0, .off = 512 }, .n = 64, .k = 0 },
        .{ .ref = .{ .buf_idx = 0, .off = 512 }, .n = 33, .k = 64 },
        .{ .ref = .{ .buf_idx = 0, .off = 512 }, .n = 64, .k = 65 },
        .{ .ref = .{ .buf_idx = 0, .off = page_size - 1152 }, .n = 32, .k = 64 },
        .{ .ref = .{ .buf_idx = 0, .off = page_size }, .n = 32, .k = 64 },
        .{ .ref = .{ .buf_idx = 0, .off = 0 }, .n = 512, .k = 512 },
        .{ .ref = .{ .buf_idx = 0, .off = 0 }, .n = 0xFFFF_FFE0, .k = 0xFFFF_FFC0 },
    };
    for (bad_qks) |bad_qk| {
        var hdr = base_hdr;
        hdr.lm_head = bad_qk;
        const c = try buildCache(a, hdr, &base_bufs, &base_layers, 2 * page_size);
        defer a.free(c);
        try std.testing.expectError(error.InvalidCache, pcv.validateMappedCache(c, base_hdr.config_hash, 0, 4, false));
    }

    // Layer-level QkDesc span overflow must refuse too.
    var bad_layers = base_layers;
    bad_layers[1].full_qkv = .{ .ref = .{ .buf_idx = 0, .off = page_size - 64 }, .n = 32, .k = 64 };
    const c_layer = try buildCache(a, base_hdr, &base_bufs, &bad_layers, 2 * page_size);
    defer a.free(c_layer);
    try std.testing.expectError(error.InvalidCache, pcv.validateMappedCache(c_layer, base_hdr.config_hash, 0, 4, false));
}

test "pack cache safety: overlapping buffers, total_bytes mismatch, tail RefDesc, and bad MoE strides refuse" {
    const a = std.testing.allocator;
    const base_hdr = makeValidHeader();
    const base_bufs = [_]BufDesc{.{ .file_off = page_size, .byte_len = page_size }};
    const base_layers = makeValidLayers();

    // Overlapping or out-of-order BufDesc entries must refuse so two Metal buffers never alias.
    var hdr_two = base_hdr;
    hdr_two.num_buffers = 2;
    hdr_two.total_bytes = 2 * page_size;
    const overlap_bufs = [_]BufDesc{
        .{ .file_off = page_size, .byte_len = 2 * page_size },
        .{ .file_off = 2 * page_size, .byte_len = page_size },
    };
    const c_ov = try buildCache(a, hdr_two, &overlap_bufs, &base_layers, 4 * page_size);
    defer a.free(c_ov);
    try std.testing.expectError(error.InvalidCache, pcv.validateMappedCache(c_ov, base_hdr.config_hash, 0, 4, false));

    const dup_bufs = [_]BufDesc{
        .{ .file_off = page_size, .byte_len = page_size },
        .{ .file_off = page_size, .byte_len = page_size },
    };
    const c_dup = try buildCache(a, hdr_two, &dup_bufs, &base_layers, 3 * page_size);
    defer a.free(c_dup);
    try std.testing.expectError(error.InvalidCache, pcv.validateMappedCache(c_dup, base_hdr.config_hash, 0, 4, false));

    // Disjoint monotonic buffers with matching total_bytes pass cleanly.
    const good_two = [_]BufDesc{
        .{ .file_off = page_size, .byte_len = page_size },
        .{ .file_off = 2 * page_size, .byte_len = page_size },
    };
    const c_good2 = try buildCache(a, hdr_two, &good_two, &base_layers, 3 * page_size);
    defer a.free(c_good2);
    _ = try pcv.validateMappedCache(c_good2, base_hdr.config_hash, 0, 4, false);

    // Header total_bytes mismatch must refuse.
    var bad_total = base_hdr;
    bad_total.total_bytes = 0;
    const c_tot = try buildCache(a, bad_total, &base_bufs, &base_layers, 2 * page_size);
    defer a.free(c_tot);
    try std.testing.expectError(error.InvalidCache, pcv.validateMappedCache(c_tot, base_hdr.config_hash, 0, 4, false));

    // RefDesc pointing exactly at buffer end leaves zero readable bytes and must refuse.
    var bad_tail = base_hdr;
    bad_tail.final_norm.off = page_size;
    const c_tail = try buildCache(a, bad_tail, &base_bufs, &base_layers, 2 * page_size);
    defer a.free(c_tail);
    try std.testing.expectError(error.InvalidCache, pcv.validateMappedCache(c_tail, base_hdr.config_hash, 0, 4, false));

    // MoE layer with zero or out-of-range expert stride must refuse.
    for ([_]u64{ 0, page_size }) |bad_stride| {
        var bad_moe = base_layers;
        bad_moe[3].moe_fc1_stride = bad_stride;
        const c_moe = try buildCache(a, base_hdr, &base_bufs, &bad_moe, 2 * page_size);
        defer a.free(c_moe);
        try std.testing.expectError(error.InvalidCache, pcv.validateMappedCache(c_moe, base_hdr.config_hash, 0, 4, false));
    }
}

test "pack cache safety: qkByteSizeChecked, computeSaveLayout, and resolveRefDesc guard overflow and unowned refs" {
    // Exact byteSize parity with ((n / 32) * (k / 64) + 1) * 1152.
    try std.testing.expectEqual(@as(usize, 2 * 1152), try pcv.qkByteSizeChecked(32, 64));
    try std.testing.expectEqual(@as(usize, (64 * 32 + 1) * 1152), try pcv.qkByteSizeChecked(2048, 2048));
    try std.testing.expectError(error.InvalidCache, pcv.qkByteSizeChecked(0, 64));
    try std.testing.expectError(error.InvalidCache, pcv.qkByteSizeChecked(32, 0));
    try std.testing.expectError(error.InvalidCache, pcv.qkByteSizeChecked(48, 64));
    try std.testing.expectError(error.InvalidCache, pcv.qkByteSizeChecked(32, 96));

    // Save layout computes aligned totals and refuses empty or overflowing inputs.
    const lay = try pcv.computeSaveLayout(&.{ 1, page_size + 1 }, 2);
    try std.testing.expectEqual(page_size, lay.hdr_aligned);
    try std.testing.expectEqual(3 * page_size, lay.total_bytes);
    try std.testing.expectError(error.InvalidCache, pcv.computeSaveLayout(&.{}, 2));
    try std.testing.expectError(error.InvalidCache, pcv.computeSaveLayout(&.{16}, 0));
    try std.testing.expectError(error.InvalidCache, pcv.computeSaveLayout(&.{0}, 2));
    try std.testing.expectError(error.InvalidCache, pcv.computeSaveLayout(&.{std.math.maxInt(usize)}, 2));
    try std.testing.expectError(error.InvalidCache, pcv.computeSaveLayout(&.{ page_size, std.math.maxInt(usize) - page_size }, 2));

    // Reference resolution refuses unowned buffer IDs and offsets at or past buffer end.
    const spans = [_]pcv.BufferSpan{
        .{ .id = 101, .len = 4096 },
        .{ .id = 202, .len = 8192 },
    };
    const found = try pcv.resolveRefDesc(&spans, 202, 128);
    try std.testing.expectEqual(@as(u32, 1), found.buf_idx);
    try std.testing.expectEqual(@as(u64, 128), found.off);
    try std.testing.expectError(error.InvalidCache, pcv.resolveRefDesc(&spans, 999, 0));
    try std.testing.expectError(error.InvalidCache, pcv.resolveRefDesc(&spans, 101, 4096));
}
