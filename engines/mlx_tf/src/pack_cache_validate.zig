//! Metal-free validation for `.mlxtf` packed weight cache headers, buffers, and descriptors.
const std = @import("std");

pub const page_size: usize = 16384;
pub const cache_magic: [8]u8 = "MLXTF001".*;
pub const cache_version: u32 = 1;

pub const CacheLayerKind = enum(u32) {
    linear = 0,
    full = 1,
    mamba = 2,
    moe = 3,
};

pub const RefDesc = extern struct {
    buf_idx: u32 = 0,
    _pad: u32 = 0,
    off: u64 = 0,
};

pub const QkDesc = extern struct {
    ref: RefDesc = .{},
    n: u32 = 0,
    k: u32 = 0,
};

pub const BufDesc = extern struct {
    file_off: u64 = 0,
    byte_len: u64 = 0,
};

pub const LayerDesc = extern struct {
    kind: u32 = 0,
    has_qkv_bias: u32 = 0,
    input_norm: RefDesc = .{},
    post_attn_norm: RefDesc = .{},
    gate_up: QkDesc = .{},
    down_proj: QkDesc = .{},
    lin_in_proj: QkDesc = .{},
    lin_out_proj: QkDesc = .{},
    lin_conv_w: RefDesc = .{},
    lin_a_log: RefDesc = .{},
    lin_dt_bias: RefDesc = .{},
    lin_gdn_norm: RefDesc = .{},
    full_qkv: QkDesc = .{},
    full_o: QkDesc = .{},
    full_q_norm: RefDesc = .{},
    full_k_norm: RefDesc = .{},
    full_qkv_bias: RefDesc = .{},
    mamba_in_proj: QkDesc = .{},
    mamba_out_proj: QkDesc = .{},
    mamba_conv_w: RefDesc = .{},
    mamba_conv_b: RefDesc = .{},
    mamba_a_log: RefDesc = .{},
    mamba_dt_bias: RefDesc = .{},
    mamba_d_skip: RefDesc = .{},
    mamba_norm: RefDesc = .{},
    moe_gate_w: RefDesc = .{},
    moe_gate_b: RefDesc = .{},
    moe_shared_up: QkDesc = .{},
    moe_shared_down: QkDesc = .{},
    moe_fc1_experts: RefDesc = .{},
    moe_fc2_experts: RefDesc = .{},
    moe_fc1_stride: u64 = 0,
    moe_fc2_stride: u64 = 0,
};

pub const FileHeader = extern struct {
    magic: [8]u8 = cache_magic,
    version: u32 = cache_version,
    arch: u32 = 0,
    num_buffers: u32 = 0,
    num_layers: u32 = 0,
    config_hash: u64 = 0,
    total_bytes: u64 = 0,
    embed_codes: RefDesc = .{},
    embed_scales: RefDesc = .{},
    embed_biases: RefDesc = .{},
    final_norm: RefDesc = .{},
    lm_head: QkDesc = .{},
};

pub const ValidatedCache = struct {
    hdr: FileHeader,
    buf_descs: []align(1) const BufDesc,
    layer_descs: []align(1) const LayerDesc,
};

pub fn align16K(n: usize) usize {
    return (n + page_size - 1) & ~(page_size - 1);
}

pub fn align16KChecked(n: usize) error{InvalidCache}!usize {
    if (n > std.math.maxInt(usize) - (page_size - 1)) return error.InvalidCache;
    return align16K(n);
}

pub fn parseLayerKind(raw: u32) ?CacheLayerKind {
    return switch (raw) {
        0 => .linear,
        1 => .full,
        2 => .mamba,
        3 => .moe,
        else => null,
    };
}

fn checkRef(buf_descs: []align(1) const BufDesc, d: RefDesc) error{InvalidCache}!void {
    if (d.buf_idx >= buf_descs.len) return error.InvalidCache;
    const off = std.math.cast(usize, d.off) orelse return error.InvalidCache;
    const blen: usize = @intCast(buf_descs[d.buf_idx].byte_len);
    if (off > blen) return error.InvalidCache;
}

/// Validate a mapped `.mlxtf` file before allocating Metal buffers or indexing descriptors.
pub fn validateMappedCache(
    bytes: []const u8,
    expected_hash: u64,
    expected_arch: u32,
    expected_layers: usize,
    is_nemotron: bool,
) error{InvalidCache}!ValidatedCache {
    if (bytes.len < page_size or bytes.len < @sizeOf(FileHeader)) return error.InvalidCache;
    const hdr = std.mem.bytesToValue(FileHeader, bytes[0..@sizeOf(FileHeader)]);
    if (!std.mem.eql(u8, &hdr.magic, &cache_magic) or
        hdr.version != cache_version or
        hdr.config_hash != expected_hash or
        hdr.arch != expected_arch or
        hdr.num_layers != expected_layers or
        hdr.num_buffers == 0)
    {
        return error.InvalidCache;
    }

    const buf_descs_off = @sizeOf(FileHeader);
    const buf_descs_bytes = std.math.mul(usize, @as(usize, hdr.num_buffers), @sizeOf(BufDesc)) catch return error.InvalidCache;
    const layer_descs_off = std.math.add(usize, buf_descs_off, buf_descs_bytes) catch return error.InvalidCache;
    const layer_descs_bytes = std.math.mul(usize, @as(usize, hdr.num_layers), @sizeOf(LayerDesc)) catch return error.InvalidCache;
    const raw_hdr_end = std.math.add(usize, layer_descs_off, layer_descs_bytes) catch return error.InvalidCache;
    if (raw_hdr_end > bytes.len) return error.InvalidCache;
    const hdr_aligned = try align16KChecked(raw_hdr_end);
    if (hdr_aligned > bytes.len) return error.InvalidCache;

    const buf_descs = std.mem.bytesAsSlice(BufDesc, bytes[buf_descs_off..][0..buf_descs_bytes]);
    const layer_descs = std.mem.bytesAsSlice(LayerDesc, bytes[layer_descs_off..][0..layer_descs_bytes]);

    for (buf_descs) |bd| {
        const foff = std.math.cast(usize, bd.file_off) orelse return error.InvalidCache;
        const blen = std.math.cast(usize, bd.byte_len) orelse return error.InvalidCache;
        if (blen == 0 or foff < hdr_aligned or foff % page_size != 0 or blen % page_size != 0) {
            return error.InvalidCache;
        }
        if (foff > bytes.len or blen > bytes.len - foff) return error.InvalidCache;
    }

    try checkRef(buf_descs, hdr.embed_codes);
    try checkRef(buf_descs, hdr.embed_scales);
    try checkRef(buf_descs, hdr.embed_biases);
    try checkRef(buf_descs, hdr.final_norm);
    try checkRef(buf_descs, hdr.lm_head.ref);

    for (layer_descs) |ld| {
        const kind = parseLayerKind(ld.kind) orelse return error.InvalidCache;
        try checkRef(buf_descs, ld.input_norm);
        try checkRef(buf_descs, ld.post_attn_norm);
        if (!is_nemotron) {
            try checkRef(buf_descs, ld.gate_up.ref);
            try checkRef(buf_descs, ld.down_proj.ref);
        }
        switch (kind) {
            .linear => {
                try checkRef(buf_descs, ld.lin_in_proj.ref);
                try checkRef(buf_descs, ld.lin_out_proj.ref);
                try checkRef(buf_descs, ld.lin_conv_w);
                try checkRef(buf_descs, ld.lin_a_log);
                try checkRef(buf_descs, ld.lin_dt_bias);
                try checkRef(buf_descs, ld.lin_gdn_norm);
            },
            .full => {
                try checkRef(buf_descs, ld.full_qkv.ref);
                try checkRef(buf_descs, ld.full_o.ref);
                try checkRef(buf_descs, ld.full_q_norm);
                try checkRef(buf_descs, ld.full_k_norm);
                if (ld.has_qkv_bias != 0) try checkRef(buf_descs, ld.full_qkv_bias);
            },
            .mamba => {
                try checkRef(buf_descs, ld.mamba_in_proj.ref);
                try checkRef(buf_descs, ld.mamba_out_proj.ref);
                try checkRef(buf_descs, ld.mamba_conv_w);
                try checkRef(buf_descs, ld.mamba_conv_b);
                try checkRef(buf_descs, ld.mamba_a_log);
                try checkRef(buf_descs, ld.mamba_dt_bias);
                try checkRef(buf_descs, ld.mamba_d_skip);
                try checkRef(buf_descs, ld.mamba_norm);
            },
            .moe => {
                try checkRef(buf_descs, ld.moe_gate_w);
                try checkRef(buf_descs, ld.moe_gate_b);
                try checkRef(buf_descs, ld.moe_shared_up.ref);
                try checkRef(buf_descs, ld.moe_shared_down.ref);
                try checkRef(buf_descs, ld.moe_fc1_experts);
                try checkRef(buf_descs, ld.moe_fc2_experts);
            },
        }
    }

    return .{ .hdr = hdr, .buf_descs = buf_descs, .layer_descs = layer_descs };
}

fn buildTestCache(a: std.mem.Allocator, hdr: FileHeader, bufs: []const BufDesc, layers: []const LayerDesc, total_len: usize) ![]u8 {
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

test "pack_cache_validate accepts valid descriptors and refuses OOB/corrupt fields" {
    const a = std.testing.allocator;
    const base_hdr = FileHeader{
        .arch = 0,
        .num_buffers = 1,
        .num_layers = 4,
        .config_hash = 0x123456789ABCDEF0,
        .total_bytes = page_size,
        .embed_codes = .{ .buf_idx = 0, .off = 0 },
        .embed_scales = .{ .buf_idx = 0, .off = 64 },
        .embed_biases = .{ .buf_idx = 0, .off = 128 },
        .final_norm = .{ .buf_idx = 0, .off = 256 },
        .lm_head = .{ .ref = .{ .buf_idx = 0, .off = 512 }, .n = 64, .k = 64 },
    };
    const base_bufs = [_]BufDesc{.{ .file_off = page_size, .byte_len = page_size }};
    const base_layers = [_]LayerDesc{
        .{ .kind = 0 },
        .{ .kind = 1, .has_qkv_bias = 1, .full_qkv_bias = .{ .buf_idx = 0, .off = 1024 } },
        .{ .kind = 2 },
        .{ .kind = 3 },
    };

    const good = try buildTestCache(a, base_hdr, &base_bufs, &base_layers, 2 * page_size);
    defer a.free(good);
    const ok = try validateMappedCache(good, base_hdr.config_hash, 0, 4, false);
    try std.testing.expectEqual(@as(usize, 1), ok.buf_descs.len);
    try std.testing.expectEqual(@as(usize, 4), ok.layer_descs.len);

    // Out-of-bounds buffer index in header RefDesc refuses cleanly.
    var bad_hdr = base_hdr;
    bad_hdr.final_norm.buf_idx = 1;
    const c1 = try buildTestCache(a, bad_hdr, &base_bufs, &base_layers, 2 * page_size);
    defer a.free(c1);
    try std.testing.expectError(error.InvalidCache, validateMappedCache(c1, base_hdr.config_hash, 0, 4, false));

    // Offset past buffer byte_len refuses cleanly.
    bad_hdr = base_hdr;
    bad_hdr.embed_codes.off = page_size + 1;
    const c2 = try buildTestCache(a, bad_hdr, &base_bufs, &base_layers, 2 * page_size);
    defer a.free(c2);
    try std.testing.expectError(error.InvalidCache, validateMappedCache(c2, base_hdr.config_hash, 0, 4, false));

    // Invalid layer kind (99) and unsupported short_conv (4) refuse instead of @fromBackingInt/unreachable.
    for ([_]u32{ 4, 99 }) |bad_kind| {
        var bad_layers = base_layers;
        bad_layers[1].kind = bad_kind;
        const c3 = try buildTestCache(a, base_hdr, &base_bufs, &bad_layers, 2 * page_size);
        defer a.free(c3);
        try std.testing.expectError(error.InvalidCache, validateMappedCache(c3, base_hdr.config_hash, 0, 4, false));
    }

    // Buffer overlapping header (file_off == 0) or zero-length buffer refuses cleanly.
    for ([_]BufDesc{
        .{ .file_off = 0, .byte_len = page_size },
        .{ .file_off = page_size, .byte_len = 0 },
    }) |bad_bd| {
        const c4 = try buildTestCache(a, base_hdr, &.{bad_bd}, &base_layers, 2 * page_size);
        defer a.free(c4);
        try std.testing.expectError(error.InvalidCache, validateMappedCache(c4, base_hdr.config_hash, 0, 4, false));
    }

    // Layer RefDesc with OOB buf_idx in optional qkv_bias refuses cleanly when enabled.
    var bad_layers = base_layers;
    bad_layers[1].full_qkv_bias.buf_idx = 7;
    const c5 = try buildTestCache(a, base_hdr, &base_bufs, &bad_layers, 2 * page_size);
    defer a.free(c5);
    try std.testing.expectError(error.InvalidCache, validateMappedCache(c5, base_hdr.config_hash, 0, 4, false));

    // Planted-fault control: legacy header-only check accepts OOB refs that validateMappedCache refuses.
    const legacyAccepts = struct {
        fn check(bytes: []const u8, hash: u64, arch: u32, layers: usize) bool {
            if (bytes.len < page_size) return false;
            const h = std.mem.bytesToValue(FileHeader, bytes[0..@sizeOf(FileHeader)]);
            if (!std.mem.eql(u8, &h.magic, &cache_magic) or h.version != cache_version or
                h.config_hash != hash or h.arch != arch or h.num_layers != layers or h.num_buffers == 0) return false;
            const off = @sizeOf(FileHeader) + @as(usize, h.num_buffers) * @sizeOf(BufDesc);
            return off + @as(usize, h.num_layers) * @sizeOf(LayerDesc) <= bytes.len;
        }
    }.check;
    try std.testing.expect(legacyAccepts(c1, base_hdr.config_hash, 0, 4));
    try std.testing.expect(legacyAccepts(c2, base_hdr.config_hash, 0, 4));
    try std.testing.expect(legacyAccepts(c5, base_hdr.config_hash, 0, 4));
}
