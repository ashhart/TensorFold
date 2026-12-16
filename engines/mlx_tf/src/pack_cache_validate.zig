//! Metal-free validation for `.mlxtf` packed weight cache headers, buffers, and descriptors.
const std = @import("std");

pub const page_size: usize = 16384;
pub const cache_magic: [8]u8 = "MLXTF001".*;
pub const cache_version: u32 = 1;
pub const qk_nt: usize = 32;
pub const qk_gs: usize = 64;
pub const qk_block_bytes: usize = 1152;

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

pub const SaveLayout = struct {
    hdr_aligned: usize,
    total_bytes: usize,
};

pub const BufferSpan = struct {
    id: usize,
    len: usize,
};

pub fn align16K(n: usize) usize {
    return (n + page_size - 1) & ~(page_size - 1);
}

pub fn align16KChecked(n: usize) error{InvalidCache}!usize {
    if (n > std.math.maxInt(usize) - (page_size - 1)) return error.InvalidCache;
    return align16K(n);
}

pub fn qkByteSizeChecked(n: u32, k: u32) error{InvalidCache}!usize {
    const n_u: usize = n;
    const k_u: usize = k;
    if (n_u == 0 or k_u == 0 or n_u % qk_nt != 0 or k_u % qk_gs != 0) return error.InvalidCache;
    const tiles_n = n_u / qk_nt;
    const groups = k_u / qk_gs;
    const prod = std.math.mul(usize, tiles_n, groups) catch return error.InvalidCache;
    const blocks = std.math.add(usize, prod, 1) catch return error.InvalidCache;
    return std.math.mul(usize, blocks, qk_block_bytes) catch return error.InvalidCache;
}

pub fn computeSaveLayout(buf_lens: []const usize, num_layers: usize) error{InvalidCache}!SaveLayout {
    if (buf_lens.len == 0 or num_layers == 0) return error.InvalidCache;
    if (buf_lens.len > std.math.maxInt(u32) or num_layers > std.math.maxInt(u32)) return error.InvalidCache;
    const buf_bytes = std.math.mul(usize, buf_lens.len, @sizeOf(BufDesc)) catch return error.InvalidCache;
    const hdr_plus_bufs = std.math.add(usize, @sizeOf(FileHeader), buf_bytes) catch return error.InvalidCache;
    const layer_bytes = std.math.mul(usize, num_layers, @sizeOf(LayerDesc)) catch return error.InvalidCache;
    const raw_hdr = std.math.add(usize, hdr_plus_bufs, layer_bytes) catch return error.InvalidCache;
    const hdr_aligned = try align16KChecked(raw_hdr);

    var cur_off = hdr_aligned;
    var total: usize = 0;
    for (buf_lens) |len| {
        if (len == 0) return error.InvalidCache;
        const blen = try align16KChecked(len);
        cur_off = std.math.add(usize, cur_off, blen) catch return error.InvalidCache;
        total = std.math.add(usize, total, blen) catch return error.InvalidCache;
    }
    return .{ .hdr_aligned = hdr_aligned, .total_bytes = total };
}

pub fn resolveRefDesc(spans: []const BufferSpan, buf_id: usize, offset: usize) error{InvalidCache}!RefDesc {
    for (spans, 0..) |span, i| {
        if (span.id == buf_id) {
            if (offset >= span.len) return error.InvalidCache;
            const idx = std.math.cast(u32, i) orelse return error.InvalidCache;
            return .{ .buf_idx = idx, .off = @intCast(offset) };
        }
    }
    return error.InvalidCache;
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
    if (off >= blen) return error.InvalidCache;
}

fn checkRefSpan(buf_descs: []align(1) const BufDesc, d: RefDesc, min_bytes: usize) error{InvalidCache}!void {
    if (min_bytes == 0 or d.buf_idx >= buf_descs.len) return error.InvalidCache;
    const off = std.math.cast(usize, d.off) orelse return error.InvalidCache;
    const blen: usize = @intCast(buf_descs[d.buf_idx].byte_len);
    if (off >= blen or min_bytes > blen - off) return error.InvalidCache;
}

fn checkQk(buf_descs: []align(1) const BufDesc, qk: QkDesc) error{InvalidCache}!void {
    const need = try qkByteSizeChecked(qk.n, qk.k);
    try checkRefSpan(buf_descs, qk.ref, need);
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
        hdr.num_layers == 0 or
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

    var prev_end: usize = hdr_aligned;
    var sum_bytes: usize = 0;
    for (buf_descs) |bd| {
        const foff = std.math.cast(usize, bd.file_off) orelse return error.InvalidCache;
        const blen = std.math.cast(usize, bd.byte_len) orelse return error.InvalidCache;
        if (blen == 0 or foff < prev_end or foff % page_size != 0 or blen % page_size != 0) {
            return error.InvalidCache;
        }
        if (foff > bytes.len or blen > bytes.len - foff) return error.InvalidCache;
        prev_end = foff + blen;
        sum_bytes = std.math.add(usize, sum_bytes, blen) catch return error.InvalidCache;
    }
    const hdr_total = std.math.cast(usize, hdr.total_bytes) orelse return error.InvalidCache;
    if (hdr_total != sum_bytes) return error.InvalidCache;

    try checkRef(buf_descs, hdr.embed_codes);
    try checkRef(buf_descs, hdr.embed_scales);
    try checkRef(buf_descs, hdr.embed_biases);
    try checkRef(buf_descs, hdr.final_norm);
    try checkQk(buf_descs, hdr.lm_head);

    for (layer_descs) |ld| {
        const kind = parseLayerKind(ld.kind) orelse return error.InvalidCache;
        try checkRef(buf_descs, ld.input_norm);
        try checkRef(buf_descs, ld.post_attn_norm);
        if (!is_nemotron) {
            try checkQk(buf_descs, ld.gate_up);
            try checkQk(buf_descs, ld.down_proj);
        }
        switch (kind) {
            .linear => {
                try checkQk(buf_descs, ld.lin_in_proj);
                try checkQk(buf_descs, ld.lin_out_proj);
                try checkRef(buf_descs, ld.lin_conv_w);
                try checkRef(buf_descs, ld.lin_a_log);
                try checkRef(buf_descs, ld.lin_dt_bias);
                try checkRef(buf_descs, ld.lin_gdn_norm);
            },
            .full => {
                try checkQk(buf_descs, ld.full_qkv);
                try checkQk(buf_descs, ld.full_o);
                try checkRef(buf_descs, ld.full_q_norm);
                try checkRef(buf_descs, ld.full_k_norm);
                if (ld.has_qkv_bias != 0) try checkRef(buf_descs, ld.full_qkv_bias);
            },
            .mamba => {
                try checkQk(buf_descs, ld.mamba_in_proj);
                try checkQk(buf_descs, ld.mamba_out_proj);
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
                try checkQk(buf_descs, ld.moe_shared_up);
                try checkQk(buf_descs, ld.moe_shared_down);
                const fc1_stride = std.math.cast(usize, ld.moe_fc1_stride) orelse return error.InvalidCache;
                const fc2_stride = std.math.cast(usize, ld.moe_fc2_stride) orelse return error.InvalidCache;
                try checkRefSpan(buf_descs, ld.moe_fc1_experts, fc1_stride);
                try checkRefSpan(buf_descs, ld.moe_fc2_experts, fc2_stride);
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
    const base_qk: QkDesc = .{ .ref = .{ .buf_idx = 0, .off = 512 }, .n = 32, .k = 64 };
    const base_bufs = [_]BufDesc{.{ .file_off = page_size, .byte_len = page_size }};
    const base_layers = [_]LayerDesc{
        .{ .kind = 0, .gate_up = base_qk, .down_proj = base_qk, .lin_in_proj = base_qk, .lin_out_proj = base_qk },
        .{
            .kind = 1,
            .has_qkv_bias = 1,
            .gate_up = base_qk,
            .down_proj = base_qk,
            .full_qkv = base_qk,
            .full_o = base_qk,
            .full_qkv_bias = .{ .buf_idx = 0, .off = 1024 },
        },
        .{ .kind = 2, .gate_up = base_qk, .down_proj = base_qk, .mamba_in_proj = base_qk, .mamba_out_proj = base_qk },
        .{
            .kind = 3,
            .gate_up = base_qk,
            .down_proj = base_qk,
            .moe_shared_up = base_qk,
            .moe_shared_down = base_qk,
            .moe_fc1_stride = 2304,
            .moe_fc2_stride = 2304,
        },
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

test "FX121 mapped cache refuses zero layers like the save layout" {
    const a = std.testing.allocator;
    const hdr: FileHeader = .{
        .num_buffers = 1,
        .num_layers = 0,
        .config_hash = 0x123456789abcdef0,
        .total_bytes = page_size,
        .lm_head = .{ .ref = .{ .off = 512 }, .n = 32, .k = 64 },
    };
    const bufs = [_]BufDesc{.{ .file_off = page_size, .byte_len = page_size }};
    const bytes = try buildTestCache(a, hdr, &bufs, &.{}, 2 * page_size);
    defer a.free(bytes);
    try std.testing.expectError(error.InvalidCache, computeSaveLayout(&.{page_size}, 0));
    for ([_]bool{ false, true }) |is_nemotron| {
        try std.testing.expectError(error.InvalidCache, validateMappedCache(bytes, hdr.config_hash, 0, 0, is_nemotron));
    }
}

test "FX121 mapped cache retains valid save geometry and exact descriptors" {
    const a = std.testing.allocator;
    const qk: QkDesc = .{ .ref = .{ .off = 512 }, .n = 32, .k = 64 };
    const layer: LayerDesc = .{
        .kind = @backingInt(CacheLayerKind.full),
        .gate_up = qk,
        .down_proj = qk,
        .full_qkv = qk,
        .full_o = qk,
    };
    const layers: [40]LayerDesc = @splat(layer);
    for ([_]usize{ 1, layers.len }) |num_layers| {
        const layout = try computeSaveLayout(&.{page_size}, num_layers);
        const hdr: FileHeader = .{
            .num_buffers = 1,
            .num_layers = @intCast(num_layers),
            .config_hash = 0x123456789abcdef0,
            .total_bytes = layout.total_bytes,
            .lm_head = qk,
        };
        const bufs = [_]BufDesc{.{ .file_off = layout.hdr_aligned, .byte_len = page_size }};
        const bytes = try buildTestCache(a, hdr, &bufs, layers[0..num_layers], layout.hdr_aligned + layout.total_bytes);
        defer a.free(bytes);
        const original = try a.dupe(u8, bytes);
        defer a.free(original);
        for ([_]bool{ false, true }) |is_nemotron| {
            const validated = try validateMappedCache(bytes, hdr.config_hash, 0, num_layers, is_nemotron);
            try std.testing.expectEqualDeep(hdr, validated.hdr);
            try std.testing.expectEqual(@as(usize, 1), validated.buf_descs.len);
            try std.testing.expectEqualDeep(bufs[0], validated.buf_descs[0]);
            try std.testing.expectEqual(num_layers, validated.layer_descs.len);
            for (validated.layer_descs) |desc| try std.testing.expectEqualDeep(layer, desc);
            try std.testing.expectEqualSlices(u8, original, bytes);
        }
    }
}
