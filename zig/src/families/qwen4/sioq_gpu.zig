//! Unified multi-shard SIOQ0001 v0.9.8 GPU descriptor index, ABI admission, and shard-offset resolver.
const std = @import("std");
const sioq_fmt = @import("core").sioq_v098_types;
const cfg = @import("config.zig");
const sioq_reader = @import("sioq_reader.zig");

pub const Target = enum {
    sm12x,
    gfx115x,
    sm70,

    pub fn expectedAbi(self: Target) u32 {
        return switch (self) {
            .sm12x => 3,
            .gfx115x => 4,
            .sm70 => 6,
        };
    }

    pub fn fromAbi(abi: u32) ?Target {
        return switch (abi) {
            3 => .sm12x,
            4 => .gfx115x,
            6 => .sm70,
            else => null,
        };
    }
};

pub const v100_32gib_bytes: u64 = 32 * 1024 * 1024 * 1024;
pub const v100_32gib_min_kv_headroom: u64 = 2 * 1024 * 1024 * 1024;

/// Parsed 256-byte TensorDesc with verified shard-local byte ranges.
pub const Desc = struct {
    name: []const u8,
    shard_idx: u32,
    tier: u32,
    act_mode: u32,
    rotation: u32,
    scale_mode: u32,
    codebook: u32,
    rate_q4: u16,
    state_bits: u16,
    rows: u32,
    cols: u32,
    num_experts: u32,
    split_k_groups: u32,
    data_off: u64,
    data_bytes: u64,
    scale_off: u64,
    scale_bytes: u64,
    aux_off: u64,
    aux_bytes: u64,
    rot_seed_left: u64,
    rot_seed_right: u64,
    payload_crc32: u32,
    tensor_flags: u8,

    pub fn isNative(self: Desc) bool {
        return self.tier == @backingInt(sioq_fmt.Tier.native_bf16) or
            self.tier == @backingInt(sioq_fmt.Tier.native_fp16) or
            self.tier == @backingInt(sioq_fmt.Tier.native_fp32);
    }

    pub fn isHi6Lut64(self: Desc) bool {
        return self.tier == @backingInt(sioq_fmt.Tier.hi6) and
            self.scale_mode == @backingInt(sioq_fmt.ScaleMode.hi6_lut64_g128);
    }

    pub fn isHi6Unif(self: Desc) bool {
        return self.tier == @backingInt(sioq_fmt.Tier.hi6) and
            (self.scale_mode == @backingInt(sioq_fmt.ScaleMode.hi_g128_f16) or
                self.scale_mode == @backingInt(sioq_fmt.ScaleMode.hi_row_f16));
    }

    pub fn isHsq4G16(self: Desc) bool {
        return self.tier == @backingInt(sioq_fmt.Tier.hsq4) and
            self.scale_mode == @backingInt(sioq_fmt.ScaleMode.hsq4_row_u4_g16);
    }

    pub fn isNvfp4(self: Desc) bool {
        return self.tier == @backingInt(sioq_fmt.Tier.nvfp4) and
            self.scale_mode == @backingInt(sioq_fmt.ScaleMode.g16_e4m3_tensor);
    }

    pub fn isMxfp8(self: Desc) bool {
        return self.tier == @backingInt(sioq_fmt.Tier.fp8_e4m3) and
            (self.scale_mode == @backingInt(sioq_fmt.ScaleMode.ue8m0_raw) or
                self.scale_mode == @backingInt(sioq_fmt.ScaleMode.none));
    }

    pub fn isMoeBank(self: Desc) bool {
        return std.mem.indexOf(u8, self.name, ".mlp.experts.") != null;
    }

    pub fn isPleTable(self: Desc) bool {
        return std.mem.indexOf(u8, self.name, sioq_reader.ple_table_marker) != null;
    }

    pub fn sharedMoeSeed(self: Desc) bool {
        return (self.tensor_flags & sioq_fmt.TensorFlags.SHARED_MOE_SEED) != 0;
    }

    pub fn usesRotation(self: Desc) bool {
        return self.rotation == 1 or self.rotation == 2;
    }
};

fn readU16(buf: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, buf[off..][0..2], .little);
}

fn readU32(buf: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, buf[off..][0..4], .little);
}

fn readU64(buf: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, buf[off..][0..8], .little);
}

pub fn parseDesc(raw: []const u8) !Desc {
    if (raw.len < sioq_reader.desc_size) return error.BadSioqDesc;
    const raw_name = raw[0..128];
    const name = raw_name[0 .. std.mem.indexOfScalar(u8, raw_name, 0) orelse 128];
    return .{
        .name = name,
        .shard_idx = readU32(raw, 128),
        .tier = readU32(raw, 132),
        .act_mode = readU32(raw, 136),
        .rotation = readU32(raw, 140),
        .scale_mode = readU32(raw, 144),
        .codebook = readU32(raw, 148),
        .rate_q4 = readU16(raw, 152),
        .state_bits = readU16(raw, 154),
        .rows = readU32(raw, 156),
        .cols = readU32(raw, 160),
        .num_experts = readU32(raw, 164),
        .split_k_groups = readU32(raw, 168),
        .data_off = readU64(raw, 172),
        .data_bytes = readU64(raw, 180),
        .scale_off = readU64(raw, 188),
        .scale_bytes = readU64(raw, 196),
        .aux_off = readU64(raw, 204),
        .aux_bytes = readU64(raw, 212),
        .rot_seed_left = readU64(raw, 220),
        .rot_seed_right = readU64(raw, 228),
        .payload_crc32 = readU32(raw, 236),
        .tensor_flags = raw[240],
    };
}

/// Validates descriptor payload, scale, and aux byte ranges within its shard mapping.
pub fn validateDescBounds(d: Desc, shard_len: u64) !void {
    if (d.data_off > shard_len or d.data_bytes > shard_len - d.data_off) return error.BadSioqRange;
    if (d.scale_bytes > 0 and (d.scale_off > shard_len or d.scale_bytes > shard_len - d.scale_off)) return error.BadSioqRange;
    if (d.aux_bytes > 0 and (d.aux_off > shard_len or d.aux_bytes > shard_len - d.aux_off)) return error.BadSioqRange;
    if (d.data_bytes > 0 and (d.data_off & 15) != 0) return error.BadSioqAlign;
}

/// Zero-copy resolved slice triple (data, scales, aux) for a descriptor in its owning shard.
pub const PayloadSlices = struct {
    data: []const u8,
    scales: []const u8,
    aux: []const u8,
};

pub fn resolveSlices(store: *const sioq_reader.Store, d: Desc) !PayloadSlices {
    const raw = try store.shardSlice(d.shard_idx);
    try validateDescBounds(d, raw.len);
    return .{
        .data = raw[@intCast(d.data_off)..][0..@intCast(d.data_bytes)],
        .scales = if (d.scale_bytes > 0) raw[@intCast(d.scale_off)..][0..@intCast(d.scale_bytes)] else &.{},
        .aux = if (d.aux_bytes > 0) raw[@intCast(d.aux_off)..][0..@intCast(d.aux_bytes)] else &.{},
    };
}

/// Version- and ABI-gated tier check for each GPU target.
pub fn isTierSupported(target: Target, ver_major: u16, ver_minor: u16, d: Desc) bool {
    if (d.tier == @backingInt(sioq_fmt.Tier.aux_blob)) return true;
    if (d.isNative()) return true;
    if (d.cols == 0 or d.rotation > 2) return false;
    if (d.isHi6Lut64()) return ver_major >= 9 and ver_minor >= 8 and (d.cols & 127) == 0;
    if (d.isHi6Unif()) return (d.cols & 127) == 0;
    return switch (target) {
        .sm12x => d.isNvfp4() and (d.cols & 15) == 0,
        .gfx115x => (d.isHsq4G16() and (d.cols & 127) == 0) or (d.isMxfp8() and (d.cols & 31) == 0),
        .sm70 => d.isHsq4G16() and (d.cols & 127) == 0,
    };
}

pub const ManifestStats = struct {
    target: Target,
    ver_major: u16,
    ver_minor: u16,
    layout_abi: u32,
    eff_align: u32,
    shard_count: u32,
    tensor_count: u32,
    total_bytes: u64,
    hi6_lut64: usize = 0,
    hi6_unif: usize = 0,
    nvfp4_moe: usize = 0,
    hsq4_g16_moe: usize = 0,
    mxfp8_ple: usize = 0,
    native_bf16: usize = 0,
    optional_mtp: usize = 0,
    optional_visual: usize = 0,
    single_v100_fits: bool = false,
};

pub fn singleV100Fits(total_bytes: u64) bool {
    return total_bytes <= v100_32gib_bytes - v100_32gib_min_kv_headroom;
}

/// Verifies that a companion drafter's drafter_target_sha256 binds to the target's weights_sha256.
pub fn verifyDrafterPairing(target_hdr: sioq_reader.HeaderInfo, drafter_hdr: sioq_reader.HeaderInfo) bool {
    const zero: [32]u8 = @splat(0);
    if (std.mem.eql(u8, &target_hdr.weights_sha256, &zero)) return false;
    if (std.mem.eql(u8, &drafter_hdr.drafter_target_sha256, &zero)) return false;
    return std.mem.eql(u8, &target_hdr.weights_sha256, &drafter_hdr.drafter_target_sha256);
}

/// Fail-closed manifest admission over an already-opened sioq_reader.Store (zero extra mmap).
pub fn admitStore(store: *const sioq_reader.Store, target: Target, p: *cfg.Problem) !ManifestStats {
    const h = store.header_info;
    if (h.ver_major != 9 or h.ver_minor < 8) return p.reject("SIOQ v0.9.8+ required for GPU Qwen4");
    if (h.layout_abi != target.expectedAbi()) return p.reject("SIOQ layout_abi mismatch for GPU target");
    if (h.eff_align != 4096 and h.eff_align != 16384) return p.reject("SIOQ payload alignment must be 4 KiB or 16 KiB");

    var stats: ManifestStats = .{
        .target = target,
        .ver_major = h.ver_major,
        .ver_minor = h.ver_minor,
        .layout_abi = h.layout_abi,
        .eff_align = h.eff_align,
        .shard_count = h.shard_count,
        .tensor_count = h.tensor_count,
        .total_bytes = 0,
    };

    var gpu_bytes: u64 = 0;
    for (0..h.tensor_count) |i| {
        const d = parseDesc(store.descAt(i)) catch return p.reject("SIOQ tensor descriptor");
        if (d.shard_idx >= h.shard_count) return p.reject(d.name);
        const shard = store.shardSlice(d.shard_idx) catch return p.reject(d.name);
        validateDescBounds(d, shard.len) catch return p.reject(d.name);

        if (std.mem.startsWith(u8, d.name, "model.visual.")) {
            stats.optional_visual += 1;
            continue;
        }
        if (std.mem.startsWith(u8, d.name, "mtp.")) {
            stats.optional_mtp += 1;
            continue;
        }
        if (!isTierSupported(target, h.ver_major, h.ver_minor, d)) return p.reject(d.name);

        if (d.tier != @backingInt(sioq_fmt.Tier.aux_blob) and !d.isPleTable()) {
            const tb = std.math.add(u64, d.data_bytes, std.math.add(u64, d.scale_bytes, d.aux_bytes) catch return p.reject(d.name)) catch return p.reject(d.name);
            gpu_bytes = std.math.add(u64, gpu_bytes, tb) catch return p.reject(d.name);
        }

        if (d.isHi6Lut64()) {
            stats.hi6_lut64 += 1;
        } else if (d.isHi6Unif()) {
            stats.hi6_unif += 1;
        } else if (d.isNvfp4() and d.isMoeBank()) {
            stats.nvfp4_moe += 1;
        } else if (d.isHsq4G16() and d.isMoeBank()) {
            stats.hsq4_g16_moe += 1;
        } else if (d.isMxfp8() and d.isPleTable()) {
            stats.mxfp8_ple += 1;
        } else if (d.isNative()) {
            stats.native_bf16 += 1;
        }
    }

    stats.total_bytes = gpu_bytes;
    stats.single_v100_fits = singleV100Fits(gpu_bytes);
    return stats;
}

/// Canonical stem normalization shared with metal_sioq_hi.zig.
pub fn stripWeightSuffix(name: []const u8) []const u8 {
    return if (std.mem.endsWith(u8, name, ".weight")) name[0 .. name.len - ".weight".len] else name;
}

pub fn stripModelPrefix(name: []const u8) []const u8 {
    if (std.mem.startsWith(u8, name, "model.language_model.")) return name["model.language_model.".len..];
    if (std.mem.startsWith(u8, name, "language_model.model.")) return name["language_model.model.".len..];
    if (std.mem.startsWith(u8, name, "language_model.")) return name["language_model.".len..];
    if (std.mem.startsWith(u8, name, "model.")) return name["model.".len..];
    return name;
}

pub fn canonStem(name: []const u8) []const u8 {
    return stripModelPrefix(stripWeightSuffix(name));
}

/// Descriptor-only index for dense quantized matrices and MoE banks over sioq_reader.Store.
pub const Index = struct {
    a: std.mem.Allocator,
    by_stem: std.StringHashMapUnmanaged(Desc) = .empty,
    moe_by_stem: std.StringHashMapUnmanaged(Desc) = .empty,
    ple_by_name: std.StringHashMapUnmanaged(Desc) = .empty,
    target: Target,
    file_bytes: u64,
    shard_count: u32,

    pub fn build(a: std.mem.Allocator, store: *const sioq_reader.Store, target: Target, p: *cfg.Problem) !Index {
        _ = try admitStore(store, target, p);
        var idx: Index = .{ .a = a, .target = target, .file_bytes = store.total_bytes, .shard_count = store.shard_count };
        errdefer idx.deinit();

        for (0..store.header_info.tensor_count) |i| {
            const d = try parseDesc(store.descAt(i));
            if (std.mem.startsWith(u8, d.name, "model.visual.") or std.mem.startsWith(u8, d.name, "mtp.")) continue;
            if (d.tier == @backingInt(sioq_fmt.Tier.aux_blob) or d.isNative()) continue;
            if (d.isMoeBank()) {
                try idx.moe_by_stem.put(a, canonStem(d.name), d);
            } else if (d.isPleTable()) {
                try idx.ple_by_name.put(a, d.name, d);
            } else {
                try idx.by_stem.put(a, canonStem(d.name), d);
            }
        }
        return idx;
    }

    pub fn lookupDense(self: *const Index, name: []const u8, rows: usize, cols: usize) ?Desc {
        const d = self.by_stem.get(canonStem(name)) orelse return null;
        return if (@as(usize, d.rows) == rows and @as(usize, d.cols) == cols) d else null;
    }

    pub fn lookupMoe(self: *const Index, name: []const u8) ?Desc {
        return self.moe_by_stem.get(canonStem(name));
    }

    pub fn deinit(self: *Index) void {
        self.ple_by_name.deinit(self.a);
        self.moe_by_stem.deinit(self.a);
        self.by_stem.deinit(self.a);
        self.* = undefined;
    }
};

fn writeTestDesc(raw: []u8, name: []const u8, shard_idx: u32, tier: u32, rot: u32, scale_mode: u32, rows: u32, cols: u32, num_experts: u32, data_off: u64, data_bytes: u64, scale_off: u64, scale_bytes: u64, tflags: u8) void {
    @memset(raw[0..256], 0);
    @memcpy(raw[0..name.len], name);
    std.mem.writeInt(u32, raw[128..132], shard_idx, .little);
    std.mem.writeInt(u32, raw[132..136], tier, .little);
    std.mem.writeInt(u32, raw[140..144], rot, .little);
    std.mem.writeInt(u32, raw[144..148], scale_mode, .little);
    std.mem.writeInt(u32, raw[156..160], rows, .little);
    std.mem.writeInt(u32, raw[160..164], cols, .little);
    std.mem.writeInt(u32, raw[164..168], num_experts, .little);
    std.mem.writeInt(u64, raw[172..180], data_off, .little);
    std.mem.writeInt(u64, raw[180..188], data_bytes, .little);
    std.mem.writeInt(u64, raw[188..196], scale_off, .little);
    std.mem.writeInt(u64, raw[196..204], scale_bytes, .little);
    raw[240] = tflags;
}

fn writeTestContainer(a: std.mem.Allocator, io: std.Io, dir: []const u8, layout_abi: u32, ver_minor: u16, descs: []const [256]u8, shard_count: u32, payload_size: usize) !void {
    const al: usize = 4096;
    const table_off: usize = 256;
    const payload_off: usize = (table_off + descs.len * 256 + al - 1) & ~(al - 1);
    const img0 = try a.alloc(u8, payload_off + payload_size);
    defer a.free(img0);
    @memset(img0, 0);
    for (descs, 0..) |d, i| @memcpy(img0[table_off + i * 256 ..][0..256], &d);

    var hdr: [256]u8 = @splat(0);
    std.mem.writeInt(u64, hdr[0..8], sioq_fmt.MAGIC_V9, .little);
    std.mem.writeInt(u16, hdr[8..10], 9, .little);
    std.mem.writeInt(u16, hdr[10..12], ver_minor, .little);
    std.mem.writeInt(u32, hdr[12..16], 256, .little);
    std.mem.writeInt(u32, hdr[24..28], shard_count, .little);
    std.mem.writeInt(u32, hdr[28..32], @intCast(descs.len), .little);
    std.mem.writeInt(u64, hdr[40..48], table_off, .little);
    std.mem.writeInt(u64, hdr[48..56], payload_off, .little);
    std.mem.writeInt(u64, hdr[56..64], payload_size, .little);
    std.mem.writeInt(u32, hdr[168..172], layout_abi, .little);
    std.mem.writeInt(u32, hdr[172..176], al, .little);
    if (layout_abi == 6) {
        std.mem.writeInt(u16, hdr[176..178], 8, .little);
        std.mem.writeInt(u16, hdr[178..180], 8, .little);
        std.mem.writeInt(u16, hdr[180..182], 4, .little);
    }
    std.mem.writeInt(u32, hdr[68..72], std.hash.crc.@"CRC-32/ISCSI".hash(&hdr), .little);
    @memcpy(img0[0..256], &hdr);

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const f0 = try std.Io.Dir.cwd().createFile(io, try sioq_reader.shardPath(&pbuf, dir, 0), .{});
    defer f0.close(io);
    try f0.writePositionalAll(io, img0, 0);

    for (1..shard_count) |si| {
        const img = try a.alloc(u8, al + payload_size);
        defer a.free(img);
        @memset(img, 0);
        @memset(&hdr, 0);
        std.mem.writeInt(u64, hdr[0..8], sioq_fmt.MAGIC_V9, .little);
        std.mem.writeInt(u16, hdr[8..10], 9, .little);
        std.mem.writeInt(u16, hdr[10..12], ver_minor, .little);
        std.mem.writeInt(u32, hdr[12..16], 256, .little);
        std.mem.writeInt(u32, hdr[20..24], @intCast(si), .little);
        std.mem.writeInt(u32, hdr[24..28], shard_count, .little);
        std.mem.writeInt(u64, hdr[40..48], 256, .little);
        std.mem.writeInt(u64, hdr[48..56], al, .little);
        std.mem.writeInt(u64, hdr[56..64], payload_size, .little);
        std.mem.writeInt(u32, hdr[168..172], layout_abi, .little);
        std.mem.writeInt(u32, hdr[172..176], al, .little);
        std.mem.writeInt(u32, hdr[68..72], std.hash.crc.@"CRC-32/ISCSI".hash(&hdr), .little);
        @memcpy(img[0..256], &hdr);
        const fs = try std.Io.Dir.cwd().createFile(io, try sioq_reader.shardPath(&pbuf, dir, @intCast(si)), .{});
        defer fs.close(io);
        try fs.writePositionalAll(io, img, 0);
    }
}

test "sioq_gpu admits sm12x (4.9bpw), gfx115x (4.6bpw + MXFP8 PLE), and sm70 (4.6bpw 1x V100) and fails closed on mismatch" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var p: cfg.Problem = .{};
    var c: cfg.Config = undefined;
    c.ple_count = 0;

    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var dbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = dbuf[0..try tmp.dir.realPath(io, &dbuf)];
        var descs: [4][256]u8 = undefined;
        writeTestDesc(&descs[0], "model.language_model.layers.3.self_attn.q_proj.weight", 0, 23, 1, 22, 128, 128, 1, 4096, 256, 4352, 64, 0);
        writeTestDesc(&descs[1], "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", 0, 23, 1, 12, 128, 128, 1, 4416, 256, 4672, 64, 0);
        writeTestDesc(&descs[2], "model.language_model.layers.0.mlp.experts.gate_up_proj", 1, 5, 0, 9, 256, 128, 2, 4096, 512, 4608, 64, 0);
        writeTestDesc(&descs[3], "model.embed_tokens.weight", 0, 0, 0, 0, 8, 16, 1, 4736, 256, 0, 0, 0);
        try writeTestContainer(a, io, dir, 3, 8, &descs, 2, 4096);

        var hdr: @import("core").safetensors.Header = .empty;
        defer hdr.deinit(a);
        var store = try sioq_reader.Store.open(a, io, dir, &c, null, &hdr, &p);
        defer store.close();

        var idx = try Index.build(a, &store, .sm12x, &p);
        defer idx.deinit();
        try std.testing.expect(idx.lookupDense("layers.3.self_attn.q_proj", 128, 128).?.isHi6Lut64());
        try std.testing.expect(idx.lookupMoe("model.language_model.layers.0.mlp.experts.gate_up_proj").?.isNvfp4());
        try std.testing.expectError(error.UnsupportedQwen4, admitStore(&store, .sm70, &p));
        try std.testing.expect(!isTierSupported(.sm12x, 9, 7, idx.lookupDense("layers.3.self_attn.q_proj", 128, 128).?));
    }
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var dbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = dbuf[0..try tmp.dir.realPath(io, &dbuf)];
        var descs: [5][256]u8 = undefined;
        writeTestDesc(&descs[0], "lm_head.weight", 0, 23, 1, 22, 128, 128, 1, 4096, 256, 4352, 64, 0);
        writeTestDesc(&descs[1], "model.language_model.layers.0.mlp.experts.gate_up_proj", 1, 18, 1, 8, 256, 128, 2, 4096, 512, 4608, 64, sioq_fmt.TensorFlags.SHARED_MOE_SEED);
        writeTestDesc(&descs[2], "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", 1, 3, 0, 2, 64, 128, 1, 4672, 256, 4928, 64, 0);
        writeTestDesc(&descs[3], "mtp.layers.0.self_attn.q_proj.weight", 0, 23, 1, 22, 128, 128, 1, 4416, 256, 4672, 64, 0);
        writeTestDesc(&descs[4], "model.language_model.layers.0.linear_attn.out_proj.weight", 0, 23, 1, 12, 128, 128, 1, 4736, 256, 4992, 64, 0);
        try writeTestContainer(a, io, dir, 4, 8, &descs, 2, 4096);

        var c_ple: cfg.Config = undefined;
        c_ple.ple_count = 1;
        var hdr: @import("core").safetensors.Header = .empty;
        defer hdr.deinit(a);
        var store = try sioq_reader.Store.open(a, io, dir, &c_ple, null, &hdr, &p);
        defer store.close();

        const stats = try admitStore(&store, .gfx115x, &p);
        try std.testing.expectEqual(@as(usize, 1), stats.hi6_lut64);
        try std.testing.expectEqual(@as(usize, 1), stats.hi6_unif);
        try std.testing.expectEqual(@as(usize, 1), stats.hsq4_g16_moe);
        try std.testing.expectEqual(@as(usize, 1), stats.mxfp8_ple);
        try std.testing.expectEqual(@as(usize, 1), stats.optional_mtp);
    }
    {
        try std.testing.expect(singleV100Fits(20_451_429_888));
        try std.testing.expect(!singleV100Fits(31 * 1024 * 1024 * 1024));
        const h_tgt: sioq_reader.HeaderInfo = .{
            .ver_major = 9,
            .ver_minor = 8,
            .shard_index = 0,
            .shard_count = 2,
            .tensor_count = 1,
            .table_off = 256,
            .payload_off = 4096,
            .payload_bytes = 0,
            .weights_sha256 = @splat(0x42),
            .layout_abi = 6,
            .eff_align = 4096,
            .tile_m = 8,
            .tile_n = 8,
            .tile_k = 4,
            .file_size = 4096,
        };
        var h_dft = h_tgt;
        try std.testing.expect(!verifyDrafterPairing(h_tgt, h_dft));
        h_dft.drafter_target_sha256 = @splat(0x42);
        try std.testing.expect(verifyDrafterPairing(h_tgt, h_dft));
    }
}
