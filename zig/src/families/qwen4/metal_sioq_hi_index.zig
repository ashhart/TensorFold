//! Header validation, descriptor index, and layout helpers for Qwen4 Metal SiOQ HI/HSQ4/slab dense linears.
const std = @import("std");
const cfg = @import("config.zig");
const sioq_fmt = @import("core").sioq_v098_types;

pub const filename = "dense_sioq_hi.sioq";
pub const unified_shard0_filename = "model-00000.sioq";

pub const header_size: usize = 256;
pub const desc_size: usize = 256;
pub const slab_desc_size: usize = 16;
pub const magic_bytes = "SIOQ0001";
pub const max_shards: u32 = @intCast(sioq_fmt.MAX_SHARDS);

pub const tier_hi8: u32 = @backingInt(sioq_fmt.Tier.hi8);
pub const tier_hsq4: u32 = @backingInt(sioq_fmt.Tier.hsq4);
pub const tier_slab_trellis_i8: u32 = @backingInt(sioq_fmt.Tier.slab_trellis_i8);
pub const tier_hi6: u32 = @backingInt(sioq_fmt.Tier.hi6);
pub const tier_hi4: u32 = @backingInt(sioq_fmt.Tier.hi4);

pub const rot_none: u32 = 0;
pub const rot_h128: u32 = 1;
pub const rot_hwide: u32 = 2;

pub const scale_tile128_fp16: u32 = @backingInt(sioq_fmt.ScaleMode.tile128_fp16);
pub const scale_hsq4_row_u4_g16: u32 = @backingInt(sioq_fmt.ScaleMode.hsq4_row_u4_g16);
pub const scale_hi_row_f16: u32 = @backingInt(sioq_fmt.ScaleMode.hi_row_f16);
pub const scale_hi_g128_f16: u32 = @backingInt(sioq_fmt.ScaleMode.hi_g128_f16);
pub const scale_hi4_g128_u4: u32 = @backingInt(sioq_fmt.ScaleMode.hi4_g128_u4);
pub const scale_hsq4_row_u2_g8: u32 = @backingInt(sioq_fmt.ScaleMode.hsq4_row_u2_g8);
pub const scale_hi4_row_u4: u32 = @backingInt(sioq_fmt.ScaleMode.hi4_row_u4);
pub const scale_trellis_g128_f16: u32 = @backingInt(sioq_fmt.ScaleMode.trellis_g128_f16);
pub const scale_trellis_row_u4_g128: u32 = @backingInt(sioq_fmt.ScaleMode.trellis_row_u4_g128);
pub const scale_hi6_lut64_g128: u32 = @backingInt(sioq_fmt.ScaleMode.hi6_lut64_g128);

pub const codebook_cpt_i8: u32 = @backingInt(sioq_fmt.Codebook.cpt_i8);
pub const codebook_cpt_fp8: u32 = @backingInt(sioq_fmt.Codebook.cpt_fp8);
pub const codebook_pop25: u32 = @backingInt(sioq_fmt.Codebook.pop25);
pub const tflag_row_contig_ring: u8 = sioq_fmt.TensorFlags.ROW_CONTIG_RING;

pub const Entry = struct {
    data_off: usize,
    scale_off: usize,
    rows: u32,
    cols: u32,
    tier: u32,
    scale_mode: u32,
    rotation: u32,
    rot_seed_right: u64,
    rot_seed_left: u64 = 0,
    sign_off: usize = 0,
    sign_l_off: usize = 0,
    shard_idx: u32 = 0,
    aux_off: usize = 0,
    aux_bytes: usize = 0,
    state_bits: u16 = 0,
    tensor_flags: u8 = 0,
    act_mode: u32 = 0,
};

pub const RotArgs = extern struct { rows: u32, cols: u32, rot_width: u32, has_signs: u32 };
pub const LinearArgs = extern struct { rows: u32, n: u32, k: u32, tier: u32, scale_mode: u32, ldy: u32 = 0, col_off: u32 = 0, pad2: u32 = 0 };
pub const V098GemmArgs = extern struct { M: u32, N: u32, K: u32, pad: u32 = 0 };
pub const V098SlabDecodeArgs = extern struct { M: u32, N: u32, K: u32, state_bits: u32, scale_mode: u32, act_mode: u32, flags: u32, pad: u32 = 0 };
pub const V098QuantArgs = extern struct { M: u32, K: u32, rot_width: u32, flags: u32 };
pub const V098CastArgs = extern struct { M: u32, N: u32, ldy: u32, col_off: u32, row_off: u32, pad0: u32 = 0 };

pub fn readU16(b: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, b[off..][0..2], .little);
}
pub fn readU32(b: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, b[off..][0..4], .little);
}
pub fn readU64(b: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, b[off..][0..8], .little);
}

pub fn descName(desc: []const u8) []const u8 {
    const raw = desc[0..128];
    return raw[0 .. std.mem.indexOfScalar(u8, raw, 0) orelse 128];
}

fn stripWeightSuffix(name: []const u8) []const u8 {
    return if (std.mem.endsWith(u8, name, ".weight")) name[0 .. name.len - 7] else name;
}

fn stripModelPrefix(name: []const u8) []const u8 {
    if (std.mem.startsWith(u8, name, "model.language_model.")) return name["model.language_model.".len..];
    if (std.mem.startsWith(u8, name, "model.")) return name["model.".len..];
    return name;
}

pub fn rotWideWidth(cols: u32) u32 {
    var w: u32 = 4096;
    while (w > 128 and (w > cols or (cols % w) != 0)) : (w >>= 1) {}
    return w;
}

/// Exact match to sioq_gen_signs: 1 SplitMix64 word per 64 signs, bit 1 -> +1.0f, bit 0 -> -1.0f.
pub fn fillSplitMixSignsF32(seed: u64, out: []f32) void {
    var st: u64 = seed;
    var bits: u64 = 0;
    for (out, 0..) |*dst, i| {
        if ((i & 63) == 0) {
            st +%= 0x9E3779B97F4A7C15;
            var x: u64 = st;
            x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
            x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
            bits = x ^ (x >> 31);
        }
        dst.* = if (((bits >> @as(u6, @intCast(i & 63))) & 1) != 0) 1.0 else -1.0;
    }
}

pub fn headerCrc32c(hdr: []const u8) u32 {
    var copy: [header_size]u8 = undefined;
    @memcpy(&copy, hdr[0..header_size]);
    @memset(copy[68..72], 0);
    return std.hash.crc.@"CRC-32/ISCSI".hash(&copy);
}

fn isValidSlabRate(rate_q4: u16) bool {
    return switch (rate_q4) {
        8, 9, 10, 11, 12, 13, 14, 16 => true,
        else => false,
    };
}

fn isValidSlabCodebook(cb: u16) bool {
    return cb == codebook_cpt_i8 or cb == codebook_cpt_fp8 or cb == codebook_pop25;
}

pub fn isSupportedHiDesc(ver_major: u16, ver_minor: u16, tier: u32, scale_mode: u32, rotation: u32, cols: u32) bool {
    if (cols == 0 or (cols & 127) != 0) return false;
    if (rotation != rot_none and rotation != rot_h128 and rotation != rot_hwide) return false;
    return switch (tier) {
        tier_hi8 => scale_mode == scale_hi_row_f16 or scale_mode == scale_hi_g128_f16,
        tier_hi6 => scale_mode == scale_hi_row_f16 or
            scale_mode == scale_hi_g128_f16 or
            (scale_mode == scale_hi6_lut64_g128 and ver_major >= 9 and ver_minor >= 8),
        tier_hi4 => scale_mode == scale_hi4_row_u4 or scale_mode == scale_hi4_g128_u4,
        tier_hsq4 => scale_mode == scale_hsq4_row_u2_g8 or scale_mode == scale_hsq4_row_u4_g16,
        tier_slab_trellis_i8 => ver_major >= 9 and ver_minor >= 7 and
            (scale_mode == scale_tile128_fp16 or scale_mode == scale_trellis_g128_f16 or scale_mode == scale_trellis_row_u4_g128),
        else => false,
    };
}

pub fn fp16BufFinite(buf: []const u8) bool {
    if ((buf.len & 1) != 0) return false;
    var i: usize = 0;
    while (i < buf.len) : (i += 2) {
        const h: u16 = @as(u16, buf[i]) | (@as(u16, buf[i + 1]) << 8);
        if ((h & 0x7C00) == 0x7C00) return false;
    }
    return true;
}

pub fn validateSlabTrellisDesc(raw: []const u8, rows: u32, cols: u32, scale_mode: u32, state_bits: u16, data_bytes: u64, scale_off: u64, scale_bytes: u64, aux_off: u64, aux_bytes: u64) bool {
    if (rows == 0 or cols == 0 or (rows & 127) != 0 or (cols & 127) != 0) return false;
    if (state_bits != 12 and state_bits != 16) return false;
    const nb: u64 = @as(u64, cols >> 7);
    const num_slabs: u64 = @as(u64, rows >> 7);
    const need_aux: u64 = std.math.mul(u64, num_slabs, slab_desc_size) catch return false;
    if (aux_bytes != need_aux or (aux_off & 15) != 0) return false;
    if (aux_off + aux_bytes > raw.len or scale_off + scale_bytes > raw.len) return false;
    const need_scale: u64 = switch (scale_mode) {
        scale_tile128_fp16 => std.math.mul(u64, std.math.mul(u64, num_slabs, nb) catch return false, 2) catch return false,
        scale_trellis_g128_f16 => std.math.mul(u64, std.math.mul(u64, @as(u64, rows), nb) catch return false, 2) catch return false,
        scale_trellis_row_u4_g128 => std.math.add(
            u64,
            std.math.mul(u64, @as(u64, rows), 2) catch return false,
            std.math.mul(u64, @as(u64, rows), (nb + 1) >> 1) catch return false,
        ) catch return false,
        else => return false,
    };
    if (scale_bytes != need_scale) return false;
    const sc_slice = raw[@intCast(scale_off)..@intCast(scale_off + scale_bytes)];
    const fin_len: usize = if (scale_mode == scale_trellis_row_u4_g128) @intCast(@as(u64, rows) * 2) else sc_slice.len;
    if (!fp16BufFinite(sc_slice[0..fin_len])) return false;

    const aux_slice = raw[@intCast(aux_off)..@intCast(aux_off + aux_bytes)];
    var s: u64 = 0;
    while (s < num_slabs) : (s += 1) {
        const base: usize = @intCast(s * slab_desc_size);
        const rate_q4 = readU16(aux_slice, base + 0);
        const cb = readU16(aux_slice, base + 2);
        const s_data_bytes = readU32(aux_slice, base + 4);
        const s_rel_off = readU64(aux_slice, base + 8);
        if (!isValidSlabRate(rate_q4) or !isValidSlabCodebook(cb) or (s_rel_off & 127) != 0) return false;
        const expect_bytes = std.math.mul(u64, 4 * nb, @as(u64, rate_q4) * 128) catch return false;
        if (@as(u64, s_data_bytes) != expect_bytes) return false;
        if ((std.math.add(u64, s_rel_off, s_data_bytes) catch return false) > data_bytes) return false;
    }
    return true;
}

pub fn shardPath(buf: []u8, dir: []const u8, shard_idx: u32) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}/model-{d:0>5}.sioq", .{ dir, shard_idx });
}

fn readAndValidateHeader(io: std.Io, path: []const u8, expected_shard_idx: u32) !struct {
    ver_major: u16,
    ver_minor: u16,
    shard_count: u32,
    tensor_count: u32,
    table_off: u64,
    file_size: u64,
} {
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const st = try f.stat(io);
    var hdr: [header_size]u8 = undefined;
    if ((try f.readPositionalAll(io, &hdr, 0)) != header_size) return error.InvalidSioqHeader;
    if (!std.mem.eql(u8, hdr[0..8], magic_bytes)) return error.InvalidSioqHeader;
    const ver_major = readU16(&hdr, 8);
    const ver_minor = readU16(&hdr, 10);
    const shard_count = readU32(&hdr, 24);
    if (ver_major < 8 or ver_major > 9 or (ver_major == 9 and ver_minor > 8) or readU32(&hdr, 12) != header_size) return error.InvalidSioqHeader;
    if (shard_count == 0 or shard_count > max_shards or readU32(&hdr, 20) != expected_shard_idx) return error.InvalidSioqHeader;
    if (headerCrc32c(&hdr) != readU32(&hdr, 68)) return error.InvalidSioqHeader;
    return .{
        .ver_major = ver_major,
        .ver_minor = ver_minor,
        .shard_count = shard_count,
        .tensor_count = readU32(&hdr, 28),
        .table_off = readU64(&hdr, 40),
        .file_size = st.size,
    };
}

pub fn hasUnifiedContainer(_: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = shardPath(&path_buf, dir, 0) catch return false;
    _ = readAndValidateHeader(io, path, 0) catch return false;
    return true;
}

pub fn discoverContainer(_: std.mem.Allocator, io: std.Io, dir: []const u8) ?struct { is_unified: bool, shard_count: u32 } {
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (shardPath(&path_buf, dir, 0)) |p0| {
        if (readAndValidateHeader(io, p0, 0)) |h| return .{ .is_unified = true, .shard_count = h.shard_count } else |_| {}
    } else |_| {}
    if (std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ dir, filename })) |ps| {
        const f = std.Io.Dir.cwd().openFile(io, ps, .{}) catch return null;
        f.close(io);
        return .{ .is_unified = false, .shard_count = 1 };
    } else |_| return null;
}

pub fn hasContainer(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    return discoverContainer(a, io, dir) != null;
}

pub fn isMoeBankName(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".mlp.experts.") != null;
}

pub const Index = struct {
    const Info = struct { id: u32, rows: u32, cols: u32 };
    a: std.mem.Allocator,
    table: []u8,
    by_stem: std.StringHashMapUnmanaged(Info) = .empty,
    file_bytes: u64 = 0,
    is_unified: bool = false,
    shard_count: u32 = 1,
    want_hi_lm: bool = false,

    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, p: *cfg.Problem) !Index {
        const disc = discoverContainer(a, io, dir) orelse return p.reject(filename);
        const want_hi_lm = try @import("sys").environment.read(bool, "TF_QWEN4_SIOQ_HI_LM_HEAD", false);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path0 = if (disc.is_unified) try shardPath(&path_buf, dir, 0) else try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ dir, filename });
        const h0 = readAndValidateHeader(io, path0, 0) catch return p.reject(if (disc.is_unified) unified_shard0_filename else filename);

        var total_bytes: u64 = h0.file_size;
        if (disc.is_unified) {
            var si: u32 = 1;
            while (si < h0.shard_count) : (si += 1) {
                var sp_buf: [std.fs.max_path_bytes]u8 = undefined;
                const sp = shardPath(&sp_buf, dir, si) catch return p.reject(unified_shard0_filename);
                const hs = readAndValidateHeader(io, sp, si) catch return p.reject(unified_shard0_filename);
                if (hs.shard_count != h0.shard_count) return p.reject(unified_shard0_filename);
                total_bytes = std.math.add(u64, total_bytes, hs.file_size) catch return p.reject(unified_shard0_filename);
            }
        }

        const f = try std.Io.Dir.cwd().openFile(io, path0, .{});
        defer f.close(io);
        const table_bytes = try std.math.mul(usize, h0.tensor_count, desc_size);
        const table = try a.alloc(u8, table_bytes);
        errdefer a.free(table);
        if ((try f.readPositionalAll(io, table, h0.table_off)) != table_bytes) return p.reject(if (disc.is_unified) unified_shard0_filename else filename);

        var by_stem: std.StringHashMapUnmanaged(Info) = .empty;
        errdefer by_stem.deinit(a);
        var entry_idx: u32 = 0;
        for (0..h0.tensor_count) |i| {
            const desc = table[i * desc_size ..][0..desc_size];
            const name = descName(desc);
            if (disc.is_unified and (isMoeBankName(name) or std.mem.startsWith(u8, name, "mtp."))) continue;
            if (readU32(desc, 128) >= h0.shard_count) return p.reject(name);
            if (!isSupportedHiDesc(h0.ver_major, h0.ver_minor, readU32(desc, 132), readU32(desc, 144), readU32(desc, 140), readU32(desc, 160))) continue;
            entry_idx += 1;
            try by_stem.put(a, stripModelPrefix(stripWeightSuffix(name)), .{ .id = entry_idx, .rows = readU32(desc, 156), .cols = readU32(desc, 160) });
        }
        return .{ .a = a, .table = table, .by_stem = by_stem, .file_bytes = total_bytes, .is_unified = disc.is_unified, .shard_count = h0.shard_count, .want_hi_lm = want_hi_lm };
    }

    pub fn lookup(self: *const Index, name: []const u8, rows: usize, cols: usize) ?u32 {
        const stem = stripModelPrefix(stripWeightSuffix(name));
        if (!self.is_unified and std.mem.eql(u8, stem, "lm_head") and !self.want_hi_lm) return null;
        const info = self.by_stem.get(stem) orelse return null;
        return if (@as(usize, info.rows) == rows and @as(usize, info.cols) == cols) info.id else null;
    }

    pub fn deinit(self: *Index) void {
        self.by_stem.deinit(self.a);
        self.a.free(self.table);
    }
};

/// Tag matching Matrix entries with 1-based sioq_hi_id from the descriptor table.
pub fn tagMatrices(a: std.mem.Allocator, io: std.Io, dir: []const u8, matrices: anytype, p: *cfg.Problem) !usize {
    var idx = Index.open(a, io, dir, p) catch return 0;
    defer idx.deinit();
    var matched: usize = 0;
    var it = matrices.iterator();
    while (it.next()) |kv| {
        const stem = stripModelPrefix(stripWeightSuffix(kv.key_ptr.*));
        if (idx.by_stem.get(stem)) |info| {
            const m = kv.value_ptr;
            if (@as(u32, @intCast(m.params.n)) == info.rows and @as(u32, @intCast(m.params.k)) == info.cols) {
                m.sioq_hi_id = info.id;
                matched += 1;
            }
        }
    }
    return matched;
}
