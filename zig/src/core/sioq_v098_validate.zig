//! Fail-closed validators for SiOQ v0.9.8 headers, descriptors, tiers, scales, and LUTs.

const std = @import("std");
const t = @import("sioq_v098_types.zig");
const ts = @import("sioq_v098_tier_sizes.zig");

const LoaderError = t.LoaderError;
const Tier = t.Tier;
const ActMode = t.ActMode;
const ScaleMode = t.ScaleMode;
const Codebook = t.Codebook;
const ScaleDtype = t.ScaleDtype;
const PleEncoding = t.PleEncoding;
const PleTableHeader = t.PleTableHeader;
const KvMeanDtype = t.KvMeanDtype;
const KvMeanFlags = t.KvMeanFlags;
const KvChannelMeanHeader = t.KvChannelMeanHeader;
const KvProfile = t.KvProfile;
const SlabDesc = t.SlabDesc;
const ExpertTierEntry = t.ExpertTierEntry;
const FileHeader = t.FileHeader;
const TensorDesc = t.TensorDesc;

const mulU64 = ts.mulU64;
const addU64 = ts.addU64;

pub fn scaleBufferIsFinite(dtype: ScaleDtype, buf: []const u8) bool {
    if (buf.len == 0) return false;
    switch (dtype) {
        .raw => return true,
        .fp16 => {
            if ((buf.len & 1) != 0) return false;
            var i: usize = 0;
            while (i < buf.len) : (i += 2) {
                const h: u16 = @as(u16, buf[i]) | (@as(u16, buf[i + 1]) << 8);
                if ((h & 0x7C00) == 0x7C00) return false;
            }
            return true;
        },
        .bf16 => {
            if ((buf.len & 1) != 0) return false;
            var i: usize = 0;
            while (i < buf.len) : (i += 2) {
                const b: u16 = @as(u16, buf[i]) | (@as(u16, buf[i + 1]) << 8);
                if ((b & 0x7F80) == 0x7F80) return false;
            }
            return true;
        },
        .fp32 => {
            if ((buf.len & 3) != 0) return false;
            var i: usize = 0;
            while (i < buf.len) : (i += 4) {
                const u = std.mem.readInt(u32, buf[i..][0..4], .little);
                if ((u & 0x7F800000) == 0x7F800000) return false;
            }
            return true;
        },
        .e4m3 => {
            for (buf) |x| {
                if ((x & 0x7F) == 0x7F) return false;
            }
            return true;
        },
        .ue8m0 => {
            for (buf) |x| {
                if (x == 0xFF) return false;
            }
            return true;
        },
    }
}

pub fn tierSupportedByVersion(tier: u32, max_version_major: u16) bool {
    return switch (tier) {
        0, 1, 2, 3, 4, 5, 6, 9, 12, 13, 14, 16, 17, 20, 21, 22 => true,
        23, 24, 25 => max_version_major > t.VERSION_MAJOR_V7,
        7, 8, 10, 11, 15, 18, 19 => max_version_major >= t.VERSION_MAJOR_V9,
        else => false,
    };
}

pub fn tierSupportedByVersionMinor(tier: u32, max_major: u16, max_minor: u16) bool {
    if (!tierSupportedByVersion(tier, max_major)) return false;
    if (tier == @backingInt(Tier.slab_trellis_i8) and max_major == t.VERSION_MAJOR_V9 and max_minor < 7) {
        return false;
    }
    return true;
}

pub const ring128GroupBytes = ts.ring128GroupBytes;

pub fn codebookIsTrellis(codebook: u32) bool {
    return codebook == @backingInt(Codebook.pop25) or
        codebook == @backingInt(Codebook.cpt_i8) or
        codebook == @backingInt(Codebook.cpt_fp8);
}

pub fn codebookIsValid(codebook: u32) bool {
    return codebook == @backingInt(Codebook.none) or codebookIsTrellis(codebook);
}

pub fn actModeIsValid(act_mode: u32) bool {
    return act_mode <= @backingInt(ActMode.i8_blk128);
}

pub fn rotationIsValid(rot: u32) bool {
    return rot <= 2;
}

pub fn scaleModeIsValid(scale_mode: u32) bool {
    return scale_mode <= @backingInt(ScaleMode.trellis_row_u4_g128) or
        scale_mode == @backingInt(ScaleMode.hi6_lut64_g128);
}

pub fn scaleModeSupportedByVersionMinor(scale_mode: u32, max_major: u16, max_minor: u16) bool {
    if (!scaleModeIsValid(scale_mode)) return false;
    if (scale_mode == @backingInt(ScaleMode.hi6_lut64_g128) and
        (max_major < t.VERSION_MAJOR_V9 or (max_major == t.VERSION_MAJOR_V9 and max_minor < 8)))
    {
        return false;
    }
    return true;
}

pub fn pleRowBytes(enc: PleEncoding, row_dim: u32) u32 {
    if (row_dim == 0) return 0;
    return switch (enc) {
        .bf16, .fp16 => if (row_dim > std.math.maxInt(u32) / 2) 0 else row_dim * 2,
        .nf4_row => if ((row_dim & 1) != 0) 0 else 2 + (row_dim >> 1),
        .i8_row => if (row_dim > std.math.maxInt(u32) - 2) 0 else 2 + row_dim,
    };
}

pub fn validatePleTable(blob: []const u8) LoaderError!PleTableHeader {
    if (blob.len < @sizeOf(PleTableHeader)) return error.BadMagic;
    var hdr: PleTableHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), blob[0..@sizeOf(PleTableHeader)]);
    if (hdr.magic != t.PLE_MAGIC or hdr.version != t.PLE_HEADER_VERSION or
        hdr.encoding > @backingInt(PleEncoding.i8_row))
    {
        return error.BadMagic;
    }
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (t.crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    const enc: PleEncoding = std.enums.fromInt(PleEncoding, @as(u8, @intCast(hdr.encoding))) orelse
        return error.BadMagic;
    const min_stride = pleRowBytes(enc, hdr.row_dim);
    if (min_stride == 0 or hdr.num_rows == 0 or hdr.row_stride_bytes < min_stride) return error.InvalidArg;
    if (hdr.data_offset < @sizeOf(PleTableHeader) or (hdr.data_offset & 63) != 0 or hdr.data_offset > blob.len) {
        return error.InvalidArg;
    }
    if (hdr.num_rows > (blob.len - hdr.data_offset) / hdr.row_stride_bytes) return error.InvalidArg;
    return hdr;
}

/// Fail-closed validator for optional KV_CHANNEL_MEAN auxiliary blobs ("SIQKVMN1").
pub fn validateKvChannelMean(blob: []const u8) LoaderError!KvChannelMeanHeader {
    if (blob.len < @sizeOf(KvChannelMeanHeader)) return error.BadMagic;
    var hdr: KvChannelMeanHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), blob[0..@sizeOf(KvChannelMeanHeader)]);
    if (hdr.magic != t.KV_MEAN_MAGIC or hdr.version != t.KV_MEAN_HEADER_VERSION) return error.BadMagic;
    if ((hdr.flags & ~KvMeanFlags.KNOWN_MASK) != 0 or (hdr.flags & KvMeanFlags.KNOWN_MASK) == 0) {
        return error.Unsupported;
    }
    if (hdr.num_layers == 0 or hdr.num_kv_heads == 0 or hdr.head_dim == 0) return error.InvalidArg;
    const stored_hcrc = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (t.crc32c(std.mem.asBytes(&hdr), 0) != stored_hcrc) return error.BadCrc;
    hdr.header_crc32 = stored_hcrc;
    const pbytes = try hdr.payloadBytes();
    if (hdr.data_offset < @sizeOf(KvChannelMeanHeader) or (hdr.data_offset & 63) != 0 or
        hdr.data_offset > blob.len or pbytes > blob.len - hdr.data_offset)
    {
        return error.InvalidArg;
    }
    const payload = blob[@intCast(hdr.data_offset)..@intCast(hdr.data_offset + pbytes)];
    if (t.crc32c(payload, 0) != hdr.payload_crc32) return error.BadCrc;
    const scale_dt: ScaleDtype = switch (hdr.dtype) {
        @backingInt(KvMeanDtype.fp16) => .fp16,
        @backingInt(KvMeanDtype.fp32) => .fp32,
        else => return error.Unsupported,
    };
    if (!scaleBufferIsFinite(scale_dt, payload)) return error.InvalidArg;
    return hdr;
}

pub fn validateSlabDescs(slabs: []const SlabDesc, rows: u32, cols: u32, data_bytes: u64) LoaderError!void {
    if (rows == 0 or cols == 0 or (rows & 127) != 0 or (cols & 127) != 0) return error.InvalidArg;
    const num_slabs: u32 = rows >> 7;
    if (slabs.len != num_slabs or num_slabs == 0) return error.InvalidArg;
    const nb: u64 = @as(u64, cols >> 7);
    var prev_end: u64 = 0;
    var monotonic = true;
    for (slabs, 0..) |sd, s| {
        if (sd.rate_q4 < 8 or sd.rate_q4 > 16) return error.Unsupported;
        const grp_b = ring128GroupBytes(sd.rate_q4);
        if (grp_b == 0 or !codebookIsTrellis(sd.codebook)) return error.Unsupported;
        const exp_bytes = try mulU64(try mulU64(4, nb), grp_b);
        if (exp_bytes > std.math.maxInt(u32) or @as(u64, sd.data_bytes) != exp_bytes) return error.InvalidArg;
        if ((sd.data_rel_off & 127) != 0 or sd.data_rel_off > data_bytes or
            @as(u64, sd.data_bytes) > data_bytes - sd.data_rel_off)
        {
            return error.InvalidArg;
        }
        if (s > 0 and sd.data_rel_off < prev_end) monotonic = false;
        prev_end = sd.data_rel_off + @as(u64, sd.data_bytes);
    }
    if (!monotonic) {
        for (slabs, 0..) |si, i| {
            const a0 = si.data_rel_off;
            const a1 = try addU64(a0, @as(u64, si.data_bytes));
            for (slabs[0..i]) |sj| {
                const b0 = sj.data_rel_off;
                const b1 = try addU64(b0, @as(u64, sj.data_bytes));
                if (a0 < b1 and b0 < a1) return error.InvalidArg;
            }
        }
    }
}

pub fn validateRange(offset: u64, bytes: u64, payload_lo: u64, payload_hi: u64, align_b: u32) LoaderError!void {
    if (bytes == 0) return;
    const end = try addU64(offset, bytes);
    if ((offset & (@as(u64, align_b) - 1)) != 0 or offset < payload_lo or end > payload_hi) {
        return error.InvalidArg;
    }
}

pub fn validateShardHeader(mem: []const u8, expected_idx: u32) LoaderError!FileHeader {
    if (mem.len < @sizeOf(FileHeader)) return error.BadMagic;
    var hdr: FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), mem[0..@sizeOf(FileHeader)]);
    const valid_magic =
        (hdr.magic == t.MAGIC_V5 and hdr.version_major == t.VERSION_MAJOR_V5) or
        (hdr.magic == t.MAGIC_V6 and (hdr.version_major == t.VERSION_MAJOR_V6 or
            hdr.version_major == t.VERSION_MAJOR_V7 or
            hdr.version_major == t.VERSION_MAJOR_V8 or
            hdr.version_major == t.VERSION_MAJOR_V9));
    if (!valid_magic or hdr.header_bytes != @sizeOf(FileHeader)) return error.BadMagic;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (t.crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    if ((hdr.flags & t.HdrFlags.HAS_KV_PROFILE) != 0) {
        var kvp: KvProfile = undefined;
        @memcpy(std.mem.asBytes(&kvp), hdr.reserved[0..16]);
        if (!kvp.isValid()) return error.BadCrc;
    }
    if (hdr.shard_index != expected_idx or hdr.shard_count == 0 or hdr.shard_count > t.MAX_SHARDS or
        !t.isValidLayoutAbi(hdr.layout_abi) or
        (((hdr.flags & t.HdrFlags.CANONICAL) != 0) != (hdr.layout_abi == @backingInt(t.LayoutAbi.canonical))))
    {
        return error.InvalidArg;
    }
    const eff_align = if (hdr.payload_align_bytes != 0)
        hdr.payload_align_bytes
    else
        t.abiDefaultAlign(hdr.layout_abi);
    if (eff_align != 64 and eff_align != 4096 and eff_align != 16384) return error.InvalidArg;
    const pay_end = try addU64(hdr.payload_offset, hdr.payload_bytes);
    if (hdr.payload_offset < @sizeOf(FileHeader) or
        (hdr.payload_offset & (@as(u64, eff_align) - 1)) != 0 or
        pay_end > mem.len)
    {
        return error.InvalidArg;
    }
    return hdr;
}

const hi4SuperBytes = ts.hi4SuperBytes;
const validateTierSizes = ts.validateTierSizes;

fn validateScalePayloads(d: TensorDesc, sc: []const u8, aux: []const u8) LoaderError!void {
    var ok = true;
    if (d.tier == @backingInt(Tier.fp6_e2m3) or d.tier == @backingInt(Tier.fp6_e3m2)) {
        ok = scaleBufferIsFinite(.ue8m0, sc);
    } else if ((d.tier == @backingInt(Tier.mxfp4) or d.tier == @backingInt(Tier.draft_mxfp4) or
        d.tier == @backingInt(Tier.fp8_e4m3)) and d.scale_bytes > 0)
    {
        if (d.scale_mode == @backingInt(ScaleMode.ue8m0_raw)) {
            ok = scaleBufferIsFinite(.ue8m0, sc);
        } else if (d.scale_mode == @backingInt(ScaleMode.tile128_fp16)) {
            ok = scaleBufferIsFinite(.fp16, sc);
        }
    } else if (d.tier == @backingInt(Tier.nvfp4)) {
        const hdr_bytes: usize = @intCast((if (d.num_experts > 1) @as(u64, d.num_experts) else 1) * 4);
        ok = scaleBufferIsFinite(.fp32, sc[0..hdr_bytes]) and scaleBufferIsFinite(.e4m3, sc[hdr_bytes..]);
    } else if (d.tier == @backingInt(Tier.hi6)) {
        if (d.scale_mode == @backingInt(ScaleMode.hi6_lut64_g128)) {
            for (sc[0..64]) |b| {
                if (b == 0x80) {
                    ok = false;
                    break;
                }
            }
            if (ok) ok = scaleBufferIsFinite(.fp16, sc[64..]);
        } else {
            ok = scaleBufferIsFinite(.fp16, sc);
        }
    } else if (d.tier == @backingInt(Tier.fp4_head) or d.tier == @backingInt(Tier.i8_head) or
        d.tier == @backingInt(Tier.prq_i8) or d.tier == @backingInt(Tier.prq_fp4))
    {
        ok = scaleBufferIsFinite(.fp16, sc);
    } else if (d.tier == @backingInt(Tier.hi8)) {
        if (d.scale_mode == @backingInt(ScaleMode.hi_row_f16) or d.scale_mode == @backingInt(ScaleMode.hi_g128_f16)) {
            ok = scaleBufferIsFinite(.fp16, sc);
        } else if (d.scale_mode == @backingInt(ScaleMode.g32_fp16_a8)) {
            const dt: ScaleDtype = if (d.scale_bytes == @as(u64, d.rows) * 4 and d.cols != 64) .fp32 else .fp16;
            ok = scaleBufferIsFinite(dt, sc);
        }
    } else if (d.tier == @backingInt(Tier.affine_q4_g64) or d.tier == @backingInt(Tier.affine_q6_g64) or
        d.tier == @backingInt(Tier.affine_q8_g64))
    {
        ok = scaleBufferIsFinite(.fp16, sc) and (aux.len == 0 or scaleBufferIsFinite(.fp16, aux));
    } else if (d.tier == @backingInt(Tier.hi4)) {
        const sup_len: usize = @intCast(try hi4SuperBytes(d));
        ok = scaleBufferIsFinite(.fp16, if (d.aux_bytes == sup_len) aux[0..sup_len] else sc[0..sup_len]);
    } else if (d.tier == @backingInt(Tier.hsq4)) {
        ok = scaleBufferIsFinite(.fp16, sc[0..@intCast(@as(u64, d.rows) * 2)]);
    } else if ((d.tier == @backingInt(Tier.trellis_i8) or d.tier == @backingInt(Tier.slab_trellis_i8)) and
        d.scale_bytes > 0)
    {
        if (d.scale_mode == @backingInt(ScaleMode.trellis_g128_f16) or
            d.scale_mode == @backingInt(ScaleMode.tile128_fp16))
        {
            ok = scaleBufferIsFinite(.fp16, sc);
        } else if (d.scale_mode == @backingInt(ScaleMode.trellis_row_u4_g128)) {
            ok = scaleBufferIsFinite(.fp16, sc[0..@intCast(@as(u64, d.rows) * 2)]);
        }
    }
    if (!ok) return error.InvalidArg;
}

fn validateTrellisDescriptor(d: TensorDesc) LoaderError!void {
    if (d.tier == @backingInt(Tier.trellis_i8) and !codebookIsTrellis(d.codebook)) return error.Unsupported;
    if ((d.tier == @backingInt(Tier.trellis_i8) or d.tier == @backingInt(Tier.slab_trellis_i8)) and
        (d.scale_mode == @backingInt(ScaleMode.trellis_g128_f16) or
            d.scale_mode == @backingInt(ScaleMode.trellis_row_u4_g128)))
    {
        if (d.rows == 0 or d.cols == 0 or (d.cols & 127) != 0) return error.InvalidArg;
        const nb: u64 = @as(u64, d.cols >> 7);
        const need_sc = if (d.scale_mode == @backingInt(ScaleMode.trellis_g128_f16))
            try mulU64(try mulU64(d.rows, nb), 2)
        else
            try addU64(try mulU64(d.rows, 2), try mulU64(d.rows, (nb + 1) >> 1));
        if (d.scale_bytes != need_sc) return error.InvalidArg;
    }
    if (d.tier == @backingInt(Tier.slab_trellis_i8)) {
        if (d.rows == 0 or d.cols == 0 or (d.rows & 127) != 0 or (d.cols & 127) != 0 or
            (d.state_bits != 12 and d.state_bits != 16)) return error.InvalidArg;
        if (d.scale_mode == @backingInt(ScaleMode.tile128_fp16)) {
            const need_sc = try mulU64(try mulU64(d.rows >> 7, d.cols >> 7), 2);
            if (d.scale_bytes != need_sc) return error.InvalidArg;
        } else if (d.scale_mode != @backingInt(ScaleMode.trellis_g128_f16) and
            d.scale_mode != @backingInt(ScaleMode.trellis_row_u4_g128))
        {
            return error.Unsupported;
        }
    }
}

pub fn validateTensorDesc(
    d: TensorDesc,
    sh_mem: []const u8,
    shard_count: u32,
    eff_align: u32,
    shard_hdr: FileHeader,
    max_major: u16,
    max_minor: u16,
    known_aux_mask: u32,
) LoaderError!void {
    if (!tierSupportedByVersionMinor(d.tier, max_major, max_minor) or
        !tierSupportedByVersionMinor(d.tier, shard_hdr.version_major, shard_hdr.version_minor) or
        (shard_hdr.version_major <= t.VERSION_MAJOR_V7 and d.tier > t.TIER_MAX_V7))
    {
        return error.Unsupported;
    }
    if (!actModeIsValid(d.act_mode) or !rotationIsValid(d.rotation) or !codebookIsValid(d.codebook) or
        !scaleModeSupportedByVersionMinor(d.scale_mode, max_major, max_minor) or
        !scaleModeSupportedByVersionMinor(d.scale_mode, shard_hdr.version_major, shard_hdr.version_minor))
    {
        return error.Unsupported;
    }
    if (d.scale_mode == @backingInt(ScaleMode.hi6_lut64_g128) and d.tier != @backingInt(Tier.hi6)) {
        return error.Unsupported;
    }
    if (d.act_mode == @backingInt(ActMode.i8_blk128) and (d.cols == 0 or (d.cols & 127) != 0)) {
        return error.InvalidArg;
    }
    try validateTrellisDescriptor(d);
    if (max_major <= t.VERSION_MAJOR_V8 and
        (d.act_mode == @backingInt(ActMode.i8_blk128) or codebookIsTrellis(d.codebook) or
            d.scale_mode == @backingInt(ScaleMode.hi4_row_u4) or
            d.scale_mode == @backingInt(ScaleMode.hsq4_row_u2_g8) or
            d.scale_mode == @backingInt(ScaleMode.hsq4_row_u4_g16) or
            d.scale_mode == @backingInt(ScaleMode.l0_top3_exp) or
            d.scale_mode == @backingInt(ScaleMode.trellis_g128_f16) or
            d.scale_mode == @backingInt(ScaleMode.trellis_row_u4_g128)))
    {
        return error.Unsupported;
    }
    if (d.shard_index >= shard_count) return error.InvalidArg;
    try validateTierSizes(d, known_aux_mask);
    const pay_lo = shard_hdr.payload_offset;
    const pay_hi = try addU64(pay_lo, shard_hdr.payload_bytes);
    if (pay_lo < @sizeOf(FileHeader) or
        (pay_lo & (@as(u64, eff_align) - 1)) != 0 or
        pay_hi > sh_mem.len)
    {
        return error.InvalidArg;
    }
    if (shard_hdr.tensor_count > 0) {
        const tbl_bytes = try mulU64(shard_hdr.tensor_count, @sizeOf(TensorDesc));
        const tbl_end = try addU64(shard_hdr.tensor_table_offset, tbl_bytes);
        if (shard_hdr.tensor_table_offset < @sizeOf(FileHeader) or tbl_end > sh_mem.len) {
            return error.InvalidArg;
        }
        if (shard_hdr.payload_bytes > 0 and shard_hdr.tensor_table_offset < pay_hi and pay_lo < tbl_end) {
            return error.InvalidArg;
        }
    }
    try validateRange(d.data_offset, d.data_bytes, pay_lo, pay_hi, eff_align);
    try validateRange(d.scale_offset, d.scale_bytes, pay_lo, pay_hi, eff_align);
    try validateRange(d.aux_offset, d.aux_bytes, pay_lo, pay_hi, eff_align);
    const sc: []const u8 = if (d.scale_bytes > 0)
        sh_mem[@intCast(d.scale_offset)..@intCast(d.scale_offset + d.scale_bytes)]
    else
        &.{};
    const aux: []const u8 = if (d.aux_bytes > 0)
        sh_mem[@intCast(d.aux_offset)..@intCast(d.aux_offset + d.aux_bytes)]
    else
        &.{};
    try validateScalePayloads(d, sc, aux);
    if (d.tier == @backingInt(Tier.slab_trellis_i8)) {
        const num_slabs: u32 = d.rows >> 7;
        const need_aux = try mulU64(num_slabs, @sizeOf(SlabDesc));
        if (d.aux_bytes != need_aux or (d.aux_offset & (@alignOf(SlabDesc) - 1)) != 0) return error.InvalidArg;
        const slab_ptr: [*]const SlabDesc = @ptrCast(@alignCast(sh_mem.ptr + @as(usize, @intCast(d.aux_offset))));
        try validateSlabDescs(slab_ptr[0..num_slabs], d.rows, d.cols, d.data_bytes);
    }
    if (d.tier == @backingInt(Tier.mixed_expert_bank)) {
        const need_aux = try mulU64(d.num_experts, @sizeOf(ExpertTierEntry));
        if (d.rows == 0 or d.num_experts == 0 or (d.rows % d.num_experts) != 0 or
            d.aux_bytes < need_aux or
            (d.aux_offset & (@alignOf(ExpertTierEntry) - 1)) != 0) return error.InvalidArg;
        const r_per_exp = d.rows / d.num_experts;
        const entries: [*]const ExpertTierEntry = @ptrCast(@alignCast(sh_mem.ptr + @as(usize, @intCast(d.aux_offset))));
        for (entries[0..d.num_experts], 0..) |ent, e| {
            if (!tierSupportedByVersionMinor(ent.sub_tier, max_major, max_minor) or
                !tierSupportedByVersionMinor(ent.sub_tier, shard_hdr.version_major, shard_hdr.version_minor) or
                (shard_hdr.version_major <= t.VERSION_MAJOR_V7 and ent.sub_tier > t.TIER_MAX_V7) or
                ent.sub_tier == @backingInt(Tier.mixed_expert_bank) or
                ent.sub_tier == @backingInt(Tier.slab_trellis_i8) or
                ent.sub_tier == @backingInt(Tier.aux_blob) or
                ent.sub_tier == @backingInt(Tier.engram_tans_fp8) or
                !codebookIsValid(ent.codebook) or
                (ent.sub_tier == @backingInt(Tier.trellis_i8) and !codebookIsTrellis(ent.codebook)))
            {
                return error.Unsupported;
            }
            if (ent.expert_id != e or (ent.data_rel_off & 63) != 0 or ent.data_rel_off > d.data_bytes or
                @as(u64, ent.data_bytes) > d.data_bytes - ent.data_rel_off or
                @as(u64, ent.scale_rel_off) > d.scale_bytes or
                @as(u64, ent.scale_bytes) > d.scale_bytes - @as(u64, ent.scale_rel_off)) return error.InvalidArg;
            var sub_desc = d;
            sub_desc.tier = ent.sub_tier;
            sub_desc.codebook = ent.codebook;
            sub_desc.rate_q4 = ent.rate_q4;
            sub_desc.rows = r_per_exp;
            sub_desc.cols = d.cols;
            sub_desc.num_experts = 1;
            sub_desc.data_bytes = ent.data_bytes;
            sub_desc.scale_bytes = ent.scale_bytes;
            sub_desc.aux_bytes = 0;
            try validateTrellisDescriptor(sub_desc);
            try validateTierSizes(sub_desc, 0);
            const ent_sc: []const u8 = if (ent.scale_bytes > 0)
                sc[@intCast(ent.scale_rel_off)..@intCast(@as(u64, ent.scale_rel_off) + @as(u64, ent.scale_bytes))]
            else
                &.{};
            try validateScalePayloads(sub_desc, ent_sc, &.{});
        }
    }
    if (d.tier == @backingInt(Tier.aux_blob) and
        d.auxSubtype() == @backingInt(t.AuxSubtype.kv_channel_mean) and
        d.data_bytes >= @sizeOf(KvChannelMeanHeader))
    {
        const kv_slice = sh_mem[@intCast(d.data_offset)..@intCast(d.data_offset + d.data_bytes)];
        if (std.mem.readInt(u64, kv_slice[0..8], .little) == t.KV_MEAN_MAGIC) {
            _ = try validateKvChannelMean(kv_slice);
        }
    }
}
