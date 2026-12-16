//! The TFP5 shard format: PWV5 tables, header and tensor validation, row-block rate metadata and the MoE shard layout.
const tfq5 = @import("tfq5.zig");
const std = @import("std");
const tables = @import("tfq5_tables.zig");
const ExpertDesc = tfq5.ExpertDesc;
const PwV5TablesFile = tfq5.PwV5TablesFile;
const Tfp5Header = tfq5.Tfp5Header;
const Tfp5TensorMeta = tfq5.Tfp5TensorMeta;
const format_version = tfq5.format_version;
const lut_fp16_byte_offset = tfq5.lut_fp16_byte_offset;
const lut_shift = tfq5.lut_shift;
const lut_size = tfq5.lut_size;
const magic_pwv5 = tfq5.magic_pwv5;
const magic_tfp5 = tfq5.magic_tfp5;
const mul_const = tfq5.mul_const;
const no_vec = tfq5.no_vec;
const page_size = tfq5.page_size;
const rowblkMetaBytes = tfq5.rowblkMetaBytes;
const rowblkMetaPadBytes = tfq5.rowblkMetaPadBytes;
const seed_init = tfq5.seed_init;
const tables_bytes = tfq5.tables_bytes;
const tensorU32Words = tfq5.tensorU32Words;
const validRateX2 = tfq5.validRateX2;
const xxh64 = tfq5.xxh64;

pub fn writeRowblkMeta(rowblk_rates: []const u8, nbr: u32, nbc: u32, dst: []u8) !u64 {
    if (nbr == 0 or nbc == 0 or rowblk_rates.len < nbr) return error.Tfq5BadRowblkMeta;
    const need = std.math.cast(usize, rowblkMetaBytes(nbr)) orelse return error.Tfq5BadRowblkMeta;
    if (dst.len < need) return error.Tfq5BadRowblkMeta;
    // Validate rates and cumulative word-count overflow before modifying destination bytes.
    var total: u64 = 0;
    for (0..nbr) |br| {
        const r = rowblk_rates[br];
        if (!validRateX2(r)) return error.Tfq5BadRowblkMeta;
        const step: u64 = @as(u64, nbc) * 256 * @as(u64, r);
        total = std.math.add(u64, total, step) catch return error.Tfq5BadRowblkMeta;
    }
    const pad: usize = @intCast(rowblkMetaPadBytes(nbr));
    const offs_off: usize = @as(usize, nbr) + pad;
    @memcpy(dst[0..nbr], rowblk_rates[0..nbr]);
    if (pad > 0) @memset(dst[nbr..offs_off], 0);
    var cur: u64 = 0;
    for (0..nbr) |br| {
        const r = rowblk_rates[br];
        std.mem.writeInt(u64, dst[offs_off + br * 8 ..][0..8], cur, .little);
        const step: u64 = @as(u64, nbc) * 256 * @as(u64, r);
        cur += step;
    }
    std.mem.writeInt(u64, dst[offs_off + @as(usize, nbr) * 8 ..][0..8], cur, .little);
    return cur;
}

pub fn validateRowblkMeta(
    buf: []const u8,
    nbr: u32,
    nbc: u32,
    expected_word_count: u64,
    out_rates: ?[]u8,
    out_word_offs: ?[]u64,
) bool {
    if (nbr == 0 or nbc == 0) return false;
    const need = rowblkMetaBytes(nbr);
    if (buf.len < need) return false;
    const pad: usize = @intCast(rowblkMetaPadBytes(nbr));
    const offs_off: usize = @as(usize, nbr) + pad;
    for (0..pad) |i| {
        if (buf[nbr + i] != 0) return false;
    }
    const o0 = std.mem.readInt(u64, buf[offs_off..][0..8], .little);
    if (o0 != 0) return false;
    if (out_word_offs) |ow| {
        if (ow.len < @as(usize, nbr) + 1) return false;
        ow[0] = 0;
    }
    if (out_rates) |orr| {
        if (orr.len < nbr) return false;
    }

    var cur: u64 = 0;
    for (0..nbr) |br| {
        const r = buf[br];
        if (!validRateX2(r)) return false;
        const o_cur = std.mem.readInt(u64, buf[offs_off + br * 8 ..][0..8], .little);
        const o_next = std.mem.readInt(u64, buf[offs_off + (br + 1) * 8 ..][0..8], .little);
        if (o_cur != cur) return false;
        const step: u64 = @as(u64, nbc) * 256 * @as(u64, r);
        if (step == 0 or cur > std.math.maxInt(u64) - step) return false;
        cur += step;
        if (o_next != cur) return false;
        if (out_rates) |orr| orr[br] = r;
        if (out_word_offs) |ow| ow[br + 1] = o_next;
    }
    return cur == expected_word_count;
}

pub fn buildCanonicalPwV5() PwV5TablesFile {
    var t = std.mem.zeroes(PwV5TablesFile);
    t.magic = magic_pwv5;
    t.version = format_version;
    t.lut_size = lut_size;
    t.mul_const = mul_const;
    t.seed_init = seed_init;
    t.lut_shift = lut_shift;
    t.table_kind = 0;
    t.flags = 0;
    t.lut_fp16 = tables.canonical_lut_fp16;
    t.lut_e4m3 = tables.canonical_lut_e4m3;
    const raw = std.mem.asBytes(&t);
    t.payload_xxh64 = xxh64(raw[lut_fp16_byte_offset .. lut_fp16_byte_offset + 4096 + 2048], 0);
    return t;
}

pub fn validatePwV5Tables(bytes: []const u8) !void {
    if (bytes.len < tables_bytes) return error.Tfq5InvalidTables;
    const tbl: *align(1) const PwV5TablesFile = @ptrCast(bytes.ptr);
    if (tbl.magic != magic_pwv5) return error.Tfq5InvalidTables;
    if (tbl.version != format_version) return error.Tfq5InvalidTables;
    if (tbl.lut_size != lut_size or tbl.mul_const != mul_const or tbl.seed_init != seed_init or tbl.lut_shift != lut_shift) {
        return error.Tfq5InvalidTables;
    }
    const got = xxh64(bytes[lut_fp16_byte_offset .. lut_fp16_byte_offset + 4096 + 2048], 0);
    if (got != tbl.payload_xxh64) return error.Tfq5ChecksumMismatch;
}

pub fn validateTfp5Header(bytes: []const u8) !Tfp5Header {
    if (bytes.len < @sizeOf(Tfp5Header)) return error.Tfq5Truncated;
    const hdr = std.mem.bytesToValue(Tfp5Header, bytes[0..@sizeOf(Tfp5Header)]);
    if (hdr.magic != magic_tfp5) return error.Tfq5BadMagic;
    if (hdr.version != format_version) return error.Tfq5BadVersion;
    if (hdr.off_meta < @sizeOf(Tfp5Header)) return error.Tfq5BadBounds;
    if (hdr.off_scales % page_size != 0 or hdr.off_su_sv % page_size != 0 or hdr.off_weights % page_size != 0) {
        return error.Tfq5Unaligned;
    }
    const meta_bytes = @as(u64, hdr.num_tensors) * @sizeOf(Tfp5TensorMeta);
    if (hdr.off_meta > hdr.off_scales or meta_bytes > hdr.off_scales - hdr.off_meta) return error.Tfq5BadBounds;
    if (hdr.off_scales > hdr.off_su_sv or hdr.off_su_sv > hdr.off_weights) return error.Tfq5BadBounds;
    if (hdr.total_scale_halfs > (hdr.off_su_sv - hdr.off_scales) / 2) return error.Tfq5BadBounds;
    if (hdr.off_weights > bytes.len or hdr.total_weight_words > (bytes.len - hdr.off_weights) / 4) return error.Tfq5BadBounds;
    return hdr;
}

pub fn validateTfp5TensorMeta(
    hdr: *const Tfp5Header,
    file_bytes: []const u8,
    m: *const Tfp5TensorMeta,
    out_rates: ?[]u8,
    out_word_offs: ?[]u64,
) !void {
    if (m.R == 0 or m.C == 0 or m.R % 128 != 0 or m.C % 128 != 0) return error.Tfq5BadTensorMeta;
    if (m.orig_R == 0 or m.orig_C == 0 or m.orig_R > m.R or m.orig_C > m.C) return error.Tfq5BadTensorMeta;

    const nbr: u32 = m.R / 128;
    const nbc: u32 = m.C / 128;
    const expected_sc: u64 = @as(u64, nbr) * @as(u64, nbc);
    if (@as(u64, m.sc_off) + expected_sc > hdr.total_scale_halfs) return error.Tfq5BadBounds;
    if (m.word_off > hdr.total_weight_words or m.word_count > hdr.total_weight_words - m.word_off) return error.Tfq5BadBounds;

    if (hdr.off_weights < hdr.off_su_sv) return error.Tfq5BadBounds;
    const su_sv_halfs: u64 = (hdr.off_weights - hdr.off_su_sv) / 2;
    if (m.hasSu()) {
        if (@as(u64, m.su_off) + m.C > su_sv_halfs) return error.Tfq5BadBounds;
    }
    if (m.hasSv()) {
        if (@as(u64, m.sv_off) + m.R > su_sv_halfs) return error.Tfq5BadBounds;
    }

    if (m.isPerRowblkRate()) {
        if (m.rate_x2 != 0 or m.block_meta_off == 0) return error.Tfq5BadRowblkMeta;
        if (m.block_meta_off >= file_bytes.len) return error.Tfq5BadRowblkMeta;
        const off: usize = @intCast(m.block_meta_off);
        if (!validateRowblkMeta(file_bytes[off..], nbr, nbc, m.word_count, out_rates, out_word_offs)) {
            return error.Tfq5BadRowblkMeta;
        }
    } else {
        if (!validRateX2(m.rate_x2)) return error.Tfq5BadTensorMeta;
        if (m.word_count != tensorU32Words(m.R, m.C, m.rate_x2)) return error.Tfq5BadTensorMeta;
    }
}

/// Normalize module names across `language_model.model.`, `model.language_model.`, `language_model.`, `model.`, `backbone.`.
pub fn canonicalModule(raw: []const u8) []const u8 {
    var s = raw;
    if (std.mem.endsWith(u8, s, ".weight")) s = s[0 .. s.len - ".weight".len];
    const prefixes = [_][]const u8{
        "language_model.model.",
        "model.language_model.",
        "language_model.",
        "model.",
        "backbone.",
    };
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, s, p)) return s[p.len..];
    }
    return s;
}

/// Parse `moe_L{ll}.tffp5` (e.g. `moe_L01.tffp5` -> 1, `moe_L63.tffp5` -> 63).
pub fn parseMoeLayerFilename(name: []const u8) ?u32 {
    if (!std.mem.startsWith(u8, name, "moe_L")) return null;
    if (!std.mem.endsWith(u8, name, ".tffp5")) return null;
    const digits = name["moe_L".len .. name.len - ".tffp5".len];
    if (digits.len == 0 or digits.len > 4) return null;
    return std.fmt.parseInt(u32, digits, 10) catch null;
}

pub const MoeProj = enum { gate, up, down };

pub const ParsedExpertName = struct {
    expert_id: u32,
    proj: MoeProj,
};

/// Parse `e{eee}.up`, `e{eee}.down`, `e{eee}.gate` (canonical TFP5 MoE tensor naming).
pub fn parseExpertTensorName(raw: []const u8) ?ParsedExpertName {
    const s = canonicalModule(raw);
    if (s.len < 5 or s[0] != 'e') return null;
    const dot = std.mem.indexOfScalar(u8, s, '.') orelse return null;
    const eid = std.fmt.parseInt(u32, s[1..dot], 10) catch return null;
    const suffix = s[dot + 1 ..];
    const proj: MoeProj = if (std.mem.eql(u8, suffix, "gate") or std.mem.eql(u8, suffix, "gate_proj"))
        .gate
    else if (std.mem.eql(u8, suffix, "up") or std.mem.eql(u8, suffix, "up_proj"))
        .up
    else if (std.mem.eql(u8, suffix, "down") or std.mem.eql(u8, suffix, "down_proj"))
        .down
    else
        return null;
    return .{ .expert_id = eid, .proj = proj };
}

pub const ParsedMoeShard = struct {
    num_experts: u32,
    has_gate: bool,
    hidden_size: u32,
    padded_hidden: u32,
    moe_inter: u32,
    padded_inter: u32,
    gate_descs: ?[]ExpertDesc,
    up_descs: []ExpertDesc,
    down_descs: []ExpertDesc,
    rb_rates: []u8,
    rb_woffs: []u64,

    pub fn deinit(self: *ParsedMoeShard, a: std.mem.Allocator) void {
        if (self.gate_descs) |g| a.free(g);
        a.free(self.up_descs);
        a.free(self.down_descs);
        a.free(self.rb_rates);
        a.free(self.rb_woffs);
    }
};

/// Parse & validate a TFP5 MoE shard's tensor metadata into contiguous per-expert descriptor tables.
/// Automatically detects BOTH 2-proj Ergo (`up`/`down`, `has_gate = false`) and 3-proj SwiGLU (`gate`/`up`/`down`).
pub fn parseMoeShardMetas(
    a: std.mem.Allocator,
    hdr: *const Tfp5Header,
    file_bytes: []const u8,
    metas: []const Tfp5TensorMeta,
) !ParsedMoeShard {
    if (metas.len == 0) return error.Tfq5BadMoeShard;

    var max_eid: u32 = 0;
    var saw_gate = false;
    var saw_any = false;
    for (metas) |*m| {
        const pn = parseExpertTensorName(m.nameSlice()) orelse return error.Tfq5BadMoeShard;
        if (pn.expert_id > max_eid) max_eid = pn.expert_id;
        if (pn.proj == .gate) saw_gate = true;
        saw_any = true;
    }
    if (!saw_any) return error.Tfq5BadMoeShard;

    const num_experts = std.math.add(u32, max_eid, 1) catch return error.Tfq5BadMoeShard;
    const expected_tensors = std.math.mul(usize, @as(usize, num_experts), if (saw_gate) @as(usize, 3) else @as(usize, 2)) catch return error.Tfq5BadMoeShard;
    if (metas.len != expected_tensors) return error.Tfq5BadMoeShard;

    const up_descs = try a.alloc(ExpertDesc, num_experts);
    errdefer a.free(up_descs);
    const down_descs = try a.alloc(ExpertDesc, num_experts);
    errdefer a.free(down_descs);
    const gate_descs: ?[]ExpertDesc = if (saw_gate) try a.alloc(ExpertDesc, num_experts) else null;
    errdefer if (gate_descs) |g| a.free(g);

    const seen_up = try a.alloc(bool, num_experts);
    defer a.free(seen_up);
    @memset(seen_up, false);
    const seen_down = try a.alloc(bool, num_experts);
    defer a.free(seen_down);
    @memset(seen_down, false);
    const seen_gate = try a.alloc(bool, num_experts);
    defer a.free(seen_gate);
    @memset(seen_gate, false);

    var rb_rates: std.ArrayList(u8) = .empty;
    errdefer rb_rates.deinit(a);
    var rb_woffs: std.ArrayList(u64) = .empty;
    errdefer rb_woffs.deinit(a);

    var hidden_size: u32 = 0;
    var padded_hidden: u32 = 0;
    var moe_inter: u32 = 0;
    var padded_inter: u32 = 0;
    var have_up_shape = false;

    for (metas) |*m| {
        const pn = parseExpertTensorName(m.nameSlice()).?;
        var desc = ExpertDesc{
            .word_off = m.word_off,
            .sc_off = m.sc_off,
            .su_off = if (m.hasSu()) m.su_off else no_vec,
            .sv_off = if (m.hasSv()) m.sv_off else no_vec,
            .rate_x2 = m.rate_x2,
            .flags = m.flags,
        };

        if (m.isPerRowblkRate()) {
            // Refuse a meta before sizing the rate tables by its R: a forged R would otherwise allocate ~300 MB first.
            try validateTfp5TensorMeta(hdr, file_bytes, m, null, null);
            const nbr: usize = m.R / 128;
            const r_off = std.math.cast(u32, rb_rates.items.len) orelse return error.Tfq5BadBounds;
            const w_off = std.math.cast(u32, rb_woffs.items.len) orelse return error.Tfq5BadBounds;
            try rb_rates.resize(a, rb_rates.items.len + nbr);
            try rb_woffs.resize(a, rb_woffs.items.len + nbr + 1);
            try validateTfp5TensorMeta(
                hdr,
                file_bytes,
                m,
                rb_rates.items[r_off..][0..nbr],
                rb_woffs.items[w_off..][0 .. nbr + 1],
            );
            desc.rb_rates_off = r_off;
            desc.rb_woffs_off = w_off;
        } else {
            try validateTfp5TensorMeta(hdr, file_bytes, m, null, null);
        }

        switch (pn.proj) {
            .up => {
                if (seen_up[pn.expert_id]) return error.Tfq5DuplicateTensor;
                seen_up[pn.expert_id] = true;
                if (!have_up_shape) {
                    moe_inter = m.orig_R;
                    padded_inter = m.R;
                    hidden_size = m.orig_C;
                    padded_hidden = m.C;
                    have_up_shape = true;
                } else if (m.orig_R != moe_inter or m.R != padded_inter or m.orig_C != hidden_size or m.C != padded_hidden) {
                    return error.Tfq5BadMoeShard;
                }
                up_descs[pn.expert_id] = desc;
            },
            .gate => {
                if (seen_gate[pn.expert_id]) return error.Tfq5DuplicateTensor;
                seen_gate[pn.expert_id] = true;
                if (!have_up_shape) {
                    moe_inter = m.orig_R;
                    padded_inter = m.R;
                    hidden_size = m.orig_C;
                    padded_hidden = m.C;
                    have_up_shape = true;
                } else if (m.orig_R != moe_inter or m.R != padded_inter or m.orig_C != hidden_size or m.C != padded_hidden) {
                    return error.Tfq5BadMoeShard;
                }
                gate_descs.?[pn.expert_id] = desc;
            },
            .down => {
                if (seen_down[pn.expert_id]) return error.Tfq5DuplicateTensor;
                seen_down[pn.expert_id] = true;
                down_descs[pn.expert_id] = desc;
            },
        }
    }

    if (!have_up_shape) return error.Tfq5BadMoeShard;
    for (0..num_experts) |e| {
        if (!seen_up[e] or !seen_down[e]) return error.Tfq5BadMoeShard;
        if (saw_gate and !seen_gate[e]) return error.Tfq5BadMoeShard;
    }
    for (metas) |*m| {
        const pn = parseExpertTensorName(m.nameSlice()).?;
        if (pn.proj == .down) {
            if (m.orig_R != hidden_size or m.R != padded_hidden or m.orig_C != moe_inter or m.C != padded_inter) {
                return error.Tfq5BadMoeShard;
            }
        }
    }

    const owned_rates = try rb_rates.toOwnedSlice(a);
    errdefer a.free(owned_rates);
    const owned_woffs = try rb_woffs.toOwnedSlice(a);
    return .{
        .num_experts = num_experts,
        .has_gate = saw_gate,
        .hidden_size = hidden_size,
        .padded_hidden = padded_hidden,
        .moe_inter = moe_inter,
        .padded_inter = padded_inter,
        .gate_descs = gate_descs,
        .up_descs = up_descs,
        .down_descs = down_descs,
        .rb_rates = owned_rates,
        .rb_woffs = owned_woffs,
    };
}

test "TFQ tensor meta rejects inverted su_sv and weights offsets without underflow" {
    var hdr = std.mem.zeroes(Tfp5Header);
    hdr.off_su_sv = 16384;
    hdr.off_weights = 0;
    hdr.total_scale_halfs = 2;
    hdr.total_weight_words = 10000;

    var meta = std.mem.zeroes(Tfp5TensorMeta);
    meta.R = 128;
    meta.C = 128;
    meta.orig_R = 128;
    meta.orig_C = 128;
    meta.rate_x2 = 6;
    meta.flags = tfq5.flag_has_su;
    meta.su_off = 0;
    meta.word_count = tensorU32Words(128, 128, 6);

    try std.testing.expectError(error.Tfq5BadBounds, validateTfp5TensorMeta(&hdr, &.{}, &meta, null, null));
}

test "TFQ row-block writer refuses zero dimensions and invalid rates without mutating dst" {
    var dst: [48]u8 = @splat(0xA5);
    try std.testing.expectError(error.Tfq5BadRowblkMeta, writeRowblkMeta(&.{}, 0, 1, &dst));
    try std.testing.expect(std.mem.allEqual(u8, &dst, 0xA5));
    try std.testing.expectError(error.Tfq5BadRowblkMeta, writeRowblkMeta(&.{6}, 1, 0, &dst));
    try std.testing.expect(std.mem.allEqual(u8, &dst, 0xA5));
    try std.testing.expectError(error.Tfq5BadRowblkMeta, writeRowblkMeta(&.{ 6, 99 }, 2, 1, &dst));
    try std.testing.expect(std.mem.allEqual(u8, &dst, 0xA5));

    const words = try writeRowblkMeta(&.{ 3, 6 }, 2, 2, &dst);
    try std.testing.expectEqual(@as(u64, 4608), words);
    try std.testing.expect(validateRowblkMeta(&dst, 2, 2, words, null, null));
}
