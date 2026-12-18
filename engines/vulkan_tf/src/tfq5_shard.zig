//! TFP5 shards: parse and write, and the MoE expert metadata layout read from a shard.

const std = @import("std");
const page_size = @import("tfq5_format.zig").page_size;
const magic_tfp5 = @import("tfq5_format.zig").magic_tfp5;
const format_version = @import("tfq5_format.zig").format_version;
const flag_has_su = @import("tfq5_format.zig").flag_has_su;
const flag_has_sv = @import("tfq5_format.zig").flag_has_sv;
const flag_per_rowblk_rate = @import("tfq5_format.zig").flag_per_rowblk_rate;
const no_vec = @import("tfq5_format.zig").no_vec;
const expert_flag_has_gate = @import("tfq5_format.zig").expert_flag_has_gate;
const Error = @import("tfq5_format.zig").Error;
const Tfp5Header = @import("tfq5_format.zig").Tfp5Header;
const Tfp5TensorMeta = @import("tfq5_format.zig").Tfp5TensorMeta;
const Tfq5ExpertMeta = @import("tfq5_format.zig").Tfq5ExpertMeta;
const xxh64 = @import("tfq5_format.zig").xxh64;
const alignUp8 = @import("tfq5_format.zig").alignUp8;
const alignUp16K = @import("tfq5_format.zig").alignUp16K;
const validRateX2 = @import("tfq5_format.zig").validRateX2;
const tensorU32Words = @import("tfq5_format.zig").tensorU32Words;
const rowblkMetaBytes = @import("tfq5_format.zig").rowblkMetaBytes;
const validateRowblkMeta = @import("tfq5_format.zig").validateRowblkMeta;

// ============================================================================
// TFP5 v5 Binary Parser, Validator, and Serializer
// ============================================================================
pub const ParsedTfp5Shard = struct {
    hdr: Tfp5Header,
    raw: []const u8,
    metas: []align(1) const Tfp5TensorMeta,
    scales: []align(1) const u16,
    su_sv: []align(1) const u16,
    weights: []align(1) const u32,
};

pub fn parseTfp5Bytes(bytes: []const u8, verify_checksums: bool) Error!ParsedTfp5Shard {
    if (bytes.len < @sizeOf(Tfp5Header)) return error.Tfq5Truncated;
    var hdr: Tfp5Header = undefined;
    @memcpy(std.mem.asBytes(&hdr), bytes[0..@sizeOf(Tfp5Header)]);

    if (hdr.magic != magic_tfp5) return error.Tfq5BadMagic;
    if (hdr.version != format_version) return error.Tfq5BadVersion;

    if ((hdr.off_scales % page_size) != 0 or (hdr.off_su_sv % page_size) != 0 or (hdr.off_weights % page_size) != 0) {
        return error.Tfq5Unaligned;
    }

    const off_meta: usize = @intCast(hdr.off_meta);
    const meta_bytes: usize = @as(usize, hdr.num_tensors) * @sizeOf(Tfp5TensorMeta);
    const off_scales: usize = @intCast(hdr.off_scales);
    const off_su_sv: usize = @intCast(hdr.off_su_sv);
    const off_weights: usize = @intCast(hdr.off_weights);

    if (off_meta < @sizeOf(Tfp5Header)) return error.Tfq5BadBounds;
    if (off_meta > off_scales or meta_bytes > off_scales - off_meta) return error.Tfq5BadBounds;
    if (off_scales > off_su_sv or hdr.total_scale_halfs > (off_su_sv - off_scales) / @sizeOf(u16)) return error.Tfq5BadBounds;
    if (off_su_sv > off_weights) return error.Tfq5BadBounds;
    if (off_weights > bytes.len or hdr.total_weight_words > (bytes.len - off_weights) / @sizeOf(u32)) return error.Tfq5BadBounds;

    const sc_bytes: usize = @as(usize, @intCast(hdr.total_scale_halfs)) * @sizeOf(u16);
    const w_bytes: usize = @as(usize, @intCast(hdr.total_weight_words)) * @sizeOf(u32);

    const metas = std.mem.bytesAsSlice(Tfp5TensorMeta, bytes[off_meta .. off_meta + meta_bytes]);
    const scales = std.mem.bytesAsSlice(u16, bytes[off_scales .. off_scales + sc_bytes]);
    const weights = std.mem.bytesAsSlice(u32, bytes[off_weights .. off_weights + w_bytes]);

    var max_susv_halfs: usize = 0;
    var min_bmeta_off: usize = off_weights;

    for (metas) |m| {
        if (m.R == 0 or m.C == 0 or (m.R & 127) != 0 or (m.C & 127) != 0) return error.Tfq5BadTensorMeta;
        if (m.orig_R == 0 or m.orig_C == 0 or m.orig_R > m.R or m.orig_C > m.C) return error.Tfq5BadTensorMeta;

        const nbr: u32 = m.R / 128;
        const nbc: u32 = m.C / 128;
        const sc_need: u64 = @as(u64, nbr) * @as(u64, nbc);
        if (@as(u64, m.sc_off) + sc_need > hdr.total_scale_halfs) return error.Tfq5BadBounds;

        if ((m.flags & flag_has_su) != 0) {
            if (m.su_off == no_vec) return error.Tfq5BadTensorMeta;
            const end_su = @as(usize, m.su_off) + @as(usize, m.C);
            if (end_su > max_susv_halfs) max_susv_halfs = end_su;
        } else if (m.su_off != no_vec) {
            return error.Tfq5BadTensorMeta;
        }

        if ((m.flags & flag_has_sv) != 0) {
            if (m.sv_off == no_vec) return error.Tfq5BadTensorMeta;
            const end_sv = @as(usize, m.sv_off) + @as(usize, m.R);
            if (end_sv > max_susv_halfs) max_susv_halfs = end_sv;
        } else if (m.sv_off != no_vec) {
            return error.Tfq5BadTensorMeta;
        }

        if (m.word_off > hdr.total_weight_words or m.word_count > hdr.total_weight_words - m.word_off) {
            return error.Tfq5BadBounds;
        }

        if ((m.flags & flag_per_rowblk_rate) != 0) {
            if (m.rate_x2 != 0) return error.Tfq5BadRate;
            if (m.block_meta_off < hdr.off_su_sv or m.block_meta_off >= hdr.off_weights) return error.Tfq5BadRowblkMeta;
            // Kernels read the row-block word offsets as 8-byte aligned u64s; the writer aligns blocks to 8.
            if ((m.block_meta_off & 7) != 0) return error.Tfq5BadRowblkMeta;
            const bm_off: usize = @intCast(m.block_meta_off);
            const bm_need: usize = @intCast(rowblkMetaBytes(nbr));
            if (bm_off > off_weights or bm_need > off_weights - bm_off) return error.Tfq5BadRowblkMeta;
            try validateRowblkMeta(bytes[bm_off..off_weights], nbr, nbc, m.word_count, null, null);
            if (bm_off < min_bmeta_off) min_bmeta_off = bm_off;
        } else {
            if (!validRateX2(m.rate_x2)) return error.Tfq5BadRate;
            if (m.block_meta_off != 0) return error.Tfq5BadRowblkMeta;
            if (m.word_count != tensorU32Words(m.R, m.C, m.rate_x2)) return error.Tfq5BadTensorMeta;
        }

        if (verify_checksums and m.weight_xxh64 != 0) {
            const w_start: usize = off_weights + @as(usize, @intCast(m.word_off)) * @sizeOf(u32);
            const w_len: usize = @as(usize, @intCast(m.word_count)) * @sizeOf(u32);
            const got = xxh64(bytes[w_start .. w_start + w_len]);
            if (got != m.weight_xxh64) return error.Tfq5BadChecksum;
        }
    }

    const susv_need = std.math.mul(usize, max_susv_halfs, @sizeOf(u16)) catch return error.Tfq5BadBounds;
    if (off_su_sv > min_bmeta_off or susv_need > min_bmeta_off - off_su_sv) return error.Tfq5BadBounds;
    const susv_bytes = min_bmeta_off - off_su_sv;
    const su_sv = std.mem.bytesAsSlice(u16, bytes[off_su_sv .. off_su_sv + (susv_bytes & ~@as(usize, 1))]);

    return .{
        .hdr = hdr,
        .raw = bytes,
        .metas = metas,
        .scales = scales,
        .su_sv = su_sv,
        .weights = weights,
    };
}

pub fn writeTfp5ShardBytes(
    a: std.mem.Allocator,
    metas_in: []const Tfp5TensorMeta,
    scales: []const u16,
    su_sv: []const u16,
    words: []const u32,
    block_meta_all: []const u8,
    rel_bmeta_offs: []const u64,
) ![]u8 {
    const off_meta: u64 = @sizeOf(Tfp5Header);
    const meta_bytes: u64 = @as(u64, metas_in.len) * @sizeOf(Tfp5TensorMeta);
    const off_scales: u64 = alignUp16K(off_meta + meta_bytes);
    const sc_bytes: u64 = @as(u64, scales.len) * @sizeOf(u16);
    const off_su_sv: u64 = alignUp16K(off_scales + sc_bytes);
    const susv_bytes: u64 = @as(u64, su_sv.len) * @sizeOf(u16);
    const bmeta_off: u64 = alignUp8(off_su_sv + susv_bytes);
    const bmeta_bytes: u64 = block_meta_all.len;
    const off_weights: u64 = alignUp16K(bmeta_off + bmeta_bytes);
    const w_bytes: u64 = @as(u64, words.len) * @sizeOf(u32);
    const total_size: usize = @intCast(alignUp16K(off_weights + w_bytes));

    const out = try a.alloc(u8, total_size);
    errdefer a.free(out);
    @memset(out, 0);

    const metas_copy = try a.alloc(Tfp5TensorMeta, metas_in.len);
    defer a.free(metas_copy);
    @memcpy(metas_copy, metas_in);

    for (metas_copy, 0..) |*m, i| {
        if ((m.flags & flag_per_rowblk_rate) != 0) {
            if (i >= rel_bmeta_offs.len or rel_bmeta_offs[i] == std.math.maxInt(u64)) {
                return error.Tfq5BadRowblkMeta;
            }
            m.block_meta_off = bmeta_off + rel_bmeta_offs[i];
        } else {
            m.block_meta_off = 0;
        }
        if (m.weight_xxh64 == 0 and m.word_count > 0) {
            const ws = std.math.cast(usize, m.word_off) orelse return error.Tfq5BadBounds;
            const wc = std.math.cast(usize, m.word_count) orelse return error.Tfq5BadBounds;
            if (ws > words.len or wc > words.len - ws) return error.Tfq5BadBounds;
            m.weight_xxh64 = xxh64(std.mem.sliceAsBytes(words[ws .. ws + wc]));
        }
    }

    const hdr = Tfp5Header{
        .magic = magic_tfp5,
        .version = format_version,
        .num_tensors = @intCast(metas_copy.len),
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = scales.len,
        .total_weight_words = words.len,
    };

    @memcpy(out[0..@sizeOf(Tfp5Header)], std.mem.asBytes(&hdr));
    if (meta_bytes > 0) @memcpy(out[@intCast(off_meta)..][0..@intCast(meta_bytes)], std.mem.sliceAsBytes(metas_copy));
    if (sc_bytes > 0) @memcpy(out[@intCast(off_scales)..][0..@intCast(sc_bytes)], std.mem.sliceAsBytes(scales));
    if (susv_bytes > 0) @memcpy(out[@intCast(off_su_sv)..][0..@intCast(susv_bytes)], std.mem.sliceAsBytes(su_sv));
    if (bmeta_bytes > 0) @memcpy(out[@intCast(bmeta_off)..][0..@intCast(bmeta_bytes)], block_meta_all);
    if (w_bytes > 0) @memcpy(out[@intCast(off_weights)..][0..@intCast(w_bytes)], std.mem.sliceAsBytes(words));
    return out;
}

// ============================================================================
// MoE Shard Metadata Builder (Supports 3-proj Gated & 2-proj Ergo Up+Down)
// ============================================================================
pub const ParsedMoeMetaLayout = struct {
    metas: []Tfq5ExpertMeta,
    num_experts: u32,
    hidden_size: u32,
    moe_inter: u32,
    orig_hidden: u32,
    orig_inter: u32,
    has_gate: bool,
};

const ParsedExpertProj = struct {
    expert_idx: u32,
    proj: enum { gate, up, down },
};

fn parseExpertTensorName(name: []const u8) ?ParsedExpertProj {
    if (name.len < 5 or name[0] != 'e') return null;
    const dot = std.mem.indexOfScalar(u8, name, '.') orelse return null;
    if (dot <= 1) return null;
    const eid = std.fmt.parseInt(u32, name[1..dot], 10) catch return null;
    const suffix = name[dot + 1 ..];
    if (std.mem.eql(u8, suffix, "gate") or std.mem.eql(u8, suffix, "gate_proj")) {
        return .{ .expert_idx = eid, .proj = .gate };
    } else if (std.mem.eql(u8, suffix, "up") or std.mem.eql(u8, suffix, "up_proj")) {
        return .{ .expert_idx = eid, .proj = .up };
    } else if (std.mem.eql(u8, suffix, "down") or std.mem.eql(u8, suffix, "down_proj")) {
        return .{ .expert_idx = eid, .proj = .down };
    }
    return null;
}

// Parse a TFP5 MoE shard into GPU-ready Tfq5ExpertMeta[num_experts].
// Automatically detects 3-projection gated MoE (e{eee}.{gate,up,down}) vs
// 2-projection Ergo MoE (e{eee}.{up,down}, has_gate = false).
pub fn parseMoeShardMetas(a: std.mem.Allocator, parsed: ParsedTfp5Shard) !ParsedMoeMetaLayout {
    var max_eid: ?u32 = null;
    var any_gate = false;
    var any_up = false;
    var any_down = false;

    for (parsed.metas) |m| {
        const ep = parseExpertTensorName(m.nameSlice()) orelse continue;
        if (max_eid == null or ep.expert_idx > max_eid.?) max_eid = ep.expert_idx;
        switch (ep.proj) {
            .gate => any_gate = true,
            .up => any_up = true,
            .down => any_down = true,
        }
    }
    if (max_eid == null or !any_up or !any_down) return error.Tfq5InvalidMoeLayout;

    const num_experts = std.math.add(u32, max_eid.?, 1) catch return error.Tfq5InvalidMoeLayout;
    const min_tensors = std.math.mul(usize, @as(usize, num_experts), if (any_gate) @as(usize, 3) else @as(usize, 2)) catch return error.Tfq5InvalidMoeLayout;
    if (parsed.metas.len < min_tensors) return error.Tfq5InvalidMoeLayout;
    const metas = try a.alloc(Tfq5ExpertMeta, num_experts);
    errdefer a.free(metas);
    for (metas) |*em| em.* = .{ .flags = if (any_gate) expert_flag_has_gate else 0 };

    const seen_mask = try a.alloc(u8, num_experts);
    defer a.free(seen_mask);
    @memset(seen_mask, 0);

    var hidden_size: u32 = 0;
    var moe_inter: u32 = 0;
    var orig_hidden: u32 = 0;
    var orig_inter: u32 = 0;

    for (parsed.metas) |m| {
        const ep = parseExpertTensorName(m.nameSlice()) orelse continue;
        if ((m.flags & flag_per_rowblk_rate) != 0) return error.Tfq5BadRate;
        if (!validRateX2(m.rate_x2)) return error.Tfq5BadRate;
        const em = &metas[ep.expert_idx];
        switch (ep.proj) {
            .gate => {
                if ((seen_mask[ep.expert_idx] & 1) != 0) return error.Tfq5DuplicateTensor;
                seen_mask[ep.expert_idx] |= 1;
                if (moe_inter == 0) {
                    moe_inter = m.R;
                    hidden_size = m.C;
                    orig_inter = m.orig_R;
                    orig_hidden = m.orig_C;
                } else if (m.R != moe_inter or m.C != hidden_size or m.orig_R != orig_inter or m.orig_C != orig_hidden) {
                    return error.Tfq5InvalidMoeLayout;
                }
                em.gate_rate_x2 = m.rate_x2;
                em.gate_word_off = m.word_off;
                em.gate_sc_off = m.sc_off;
                em.gate_su_off = m.su_off;
                em.gate_sv_off = m.sv_off;
            },
            .up => {
                if ((seen_mask[ep.expert_idx] & 2) != 0) return error.Tfq5DuplicateTensor;
                seen_mask[ep.expert_idx] |= 2;
                if (moe_inter == 0) {
                    moe_inter = m.R;
                    hidden_size = m.C;
                    orig_inter = m.orig_R;
                    orig_hidden = m.orig_C;
                } else if (m.R != moe_inter or m.C != hidden_size or m.orig_R != orig_inter or m.orig_C != orig_hidden) {
                    return error.Tfq5InvalidMoeLayout;
                }
                em.up_rate_x2 = m.rate_x2;
                em.up_word_off = m.word_off;
                em.up_sc_off = m.sc_off;
                em.up_su_off = m.su_off;
                em.up_sv_off = m.sv_off;
            },
            .down => {
                if ((seen_mask[ep.expert_idx] & 4) != 0) return error.Tfq5DuplicateTensor;
                seen_mask[ep.expert_idx] |= 4;
                if (hidden_size == 0) {
                    hidden_size = m.R;
                    moe_inter = m.C;
                    orig_hidden = m.orig_R;
                    orig_inter = m.orig_C;
                } else if (m.R != hidden_size or m.C != moe_inter or m.orig_R != orig_hidden or m.orig_C != orig_inter) {
                    return error.Tfq5InvalidMoeLayout;
                }
                em.down_rate_x2 = m.rate_x2;
                em.down_word_off = m.word_off;
                em.down_sc_off = m.sc_off;
                em.down_su_off = m.su_off;
                em.down_sv_off = m.sv_off;
            },
        }
    }

    const expected_mask: u8 = if (any_gate) 0b111 else 0b110;
    for (seen_mask) |sm| {
        if (sm != expected_mask) return error.Tfq5InvalidMoeLayout;
    }

    return .{
        .metas = metas,
        .num_experts = num_experts,
        .hidden_size = hidden_size,
        .moe_inter = moe_inter,
        .orig_hidden = orig_hidden,
        .orig_inter = orig_inter,
        .has_gate = any_gate,
    };
}

test {
    _ = @import("tfq5_shard_test.zig");
}

fn readMoeTestShard(a: std.mem.Allocator, metas: []const Tfp5TensorMeta) !void {
    const words: [3 * 1536]u32 = @splat(0);
    const bytes = try writeTfp5ShardBytes(a, metas, &.{ 0, 0, 0 }, &.{}, &words, &.{}, &.{});
    defer a.free(bytes);
    const parsed = try parseTfp5Bytes(bytes, true);
    const layout = try parseMoeShardMetas(a, parsed);
    defer a.free(layout.metas);
}

test "MoE projections agree on original dimensions" {
    const a = std.testing.allocator;
    var metas: [3]Tfp5TensorMeta = undefined;
    for (&metas, 0..) |*m, i| {
        m.* = .{
            .R = 128,
            .C = 128,
            .orig_R = if (i == 2) 64 else 96,
            .orig_C = if (i == 2) 96 else 64,
            .rate_x2 = 6,
            .word_off = i * 1536,
            .word_count = 1536,
            .sc_off = @intCast(i),
        };
    }
    try metas[0].setName("e0.gate");
    try metas[1].setName("e0.up");
    try metas[2].setName("e0.down");
    try readMoeTestShard(a, &metas);
    for (0..metas.len) |i| {
        var wrong_rows = metas;
        wrong_rows[i].orig_R -= 1;
        try std.testing.expectError(error.Tfq5InvalidMoeLayout, readMoeTestShard(a, &wrong_rows));
        var wrong_cols = metas;
        wrong_cols[i].orig_C -= 1;
        try std.testing.expectError(error.Tfq5InvalidMoeLayout, readMoeTestShard(a, &wrong_cols));
    }
    var rev = [3]Tfp5TensorMeta{ metas[2], metas[1], metas[0] };
    rev[2].orig_R -= 1;
    try std.testing.expectError(error.Tfq5InvalidMoeLayout, readMoeTestShard(a, &rev));
    rev = .{ metas[2], metas[1], metas[0] };
    rev[2].orig_C -= 1;
    try std.testing.expectError(error.Tfq5InvalidMoeLayout, readMoeTestShard(a, &rev));
}

fn rowblkPairShard(a: std.mem.Allocator, second_rel: u64) ![]u8 {
    const writeRowblkMeta = @import("tfq5_format.zig").writeRowblkMeta;
    var bm: [64]u8 = @splat(0);
    _ = try writeRowblkMeta(&.{6}, 1, bm[0..24]);
    _ = try writeRowblkMeta(&.{6}, 1, bm[@intCast(second_rel)..][0..24]);
    var metas: [2]Tfp5TensorMeta = undefined;
    for (&metas, 0..) |*m, i| {
        m.* = .{ .R = 128, .C = 128, .orig_R = 128, .orig_C = 128, .rate_x2 = 0, .flags = flag_per_rowblk_rate, .sc_off = @intCast(i), .word_off = i * 1536, .word_count = 1536 };
    }
    try metas[0].setName("layers.0.mlp.up_proj");
    try metas[1].setName("layers.0.mlp.down_proj");
    const words: [2 * 1536]u32 = @splat(0x5a5a5a5a);
    return writeTfp5ShardBytes(a, &metas, &.{ 0x3c00, 0x3c00 }, &.{}, &words, bm[0 .. second_rel + 24], &.{ 0, second_rel });
}

test "row-block metadata the kernels would read with misaligned u64 loads is refused" {
    const a = std.testing.allocator;
    for ([_]u64{ 24, 32 }) |rel| {
        const ok = try rowblkPairShard(a, rel);
        defer a.free(ok);
        const parsed = try parseTfp5Bytes(ok, true);
        try std.testing.expectEqual(@as(u64, 0), (parsed.metas[1].block_meta_off - parsed.metas[0].block_meta_off) % 8);
    }
    // 28 bytes after the first: the GPU copy starts at the first block, so the second u64 table is off by 4.
    for ([_]u64{ 25, 28, 31 }) |rel| {
        const bad = try rowblkPairShard(a, rel);
        defer a.free(bad);
        try std.testing.expectError(error.Tfq5BadRowblkMeta, parseTfp5Bytes(bad, true));
    }
}
