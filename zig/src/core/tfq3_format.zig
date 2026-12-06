//! TFQ3's on-disk records, wire constants and shared arithmetic, one copy; each backend keeps its checks and loaders.
const std = @import("std");
pub const tfq4 = @import("tfq4_format.zig");
pub const tfq5 = @import("tfq5_format.zig");
pub const tfq6 = @import("tfq6_format.zig");
pub const tfq6_moe_layout = @import("tfq6_moe_layout.zig");
pub const tfq_tp = @import("tfq_tp.zig");
pub const row_signs = @import("tfq3_row_signs.zig");
pub const ranges = @import("tfq_ranges.zig");

pub const magic_layer: u32 = 0x57504654; // "TFPW": layer_NN.tffpw and mtp_00.tffpw, routed experts
pub const magic_nonmoe: u32 = 0x4E504654; // "TFPN": nonmoe.tffpw and dense shards
pub const magic_tables: u32 = 0x33565750; // "PWV3": pw_v3_tables.bin
pub const format_version: u32 = 3;
/// The boundary a GPU section (scales, weights) starts on in a published file.
pub const section_align: usize = 16384;
/// The kernels' whole table: magic, version, six affine floats, padding, three LUTs and three c64 tables.
pub const tables_bytes: usize = 10816;
/// A published pw_v3_tables.bin: the table padded to one section.
pub const tables_file_bytes: usize = 16384;

/// A TFPW file's header: one layer's routed experts, their sections and the converter's tag.
pub const LayerHeader = extern struct {
    magic: u32,
    version: u32,
    layer_idx: u32,
    num_experts: u32,
    num_tensors: u32,
    hidden_size: u32,
    moe_inter: u32,
    reserved0: u32,
    raw_fp8_bytes: u64,
    stream_words: u64,
    scale_halfs: u64,
    off_meta: u64,
    off_scales: u64,
    off_weights: u64,
    reserved1: [4]u64,
    meta_tag: [32]u8,
};

/// One routed expert's record in a TFPW file: its width and the gate, up and down offsets into both sections.
pub const ExpertMeta = extern struct {
    b_bits: u32,
    heat_rank: u32,
    gate_word_off: u64,
    up_word_off: u64,
    down_word_off: u64,
    gate_sc_off: u32,
    up_sc_off: u32,
    down_sc_off: u32,
    gate_snr_db: f32,
    up_snr_db: f32,
    down_snr_db: f32,
    reserved: [2]u32,
};

/// A TFPN file's header: its dense tensor records and both sections' extents.
pub const NonMoeHeader = extern struct {
    magic: u32,
    version: u32,
    num_tensors: u32,
    pad0: u32,
    off_meta: u64,
    off_scales: u64,
    off_weights: u64,
    total_scale_halfs: u64,
    total_weight_words: u64,
    pad1: u64,
};

/// A byte range of a file: [off, off + len).
pub const Span = struct { off: usize, len: usize };

/// Words of an R x C matrix at `bits`: floor(R * C * bits / 32), checked R * C first; null when a product overflows.
pub fn checkedMatWords(r: usize, c: usize, bits: usize) ?usize {
    const rc = std.math.mul(usize, r, c) catch return null;
    const all = std.math.mul(usize, rc, bits) catch return null;
    return all / 32;
}

/// A width the routed kernels decode: 3, 4 or 5 bits (each backend's dense rule may admit fewer).
pub fn validBits(bits: u32) bool {
    return bits == 3 or bits == 4 or bits == 5;
}

/// A 4-bit matrix whose words start off 16 bytes: the kernels read 4-bit words four at a time as uint4.
pub fn uint4Misaligned(bits: u32, word_off: u64) bool {
    return bits == 4 and word_off % 4 != 0;
}

/// Whether two non-empty spans share a byte or one starts inside the first `head` bytes; each end must fit usize.
pub fn overlaps(head: usize, spans: []const Span) bool {
    for (spans, 0..) |a, i| {
        if (a.len == 0) continue;
        if (a.off < head) return true;
        for (spans[i + 1 ..]) |b| if (b.len > 0 and a.off < b.off + b.len and b.off < a.off + a.len) return true;
    }
    return false;
}

const Experts = struct { meta: []const u8, hidden: usize, inter: usize };

fn expertRanges(e: Experts, i: usize) [6]ranges.Range {
    const m = std.mem.bytesToValue(ExpertMeta, e.meta[i * @sizeOf(ExpertMeta) ..][0..@sizeOf(ExpertMeta)]);
    const gu = checkedMatWords(e.inter, e.hidden, m.b_bits) orelse 0;
    const dn = checkedMatWords(e.hidden, e.inter, m.b_bits) orelse 0;
    const s = (e.inter / 128) * (e.hidden / 128);
    return .{
        .{ .section = 0, .off = m.gate_word_off, .len = gu }, .{ .section = 0, .off = m.up_word_off, .len = gu }, .{ .section = 0, .off = m.down_word_off, .len = dn },
        .{ .section = 1, .off = m.gate_sc_off, .len = s },    .{ .section = 1, .off = m.up_sc_off, .len = s },    .{ .section = 1, .off = m.down_sc_off, .len = s },
    };
}

/// The first of `experts` bounded records in `meta` whose words or scales partly share its own or an earlier one's.
pub fn sharedExpert(meta: []const u8, experts: usize, hidden: usize, inter: usize) ?usize {
    return ranges.firstShared(experts, Experts{ .meta = meta, .hidden = hidden, .inter = inter }, 6, expertRanges);
}

comptime {
    std.debug.assert(@sizeOf(LayerHeader) == 144);
    std.debug.assert(@sizeOf(ExpertMeta) == 64);
    std.debug.assert(@sizeOf(NonMoeHeader) == 64);
}

/// Whether `bits` is valid in a hybrid `TFPW` v3 MoE shard (`2`/`225` TFQ4 E8P or `3`/`4`/`5` TFQ3).
pub fn validTfpwBits(bits: u32) bool {
    return tfq4.isValidHybridBits(bits);
}

/// Packed `u32` weight word count for a hybrid `TFPW` `[r, c]` matrix (`b_bits in {2, 225, 3, 4, 5}`).
pub fn matWords(r: u32, c: u32, bits: u32) tfq4.Error!u64 {
    return tfq4.hybridMatWords(r, c, bits);
}

test {
    _ = @import("tfq3_format_test.zig");
    _ = tfq4;
    _ = tfq5;
    _ = tfq_tp;
    _ = ranges;
    _ = @import("tfq3_arith_test.zig");
}

test {
    _ = @import("tfq3_row_signs_test.zig");
    // the TFQ6 expert layout's own checks; tfq6_format.zig has its own step
    _ = tfq6_moe_layout;
}
