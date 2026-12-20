//! Lossless C12 ("SC12") BF16 exponent-mantissa codec with 0-ULP roundtrip across all u16 values.

const std = @import("std");

pub const MAGIC: u32 = 0x32314353; // "SC12" LE
pub const VERSION: u16 = 1;
pub const FLAGS: u16 = 0;

pub const Error = error{
    InvalidArg,
    BadMagic,
    Overflow,
    Truncated,
};

pub const Header = struct {
    n_elems: usize,
    n_blocks: usize,
    base_exp: []const u8,
    delta4: []const u8,
    sign_mant: []const u8,
    esc_exps: []const u8,
};

fn checkedFixedPrefix(n_elems: usize, n_blocks: usize) Error!usize {
    const d4 = std.math.mul(usize, n_blocks, 16) catch return error.Overflow;
    var acc: usize = 16;
    acc = std.math.add(usize, acc, n_blocks) catch return error.Overflow;
    acc = std.math.add(usize, acc, d4) catch return error.Overflow;
    acc = std.math.add(usize, acc, n_elems) catch return error.Overflow;
    return std.math.add(usize, acc, 4) catch return error.Overflow;
}

fn blockCount(n_elems: usize) Error!usize {
    const padded = std.math.add(usize, n_elems, 31) catch return error.Overflow;
    return padded / 32;
}

pub fn maxBytes(n_elems: usize) Error!usize {
    if (n_elems == 0) return 20;
    const n_blocks = ((n_elems - 1) / 32) + 1;
    const prefix = try checkedFixedPrefix(n_elems, n_blocks);
    return std.math.add(usize, prefix, n_elems) catch return error.Overflow;
}

pub fn isMagic(blob: []const u8) bool {
    return blob.len >= 4 and std.mem.readInt(u32, blob[0..4], .little) == MAGIC;
}

pub fn checkedEscCount(esc_pos: usize) Error!u32 {
    return std.math.cast(u32, esc_pos) orelse return error.Overflow;
}

pub fn checkedEscAdd(esc_pos: u32, delta: u32) Error!u32 {
    return std.math.add(u32, esc_pos, delta) catch return error.Overflow;
}

pub fn parse(blob: []const u8) Error!Header {
    if (blob.len < 20) return error.InvalidArg;
    const magic = std.mem.readInt(u32, blob[0..4], .little);
    const version = std.mem.readInt(u16, blob[4..6], .little);
    const flags = std.mem.readInt(u16, blob[6..8], .little);
    const ne64 = std.mem.readInt(u64, blob[8..16], .little);
    if (magic != MAGIC or version != VERSION or flags != FLAGS) return error.BadMagic;
    const n_elems = std.math.cast(usize, ne64) orelse return error.InvalidArg;
    if (n_elems == 0) return error.InvalidArg;
    const n_blocks = try blockCount(n_elems);
    const fixed_prefix = try checkedFixedPrefix(n_elems, n_blocks);
    if (blob.len < fixed_prefix) return error.Truncated;

    const base_exp = blob[16 .. 16 + n_blocks];
    const delta4_off = 16 + n_blocks;
    const delta4 = blob[delta4_off .. delta4_off + n_blocks * 16];
    const sm_off = delta4_off + n_blocks * 16;
    const sign_mant = blob[sm_off .. sm_off + n_elems];
    const esc_cnt_off = sm_off + n_elems;
    const esc_count = std.math.cast(usize, std.mem.readInt(u32, blob[esc_cnt_off..][0..4], .little)) orelse return error.Overflow;
    const esc_off = esc_cnt_off + 4;
    if (esc_count > blob.len - esc_off) return error.Truncated;

    return .{
        .n_elems = n_elems,
        .n_blocks = n_blocks,
        .base_exp = base_exp,
        .delta4 = delta4,
        .sign_mant = sign_mant,
        .esc_exps = blob[esc_off .. esc_off + esc_count],
    };
}

/// Encodes BF16 words into SC12 format using 4-bit exponent deltas (14=exp 0, 15=8-bit escape).
pub fn encode(bf16_in: []const u16, out_blob: []u8) Error!usize {
    const n_elems = bf16_in.len;
    if (n_elems == 0) return error.InvalidArg;
    const n_blocks = try blockCount(n_elems);
    const fixed_prefix = try checkedFixedPrefix(n_elems, n_blocks);
    if (out_blob.len < fixed_prefix) return error.Overflow;

    std.mem.writeInt(u32, out_blob[0..4], MAGIC, .little);
    std.mem.writeInt(u16, out_blob[4..6], VERSION, .little);
    std.mem.writeInt(u16, out_blob[6..8], FLAGS, .little);
    std.mem.writeInt(u64, out_blob[8..16], @intCast(n_elems), .little);

    const base_exps = out_blob[16 .. 16 + n_blocks];
    const delta4 = out_blob[16 + n_blocks .. 16 + n_blocks + n_blocks * 16];
    const sign_mant = out_blob[16 + n_blocks + n_blocks * 16 .. 16 + n_blocks + n_blocks * 16 + n_elems];
    const esc_cnt_p = out_blob[fixed_prefix - 4 .. fixed_prefix];
    const esc_buf = out_blob[fixed_prefix..];

    var esc_pos: usize = 0;
    for (0..n_blocks) |b| {
        const base_i = b * 32;
        const lim = @min(@as(usize, 32), n_elems - base_i);
        var max_e: u8 = 0;
        for (0..lim) |i| {
            const e: u8 = @truncate(bf16_in[base_i + i] >> 7);
            if (e > max_e and e < 255) max_e = e;
        }
        base_exps[b] = max_e;

        const d4_blk = delta4[b * 16 ..][0..16];
        @memset(d4_blk, 0);
        for (0..lim) |i| {
            const w = bf16_in[base_i + i];
            const e: u8 = @truncate(w >> 7);
            sign_mant[base_i + i] = @as(u8, @truncate((w >> 8) & 0x80)) | @as(u8, @truncate(w & 0x7F));
            var nib: u8 = undefined;
            if (e == 0) {
                nib = 14;
            } else if (e <= max_e and (max_e - e) <= 13) {
                nib = max_e - e;
            } else {
                nib = 15;
                if (esc_pos >= esc_buf.len or esc_pos >= std.math.maxInt(u32)) return error.Overflow;
                esc_buf[esc_pos] = e;
                esc_pos += 1;
            }
            if ((i & 1) != 0) {
                d4_blk[i >> 1] |= (nib << 4);
            } else {
                d4_blk[i >> 1] |= nib;
            }
        }
    }

    const esc_count_u32 = try checkedEscCount(esc_pos);
    std.mem.writeInt(u32, esc_cnt_p[0..4], esc_count_u32, .little);
    return std.math.add(usize, fixed_prefix, esc_pos) catch return error.Overflow;
}

pub fn decode(blob: []const u8, out_bf16: []u16) Error!void {
    const h = try parse(blob);
    if (out_bf16.len != h.n_elems) return error.InvalidArg;

    var esc_pos: usize = 0;
    for (0..h.n_blocks) |b| {
        const base_i = b * 32;
        const lim = @min(@as(usize, 32), h.n_elems - base_i);
        const max_e = h.base_exp[b];
        const d4_blk = h.delta4[b * 16 ..][0..16];
        for (0..lim) |i| {
            const byte_d = d4_blk[i >> 1];
            const nib: u8 = if ((i & 1) != 0) (byte_d >> 4) else (byte_d & 0x0F);
            const exp: u8 = if (nib <= 13) blk: {
                if (nib > max_e) return error.InvalidArg;
                break :blk max_e - nib;
            } else if (nib == 14)
                0
            else blk: {
                if (esc_pos >= h.esc_exps.len) return error.InvalidArg;
                const e = h.esc_exps[esc_pos];
                esc_pos += 1;
                break :blk e;
            };
            const sm = h.sign_mant[base_i + i];
            out_bf16[base_i + i] = (@as(u16, sm & 0x80) << 8) | (@as(u16, exp) << 7) | @as(u16, sm & 0x7F);
        }
    }
    if (esc_pos != h.esc_exps.len) return error.InvalidArg;
}

/// Decodes contiguous rows [row_lo, row_lo + row_len) of a [rows, cols] SC12 matrix (cols % 32 == 0).
pub fn decodeRowSlice(blob: []const u8, cols: usize, row_lo: usize, row_len: usize, out_bf16: []u16) Error!void {
    const h = try parse(blob);
    if (cols == 0 or (cols % 32) != 0 or (h.n_elems % cols) != 0) return error.InvalidArg;
    const total_rows = h.n_elems / cols;
    const row_end = std.math.add(usize, row_lo, row_len) catch return error.Overflow;
    const need_out = std.math.mul(usize, row_len, cols) catch return error.Overflow;
    if (row_end > total_rows or out_bf16.len != need_out) return error.InvalidArg;

    const bpr = cols / 32;
    const b_start = row_lo * bpr;
    const b_end = row_end * bpr;

    var esc_pos: usize = 0;
    for (0..b_start) |b| {
        for (h.delta4[b * 16 ..][0..16]) |byte_d| {
            if ((byte_d & 0x0F) == 15) esc_pos += 1;
            if ((byte_d >> 4) == 15) esc_pos += 1;
        }
    }

    for (b_start..b_end) |b| {
        const src_i0 = b * 32;
        const dst_i0 = (b - b_start) * 32;
        const max_e = h.base_exp[b];
        const d4_blk = h.delta4[b * 16 ..][0..16];
        for (0..32) |i| {
            const byte_d = d4_blk[i >> 1];
            const nib: u8 = if ((i & 1) != 0) (byte_d >> 4) else (byte_d & 0x0F);
            const exp: u8 = if (nib <= 13) blk: {
                if (nib > max_e) return error.InvalidArg;
                break :blk max_e - nib;
            } else if (nib == 14)
                0
            else blk: {
                if (esc_pos >= h.esc_exps.len) return error.InvalidArg;
                const e = h.esc_exps[esc_pos];
                esc_pos += 1;
                break :blk e;
            };
            const sm = h.sign_mant[src_i0 + i];
            out_bf16[dst_i0 + i] = (@as(u16, sm & 0x80) << 8) | (@as(u16, exp) << 7) | @as(u16, sm & 0x7F);
        }
    }
}

/// Computes starting escape indices in esc_exps for each row of a [rows, cols] SC12 matrix.
pub fn buildRowEscOffsets(blob: []const u8, rows: usize, cols: usize, out_row_esc: []u32) Error!void {
    const h = try parse(blob);
    const total = std.math.mul(usize, rows, cols) catch return error.Overflow;
    if (cols == 0 or (cols % 32) != 0 or total != h.n_elems or out_row_esc.len != rows) return error.InvalidArg;
    const bpr = cols / 32;
    var esc_pos: u32 = 0;
    for (0..rows) |r| {
        out_row_esc[r] = esc_pos;
        const b0 = r * bpr;
        for (b0..b0 + bpr) |b| {
            for (h.delta4[b * 16 ..][0..16]) |byte_d| {
                if ((byte_d & 0x0F) == 15) esc_pos = try checkedEscAdd(esc_pos, 1);
                if ((byte_d >> 4) == 15) esc_pos = try checkedEscAdd(esc_pos, 1);
            }
        }
    }
    if (esc_pos != h.esc_exps.len) return error.InvalidArg;
}
