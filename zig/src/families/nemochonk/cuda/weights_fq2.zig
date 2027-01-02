//! FITQ 2.0 stream shape checks, lossless word pairing, and expert slab sizing helpers for CUDA NemoChonk.
const std = @import("std");
const shards_mod = @import("shards.zig");

const Shards = shards_mod.Shards;

pub const StemKind = enum { none, exl3, fq2 };

/// Verify fused dense group is uniformly none, EXL3, or FITQ 2.0 (rejects mixed groups in any order).
pub fn checkFusedStemKinds(kinds: []const StemKind) error{ TensorShape, MixedExl3FusedGroup }!StemKind {
    if (kinds.len == 0) return error.TensorShape;
    const first = kinds[0];
    for (kinds[1..]) |k| if (k != first) return error.MixedExl3FusedGroup;
    return first;
}

/// Validate rank-3 FITQ 2.0 stream dimensions (fq3 dense=24 words -> 103, fq2p5 MoE=20 words -> 125).
pub fn validateFq2StreamShape(rank: u8, shape: [4]u32, full_N: u32, full_K: u32, is_moe: bool) error{TensorShape}!u8 {
    if (full_N < 128 or full_N % 128 != 0 or full_K < 128 or full_K % 128 != 0) return error.TensorShape;
    if (rank != 3 or shape[0] != full_K / 16 or shape[1] != full_N / 16) return error.TensorShape;
    if (is_moe) return if (shape[2] == 20) 125 else error.TensorShape;
    return if (shape[2] == 24) 103 else error.TensorShape;
}

/// Interleave paired half-ring and half-fine u32 words inside one FITQ 2.0 tile for ld_nc2 pair loads.
pub fn pairWordsTile(dst: []u8, src: []const u8, words: usize, ring: usize) void {
    std.debug.assert(ring <= words and ring % 2 == 0 and (words - ring) % 2 == 0);
    std.debug.assert(src.len == words * 4 and dst.len == words * 4);
    const r_half = ring / 2;
    for (0..r_half) |i| {
        @memcpy(dst[(2 * i) * 4 ..][0..4], src[i * 4 ..][0..4]);
        @memcpy(dst[(2 * i + 1) * 4 ..][0..4], src[(r_half + i) * 4 ..][0..4]);
    }
    const f_half = (words - ring) / 2;
    for (0..f_half) |i| {
        @memcpy(dst[(ring + 2 * i) * 4 ..][0..4], src[(ring + i) * 4 ..][0..4]);
        @memcpy(dst[(ring + 2 * i + 1) * 4 ..][0..4], src[(ring + f_half + i) * 4 ..][0..4]);
    }
}

/// In-place tile-wise word pairing across a contiguous FITQ 2.0 stream buffer.
pub fn pairWordsBufferInPlace(buf: []u8, words: usize, ring: usize) void {
    const tile_b = words * 4;
    var tmp: [256]u8 = undefined;
    std.debug.assert(tile_b > 0 and tile_b <= tmp.len and buf.len % tile_b == 0);
    var off: usize = 0;
    while (off < buf.len) : (off += tile_b) {
        @memcpy(tmp[0..tile_b], buf[off..][0..tile_b]);
        pairWordsTile(buf[off..][0..tile_b], tmp[0..tile_b], words, ring);
    }
}

pub fn checkedAlign256(n: usize) !usize {
    const bumped = try std.math.add(usize, n, 255);
    return bumped & ~@as(usize, 255);
}

pub const ValidActiveI = struct {
    active: u32,
    padded: u32,
};

// Validate a signed little-endian I32 active_i entry and its 128-wide padded expert width against moe_inter.
pub fn validateActiveI(raw_le_bytes: *const [4]u8, moe_inter: u32) !ValidActiveI {
    if (moe_inter < 128 or moe_inter % 128 != 0) return error.InvalidExl3ActiveInter;
    const signed = std.mem.readInt(i32, raw_le_bytes, .little);
    if (signed < 0) return error.InvalidExl3ActiveInter;
    const act: u32 = @intCast(signed);
    if (act > moe_inter) return error.InvalidExl3ActiveInter;
    const rounded = try std.math.add(u32, act, 127);
    const pad: u32 = @max(@as(u32, 128), (rounded / 128) * 128);
    if (pad > moe_inter) return error.InvalidExl3ActiveInter;
    return .{ .active = act, .padded = pad };
}

/// Compute checked 256B-aligned slab byte size for one pruned EXL3 (sv_elem_b=2) or FITQ 2.0 (4) expert.
pub fn checkedExpertSlabBytesEx(latent: u32, padded: u32, tile_b: usize, sv_elem_b: usize) !usize {
    if (latent < 128 or latent % 128 != 0 or padded < 128 or padded % 128 != 0 or tile_b == 0) {
        return error.InvalidExl3ActiveInter;
    }
    if (sv_elem_b != 2 and sv_elem_b != 4) return error.InvalidExl3ActiveInter;
    const tr_tiles = try std.math.mul(usize, latent / 16, padded / 16);
    const tr_aligned = try checkedAlign256(try std.math.mul(usize, tr_tiles, tile_b));
    const pad_sv = try checkedAlign256(try std.math.mul(usize, padded, sv_elem_b));
    const pad_su = try checkedAlign256(try std.math.mul(usize, padded, 2));
    const lat_sv = try checkedAlign256(try std.math.mul(usize, latent, sv_elem_b));
    var total: usize = 0;
    for ([_]usize{ tr_aligned, tr_aligned, pad_sv, pad_su, lat_sv }) |sz| total = try std.math.add(usize, total, sz);
    return total;
}

/// Probe either `.trellis` (EXL3) or `.fq2_streams` (FITQ 2.0), failing closed if both exist.
pub fn probeQuantTensor(shards: *const Shards, tr_name: []const u8, fq_name: []const u8) !?struct { loc: shards_mod.TensorLoc, is_fq2: bool } {
    const tr = try shards.getOptional(tr_name, .i16, &.{});
    const fq = try shards.getOptional(fq_name, .i32, &.{});
    if (tr != null and fq != null) return error.TensorShape;
    if (tr) |loc| return .{ .loc = loc, .is_fq2 = false };
    if (fq) |loc| return .{ .loc = loc, .is_fq2 = true };
    return null;
}
