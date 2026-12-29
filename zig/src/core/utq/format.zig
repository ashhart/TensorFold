//! Frozen `utq.v1` arithmetic: TILE_32x8 LSB-first ring unpack, hash lookup, FWHT-128, L1/L2 reference decode.

const std = @import("std");
const luts = @import("luts.zig");

pub const schema_version: []const u8 = "utq.v1";
pub const max_reader_version: u32 = 1;
pub const mul_const: u32 = 0x6B859E4D;
pub const align_16k: usize = 16384;
pub const tile_rows: usize = 32;
pub const tile_cols: usize = 8;
pub const hadamard_block: usize = 128;
pub const scale_factor: f64 = 128.0;
pub const bit_order: []const u8 = "lsb_ring";
pub const tile_shape: []const u8 = "32x8";
pub const signs_dtype: []const u8 = "packed_1bit_u32";

pub const inv_sqrt_128_f64: f64 = 1.0 / @sqrt(128.0);
pub const inv_128_f32: f32 = 1.0 / 128.0;
pub const inv_128_f64: f64 = 1.0 / 128.0;

pub const Kind = enum {
    dense,
    moe,
    embedding,

    pub fn parse(s: []const u8) ?Kind {
        if (std.mem.eql(u8, s, "dense")) return .dense;
        if (std.mem.eql(u8, s, "moe")) return .moe;
        if (std.mem.eql(u8, s, "embedding")) return .embedding;
        return null;
    }
};

pub const embed_leaf_names = [_][]const u8{
    "embed_tokens",
    "tok_embeddings",
    "word_embeddings",
    "wte",
    "embed_in",
};

/// Resolves canonical `utq.v1` tensor kind (`kind_map_json` takes precedence, else 4D MoE / embed leaf / dense).
pub fn inferKind(prefix: []const u8, is_moe: bool, explicit: ?Kind) Kind {
    if (explicit) |k| return k;
    if (is_moe) return .moe;
    const leaf = if (std.mem.lastIndexOfScalar(u8, prefix, '.')) |dot| prefix[dot + 1 ..] else prefix;
    for (embed_leaf_names) |ename| {
        if (std.mem.eql(u8, leaf, ename)) return .embedding;
    }
    return .dense;
}

pub const known_features = [_][]const u8{
    "lsb_ring",
    "packed_1bit_u32_signs",
    "embedding",
    "per_expert_bpw",
    "tied_weights",
};

/// Returns true iff `feat` is one of the frozen `utq.v1` feature identifiers.
pub fn isKnownFeature(feat: []const u8) bool {
    for (known_features) |known| {
        if (std.mem.eql(u8, feat, known)) return true;
    }
    return false;
}

/// Bit-ring extraction coordinates for one lane (`0..31`) in a `TILE_32x8` block.
pub const LaneBitSpec = struct {
    word_idx: u8,
    bit_off: u6,
    ke: u6,
    ko: u6,
};

/// Computes the exact ring-buffer word index and bit shift for `(bpw_x2, lane)` per SPEC §4.
pub fn laneBitSpec(bpw_x2: u8, lane: u5) LaneBitSpec {
    const ke: u6 = @intCast(bpw_x2 >> 1);
    const ko: u6 = @intCast((bpw_x2 + 1) >> 1);
    const b0: u32 = 16 + 4 * @as(u32, lane) * @as(u32, bpw_x2) + @as(u32, ke);
    return .{
        .word_idx = @intCast(b0 >> 5),
        .bit_off = @intCast(b0 & 31),
        .ke = ke,
        .ko = ko,
    };
}

/// Returns the 32-bit word count per `TILE_32x8` tile (`4 * bpw_x2`).
pub fn tileWords(bpw_x2: u8) usize {
    return @as(usize, bpw_x2) * 4;
}

/// Extracts the 8 16-bit trellis states for `lane` (`0..31`) from a `TILE_32x8` slice (`nw == 4 * bpw_x2`).
pub fn unpackTileLaneStates(tile_u32: []const u32, bpw_x2: u8, lane: u5) [8]u16 {
    const nw = tileWords(bpw_x2);
    std.debug.assert(tile_u32.len == nw);
    const spec = laneBitSpec(bpw_x2, lane);
    const w0: u64 = ringWord(tile_u32, nw, spec.word_idx);
    const w1: u64 = ringWord(tile_u32, nw, spec.word_idx + 1);
    const w2: u64 = ringWord(tile_u32, nw, spec.word_idx + 2);
    return laneStates(bpw_x2, spec, w0, w1, w2);
}

inline fn laneStates(bpw_x2: u8, spec: LaneBitSpec, w0: u64, w1: u64, w2: u64) [8]u16 {
    const lo64: u64 = w0 | (w1 << 32);
    const bits: u64 = if (spec.bit_off == 0)
        lo64
    else
        (lo64 >> spec.bit_off) | (w2 << @as(u6, @intCast(64 - @as(u7, spec.bit_off))));

    var states: [8]u16 = undefined;
    for (0..4) |pair| {
        const sh0: u6 = @intCast(pair * bpw_x2);
        const sh1: u6 = @intCast(pair * bpw_x2 + spec.ko);
        states[2 * pair] = @truncate(bits >> sh0);
        states[2 * pair + 1] = @truncate(bits >> sh1);
    }
    return states;
}

inline fn ringWord(tile_u32: []const u32, nw: usize, idx: usize) u32 {
    if (idx == 0) return tile_u32[nw - 1];
    if (idx <= nw) return tile_u32[idx - 1];
    return 0;
}

/// Maps a 16-bit trellis state to its codebook LUT index via multiplicative hash.
pub inline fn hashIndex(state: u16, cb: luts.CodebookId) usize {
    const prod: u32 = @as(u32, state) *% mul_const;
    return @intCast(prod >> cb.shift());
}

/// Applies orthonormal Sylvester FWHT-128 in-place to every 128-element block (FP64).
pub fn fwht128BlocksF64(vec: []f64) !void {
    if (vec.len % hadamard_block != 0) return error.InvalidKAlignment;
    var blk: usize = 0;
    while (blk < vec.len) : (blk += hadamard_block) {
        var step: usize = 1;
        while (step < hadamard_block) : (step <<= 1) {
            var base: usize = blk;
            while (base < blk + hadamard_block) : (base += step * 2) {
                for (0..step) |i| {
                    const a = vec[base + i];
                    const b = vec[base + i + step];
                    vec[base + i] = a + b;
                    vec[base + i + step] = a - b;
                }
            }
        }
        for (vec[blk .. blk + hadamard_block]) |*v| v.* *= inv_sqrt_128_f64;
    }
}

/// Returns the sign `+1.0` (bit=0) or `-1.0` (bit=1) for column `k` from packed `U32` `signs`.
pub inline fn signsSignF64(signs_bytes: []const u8, k: usize) f64 {
    const word = std.mem.readInt(u32, signs_bytes[(k >> 5) * 4 ..][0..4], .little);
    const bit: u1 = @truncate(word >> @as(u5, @intCast(k & 31)));
    return if (bit == 1) -1.0 else 1.0;
}

pub const DecodedL1 = struct {
    q_i8: []i8,
    w_rot_le: []u8,

    pub fn deinit(self: DecodedL1, gpa: std.mem.Allocator) void {
        gpa.free(self.q_i8);
        gpa.free(self.w_rot_le);
    }
};

/// Decodes L1 exact signed `int8` code plane and IEEE-754 LE FP32 `W_rot` (`-0.0` canonicalized to `+0.0`).
pub fn decodeCodesAndWrot(
    gpa: std.mem.Allocator,
    tw_bytes: []const u8,
    scales_bytes: []const u8,
    experts: usize,
    n_rt: usize,
    n_cb: usize,
    bpw_x2: u8,
    cb: luts.CodebookId,
) !DecodedL1 {
    if (!luts.validRateCodebook(bpw_x2, cb)) return error.InvalidRateCodebook;
    const nw = tileWords(bpw_x2);
    const n_rows = std.math.mul(usize, n_rt, tile_rows) catch return error.InvalidPayloadSize;
    const k_cols = std.math.mul(usize, n_cb, tile_cols) catch return error.InvalidPayloadSize;
    const e_rows = std.math.mul(usize, experts, n_rows) catch return error.InvalidPayloadSize;
    const total = std.math.mul(usize, e_rows, k_cols) catch return error.InvalidPayloadSize;
    const w_bytes = std.math.mul(usize, total, 4) catch return error.InvalidPayloadSize;
    const tiles_n = std.math.mul(usize, std.math.mul(usize, experts, n_rt) catch return error.InvalidPayloadSize, n_cb) catch return error.InvalidPayloadSize;
    const tw_expected = std.math.mul(usize, tiles_n, nw * 4) catch return error.InvalidPayloadSize;
    const sr_expected = std.math.mul(usize, e_rows, 4) catch return error.InvalidPayloadSize;
    if (tw_bytes.len != tw_expected) return error.InvalidPayloadSize;
    if (scales_bytes.len != sr_expected) return error.InvalidPayloadSize;

    const q_out = try gpa.alloc(i8, total);
    errdefer gpa.free(q_out);
    const w_out = try gpa.alloc(u8, w_bytes);
    errdefer gpa.free(w_out);

    const lut = luts.slice(cb);
    var tile_buf: [48]u32 = undefined;
    const tile_u32 = tile_buf[0..nw];

    for (0..experts) |e| {
        for (0..n_rt) |rt| {
            for (0..n_cb) |cb_i| {
                const tile_word_off = ((e * n_rt + rt) * n_cb + cb_i) * nw;
                const tile_raw = tw_bytes[tile_word_off * 4 ..][0 .. nw * 4];
                for (0..nw) |w| tile_u32[w] = std.mem.readInt(u32, tile_raw[w * 4 ..][0..4], .little);
                for (0..tile_rows) |lane| {
                    const states = unpackTileLaneStates(tile_u32, bpw_x2, @intCast(lane));
                    const r = rt * tile_rows + lane;
                    const sr_bits = std.mem.readInt(u32, scales_bytes[(e * n_rows + r) * 4 ..][0..4], .little);
                    const sr: f32 = @bitCast(sr_bits);
                    const row_off = (e * n_rows + r) * k_cols + cb_i * tile_cols;
                    for (0..tile_cols) |c| {
                        const q: i8 = lut[hashIndex(states[c], cb)];
                        q_out[row_off + c] = q;
                        const w_raw: f32 = (@as(f32, @floatFromInt(q)) * inv_128_f32) * sr;
                        const w_canon: f32 = if (w_raw == 0.0) 0.0 else w_raw;
                        std.mem.writeInt(u32, w_out[(row_off + c) * 4 ..][0..4], @bitCast(w_canon), .little);
                    }
                }
            }
        }
    }
    return .{ .q_i8 = q_out, .w_rot_le = w_out };
}

/// Exact FP64 L2 reference matvec `y[0..eff_n] = W[expert_idx] @ x_pad` per SPEC §4.
pub fn refMatvecF64(
    gpa: std.mem.Allocator,
    q_i8: []const i8,
    scales_bytes: []const u8,
    signs_bytes: []const u8,
    signs_per_expert: bool,
    n_rows: usize,
    k_cols: usize,
    eff_n: usize,
    eff_k: usize,
    expert_idx: usize,
    x_f32: []const f32,
) ![]f64 {
    if (n_rows == 0 or k_cols == 0 or k_cols % hadamard_block != 0 or eff_n > n_rows or eff_k > k_cols or x_f32.len < eff_k) return error.InvalidPayloadSize;
    const available = @min(q_i8.len / k_cols, scales_bytes.len / 4) / n_rows;
    if (expert_idx >= available or (if (signs_per_expert) expert_idx else 0) >= signs_bytes.len / (k_cols / 8)) return error.InvalidPayloadSize;
    const x_rot = try gpa.alloc(f64, k_cols);
    defer gpa.free(x_rot);
    const signs_stride = (k_cols / 32) * 4;
    const signs_row = if (signs_per_expert) signs_bytes[expert_idx * signs_stride ..][0..signs_stride] else signs_bytes[0..signs_stride];
    for (0..k_cols) |k| {
        const xv: f64 = if (k < eff_k) @floatCast(x_f32[k]) else 0.0;
        x_rot[k] = xv * signsSignF64(signs_row, k);
    }
    try fwht128BlocksF64(x_rot);

    const y = try gpa.alloc(f64, eff_n);
    const e_base = expert_idx * n_rows * k_cols;
    for (0..eff_n) |r| {
        const row_off = e_base + r * k_cols;
        var acc: f64 = 0.0;
        for (0..k_cols) |k| {
            acc += (@as(f64, @floatFromInt(q_i8[row_off + k])) * inv_128_f64) * x_rot[k];
        }
        const sr_bits = std.mem.readInt(u32, scales_bytes[(expert_idx * n_rows + r) * 4 ..][0..4], .little);
        const sr: f32 = @bitCast(sr_bits);
        y[r] = acc * @as(f64, @floatCast(sr));
    }
    return y;
}

/// Decode a single token from the mapped embedding table, keeping just one FP32 Hadamard block.
pub fn decodeRowBf16(
    tw: []const u8,
    scales: []const u8,
    signs: []const u8,
    row_idx: usize,
    n_rt: usize,
    n_cb: usize,
    bpw_x2: u8,
    cb: luts.CodebookId,
    out: []u16,
) !void {
    if (!luts.validRateCodebook(bpw_x2, cb)) return error.InvalidRateCodebook;
    const nw = tileWords(bpw_x2);
    const cols = try std.math.mul(usize, n_cb, tile_cols);
    const rows = try std.math.mul(usize, n_rt, tile_rows);
    const tiles = try std.math.mul(usize, n_rt, n_cb);
    if (cols == 0 or cols % hadamard_block != 0 or out.len != cols or signs.len != cols / 8 or
        scales.len != try std.math.mul(usize, rows, 4) or tw.len != try std.math.mul(usize, tiles, nw * 4))
        return error.InvalidPayloadSize;
    if (row_idx >= rows) return error.TokenOutOfRange;
    const scale: f32 = @bitCast(std.mem.readInt(u32, scales[row_idx * 4 ..][0..4], .little));
    const tile = row_idx / tile_rows;
    const lane: u5 = @truncate(row_idx);
    const lut = luts.slice(cb);
    const spec = laneBitSpec(bpw_x2, lane);
    var block: [hadamard_block]f32 = undefined;
    for (0..cols / hadamard_block) |b| {
        const start = b * hadamard_block;
        for (0..hadamard_block / tile_cols) |i| {
            const base = (tile * n_cb + start / tile_cols + i) * nw * 4;
            // Only three ring words can contribute to this lane, even at the highest rate.
            var words: [3]u32 = @splat(0);
            for (&words, 0..) |*word, j| {
                const idx = spec.word_idx + j;
                if (idx > nw) break;
                const w = if (idx == 0) nw - 1 else idx - 1;
                word.* = std.mem.readInt(u32, tw[base + w * 4 ..][0..4], .little);
            }
            const states = laneStates(bpw_x2, spec, words[0], words[1], words[2]);
            for (states, 0..) |state, c| {
                const q: f32 = @floatFromInt(lut[hashIndex(state, cb)]);
                block[i * tile_cols + c] = q * inv_128_f32 * scale;
            }
        }
        var step: usize = 1;
        while (step < hadamard_block) : (step *= 2) {
            var base: usize = 0;
            while (base < hadamard_block) : (base += step * 2) {
                for (base..base + step) |k| {
                    const x = block[k];
                    const y = block[k + step];
                    block[k] = x + y;
                    block[k + step] = x - y;
                }
            }
        }
        for (block, start..) |x, col| {
            const v = x * @as(f32, @floatCast(inv_sqrt_128_f64));
            const bits: u32 = @bitCast(if (signsSignF64(signs, col) < 0) -v else v);
            out[col] = if (std.math.isNan(v)) @truncate((bits >> 16) | 0x40) else @truncate((bits +% (0x7fff + ((bits >> 16) & 1))) >> 16);
        }
    }
}

/// Exact FP64 L2 reference embedding row lookup (`y[i] = (W_rot[tid] @ H_128) * signs`, sliced to `eff_k`).
pub fn embeddingLookupF64(
    gpa: std.mem.Allocator,
    tw_bytes: []const u8,
    scales_bytes: []const u8,
    signs_bytes: []const u8,
    n_rt: usize,
    n_cb: usize,
    bpw_x2: u8,
    cb: luts.CodebookId,
    eff_v: usize,
    eff_k: usize,
    token_ids: []const usize,
) ![][]f64 {
    if (!luts.validRateCodebook(bpw_x2, cb)) return error.InvalidRateCodebook;
    const k_cols = std.math.mul(usize, n_cb, tile_cols) catch return error.InvalidPayloadSize;
    const n_rows = std.math.mul(usize, n_rt, tile_rows) catch return error.InvalidPayloadSize;
    if (k_cols == 0 or k_cols % hadamard_block != 0 or eff_k > k_cols or eff_v > n_rows or
        n_rows > scales_bytes.len / 4 or k_cols / 8 > signs_bytes.len) return error.InvalidPayloadSize;
    const nw = tileWords(bpw_x2);
    if (n_cb > tw_bytes.len / (nw * 4) or n_rt > tw_bytes.len / (n_cb * nw * 4)) return error.InvalidPayloadSize;
    const tile_bytes = n_cb * nw * 4;
    const rows = try gpa.alloc([]f64, token_ids.len);
    var filled: usize = 0;
    errdefer {
        for (rows[0..filled]) |row| gpa.free(row);
        gpa.free(rows);
    }

    const row_buf = try gpa.alloc(f64, k_cols);
    defer gpa.free(row_buf);

    for (token_ids, 0..) |tid, i| {
        if (tid >= eff_v or tid >= n_rt * tile_rows) return error.TokenOutOfRange;
        const rt = tid / tile_rows;
        const local_r = tid % tile_rows;
        const sub_tw = tw_bytes[rt * tile_bytes ..][0..tile_bytes];
        const sub_sr = scales_bytes[rt * tile_rows * 4 ..][0 .. tile_rows * 4];
        const dec = try decodeCodesAndWrot(gpa, sub_tw, sub_sr, 1, 1, n_cb, bpw_x2, cb);
        defer dec.deinit(gpa);
        const row_w = dec.w_rot_le[local_r * k_cols * 4 ..][0 .. k_cols * 4];
        for (0..k_cols) |k| {
            const f: f32 = @bitCast(std.mem.readInt(u32, row_w[k * 4 ..][0..4], .little));
            row_buf[k] = @floatCast(f);
        }
        try fwht128BlocksF64(row_buf);
        const out_row = try gpa.alloc(f64, eff_k);
        for (0..eff_k) |k| out_row[k] = row_buf[k] * signsSignF64(signs_bytes, k);
        rows[i] = out_row;
        filled += 1;
    }
    return rows;
}

test "utq format: orthonormal FWHT-128 is its own inverse" {
    var v: [256]f64 = undefined;
    var orig: [256]f64 = undefined;
    for (0..256) |i| {
        const val = @as(f64, @floatFromInt(@as(i64, @intCast(i)) - 100)) * 0.03125;
        v[i] = val;
        orig[i] = val;
    }
    try fwht128BlocksF64(&v);
    try fwht128BlocksF64(&v);
    for (0..256) |i| try std.testing.expectApproxEqAbs(orig[i], v[i], 1e-12);
}

test "utq format: laneBitSpec matches ring bit positions across rates" {
    const s0 = laneBitSpec(3, 0);
    try std.testing.expectEqual(@as(u8, 0), s0.word_idx);
    try std.testing.expectEqual(@as(u6, 17), s0.bit_off);
    try std.testing.expectEqual(@as(u6, 1), s0.ke);
    try std.testing.expectEqual(@as(u6, 2), s0.ko);

    const s31 = laneBitSpec(12, 31);
    try std.testing.expectEqual(@as(u8, 47), s31.word_idx);
    try std.testing.expectEqual(@as(u6, 6), s31.bit_off);
}
