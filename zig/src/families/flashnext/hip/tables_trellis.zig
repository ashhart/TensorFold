//! EXL3 trellis n-gram rows: K-bit rings over the mul1 codebook, decoded to BF16.
const std = @import("std");
const core = @import("core");

/// One trellis table: the ring width, the head offsets and the per-head f16 biases.
pub const Trellis = struct {
    k: usize,
    /// Bytes of one packed ring: scale word + dims * k / 16 words.
    src_bytes: usize,
    offsets: []const i64,
    /// f16 bits, [heads][dims].
    bias: []const u16,

    /// The last head whose offset is at most `id`.
    pub fn headOf(t: *const Trellis, id: u32) usize {
        var h: usize = 0;
        for (t.offsets, 0..) |o, i| {
            if (o <= id) h = i;
        }
        return h;
    }

    /// Symbol `i` from the packed ring: K bits at bit `i * K`, across a two-word window.
    fn symbolAt(src: []const u8, words: usize, k: usize, i: usize) u32 {
        const bit = i * k;
        const w0 = std.mem.readInt(u16, src[2 + 2 * (bit >> 4) ..][0..2], .little);
        const w1 = std.mem.readInt(u16, src[2 + 2 * (((bit >> 4) + 1) % words) ..][0..2], .little);
        const window: u32 = @as(u32, w0) | (@as(u32, w1) << 16);
        return (window >> @intCast(bit & 15)) & ((@as(u32, 1) << @intCast(k)) - 1);
    }

    /// Row `src` (one ring) of head `head` as BF16 into `out`.
    pub fn decodeRow(t: *const Trellis, src: []const u8, head: usize, out: []u8) void {
        const dim = out.len / 2;
        const words = src.len / 2 - 1;
        const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, src[0..2], .little))));
        // Element i's state: its own symbol low, the ones before it above (the ring wraps at 0).
        const span = (15 + t.k) / t.k;
        var state: u32 = 0;
        for (0..span) |j| state |= symbolAt(src, words, t.k, (dim - j) % dim) << @intCast(j * t.k);
        const shift: u5 = @intCast(t.k);
        const bias = t.bias[head * dim ..][0..dim];
        for (0..dim) |i| {
            if (i > 0) {
                const sym = symbolAt(src, words, t.k, i);
                state = ((state << shift) | sym) & 0xFFFF;
            }
            const decoded: f32 = @floatCast(core.exl3_format.codebookValue(.mul1, @truncate(state)));
            const b: f32 = @floatCast(@as(f16, @bitCast(bias[i])));
            const v: f32 = decoded * scale + b;
            std.mem.writeInt(u16, out[2 * i ..][0..2], core.bf16_round.bits(v), .little);
        }
    }
};

/// Bytes of one source row: packed rings use their own stride, other rows their staging width.
pub fn srcBytes(r: anytype) usize {
    return if (r.trellis) |t| t.src_bytes else r.wordBytes();
}

/// Copy one row into staging, decoding trellis rings to BF16 when present.
pub fn copyRow(r: anytype, sh: anytype, at: anytype, id: u32, out: []u8) void {
    if (r.trellis) |t| {
        t.decodeRow(sh.words[at.row * t.src_bytes ..][0..t.src_bytes], t.headOf(id), out);
        return;
    }
    const wb = r.wordBytes();
    @memcpy(out, sh.words[at.row * wb ..][0..wb]);
}
