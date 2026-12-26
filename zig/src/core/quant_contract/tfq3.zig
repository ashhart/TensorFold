//! TFQ3's decode in whole numbers: which table entries a lane's symbols pick, and a weight's one rounding.
const exact = @import("exact.zig");
const Exact = exact.Exact;

const mix: u32 = 0x9e3779b1;

/// One symbol's table entries: a coset under 64, and a level under 256 at 3 bits a weight or 1024 at 4 and 5.
pub const Pick = struct { coset: u32, level: u32 };

/// One lane's walk along a row strip. A symbol is 2 * bits wide, and two in a row share the first one's coset.
pub const Walk = struct {
    bits: u32,
    state: u32,
    coset: u32 = 0,
    second: bool = false,

    pub fn init(bits: u32, lane: u32) Walk {
        return .{ .bits = bits, .state = 0x13579bdf ^ (lane *% mix) };
    }

    pub fn next(w: *Walk, symbol: u32) Pick {
        const h = w.state *% mix;
        if (!w.second) w.coset = (h >> 16) & 63;
        w.second = !w.second;
        w.state = (w.state << @intCast(2 * w.bits)) | symbol;
        // widths 3 and 4 also index by two state bits, below the symbol's
        const level: u32 = switch (w.bits) {
            3 => (symbol << 2) ^ (h >> 24),
            4 => (symbol << 2) ^ (h >> 22),
            else => symbol ^ (h >> 22),
        };
        return .{ .coset = w.coset, .level = level };
    }
};

/// A weight's fp16 word before its tile scale: level * step + offset, rounded once as a fused step rounds it.
pub fn weight(level: u16, step: u16, offset: u16) u16 {
    const product = Exact.from(exact.fp16, level).mul(Exact.from(exact.fp16, step));
    return @intCast(product.add(Exact.from(exact.fp16, offset)).round(exact.fp16));
}
