//! Hit rates as whole numbers out of `one`, so every rank takes the same drafting decision from the same tokens.

pub const one: u32 = 1 << 16;

/// How often following a source was right, by how many tokens of it had already matched.
pub const Rates = struct {
    by_match: [17]u32 = .{
        0,     19661, 32768, 40632, 45875, 49152, 52429, 54395, 56361,
        57672, 58327, 58982, 59638, 60293, 60948, 61604, 63570,
    },

    pub fn at(self: *const Rates, matched: u32) u32 {
        return self.by_match[@min(matched, self.by_match.len - 1)];
    }

    pub fn learn(self: *Rates, matched: u32, hit: bool) void {
        const rate = &self.by_match[@min(matched, self.by_match.len - 1)];
        rate.* = moved(rate.*, hit, 4);
    }
};

/// A rate after one more outcome, which counts for one part in two to the `shift`.
pub fn moved(rate: u32, hit: bool, shift: u5) u32 {
    const gain = if (hit) one >> shift else 0;
    return rate - (rate >> shift) + gain;
}

/// The chance that both hold.
pub fn both(a: u32, b: u32) u32 {
    return @intCast((@as(u64, a) * b) >> 16);
}
