//! EXL3's codebooks in whole numbers: what each 16-bit trellis state is worth, rounded once to fp16.
const exact = @import("exact.zig");
const Exact = exact.Exact;

/// The codebooks a checkpoint names, and mul24, the EXL3-INT8 one.
pub const Book = enum { inst3, mcg, mul1, mul24 };

/// The state times the book's multiplier, modulo 2^32; inst3 also adds a constant.
fn mixed(book: Book, state: u16) u32 {
    const s: u32 = state;
    return switch (book) {
        .inst3 => s *% 89226354 +% 64248484,
        .mcg => s *% 0xcbac1fed,
        .mul1 => s *% 0x83dcd12d,
        .mul24 => s *% 0x00dcd12d,
    };
}

fn byteSum(x: u32) i32 {
    return @intCast((x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24));
}

fn whole(n: i32, exp: i32) Exact {
    return .{ .negative = n < 0, .mant = @abs(n), .exp = exp };
}

/// The whole number a mul24 state stores: a quarter of its byte sum above 509, rounded down.
fn mul24Int(state: u16) i32 {
    return (byteSum(mixed(.mul24, state)) - 509) >> 2;
}

/// A state's value before its one rounding to fp16.
pub fn value(book: Book, state: u16) Exact {
    const x = mixed(book, state);
    switch (book) {
        // (1024 + byte sum) * 0x1eee + 0xc931 in fp16 words: 1774 * 2^-18 and -1329 * 2^-7
        .mul1 => return whole((1024 + byteSum(x)) * 1774 - 1329 * 2048, -18),
        // 887 * 2^-15 a step
        .mul24 => return whole(mul24Int(state) * 887, -15),
        // the two halves of one word, each an fp16 number
        .inst3, .mcg => {
            const halves = (x & 0x8fff8fff) ^ 0x3b603b60;
            return Exact.from(exact.fp16, halves & 0xffff).add(Exact.from(exact.fp16, halves >> 16));
        },
    }
}

/// A state's fp16 word: what every EXL3 decoder must give, bit for bit.
pub fn word(book: Book, state: u16) u16 {
    return @intCast(value(book, state).round(exact.fp16));
}
