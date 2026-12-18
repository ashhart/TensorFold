pub fn isSentinel(exp_byte: u8) bool {
    return exp_byte == 255;
}

// The sentinel uses a separate predicate; its numeric placeholder is positive zero.
pub fn decodeF32(exp_byte: u8) f32 {
    if (isSentinel(exp_byte)) return 0.0;
    const bits: u32 = if (exp_byte == 0) 0x00400000 else @as(u32, exp_byte) << 23;
    return @bitCast(bits);
}
