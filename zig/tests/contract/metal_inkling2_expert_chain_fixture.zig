//! Deterministic FP32 cancellation fixtures for the scalar GU order controls.
const c = @import("contract").spec;

/// Correct order reduces the planted terms to one; the reversed order loses the residual and returns zero.
pub fn plant(nv: bool, x: []u16, w: []u8, scales: []u8, amax: []f32, denominator: []f32, k: usize) void {
    @memset(x, 0);
    @memset(w, 0);
    const block: usize = if (nv) 16 else 32;
    const row_bytes = if (nv) k / 2 else k;
    const scale = if (nv) 0x38 else 127;
    for (0..w.len / row_bytes) |row| {
        @memset(scales[row * (k / block) ..][0 .. k / block], scale);
        const weights = w[row * row_bytes ..][0..row_bytes];
        if (nv) {
            weights[1] = 0xa2;
            weights[2] = 0x02;
        } else {
            weights[0] = 0x38;
            weights[1] = 0xb8;
            weights[2] = 0x38;
        }
    }
    for (amax) |*v| v.* = 1;
    for (denominator) |*v| v.* = 1;
    for (0..x.len / k) |token| {
        const activations = x[token * k ..][0..k];
        if (nv) {
            activations[2] = c.toBf16(0x1p24);
            activations[3] = c.toBf16(0x1p24);
            activations[4] = c.toBf16(1);
        } else {
            activations[0] = c.toBf16(0x1p24);
            activations[1] = c.toBf16(0x1p24);
            activations[2] = c.toBf16(1);
        }
    }
}
