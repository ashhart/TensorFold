//! Shared host-only validity and row thresholds for the actual Metal dense pipelines.
pub const Call = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };
pub const min_rows: u32 = 16;
pub const tiled_min_rows: u32 = 8;
pub fn valid(c: Call) bool {
    return c.rows != 0 and c.n != 0 and c.n % 8 == 0 and c.k != 0 and c.k % 256 == 0 and c.ldy >= c.n;
}
pub fn mma(c: Call) bool {
    return c.rows >= min_rows and valid(c);
}
pub fn tiled(c: Call) bool {
    return c.rows >= tiled_min_rows and valid(c);
}
