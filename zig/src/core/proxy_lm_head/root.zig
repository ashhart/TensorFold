//! Certified proxy lm_head screening: outward-rounded bounds pick the rows the exact BF16 scan must evaluate.
pub const certificate = @import("certificate.zig");
pub const proxy = @import("proxy.zig");
pub const screener = @import("screener.zig");
pub const max_k = screener.max_k;
pub const LogitFormat = screener.LogitFormat;
pub const Fallback = screener.Fallback;
pub const Error = screener.Error;
pub const Params = screener.Params;
pub const Inputs = screener.Inputs;
pub const Matrix = screener.Matrix;
pub const Screen = screener.Screen;
pub const TopK = screener.TopK;
pub const Verdict = screener.Verdict;
pub const certify = certificate.certify;
pub const screen = screener.screen;
pub const exactTopK = screener.exactTopK;
pub const certifiedTopK = screener.certifiedTopK;
pub const exactTopKVerify = screener.exactTopKVerify;

test {
    _ = @import("proxy_lm_head_test.zig");
    _ = @import("bf16_range_test.zig");
}
