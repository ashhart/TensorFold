//! Millisecond conversion shared by Flash Next host timing metrics.

pub fn ms(ns: i96) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}
