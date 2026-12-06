//! Production HIP exceptional-channel arithmetic against independent FP64 seen-key classes, without a GPU.
const std = @import("std");
extern fn tf_prefill_nonfinite(c_uint) f32;
extern fn tf_prefill_finite_words() bool;
test "HIP prompt nonfinite: an underflowed positive weight retains the seen infinity's sign" {
    try std.testing.expectEqual(std.math.inf(f32), tf_prefill_nonfinite(0));
    try std.testing.expectEqual(-std.math.inf(f32), tf_prefill_nonfinite(1));
}
test "HIP prompt nonfinite: FP64-zero weights, NaNs and opposing infinities remain NaN" {
    for ([_]c_uint{ 2, 3, 4, 5 }) |which| try std.testing.expect(std.math.isNan(tf_prefill_nonfinite(which)));
}
test "HIP prompt nonfinite: a masked future infinity is absent from the reference" {
    try std.testing.expectEqual(@as(f32, 2), tf_prefill_nonfinite(6));
}
test "HIP prompt nonfinite: finite output words keep the original dot2 result" {
    try std.testing.expect(tf_prefill_finite_words());
}
