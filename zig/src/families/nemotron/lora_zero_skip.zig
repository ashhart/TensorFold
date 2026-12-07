//! TF_LORA_ZERO_SKIP: the learned change's output kernel that skips zero xa ranks, opt-in; off keeps main's dense loop.

/// main's kernel: every rank's xa * b is added, so a NaN or infinite learned b reaches y even where xa is 0.
pub const dense = "tf_train_lora_out";
/// The opt-in kernel: a rank whose xa is +-0 is skipped, so a NaN or infinite b there no longer reaches y. With finite b
/// it writes the dense bytes except one sign corner: a sum a fused multiply-add rounded to -0.0 stays -0.0 across a
/// skipped rank where the dense sum becomes +0.0, so a y of -0.0 can come out with the opposite sign bit to dense.
pub const sparse = "tf_train_lora_out_skip";

/// The switch, read once as a model's kernels load: exactly 0 or 1, default off; any other value refuses the load.
pub fn on() !bool {
    return @import("sys").environment.read(bool, "TF_LORA_ZERO_SKIP", false);
}
