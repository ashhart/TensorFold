//! TF_LORA_ZERO_SKIP: the learned change's output kernel that skips zero xa ranks, opt-in; off keeps main's dense loop.

/// main's kernel: every rank's xa * b is added, so a NaN or infinite learned b reaches y even where xa is 0.
pub const dense = "tf_train_lora_out";
/// Skips +-0 xa ranks: a NaN/Inf b there no longer reaches y; finite b keeps dense bytes but the FMA -0.0 sign corner.
pub const sparse = "tf_train_lora_out_skip";

/// The switch, read once as a model's kernels load: exactly 0 or 1, default off; any other value refuses the load.
pub fn on() !bool {
    return @import("sys").environment.read(bool, "TF_LORA_ZERO_SKIP", false);
}
