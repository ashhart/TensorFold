//! Which arithmetic a loop schedule runs: Qwen's own (BF16 dt_bias) or SenseNova's (FP32 dt_bias, mHC streams).
pub const Arith = enum { qwen, sensenova };
