//! The family files Inkling 2's HIP launchers and state read, as one module: Zig 0.17 keeps a file in one module.
pub const config = @import("config.zig");
pub const plan = @import("plan.zig");
pub const names = @import("names.zig");
/// The fixture readers the launchers' host tests use (names_test.unfold).
pub const names_test = @import("names_test.zig");
/// The loop's cache layout and admission (loop.zig), the state's slots follow it.
pub const loop = @import("loop.zig");
/// The kept-row snapshot walk shared with CUDA (kept_state.zig).
pub const kept_state = @import("kept_state.zig");
/// The text checkpoint on one HIP rank (hip_weights.zig), whose loader the state reads.
pub const hip_weights = @import("hip_weights.zig");
/// The parsed Mini and tiny-inkling2-mini configs the state's host tests size against.
pub const config_test = @import("config_test.zig");
