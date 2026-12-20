//! Strict opt-in configuration reader for SiOQ-Switch environment variables.
const env = @import("sys").environment;

pub const Error = env.Error;

/// Returns whether the opt-in SiOQ-Switch scheduler is enabled via `TF_SIOQ_SWITCH=1`.
pub fn enabled() Error!bool {
    return try env.read(bool, "TF_SIOQ_SWITCH", false);
}
