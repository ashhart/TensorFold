//! Startup OOM policy shared by the serving CLI and its host tests.
const policy = @import("core").oom_score;
pub const Startup = policy.Startup;
pub const Target = policy.Target;
pub const fromProcess = policy.fromProcess;
pub const fromText = policy.fromText;
pub const apply = policy.apply;
