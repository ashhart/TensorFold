//! Re-exports backend-neutral DeepSeek-V4.1 image geometry and patch layout for Metal callers.
const shared = @import("dsv41").vision_prep;

pub const vbase = shared.vbase;
pub const isVid = shared.isVid;
pub const llmGrid = shared.llmGrid;
pub const spanTokens = shared.spanTokens;
pub const Kind = shared.Kind;
pub const kindAt = shared.kindAt;
pub const vid = shared.vid;
pub const Plan = shared.Plan;
pub const plan = shared.plan;
pub const roundEven = shared.roundEven;
pub const contain = shared.contain;
pub const padOffset = shared.padOffset;
pub const patches = shared.patches;
