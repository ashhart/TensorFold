//! Metadata admission shared by the served boot and the DSpark loader, before device allocation.
const Config = @import("dsv41").config.Config;

/// The drafter's shapes a boot can run, FP8 or EXL3; DsparkOnExl3 is the historical refusal name.
pub fn checkDrafts(c: *const Config, enabled: bool) error{DsparkOnExl3}!void {
    if (!enabled or c.mtp_layers == 0) return;
    if (c.dspark_targets.len == 0 or c.dspark_experts == 0) return error.DsparkOnExl3;
    if (c.dspark_block == 0 or c.dspark_block > 16) return error.DsparkOnExl3;
    if (c.dspark_topk == 0 or c.dspark_topk > c.dspark_experts) return error.DsparkOnExl3;
    if (c.dspark_experts % 8 != 0) return error.DsparkOnExl3;
}
