//! Packed multi-request bit-exact prefill (B >= 2): shape cohorts, flat descriptors, and MoE break-even cost gating.
pub const cohort = @import("cohort.zig");
pub const pack = @import("pack.zig");
pub const cost = @import("cost.zig");

pub const min_batch = cohort.min_batch;
pub const max_batch = cohort.max_batch;
pub const PackedShape = cohort.PackedShape;
pub const default_shapes = cohort.default_shapes;
pub const PrefillOffer = cohort.PrefillOffer;
pub const RejectReason = cohort.RejectReason;
pub const SoloFallback = cohort.SoloFallback;
pub const Cohort = cohort.Cohort;
pub const Plan = cohort.Plan;
pub const PackerConfig = cohort.PackerConfig;
pub const planCohorts = cohort.planCohorts;
pub const selectTightShape = cohort.selectTightShape;
pub const efficiencyBps = cohort.efficiencyBps;
pub const withinSkewBound = cohort.withinSkewBound;

pub const PackError = pack.Error;
pub const invalid_lane = pack.invalid_lane;
pub const invalid_kv_offset = pack.invalid_kv_offset;
pub const LaneInput = pack.LaneInput;
pub const LaneDescriptor = pack.LaneDescriptor;
pub const BuildOptions = pack.BuildOptions;
pub const LogitLayout = pack.LogitLayout;
pub const LaneStatus = pack.LaneStatus;
pub const LaneLogitOut = pack.LaneLogitOut;
pub const LaneCommit = pack.LaneCommit;
pub const PackedPrefillBatch = pack.PackedPrefillBatch;

pub const CostModel = cost.CostModel;
pub const CostTracker = cost.CostTracker;
pub const CostDecision = cost.Decision;
pub const CostSource = cost.Source;
pub const EmaEntry = cost.EmaEntry;

test {
    _ = @import("packed_prefill_test.zig");
    _ = @import("packed_prefill_oracle_test.zig");
    _ = @import("padding_isolation_test.zig");
}
