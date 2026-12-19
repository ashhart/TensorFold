//! Public surface for Ling-3.2-Flash config admission, 1M YaRN/NTK RoPE, and MoE routing reference.
pub const config = @import("config.zig");
pub const route_ref = @import("route_ref.zig");

pub const MAX_HIDDEN_LAYERS = config.MAX_HIDDEN_LAYERS;
pub const MAX_MTP_LAYERS = config.MAX_MTP_LAYERS;
pub const MAX_EXPERTS = config.MAX_EXPERTS;
pub const MAX_TOP_K = config.MAX_TOP_K;
pub const MAX_GROUPS = config.MAX_GROUPS;
pub const MAX_POSITION_EMBEDDINGS = config.MAX_POSITION_EMBEDDINGS;
pub const MAX_HEAD_DIM = config.MAX_HEAD_DIM;
pub const MAX_NUM_HEADS = config.MAX_NUM_HEADS;
pub const MAX_VOCAB_SIZE = config.MAX_VOCAB_SIZE;
pub const MAX_ROPE_FACTOR = config.MAX_ROPE_FACTOR;
pub const ConfigError = config.ConfigError;
pub const ModelType = config.ModelType;
pub const RopeScalingKind = config.RopeScalingKind;
pub const RopeScheduleConfig = config.RopeScheduleConfig;
pub const LingConfig = config.LingConfig;
pub const ResidencyReq = config.ResidencyReq;
pub const KvResidencyEstimate = config.KvResidencyEstimate;
pub const parseConfigJson = config.parseConfigJson;
pub const estimateKvResidency = config.estimateKvResidency;

pub const RouteError = route_ref.RouteError;
pub const RopeError = route_ref.RopeError;
pub const RouterSpec = route_ref.RouterSpec;
pub const ExpertPick = route_ref.ExpertPick;
pub const RouteReceipt = route_ref.RouteReceipt;
pub const RopeTable = route_ref.RopeTable;
pub const sigmoidStrictF32 = route_ref.sigmoidStrictF32;
pub const routeSigmoidGroupedTopK = route_ref.routeSigmoidGroupedTopK;
pub const yarnMscale = route_ref.yarnMscale;
pub const buildRopeTable = route_ref.buildRopeTable;
pub const ulpDistanceF32 = route_ref.ulpDistanceF32;

comptime {
    _ = @import("ling_route_ref_test.zig");
}
