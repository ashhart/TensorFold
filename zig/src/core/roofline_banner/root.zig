//! Silicon-ceiling roofline calculator and deterministic startup/HUD status banner module.
pub const roofline = @import("roofline.zig");
pub const banner = @import("banner.zig");
pub const compute = @import("compute.zig");
pub const aggregate = @import("aggregate.zig");
pub const cold_start = @import("cold_start.zig");
pub const Regime = compute.Regime;
pub const ComputeMetrics = compute.ComputeMetrics;
pub const aggregateDevices = aggregate.aggregateDevices;
pub const AggregateOptions = aggregate.AggregateOptions;
pub const ColdStartInput = cold_start.ColdStartInput;
pub const estimateColdStart = cold_start.estimateColdStart;
pub const checkpointBytes = cold_start.checkpointBytes;

pub const bytes_per_gb = roofline.bytes_per_gb;
pub const milli_scale = roofline.milli_scale;
pub const max_efficiency_bps = roofline.max_efficiency_bps;
pub const RooflineError = roofline.RooflineError;
pub const Vendor = roofline.Vendor;
pub const SiliconPreset = roofline.SiliconPreset;
pub const HardwareSpec = roofline.HardwareSpec;
pub const allPresets = roofline.allPresets;
pub const gbpsToBytesPerSec = roofline.gbpsToBytesPerSec;
pub const presetFromName = roofline.presetFromName;
pub const ModelKind = roofline.ModelKind;
pub const MoeConfig = roofline.MoeConfig;
pub const KvCacheSpec = roofline.KvCacheSpec;
pub const ModelSpec = roofline.ModelSpec;
pub const ActiveBytesBreakdown = roofline.ActiveBytesBreakdown;
pub const RooflineResult = roofline.RooflineResult;
pub const computeActiveBytes = roofline.computeActiveBytes;
pub const observedTokSMilliFromTiming = roofline.observedTokSMilliFromTiming;
pub const computeRoofline = roofline.computeRoofline;

pub const schema_version = banner.schema_version;
pub const exactness_tag = banner.exactness_tag;
pub const AutoTuneError = banner.AutoTuneError;
pub const BannerError = banner.BannerError;
pub const BannerAllocError = banner.BannerAllocError;
pub const AutoTuneClaim = banner.AutoTuneClaim;
pub const VerifiedAutoTune = banner.VerifiedAutoTune;
pub const BannerInput = banner.BannerInput;
pub const computeAutoTuneSeal = banner.computeAutoTuneSeal;
pub const verifyAutoTuneReceipt = banner.verifyAutoTuneReceipt;
pub const formatSingleLineBuf = banner.formatSingleLineBuf;
pub const formatSingleLineAlloc = banner.formatSingleLineAlloc;
pub const formatJsonBuf = banner.formatJsonBuf;
pub const formatJsonAlloc = banner.formatJsonAlloc;

test {
    _ = @import("roofline_banner_test.zig");
    _ = @import("resource_test.zig");
    _ = @import("telemetry_test.zig");
}
