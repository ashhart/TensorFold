//! Split TTFT telemetry and 3-tier VRAM/RAM/NVMe residency HUD contract.
pub const ttft = @import("ttft.zig");
pub const residency = @import("residency.zig");
pub const format = @import("format.zig");

pub const DominantPhase = ttft.DominantPhase;
pub const TtftSample = ttft.TtftSample;
pub const TtftBreakdown = ttft.TtftBreakdown;
pub const TtftAccumulator = ttft.TtftAccumulator;
pub const computeBreakdown = ttft.computeBreakdown;
pub const nsToMs = ttft.nsToMs;
pub const sanitizeFiniteNonNeg = ttft.sanitizeFiniteNonNeg;

pub const ProfilePrefix = residency.ProfilePrefix;
pub const ValidationError = residency.ValidationError;
pub const ExactnessStatus = residency.ExactnessStatus;
pub const parseProfilePrefix = residency.parseProfilePrefix;
pub const bytesToGiB = residency.bytesToGiB;
pub const sanitizeUnitRatio = residency.sanitizeUnitRatio;
pub const specAcceptRatioFromCounts = residency.specAcceptRatioFromCounts;
pub const ResidencySnapshot = residency.ResidencySnapshot;
pub const HudSnapshot = residency.HudSnapshot;
pub const HudAggregator = residency.HudAggregator;

pub const schema_version = format.schema_version;
pub const FormatError = format.FormatError;
pub const TerminalOptions = format.TerminalOptions;
pub const formatJsonBuf = format.formatJsonBuf;
pub const formatJsonAlloc = format.formatJsonAlloc;
pub const formatTerminalBuf = format.formatTerminalBuf;
pub const formatTerminalBufOpts = format.formatTerminalBufOpts;
pub const formatTerminalAlloc = format.formatTerminalAlloc;
pub const formatTerminalAllocOpts = format.formatTerminalAllocOpts;

test {
    _ = @import("tier_hud_test.zig");
    _ = @import("regression_test.zig");
}
