//! Pure-Zig speculative tool-call boilerplate pre-warm compiler, multi-session drafter, and exact verifier.
pub const schema_skeleton = @import("schema_skeleton.zig");
pub const drafter = @import("drafter.zig");

pub const Error = schema_skeleton.Error;
pub const Limits = schema_skeleton.Limits;
pub const ValueKind = schema_skeleton.ValueKind;
pub const PropertySpec = schema_skeleton.PropertySpec;
pub const ToolSpec = schema_skeleton.ToolSpec;
pub const SegmentTag = schema_skeleton.SegmentTag;
pub const Segment = schema_skeleton.Segment;
pub const TokenEncoder = schema_skeleton.TokenEncoder;
pub const ToolSkeleton = schema_skeleton.ToolSkeleton;
pub const ToolRegistry = schema_skeleton.ToolRegistry;
pub const compileTool = schema_skeleton.compileTool;

pub const DrafterConfig = drafter.DrafterConfig;
pub const VerifyOutcome = drafter.VerifyOutcome;
pub const VerifyStats = drafter.VerifyStats;
pub const verifyExact = drafter.verifyExact;
pub const ToolPrewarmDrafter = drafter.ToolPrewarmDrafter;

test {
    _ = @import("tool_prewarm_test.zig");
}
