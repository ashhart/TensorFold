//! TensorFold's Metal runtime: our own Objective-C bindings over Metal and Foundation, no MLX.
const std = @import("std");

pub const objc = @import("objc.zig");
pub const types = @import("types.zig");
pub const Size = types.Size;
pub const ResourceOptions = types.ResourceOptions;
pub const ResourceUsage = types.ResourceUsage;
pub const DispatchType = types.DispatchType;

pub const Device = @import("device.zig").Device;
pub const Buffer = @import("device.zig").Buffer;
pub const MappedFile = @import("device.zig").MappedFile;
pub const Library = @import("library.zig").Library;
pub const selectMetallib = @import("metallib_select.zig").select;
pub const CompileOptions = @import("library.zig").CompileOptions;
pub const Pipeline = @import("library.zig").Pipeline;
pub const PipelineTable = @import("library.zig").PipelineTable;
/// The libraries a load builds, for an execution witness that watches it.
pub const built = @import("built.zig");
pub const Queue = @import("command.zig").Queue;
pub const CommandBuffer = @import("command.zig").CommandBuffer;
pub const ComputeEncoder = @import("command.zig").ComputeEncoder;
pub const BlitEncoder = @import("command.zig").BlitEncoder;
pub const SharedEvent = @import("sync.zig").SharedEvent;
pub const Event = @import("sync.zig").Event;
pub const Fence = @import("sync.zig").Fence;
pub const IndirectCommandBuffer = @import("icb.zig").IndirectCommandBuffer;
pub const IndirectCommand = @import("icb.zig").Command;
pub const ResidencySet = @import("residency.zig").ResidencySet;
pub const resident = @import("resident.zig");
pub const residency_policy = @import("residency_policy.zig");
pub const keepalive = @import("keepalive.zig");
pub const clock = @import("clock.zig");
pub const phase_trace = @import("phase_trace.zig");
pub const pass_metrics = @import("pass_metrics.zig");
pub const counters = @import("counters.zig");
pub const ane = @import("ane.zig");
pub const ane_share = @import("ane_share.zig");
pub const metal4 = @import("metal4.zig");
pub const lbf11 = @import("lbf11.zig");
pub const turbo_arena = @import("turbo_arena.zig");
pub const lfm = @import("lfm.zig");
pub const kv_cache = @import("kv_cache.zig");
pub const kv_copy = @import("kv_copy.zig");
pub const kv_snapshot = @import("kv_snapshot.zig");
pub const vision_ops = @import("vision_ops.zig");
pub const fitq2_plan = @import("fitq2_plan.zig");
pub const lane_backend = @import("lane_backend.zig");

test {
    std.testing.refAllDecls(@This());
}

pub const CommandSessionFor = @import("command_session.zig").Session;
pub const CommandSession = CommandSessionFor(@This());
