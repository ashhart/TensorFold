//! A checkpoint streamed in the order a forward needs it: each unit's weights are usable once its barrier opens.
const planning = @import("plan.zig");
const pipeline = @import("pipeline.zig");

pub const Barrier = @import("barrier.zig").Barrier;

pub const alignment = planning.alignment;
pub const Extent = planning.Extent;
pub const Chunk = planning.Chunk;
pub const Plan = planning.Plan;

pub const Buffer = pipeline.Buffer;
pub const Source = pipeline.Source;
pub const Sink = pipeline.Sink;
pub const Options = pipeline.Options;
pub const Pipeline = pipeline.Pipeline;

test {
    _ = @import("barrier.zig");
    _ = planning;
    _ = @import("stream_load_test.zig");
}
