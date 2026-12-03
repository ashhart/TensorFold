//! The layer-cancel poll a prompt pass carries: one edge per layer, where a pass can stop.

const hip = @import("hip");
const lanes = @import("lanes");
const fwd = @import("../forward/forward.zig");
const prefix = @import("prefix.zig");

/// Asked at a long prompt's layer edges once the layer before is done: true drains, then `error.Cancelled`.
pub const Cancel = lanes.stream.CancelCheck;

pub const Poll = struct {
    edges: @import("hip_serve").cancel.Layers(hip.Stream, hip.Event),
    cancel: Cancel,

    fn layer(ctx: *anyopaque, _: usize, _: hip.ops.Tensor, _: usize) anyerror!void {
        const p: *Poll = @ptrCast(@alignCast(ctx));
        try p.edges.edge(p.cancel.ptr, p.cancel.check);
    }
};

/// The pass over `len` rows polling the cancel after each layer; null where it cannot stop (a short prompt, or tp).
pub fn trace(world: usize, stream: hip.Stream, events: [2]hip.Event, cancel: ?Cancel, len: usize, p: *Poll) ?fwd.Trace {
    const c = cancel orelse return null;
    if (!prefix.pollsLayers(world, len)) return null;
    p.* = .{ .edges = .{ .stream = stream, .events = events }, .cancel = c };
    return .{ .ctx = p, .layer = Poll.layer, .reads = false };
}
