//! What every HIP family's lane backend shares beside the kernels: the draw, pages, prompt cache, callbacks, tp steps.
pub const draw = @import("draw.zig");
pub const sample = @import("sample.zig");
pub const pages = @import("pages.zig");
pub const snapshots = @import("snapshots.zig");
pub const protocol = @import("protocol.zig");
pub const prefix = @import("prefix.zig");
pub const backend = @import("backend.zig");
pub const costs = @import("costs.zig");
pub const Options = @import("options.zig").Options;
pub const Offer = @import("offer.zig").Offer;
pub const Kept = @import("offer.zig").Kept;
pub const vision = @import("vision.zig");
pub const cancel = @import("cancel.zig");
pub const draft_config = @import("draft/config.zig");
pub const draft_weights = @import("draft/weights.zig");
pub const draft_context = @import("draft/context.zig");
pub const draft_select = @import("draft/select.zig");
pub const draft_frame = @import("draft/frame.zig");
pub const draft_calibrate = @import("draft/calibrate.zig");
pub const draft = @import("draft/draft.zig");

test {
    _ = draw;
    _ = sample;
    _ = pages;
    _ = snapshots;
    _ = protocol;
    _ = prefix;
    _ = backend;
    _ = @import("steps_test.zig");
    _ = costs;
    _ = @import("options.zig");
    _ = @import("offer.zig");
    _ = vision;
    _ = cancel;
    _ = @import("draft/config_test.zig");
    _ = @import("draft/weights_test.zig");
    _ = draft_calibrate;
    _ = draft;
    @import("std").testing.refAllDecls(draft.Draft);
}
