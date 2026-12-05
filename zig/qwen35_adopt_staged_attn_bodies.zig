//! Emit the real modified drafter lifecycle without executing a CUDA call.
const std = @import("std");
const F = @import("qwen35");
export fn adoptionDraftOpen(out: *?*F.draft.Draft, io: *const std.Io, e: *F.engine.Engine, dir: [*]const u8, n: usize) bool {
    out.* = F.draft.Draft.init(std.heap.page_allocator, io.*, e, dir[0..n]) catch return false;
    return true;
}
