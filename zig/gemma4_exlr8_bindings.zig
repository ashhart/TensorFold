//! Type-check the actual Gemma Metal manifest constructor, execution, prompt and teardown without a device.
const std = @import("std");
const core = @import("core");
const g = core.gemma4;
export fn gemma_exlr8_load(a: *std.mem.Allocator, io: *std.Io) void {
    const m = g.Model.loadVariant(a.*, io.*, ".", "bit245") catch return;
    m.deinit();
}
export fn gemma_exlr8_forward(m: *g.Model, s: *g.state.Scratch, c: *g.state.Cache) void {
    g.forward.run(m, s, &.{.{ .cache = c, .rows = 1 }}, &.{1000}) catch {};
}
export fn gemma_exlr8_prompt(m: *g.Model, s: *g.prompt.Scratch, c: *g.state.Cache) void {
    g.prompt.run(m, s, c, &.{1000}, &.{}) catch {};
}
