//! Compile and run both production feature arms, without test-only field or hook availability.
const std = @import("std");
const api = @import("engine_api");
pub const mem_governor_budget: u64 = @import("mem_probe").budget;
const P = @typeInfo(@FieldType(api.LaneHost, "pressure")).optional.child;
comptime {
    std.debug.assert((@sizeOf(@FieldType(api.Info, "mem_governor_budget")) == 0) == (mem_governor_budget == 0));
    std.debug.assert((@sizeOf(@FieldType(P, "managed")) == 0) == (mem_governor_budget == 0));
    std.debug.assert((@sizeOf(@FieldType(api.LaneHost.Job, "governed")) == 0) == (mem_governor_budget == 0));
}
const Counts = struct { reads: usize = 0, submits: usize = 0 };
fn info(_: *anyopaque) api.Info {
    return .{ .admit = .{ .ctx = undefined, .fits = fits } };
}
fn fits(_: *anyopaque, _: u32, _: u32) bool {
    return true;
}
fn submit(ctx: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
    const counts: *Counts = @ptrCast(@alignCast(ctx));
    counts.submits += 1;
}
fn memory(ctx: *anyopaque, _: bool) ?api.Memory {
    const counts: *Counts = @ptrCast(@alignCast(ctx));
    counts.reads += 1;
    return .{ .active = 9500 };
}
fn cancel(_: *anyopaque, _: api.Id) void {}
fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
    out.* = .{};
}
fn event(_: *anyopaque, _: api.Id, _: *const api.Event) void {}
pub fn main() !void {
    var counts: Counts = .{};
    const engine: api.Engine = .{ .ctx = &counts, .vtable = &.{ .info = info, .submit = submit, .memory = memory, .cancel = cancel, .status = status } };
    const request: api.Request = .{ .prompt = &.{ 1, 2 }, .max_tokens = 1 };
    const result = engine.submit(1, &request, .{ .ctx = &counts, .event = event });
    if (comptime mem_governor_budget == 0) {
        try result;
        std.debug.assert(counts.reads == 0 and counts.submits == 1);
    } else {
        if (result) |_| return error.AdmittedAtCriticalPressure else |err| if (err != error.MemoryPressure) return err;
        std.debug.assert(counts.reads == 1 and counts.submits == 0);
    }
}
