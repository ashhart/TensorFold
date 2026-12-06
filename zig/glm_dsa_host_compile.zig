//! Compile served GLM DSA load, prompt, verify and teardown bodies without running Metal.
const std = @import("std");
const g = @import("tensorfold").glm_dsa;
const E = g.engine.Engine;
const Context = struct { a: std.mem.Allocator, io: std.Io, engine: *E };

export fn glmDsaCompileLoad(context_ptr: *anyopaque) bool {
    const ctx: *Context = @ptrCast(@alignCast(context_ptr));
    _ = E.load(ctx.a, ctx.io, "model", null, null, false, 4096, 1, 1 << 30) catch return false;
    return true;
}
export fn glmDsaCompileRun(context_ptr: *anyopaque) bool {
    const ctx: *Context = @ptrCast(@alignCast(context_ptr));
    const ids = [_]u32{1};
    ctx.engine.begin(0, &ids) catch return false;
    _ = ctx.engine.chunk(0, 0, 1, true) catch return false;
    var out: [1]u32 = undefined;
    ctx.engine.window(&.{.{ .slot = 0, .tokens = &ids }}, &out) catch return false;
    ctx.engine.deinit();
    return true;
}
