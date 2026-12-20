//! Compile the production Qwen3 loaders and forwards with inert images; these exports are never executed.
const std = @import("std");
const qwen = @import("qwen");
const backend = @import("backend");
const cuda = @hasDecl(qwen, "pass");
const Model = @FieldType(qwen.engine.Engine, "m");
const Device = if (cuda) backend.Driver else backend.Runtime;
const Ops = if (cuda) qwen.pass.Lm else backend.ops.Ops;

export fn load(a: *const std.mem.Allocator, io: *const std.Io, device: *const Device, path: [*]const u8, len: usize) c_int {
    var m = if (cuda)
        Model.load(a.*, io.*, device, path[0..len]) catch return 1
    else
        Model.load(a.*, io.*, device, path[0..len], .plain) catch return 1;
    m.deinit();
    return 0;
}

export fn forward(ops: *Ops, model: *const Model) c_int {
    if (cuda) {
        ops.forward(model, .{}, 512, 0, &.{1}) catch return 1;
    } else {
        qwen.lastRows(ops.*, model, 0, 0, &.{1}, .{ .ptr = 0, .kind = .bf16 }) catch return 1;
    }
    return 0;
}
